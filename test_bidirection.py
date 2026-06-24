"""
Author: Benny (modified for bidirectional inference)
Date: Nov 2019 (updated)

功能：
- 对每个序列进行正序与倒序各一次检测
- 结果分别保存到 visual_forward 与 visual_backward 目录
- 接口与 test2.py 保持一致，方便替换使用
"""

import argparse
import os
from data_utils.TestDataLoader import TestIRSeqDataLoader
import torch
import logging
from pathlib import Path
import sys
import importlib
from tqdm import tqdm
import numpy as np
from numpy import *  # noqa
from PIL import Image
from thop import profile, clever_format


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR


def parse_args():
    parser = argparse.ArgumentParser('Model (Bidirectional)')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size in testing [default: 32]')
    parser.add_argument('--epoch', type=int, default=None, help='Epoch of generator to test [default: None]')
    parser.add_argument('--gpu', type=str, default='0', help='specify gpu device')
    parser.add_argument('--seqlen', type=int, default=40, help='Frame number as an input [default: 100]')
    parser.add_argument('--datapath', type=str, default='./datasets/SatVideoIRSDT', help='Data path')
    parser.add_argument('--dataset', type=str, default='SatVideoIRSDT256', help='dataset name')
    parser.add_argument('--log_dir', type=str, default='best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40', help='experiment root')
    parser.add_argument('--logpath', type=str, default='./log/', help='Log path: ./log/')
    parser.add_argument('--visual', action='store_true', default=True, help='visualize result [default: False]')
    # parser.add_argument('--tile1024', default=False, action='store_true', help='Enable 2x2 tiling for >=1024 frames')
    # parser.add_argument('--tile_overlap', type=int, default=64, help='Overlap pixels for tiling')
    parser.add_argument('--attribution', action='store_true', default=False, help='This test is attribution analysis or not')
    parser.add_argument('--seq_inds', type=str, default=None, help='Comma-separated indices of sequences to process (for multi-GPU parallel testing)')
    parser.add_argument('--debug', action='store_true', help='Enable debugpy attach')
    parser.add_argument('--tqdm_pos', type=int, default=0, help='tqdm bar position when multi-process')
    return parser.parse_args()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) * 32 / 8 / 1024  # K


def _save_sequence_preds(seq_midpred_all, seq_name, visual_dir, dataset_name):
    if not isinstance(visual_dir, Path):
        visual_dir = Path(visual_dir)
    visual_dir = visual_dir / seq_name
    visual_dir.mkdir(exist_ok=True, parents=True)

    _, t, _, _ = seq_midpred_all.size()
    plus1 = 0 if dataset_name == 'RGB-T' else 1
    for ti in range(t):
        midpred_ti = seq_midpred_all[:, ti, :, :].numpy().copy()
        midpred_ti_png = Image.fromarray(np.uint8(midpred_ti.squeeze(0) * 255))
        png_name = '%06d.png' % (ti + 1 * plus1)
        midpred_ti_png.save(os.path.join(visual_dir, png_name))


def _run_sequence_in_direction(detector, seq_dataset, batch_size, direction='forward', tqdm_pos=0):
    """运行一个序列的推理，direction in ['forward','backward']。
    backward：按"从末帧开始"的批次顺序遍历，不做时间翻转，让早期帧使用后续帧的上下文。"""
    seq_dataloader = torch.utils.data.DataLoader(seq_dataset, batch_size=batch_size, shuffle=False)

    # 预取一批以判断返回格式
    sample_batch = next(iter(seq_dataloader))
    # 重建 dataloader 以从头迭代
    seq_dataloader = torch.utils.data.DataLoader(seq_dataset, batch_size=batch_size, shuffle=False)

    seq_midpred_all = None
    last_first = None
    last_end = None
    # 倒序场景下，使用“按帧聚合器”无关遍历顺序地对齐输出
    frame_to_tensor = {}  # g_frame_idx -> torch.Tensor shape (1,H,W)
    max_idx_seen = -1
    hw_cached = None

    def infer_images(images):
        # 不做时间翻转；倒序仅体现在 batch 遍历顺序上
        _, seq_midpred = detector(images)
        seq_midpred = torch.sigmoid(seq_midpred).data.cpu()
        return seq_midpred

    # 为了满足“从末帧开始送入”的需求：倒序时反向遍历 dataloader
    if direction == 'backward':
        batches = list(seq_dataloader)
        iterator = reversed(batches)
    else:
        iterator = seq_dataloader

    if len(sample_batch) == 4:
        for i, batch in enumerate(iterator):
            images, targets, centroids, first_end = batch
            images = images.float().cuda()
            first_frame, end_frame = first_end
            seq_midpred = infer_images(images)
            if direction == 'backward':
                # 顺序无关聚合：逐帧写入全局时间轴位置
                B, T, H, W = seq_midpred.shape
                if hw_cached is None:
                    hw_cached = (H, W)
                for ti in range(T):
                    g = int(first_frame + ti)
                    pred = seq_midpred[:, ti, :, :]
                    if g in frame_to_tensor:
                        frame_to_tensor[g] = torch.maximum(frame_to_tensor[g], pred)
                    else:
                        frame_to_tensor[g] = pred.clone()
                    if g > max_idx_seen:
                        max_idx_seen = g
            else:
                if i == 0:
                    seq_midpred_all = seq_midpred
                    last_first = first_frame
                    last_end = end_frame
                else:
                    seq_midpred_all[:, first_frame:last_end + 1, :, :] = torch.maximum(
                        seq_midpred_all[:, first_frame:, :, :],
                        seq_midpred[:, :last_end - first_frame + 1, :, :]
                    )
                    seq_midpred_all = torch.cat([
                        seq_midpred_all,
                        seq_midpred[:, last_end - first_frame + 1:, :, :]
                    ], dim=1)
                    last_first = first_frame
                    last_end = end_frame
    elif len(sample_batch) == 3:
        for i, batch in enumerate(iterator):
            images, centroids, first_end = batch
            images = images.float().cuda()
            first_frame, end_frame = first_end
            seq_midpred = infer_images(images)
            if direction == 'backward':
                B, T, H, W = seq_midpred.shape
                if hw_cached is None:
                    hw_cached = (H, W)
                for ti in range(T):
                    g = int(first_frame + ti)
                    pred = seq_midpred[:, ti, :, :]
                    if g in frame_to_tensor:
                        frame_to_tensor[g] = torch.maximum(frame_to_tensor[g], pred)
                    else:
                        frame_to_tensor[g] = pred.clone()
                    if g > max_idx_seen:
                        max_idx_seen = g
            else:
                if i == 0:
                    seq_midpred_all = seq_midpred
                    last_first = first_frame
                    last_end = end_frame
                else:
                    seq_midpred_all[:, first_frame:last_end + 1, :, :] = torch.maximum(
                        seq_midpred_all[:, first_frame:, :, :],
                        seq_midpred[:, :last_end - first_frame + 1, :, :]
                    )
                    seq_midpred_all = torch.cat([
                        seq_midpred_all,
                        seq_midpred[:, last_end - first_frame + 1:, :, :]
                    ], dim=1)
                    last_first = first_frame
                    last_end = end_frame
    else:
        print(f"    [warn] 不支持的数据格式: {len(sample_batch)} 个值")

    # 倒序：将帧聚合器重建为 (1, T, H, W)
    if direction == 'backward':
        if max_idx_seen < 0:
            return None
        H, W = hw_cached if hw_cached is not None else (200, 300)
        T = max_idx_seen + 1
        out = torch.zeros((1, T, H, W), dtype=next(iter(frame_to_tensor.values())).dtype)
        for g, pred in frame_to_tensor.items():
            out[:, g, :, :] = pred
        return out

    return seq_midpred_all


def main(args):
    def log_string(s):
        logger.info(s)
        print(s)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    experiment_dir = args.logpath + 'sem_seg/' + args.log_dir
    if args.visual:
        visual_forward_dir = Path(experiment_dir) / 'visual_forward'
        visual_backward_dir = Path(experiment_dir) / 'visual_backward'
        visual_forward_dir.mkdir(exist_ok=True, parents=True)
        visual_backward_dir.mkdir(exist_ok=True, parents=True)

    logger = logging.getLogger("Model-Bidir")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    if args.epoch is None:
        file_handler = logging.FileHandler('%s/eval_bidir.txt' % experiment_dir)
    else:
        file_handler = logging.FileHandler('%s/eval_bidir_epoch-%d.txt' % (experiment_dir, args.epoch))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)

    root = args.datapath
    NUM_CLASSES = 1
    SEQ_LEN = args.seqlen
    BATCH_SIZE = args.batch_size

    print("start loading test data ...")
    TEST_DATASET = TestIRSeqDataLoader(args.dataset, data_root=root, seq_len=SEQ_LEN, cat_len=int(SEQ_LEN * 0.1), transform=None)

    if args.seq_inds is not None:
        seq_indices = [int(x) for x in args.seq_inds.split(',') if x.strip() != '']
    else:
        seq_indices = list(range(len(TEST_DATASET)))

    model_name = os.listdir(experiment_dir + '/logs')[0].split('.')[0]
    sys.path.append(experiment_dir)
    MODEL = importlib.import_module(model_name)
    detector = MODEL.detector(NUM_CLASSES, SEQ_LEN, SEQ_LEN)
    if len(args.gpu.split(',')) > 1:
        detector = torch.nn.DataParallel(detector, device_ids=list(range(len(args.gpu.split(',')))))
    detector = detector.cuda()
    if args.epoch is None:
        checkpoint = torch.load(str(experiment_dir) + '/checkpoints/best_model.pth')
    else:
        checkpoint = torch.load(str(experiment_dir) + '/checkpoints/epoch_%d_model.pth' % args.epoch)
    try:
        detector.module.load_state_dict(checkpoint['model_state_dict'])
    except AttributeError:
        detector.load_state_dict(checkpoint['model_state_dict'])
    detector.eval()

    with torch.no_grad():
        if args.tqdm_pos == 0:
            log_string('---- EVALUATION (Bidirectional) ----')

        for seq_idx in tqdm(seq_indices, total=len(seq_indices), smoothing=0.1, position=args.tqdm_pos, desc=f'GPU{args.tqdm_pos}', ncols=80):
            seq_dataset = TEST_DATASET[seq_idx]

            # 正序
            seq_midpred_forward = _run_sequence_in_direction(
                detector, seq_dataset, BATCH_SIZE,
                direction='forward', tqdm_pos=args.tqdm_pos
            )
            # 倒序（内部按 batch 逆序送入网络，再恢复顺序拼接）
            seq_midpred_backward = _run_sequence_in_direction(
                detector, seq_dataset, BATCH_SIZE,
                direction='backward', tqdm_pos=args.tqdm_pos
            )

            # 保存
            if args.visual:
                _save_sequence_preds(seq_midpred_forward, TEST_DATASET.seq_names[seq_idx], Path(experiment_dir) / 'visual_forward', args.dataset)
                _save_sequence_preds(seq_midpred_backward, TEST_DATASET.seq_names[seq_idx], Path(experiment_dir) / 'visual_backward', args.dataset)

        # FLOPs / Params 统计
        model_for_profile = detector.module if isinstance(detector, torch.nn.DataParallel) else detector
        flops, params = profile(model_for_profile, inputs=(torch.randn(1, 1, args.seqlen, 200, 300).cuda(),))
        flops, params = clever_format([flops, params], '%.3f')
        print('FLOPS for %d frames: ' % SEQ_LEN, flops)
        print('Params:', count_parameters(detector))

        if args.tqdm_pos == 0:
            print("Done!")


if __name__ == '__main__':
    args = parse_args()
    main(args)
if __name__ == '__main__':
    args = parse_args()
    main(args)

