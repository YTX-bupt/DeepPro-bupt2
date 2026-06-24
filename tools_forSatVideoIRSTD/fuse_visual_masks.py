#!/usr/bin/env python3
"""
fuse_visual_masks.py
====================
将正向 (fwd) 与反向 (rev) 推理得到的 visual masks 进行多种方式融合。
输入目录：
    --fwd: <fwd>/<seq>/<frame>.png
    --rev: <rev>/<seq>/<frame>.png
输出目录：
    --out/<method>/<seq>/<frame>.png
支持的融合方法：
1. and      : 逐像素 AND
2. or       : 逐像素 OR
3. mean     : (fwd+rev)/2 > thresh  (thresh 默认 0.6)
4. vote2    : 至少 2 张 mask 中为正 (当前只有 2 张 ⇒ 同 mean, 但保留接口)
5. half_mix : 序列前半帧用 rev，后半帧用 fwd

用法示例：
    python fuse_visual_masks.py --root visual --methods and,mean --thresh 0.5
"""
from pathlib import Path
import cv2
import argparse
import numpy as np

METHODS = {"and", "or", "mean", "vote2", "half_mix"}

def parse_args():
    ap = argparse.ArgumentParser("Fuse visual masks")
    ap.add_argument('--fwd', default='../log/sem_seg/best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40/visual_forward', help='Forward visual root')
    ap.add_argument('--rev', default='../log/sem_seg/best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40/visual_backward', help='Backward visual root')
    ap.add_argument('--out', default='../log/sem_seg/best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40/visual_fusion', help='Output fusion root')
    ap.add_argument('--methods', default='half_mix', help='and,or,mean,vote2,half_mix')
    ap.add_argument('--thresh', type=float, default=100/255)
    return ap.parse_args()


def fuse_pair(img_fwd, img_rev, method, thresh):
    if method == 'and':
        return cv2.bitwise_and(img_fwd, img_rev)
    if method == 'or':
        return cv2.bitwise_or(img_fwd, img_rev)
    if method == 'mean':
        mean = ((img_fwd.astype(np.float32) + img_rev.astype(np.float32)) / 2)
        return (mean > thresh*255).astype(np.uint8)*255
    if method == 'vote2':
        # 两张投票都为正 ⇒ 等价于 AND（对二值或阈值化后图像更符合语义）
        return cv2.bitwise_and(img_fwd, img_rev)
    raise ValueError('pair fusion only for mean/and/or/vote2')


def process_sequence(seq, dir_fwd, dir_rev, out_root, methods, thresh):
    frames = sorted([p.name for p in dir_fwd.iterdir() if p.suffix == '.png'])
    T = len(frames)
    for m in methods:
        out_seq_dir = out_root/m/seq
        out_seq_dir.mkdir(parents=True, exist_ok=True)

    for idx, fname in enumerate(frames, 1):
        fwd_path = dir_fwd / fname
        rev_path = dir_rev / fname  # rev 已经存成正序帧名
        img_fwd = cv2.imread(str(fwd_path), cv2.IMREAD_GRAYSCALE)
        img_rev = cv2.imread(str(rev_path), cv2.IMREAD_GRAYSCALE)
        if img_fwd is None or img_rev is None:
            continue
        for m in methods:
            out_path = out_root/m/seq/fname
            if m == 'half_mix':
                use_rev = idx <= T//2
                out_img = img_rev if use_rev else img_fwd
            else:
                out_img = fuse_pair(img_fwd, img_rev, m, thresh)
            cv2.imwrite(str(out_path), out_img)


def main():
    args = parse_args()
    dir_fwd = Path(args.fwd)
    dir_rev = Path(args.rev)
    out_root = Path(args.out)          # 结果写到此目录 /<method>/<seq>/
    if not dir_fwd.exists() or not dir_rev.exists():
        raise FileNotFoundError('Forward or Backward directory not found')

    methods = {m.strip() for m in args.methods.split(',') if m.strip()}
    invalid = methods - METHODS
    if invalid:
        raise ValueError(f"Unsupported methods: {invalid}")

    seqs = sorted([p.name for p in dir_fwd.iterdir() if p.is_dir()])
    for seq in seqs:
        process_sequence(seq, dir_fwd/seq, dir_rev/seq, out_root, methods, args.thresh)
        print(f"seq {seq} done.")
    print('All fusion finished.')

if __name__ == '__main__':
    main() 