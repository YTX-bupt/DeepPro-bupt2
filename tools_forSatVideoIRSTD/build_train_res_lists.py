#!/usr/bin/env python3
"""build_train_res_lists.py
根据分辨率自动把序列名写入 <split>256.txt / <split>640.txt / <split>1024.txt。

改进点：
- 支持 --dataset_root 指定数据根目录（默认 /home/lihaixin/DeepPro/datasets/SatVideoIRSDT）
- 支持 --split 任意名字（默认 train_all），不再限制 choices
- 支持 --list 指定序列名清单；若未提供且清单文件不存在，则自动扫描 ROOT/<split> 下的子目录
- 兼容 img 子目录或序列根目录直接放图像
"""
from pathlib import Path
import cv2
import sys
import argparse

# -------------------- 参数 --------------------
parser = argparse.ArgumentParser(description='Build resolution-based sequence lists for SatVideoIRSDT')
parser.add_argument('--dataset_root', type=str, default='/home/lihaixin/DeepPro/datasets/SatVideoIRSDT',
                    help='Dataset root containing split directories')
parser.add_argument('--split', type=str, default='seq197',
                    help='Split folder name under dataset_root (e.g., train, val, test, train_all, val_all, ...)')
parser.add_argument('--list', type=str, default=None,
                    help='Optional path to a txt file listing sequence names. If not provided and the default list is'
                         ' missing, the script will auto-scan the split directory for subfolders.')
args = parser.parse_args()

# 路径解析
DATASET_ROOT = Path(args.dataset_root)
ROOT = DATASET_ROOT / args.split
if not ROOT.is_dir():
    sys.exit(f'split directory not found: {ROOT}')

# 序列清单路径
if args.list is not None:
    LIST_PATH = Path(args.list)
else:
    LIST_PATH = DATASET_ROOT / f'{args.split}.txt'

# -------------------- 收集序列名 --------------------
if LIST_PATH.is_file():
    with open(LIST_PATH) as f:
        seq_names = [ln.strip() for ln in f if ln.strip()]
    print(f'[info] using list file: {LIST_PATH} ({len(seq_names)} names)')
else:
    # 自动扫描 split 目录的子文件夹
    print(f'[info] list file not found, auto-scan split folder: {ROOT}')
    seq_names = sorted([p.name for p in ROOT.iterdir() if p.is_dir()])
    print(f'[info] found {len(seq_names)} sequence folders')

if not seq_names:
    sys.exit('[error] no sequences found. Provide a list file or ensure the split folder contains subfolders.')

# -------------------- 分类容器 --------------------
cats = {
    (256, 256): [],
    (512, 640): [],  # 640×512 或 512×640
    (1024, 1024): []
}

# -------------------- 遍历序列 --------------------
for seq in seq_names:
    seq_dir = ROOT / seq
    if not seq_dir.is_dir():
        print(f'[warn] seq dir not found: {seq_dir}')
        continue

    # 寻找图片子目录 /img 或直接在 seq 目录
    img_dir = seq_dir / 'img'
    candidates = []
    if img_dir.is_dir():
        candidates = sorted(img_dir.glob('*.png')) or sorted(img_dir.glob('*.bmp')) or sorted(img_dir.glob('*.jpg'))
    else:
        candidates = sorted(seq_dir.glob('*.png')) or sorted(seq_dir.glob('*.bmp')) or sorted(seq_dir.glob('*.jpg'))

    if not candidates:
        print(f'[warn] no images (png/bmp/jpg) in {seq}')
        continue

    # 读取首帧判断大小
    img = cv2.imread(str(candidates[0]), cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f'[warn] failed to read {candidates[0]}')
        continue
    h, w = img.shape

    # 归一化尺寸 (小→大 排序)
    key = (min(h, w), max(h, w))
    if key in cats:
        cats[key].append(seq)
    else:
        print(f'[info] skip uncommon size {key} for {seq}')

# -------------------- 写结果 --------------------
out_root = DATASET_ROOT
for key, seqs in cats.items():
    if not seqs:
        continue
    if key == (256, 256):
        fname = f'{args.split}256.txt'
    elif key == (512, 640):
        fname = f'{args.split}640.txt'
    else:  # 1024
        fname = f'{args.split}1024.txt'
    with open(out_root / fname, 'w') as fw:
        fw.write('\n'.join(sorted(seqs)))
    print(f'Wrote {len(seqs)} seqs -> {out_root / fname}')

print('done.') 