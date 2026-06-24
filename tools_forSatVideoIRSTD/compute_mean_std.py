#!/usr/bin/env python3
"""compute_mean_std.py
计算数据集指定 split (train/val/test) 的像素均值与标准差，保持与 TrainDataLoader 中
内置常量的逻辑一致（逐像素灰度值，未做归一化）。

示例：
    # 计算训练集统计信息
    python compute_mean_std.py \
        --root /home/lihaixin/DeepPro/datasets/SatVideoIRSDT \
        --dataset SatVideoIRSDT256 \
        --split train

    # 计算验证集统计信息
    python compute_mean_std.py \
        --root /home/lihaixin/DeepPro/datasets/SatVideoIRSDT \
        --dataset SatVideoIRSDT640 \
        --split val

    # 计算测试集统计信息
    python compute_mean_std.py \
        --root /home/lihaixin/DeepPro/datasets/SatVideoIRSDT \
        --dataset SatVideoIRSDT1024 \
        --split test

脚本会遍历  root/{split}/<seq>/img  下的所有 *.png / *.bmp 图像，
累计求 mean / std 并打印结果。
"""
from pathlib import Path
import argparse, cv2, numpy as np, sys, glob, tqdm

parser = argparse.ArgumentParser(description='Compute pixel mean and std for dataset splits')
parser.add_argument('--root', default='/home/lihaixin/DeepPro/datasets/SatVideoIRSDT', help='dataset root, e.g. /data/xxx/SatVideoIRSDT')
parser.add_argument('--dataset', default='SatVideoIRSDT640', help='dataset name (SatVideoIRSDT256 / 640 / 1024)')
parser.add_argument('--split', default='train_all', choices=['train', 'val', 'test'], help='dataset split to process (default: train)')
parser.add_argument('--list', default=None, help='optional txt list of sequence names; default uses {split}XXX.txt')
args = parser.parse_args()

root = Path(args.root)
if not root.is_dir():
    sys.exit('root not found')

# 解析 list 文件
if args.list:
    list_path = Path(args.list)
else:
    if args.dataset.endswith('256'):
        list_path = root/f'{args.split}256.txt'
    elif args.dataset.endswith('640'):
        list_path = root/f'{args.split}640.txt'
    elif args.dataset.endswith('1024'):
        list_path = root/f'{args.split}1024.txt'
    else:
        list_path = root/f'{args.split}.txt'
if not list_path.is_file():
    sys.exit(f'list file not found: {list_path}')

seq_names = np.loadtxt(list_path, dtype=str).tolist()

# 累计像素总和和平方和
count = 0
sum_pix = 0.0
sum_sq = 0.0

for seq in tqdm.tqdm(seq_names, desc=f'scanning {args.split} split'):
    img_dir = root/args.split/seq/'img'
    if not img_dir.is_dir():
        img_dir = root/args.split/seq  # 兼容直接平铺
    imgs = sorted(glob.glob(str(img_dir/'*.png')))
    if not imgs:
        imgs = sorted(glob.glob(str(img_dir/'*.bmp')))
    if not imgs:
        print(f'[warn] no images for {seq}')
        continue
    for p in imgs:
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        count += img.size
        sum_pix += img.sum()
        sum_sq += (img.astype(np.float32)**2).sum()

if count == 0:
    sys.exit('no pixels found')

mean = sum_pix / count
std = np.sqrt(sum_sq / count - mean**2)
print(f'Dataset: {args.dataset}')
print(f'Split: {args.split}')
print(f'Total pixels: {count:,}')
print(f'Mean = {mean:.4f}')
print(f'Std  = {std:.4f}') 