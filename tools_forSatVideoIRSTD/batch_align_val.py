#!/usr/bin/env python3
"""batch_align_val.py
Batch align image sequences for validation datasets using translational correction.

This script is specifically designed for 256×256 resolution sequences:
- 256×256 sequences are aligned using phase correlation relative to the first frame
- Other resolutions (640×512, 1024×1024, etc.) are copied without processing
- Output maintains the original resolution while correcting camera shake for 256×256

Key Features:
- Phase correlation alignment to avoid error accumulation
- ROI-based processing for better alignment accuracy
- Optional video generation with aligned sequences
- CSV export of translation parameters
- Support for multiple image formats (.bmp, .jpg, .png, etc.)

Usage:
    python batch_align_val.py \
       --root ../datasets/SatVideoIRSDT/val \
       --out /data/ssd1/lihaixin/SatVideoIRSDT/val \
       --make_video --fps 5
"""
import argparse, sys
#! adjustments: remove unused imports causing errors
from pathlib import Path
import cv2, numpy as np, csv

# 移除torch依赖，使用内置的True

# 支持的图片格式
SUPPORTED_EXTENSIONS = ['.bmp', '.jpg', '.jpeg', '.png', '.tif', '.tiff']

# ---------------- helper (copied minimal from single_align_sequence) ----------------
def align_sequence(seq_dir: Path, out_dir: Path, roi: float, make_video: bool, fps:int):
    """
    对齐单个图像序列
    
    Args:
        seq_dir: 输入序列目录
        out_dir: 输出目录
        roi: ROI裁剪比例 (0.95表示裁剪95%的中心区域)
        make_video: 是否生成对齐后的视频
        fps: 视频帧率
    
    处理逻辑:
        1. 256×256序列使用相位相关进行平移校正
        2. 其他分辨率（640×512、1024×1024等）直接复制，无需对齐
        3. 相对于首帧进行对齐，避免误差累积
        4. 支持多种图片格式（.bmp, .jpg, .png等）
    """
    # 查找所有支持的图片格式
    img_paths = []
    for ext in SUPPORTED_EXTENSIONS:
        img_paths.extend(sorted(seq_dir.glob(f'*{ext}')))
        img_paths.extend(sorted(seq_dir.glob(f'*{ext.upper()}')))  # 也支持大写扩展名
    
    if len(img_paths) < 2:
        print(f'[skip] {seq_dir.name}: <2 frames')
        return
    
    # 按文件名排序
    img_paths = sorted(img_paths, key=lambda x: x.name)
    
    first = cv2.imread(str(img_paths[0]), cv2.IMREAD_GRAYSCALE)
    if first is None:
        print(f'[skip] cannot read {img_paths[0]}')
        return
    H, W = first.shape
    vid_W = W // 2 * 2   # VideoWriter 需要偶数尺寸
    vid_H = H // 2 * 2
    # output dirs
    out_dir.mkdir(parents=True, exist_ok=True)
    out_img_dir = out_dir/'img'; out_img_dir.mkdir(exist_ok=True)
    # 不再处理mask文件
    mask_paths = []

    # 如果分辨率不是256x256，直接复制（包括640x512等）
    if not (H==256 and W==256):
        for p in img_paths:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # 保持原始扩展名或转换为.jpg
                output_name = p.stem + '.jpg'
                cv2.imwrite(str(out_img_dir/output_name), img)
        print(f'copied {seq_dir.name} without alignment (resolution: {W}x{H})')
        return
    
    # 仅对256x256分辨率的图像进行对齐处理
    print(f'processing {seq_dir.name}: {W}x{H} -> aligning to reference frame')

    def crop_roi(img):
        if roi>=1.0:
            return img
        h,w = img.shape
        rh,rw=int(h*roi),int(w*roi)
        y0,x0=(h-rh)//2,(w-rw)//2
        return img[y0:y0+rh, x0:x0+rw]

    first_f32 = first.astype(np.float32)
    first_roi = crop_roi(first_f32)
    win = cv2.createHanningWindow(first_roi.shape[::-1], cv2.CV_32F)
    # --- 直接与首帧做相位相关，避免误差累积 ---
    per_dx, per_dy = [0.0], [0.0]   # 第一帧位移为 0
    for p in img_paths[1:]:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        cur_roi = crop_roi(img)
        (dx, dy), _ = cv2.phaseCorrelate(first_roi * win, cur_roi * win)
        per_dx.append(dx)
        per_dy.append(dy)

    # 由于 dx,dy 已是相对于首帧的绝对位移，直接作为 cum_* 使用
    cum_dx = np.array(per_dx)
    cum_dy = np.array(per_dy)

    csv_path = out_dir/'translation_params.csv'
    with open(csv_path,'w',newline='') as f:
        w=csv.writer(f); w.writerow(['frame','dx','dy','cum_dx','cum_dy'])
        for idx,(dx,dy,cx,cy) in enumerate(zip(per_dx,per_dy,cum_dx,cum_dy)):
            w.writerow([idx,f'{dx:.4f}',f'{dy:.4f}',f'{cx:.4f}',f'{cy:.4f}'])
    # write frames
    writer=None
    # dirs already ensured above
    for idx, p in enumerate(img_paths):
        img=cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        M=np.float32([[1,0,-cum_dx[idx]],[0,1,-cum_dy[idx]]])
        aligned=cv2.warpAffine(img,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

        # 直接使用几何对齐结果，不做光照校正
        aligned_corr = aligned.astype(np.uint8)

        # 统一输出为.jpg格式
        output_name = p.stem + '.jpg'
        cv2.imwrite(str(out_img_dir/output_name), aligned_corr)
        # 不再处理mask文件
        if make_video:
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                vid_path = out_dir / 'aligned.mp4'
                writer = cv2.VideoWriter(str(vid_path), fourcc, fps, (vid_W, vid_H), isColor=False)

            # 若原图尺寸为奇数，裁掉末尾 1 行/列再写视频（保证与 writer 尺寸匹配）
            if (H % 2) or (W % 2):
                frame_vid = aligned_corr[:vid_H, :vid_W]
            else:
                frame_vid = aligned_corr
            writer.write(frame_vid)
    if writer is not None:
        writer.release()
    print(f'aligned {seq_dir.name}: saved to {out_dir}')

# ---------------- Main ----------------
parser=argparse.ArgumentParser(description="Batch align image sequences with focus on 256×256 resolution")
parser.add_argument('--root',default='../datasets/SatVideoIRSDT/test',help='validation root directory containing image sequences')
parser.add_argument('--out',default='../datasets/SatVideoIRSDT/test_aligned',help='output root for aligned sequences')
parser.add_argument('--roi',type=float,default=0.95,help='ROI crop ratio for alignment (0.95 = 95%% center crop)')
parser.add_argument('--make_video', default=True, action='store_true',help='generate aligned video output')
parser.add_argument('--fps',type=int,default=5,help='video frame rate')
args=parser.parse_args()

root=Path(args.root)
if not root.is_dir():
    sys.exit('root not found')

seq_dirs=[]
for d in root.iterdir():
    if not d.is_dir():
        continue
    img_dir=d/'img'
    if img_dir.is_dir():
        seq_dirs.append(img_dir)
    else:
        # create img subfolder and move images inside
        imgs = []
        for ext in SUPPORTED_EXTENSIONS:
            imgs.extend(list(d.glob(f'*{ext}')))
            imgs.extend(list(d.glob(f'*{ext.upper()}')))  # 也支持大写扩展名
        
        if not imgs:
            continue
        img_dir.mkdir(exist_ok=True)
        for p in imgs:
            p.rename(img_dir/p.name)
        seq_dirs.append(img_dir)

seq_dirs=sorted(seq_dirs)
for seq in seq_dirs:
    seq_name=seq.parent.name if (seq.name=='img') else seq.name
    out_seq=Path(args.out)/seq_name
    align_sequence(seq,out_seq,args.roi,args.make_video,args.fps)

print('='*60)
print('Batch alignment completed successfully!')
print('='*60)
print(f'Input directory: {args.root}')
print(f'Output directory: {args.out}')
print(f'Total sequences processed: {len(seq_dirs)}')
print('Note: 256×256 sequences were aligned using phase correlation')
print('      Other resolutions (640×512, 1024×1024, etc.) were copied without alignment')
print(f'      Supported image formats: {", ".join(SUPPORTED_EXTENSIONS)}')
print('='*60) 