#!/usr/bin/env python3
"""
帧差处理脚本
===========
支持多种帧差模式：与第一帧做差、与相邻帧做差等。

用法示例：
    python frame_diff_processor.py \
        --input_dir /path/to/sequence \
        --output_dir /path/to/output \
        --diff_mode first \
        --frame_gap 1
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import os
from tqdm import tqdm

def process_frame_difference(input_dir, output_dir, diff_mode='first', frame_gap=1):
    """
    处理帧差：支持多种参考帧模式
    
    Args:
        input_dir: 输入图像目录路径
        output_dir: 输出目录路径
        diff_mode: 帧差模式 ('first', 'previous', 'gap')
                  - 'first': 与第一帧做差
                  - 'previous': 与前一帧做差
                  - 'gap': 与前N帧做差
        frame_gap: 当mode='gap'时，与前第N帧做差
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有图像文件（支持bmp和png）
    image_files = []
    for ext in ['*.bmp', '*.png', '*.jpg', '*.jpeg']:
        image_files.extend(input_path.glob(ext))
    image_files = sorted(image_files)
    
    if not image_files:
        print(f"错误：在 {input_dir} 中没有找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 个图像文件")
    print(f"帧差模式: {diff_mode}")
    if diff_mode == 'gap':
        print(f"帧间隔: {frame_gap}")
    
    # 读取所有帧（用于gap模式或first模式）
    frames = []
    if diff_mode in ['first', 'gap']:
        print("预加载所有帧...")
        for img_file in tqdm(image_files, desc="加载图像"):
            frame = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if frame is None:
                print(f"警告：无法读取帧 {img_file}")
                frames.append(None)
            else:
                frames.append(frame)
    
    # 处理每一帧
    for i, img_file in enumerate(tqdm(image_files, desc="处理帧差")):
        if diff_mode == 'first':
            # 与第一帧做差模式
            if i == 0:
                # 第一帧，保存原图
                output_file = output_path / f"{i:05d}.png"
                cv2.imwrite(str(output_file), frames[0])
                continue
            
            if frames[i] is None or frames[0] is None:
                continue
                
            # 计算与第一帧的差值
            frame_diff = cv2.absdiff(frames[i], frames[0])
            
        elif diff_mode == 'previous':
            # 与前一帧做差模式
            current_frame = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if current_frame is None:
                print(f"警告：无法读取帧 {img_file}")
                continue
            
            if i == 0:
                # 第一帧，保存原图
                output_file = output_path / f"{i:05d}.png"
                cv2.imwrite(str(output_file), current_frame)
                prev_frame = current_frame
                continue
            
            # 确保尺寸一致
            if current_frame.shape != prev_frame.shape:
                print(f"警告：帧 {img_file} 尺寸不一致，跳过")
                continue
            
            # 计算与前一帧的差值
            frame_diff = cv2.absdiff(current_frame, prev_frame)
            prev_frame = current_frame
            
        elif diff_mode == 'gap':
            # 与前N帧做差模式
            if i < frame_gap:
                # 前N帧，保存原图
                output_file = output_path / f"{i:05d}.png"
                if frames[i] is not None:
                    cv2.imwrite(str(output_file), frames[i])
                continue
            
            if frames[i] is None or frames[i - frame_gap] is None:
                continue
            
            # 计算与前第N帧的差值
            frame_diff = cv2.absdiff(frames[i], frames[i - frame_gap])
            
        else:
            print(f"错误：不支持的帧差模式 {diff_mode}")
            return
        
        # 保存结果
        output_file = output_path / f"{i:05d}.png"
        cv2.imwrite(str(output_file), frame_diff)
    
    print(f"帧差处理完成，结果保存在: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="帧差处理脚本")
    parser.add_argument('--input_dir', default='/home/lihaixin/DeepPro/output/aligned_frames', 
                       help='输入图像目录路径（建议使用对齐后的图像）')
    parser.add_argument('--output_dir', default='/home/lihaixin/DeepPro/output/img_diff', 
                       help='输出目录路径')
    parser.add_argument('--diff_mode', choices=['first', 'previous', 'gap'], default='first',
                       help='帧差模式: first=与第一帧做差, previous=与前一帧做差, gap=与前N帧做差')
    parser.add_argument('--frame_gap', type=int, default=1,
                       help='当diff_mode=gap时，与前第N帧做差 (默认1)')
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not Path(args.input_dir).exists():
        print(f"错误：输入目录不存在 {args.input_dir}")
        return
    
    # 参数验证
    if args.frame_gap < 1:
        print("错误：frame_gap 必须大于等于1")
        return
    
    # 处理帧差
    process_frame_difference(args.input_dir, args.output_dir, args.diff_mode, args.frame_gap)

if __name__ == '__main__':
    main()