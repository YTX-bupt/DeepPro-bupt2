#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
图片转视频工具 (Unicode 版)
将一系列图片拼接为 MP4 视频，完美支持中文/Unicode 路径。
"""

import os
import argparse
import cv2
import glob
import numpy as np
from tqdm import tqdm
import re


def cv_imread_unicode(filepath):
    """使用 numpy + cv2.imdecode 读取任意 Unicode 路径的图片"""
    data = np.fromfile(filepath, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def natural_sort_key(s):
    """用于自然排序文件名的辅助函数"""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def images_to_video(image_dir, output_file, framerate=30, img_pattern="*.*", resize=None):
    """将 image_dir 中匹配到的图片按自然顺序写入 MP4 视频"""
    supported_ext = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif", ".webp"]

    image_files = []
    for ext in supported_ext:
        pattern = os.path.join(image_dir, img_pattern.replace("*.*", f"*{ext}"))
        image_files.extend(glob.glob(pattern))
    image_files.sort(key=natural_sort_key)

    if not image_files:
        print(f"错误：在 {image_dir} 中未找到图片")
        return False

    # 确保输出目录存在
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"创建输出目录: {output_dir}")

    # 读取首张图片获取尺寸
    first_img = cv_imread_unicode(image_files[0])
    if first_img is None:
        print(f"错误：无法读取图片 {image_files[0]}")
        return False

    h, w = first_img.shape[:2]
    if resize:
        w, h = resize
    
    # 确保尺寸为偶数（某些编码器要求）
    w = w + (w % 2)
    h = h + (h % 2)

    # 优化编码器设置，减少抖动
    encoders = [
        ('H264', cv2.VideoWriter_fourcc(*"H264")),  # 优先使用H264
        ('mp4v', cv2.VideoWriter_fourcc(*"mp4v")),
        ('XVID', cv2.VideoWriter_fourcc(*"XVID")), 
        ('MJPG', cv2.VideoWriter_fourcc(*"MJPG"))
    ]
    
    vw = None
    for name, fourcc in encoders:
        vw = cv2.VideoWriter(output_file, fourcc, framerate, (w, h))
        if vw.isOpened():
            print(f"使用编码器: {name}")
            # 设置编码质量（如果支持）
            if name == 'H264':
                # 设置高质量编码参数
                pass
            break
        else:
            print(f"编码器 {name} 失败，尝试下一个...")
            vw.release()
    
    if not vw or not vw.isOpened():
        print("错误：无法初始化视频写入器")
        return False

    print(f"开始处理 {len(image_files)} 张图片，输出尺寸: {w}x{h}")
    success_count = 0
    
    for path in tqdm(image_files):
        img = cv_imread_unicode(path)
        if img is None:
            print(f"警告：跳过无法读取的图片 {path}")
            continue
        if resize or img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        vw.write(img)
        success_count += 1
    
    vw.release()
    
    # 验证文件是否成功保存
    if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
        print(f"视频已成功保存到：{output_file}")
        print(f"文件大小：{os.path.getsize(output_file) / (1024*1024):.2f} MB")
        print(f"成功处理：{success_count}/{len(image_files)} 张图片")
        return True
    else:
        print(f"错误：视频文件保存失败或为空")
        return False


def main():
    parser = argparse.ArgumentParser("图片序列转 MP4 (支持中文路径)")
    parser.add_argument("--input", default='/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/test_aligned/000181/img', help="输入图片目录")
    parser.add_argument("--output", default='/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/test_aligned/000181/000181.mp4', help="输出视频文件路径 (.mp4)")
    parser.add_argument("--fps", type=int, default=30, help="帧率 (建议10-20以减少抖动)")
    parser.add_argument("--pattern", default="*.*", help="图片匹配模式")
    parser.add_argument("--width", type=int, help="输出宽度")
    parser.add_argument("--height", type=int, help="输出高度")
    args = parser.parse_args()

    # 验证输入目录
    if not os.path.exists(args.input):
        print(f"错误：输入目录不存在 {args.input}")
        return

    resize = (args.width, args.height) if args.width and args.height else None
    success = images_to_video(args.input, args.output, args.fps, args.pattern, resize)
    
    if not success:
        print("视频转换失败！")
    else:
        print("视频转换成功！")


if __name__ == "__main__":
    main()
