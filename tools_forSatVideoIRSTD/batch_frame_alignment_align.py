#!/usr/bin/env python3
"""
批量图像序列对齐处理脚本
=========================
专门用于批量处理train目录下的指定序列，对img和mask进行相同的缩放校正处理
支持保存缩放参数用于后续复原

支持多种对齐方法：
- robust: 原始鲁棒检测方法
- multi_scale: 多尺度检测方法，提高检测精度
- temporal_smooth: 时序平滑方法，减少抖动
- hybrid: 混合方法，结合多种策略

用法示例：
    python batch_frame_alignment_align.py --method robust
    python batch_frame_alignment_align.py --method multi_scale
    python batch_frame_alignment_align.py --method temporal_smooth
    python batch_frame_alignment_align.py --method hybrid
"""

import argparse
import cv2
import numpy as np
from pathlib import Path
import os
from tqdm import tqdm
import json

# 导入现有的对齐函数
import sys
sys.path.append('/home/lihaixin/DeepPro')
from frame_alignment import detect_scale_transform_robust, apply_scale_correction

def save_transform_params(transform_params, output_file):
    """
    保存变换参数到文件
    
    Args:
        transform_params: 变换参数列表 [(scale_factor, transform_matrix), ...]
        output_file: 输出文件路径
    """
    # 将transform_matrix转换为可序列化的格式
    serializable_params = []
    for scale_factor, transform_matrix in transform_params:
        if transform_matrix is not None:
            matrix_list = transform_matrix.tolist()
        else:
            matrix_list = None
        serializable_params.append({
            'scale_factor': float(scale_factor),
            'transform_matrix': matrix_list
        })
    
    # 保存为JSON格式
    with open(output_file, 'w') as f:
        json.dump(serializable_params, f, indent=2)
    
    print(f"  变换参数已保存到: {output_file}")

def get_transform_parameters_from_img_enhanced(img_sequence_dir, alignment_mode='previous', method='robust'):
    """
    增强版变换参数提取，支持多种对齐方法
    
    Args:
        img_sequence_dir: img图像序列目录
        alignment_mode: 对齐模式 ('previous', 'first', 'global')
        method: 检测方法 ('robust', 'multi_scale', 'temporal_smooth', 'hybrid')
        
    Returns:
        transform_params: 每帧的变换参数列表 [(scale_factor, transform_matrix), ...]
    """
    img_files = []
    for ext in ['*.bmp', '*.png', '*.jpg', '*.jpeg']:
        img_files.extend(Path(img_sequence_dir).glob(ext))
    img_files = sorted(img_files)
    
    if not img_files:
        print(f"错误：在 {img_sequence_dir} 中没有找到图像文件")
        return []
    
    print(f"  从 {len(img_files)} 张图像中提取变换参数 (方法: {method})...")
    
    # 读取第一帧作为参考
    reference_img = cv2.imread(str(img_files[0]), cv2.IMREAD_GRAYSCALE)
    if reference_img is None:
        print(f"  错误：无法读取参考图像 {img_files[0]}")
        return []
    
    transform_params = [(1.0, None)]  # 第一帧无需变换
    
    if method == 'multi_scale':
        # 多尺度检测方法
        transform_params = get_multi_scale_transforms(img_files, reference_img, alignment_mode)
    elif method == 'temporal_smooth':
        # 时序平滑方法
        transform_params = get_temporal_smooth_transforms(img_files, reference_img, alignment_mode)
    elif method == 'hybrid':
        # 混合方法
        transform_params = get_hybrid_transforms(img_files, reference_img, alignment_mode)
    else:
        # 默认robust方法
        transform_params = get_robust_transforms(img_files, reference_img, alignment_mode)
    
    return transform_params

def get_multi_scale_transforms(img_files, reference_img, alignment_mode):
    """多尺度检测方法"""
    print("  使用多尺度检测方法...")
    transform_params = [(1.0, None)]
    
    if alignment_mode == 'previous':
        prev_corrected_img = reference_img.copy()
        
        for i, img_file in enumerate(tqdm(img_files[1:], desc="  多尺度检测"), start=1):
            current_img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if current_img is None:
                transform_params.append((1.0, None))
                continue
            
            # 多尺度检测
            scales = [0.5, 0.75, 1.0, 1.25, 1.5]
            best_scale = 1.0
            best_confidence = 0.0
            best_matrix = None
            
            for scale in scales:
                # 缩放参考图像
                h, w = prev_corrected_img.shape
                new_h, new_w = int(h * scale), int(w * scale)
                scaled_ref = cv2.resize(prev_corrected_img, (new_w, new_h))
                
                # 检测变换
                scale_factor, confidence, transform_matrix = detect_scale_transform_robust(
                    scaled_ref, current_img, min_matches=20
                )
                
                # 调整缩放因子
                adjusted_scale = scale_factor / scale
                
                if confidence > best_confidence and 0.5 <= adjusted_scale <= 2.0:
                    best_scale = adjusted_scale
                    best_confidence = confidence
                    best_matrix = transform_matrix
            
            transform_params.append((best_scale, best_matrix))
            
            # 更新参考帧
            if best_matrix is not None:
                prev_corrected_img = apply_scale_correction(current_img, best_scale, best_matrix)
            else:
                prev_corrected_img = apply_scale_correction(current_img, best_scale)
    
    return transform_params

def get_temporal_smooth_transforms(img_files, reference_img, alignment_mode):
    """时序平滑方法"""
    print("  使用时序平滑方法...")
    
    # 先获取原始变换参数
    raw_params = get_robust_transforms(img_files, reference_img, alignment_mode)
    
    # 提取缩放因子
    scale_factors = [param[0] for param in raw_params]
    
    # 应用时序平滑
    smoothed_scales = smooth_scale_factors_enhanced(scale_factors, window_size=5, alpha=0.3)
    
    # 重建变换参数
    transform_params = []
    for i, (original_param, smoothed_scale) in enumerate(zip(raw_params, smoothed_scales)):
        if i == 0:
            transform_params.append((1.0, None))  # 第一帧不变
        else:
            # 保持原始变换矩阵，只调整缩放因子
            _, original_matrix = original_param
            transform_params.append((smoothed_scale, original_matrix))
    
    return transform_params

def get_hybrid_transforms(img_files, reference_img, alignment_mode):
    """混合方法：结合多种检测策略"""
    print("  使用混合检测方法...")
    
    # 获取多种方法的结果
    robust_params = get_robust_transforms(img_files, reference_img, alignment_mode)
    multi_scale_params = get_multi_scale_transforms(img_files, reference_img, alignment_mode)
    
    # 融合结果
    transform_params = []
    for i, (robust_param, multi_param) in enumerate(zip(robust_params, multi_scale_params)):
        if i == 0:
            transform_params.append((1.0, None))
            continue
        
        robust_scale, robust_matrix = robust_param
        multi_scale, multi_matrix = multi_param
        
        # 加权融合
        if robust_scale != 1.0 and multi_scale != 1.0:
            # 如果两种方法都检测到变换，取加权平均
            fused_scale = 0.6 * robust_scale + 0.4 * multi_scale
            fused_matrix = robust_matrix if robust_matrix is not None else multi_matrix
        elif robust_scale != 1.0:
            # 只有robust方法检测到变换
            fused_scale = robust_scale
            fused_matrix = robust_matrix
        elif multi_scale != 1.0:
            # 只有multi_scale方法检测到变换
            fused_scale = multi_scale
            fused_matrix = multi_matrix
        else:
            # 都没有检测到变换
            fused_scale = 1.0
            fused_matrix = None
        
        transform_params.append((fused_scale, fused_matrix))
    
    return transform_params

def get_robust_transforms(img_files, reference_img, alignment_mode):
    """原始robust方法"""
    transform_params = [(1.0, None)]
    
    if alignment_mode == 'previous':
        prev_corrected_img = reference_img.copy()
        
        for i, img_file in enumerate(tqdm(img_files[1:], desc="  鲁棒检测"), start=1):
            current_img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            if current_img is None:
                transform_params.append((1.0, None))
                continue
            
            # 检测相对于前一帧的变换
            scale_factor, confidence, transform_matrix = detect_scale_transform_robust(
                prev_corrected_img, current_img
            )
            
            if confidence < 0.2:
                print(f"    警告：第{i}帧检测失败，使用默认参数")
                scale_factor = 1.0
                transform_matrix = None
            
            transform_params.append((scale_factor, transform_matrix))
            
            # 更新参考帧
            if transform_matrix is not None:
                prev_corrected_img = apply_scale_correction(current_img, scale_factor, transform_matrix)
            else:
                prev_corrected_img = apply_scale_correction(current_img, scale_factor)
    
    return transform_params

def smooth_scale_factors_enhanced(scale_factors, window_size=5, alpha=0.3):
    """增强版时序平滑"""
    if len(scale_factors) < window_size:
        return scale_factors
    
    smoothed = [scale_factors[0]]  # 第一帧保持不变
    
    for i in range(1, len(scale_factors)):
        # 计算窗口内的加权平均
        start_idx = max(0, i - window_size // 2)
        end_idx = min(len(scale_factors), i + window_size // 2 + 1)
        
        window_scales = scale_factors[start_idx:end_idx]
        weights = np.exp(-alpha * np.abs(np.arange(len(window_scales)) - len(window_scales)//2))
        weights = weights / np.sum(weights)
        
        smoothed_scale = np.sum(np.array(window_scales) * weights)
        smoothed.append(smoothed_scale)
    
    return smoothed

def apply_transforms_to_sequence(input_dir, output_dir, transform_params):
    """
    将变换参数应用到图像序列
    
    Args:
        input_dir: 输入目录
        output_dir: 输出目录
        transform_params: 变换参数列表
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 获取所有图像文件
    image_files = []
    for ext in ['*.bmp', '*.png', '*.jpg', '*.jpeg']:
        image_files.extend(input_path.glob(ext))
    image_files = sorted(image_files)
    
    if not image_files:
        print(f"  错误：在 {input_dir} 中没有找到图像文件")
        return
    
    if len(image_files) != len(transform_params):
        print(f"  错误：图像数量({len(image_files)})与变换参数数量({len(transform_params)})不匹配")
        return
    
    print(f"  应用变换到 {len(image_files)} 张图像...")
    
    for i, (img_file, (scale_factor, transform_matrix)) in enumerate(
        tqdm(zip(image_files, transform_params), desc="  应用变换", total=len(image_files))
    ):
        try:
            # 读取图像
            image = cv2.imread(str(img_file))
            if image is None:
                print(f"  警告：无法读取图像 {img_file}")
                continue
            
            # 应用变换
            if i == 0:
                # 第一帧直接复制
                corrected_image = image.copy()
            else:
                corrected_image = apply_scale_correction(image, scale_factor, transform_matrix)
            
            # 保存图像
            output_file = output_path / f"{i:05d}.png"
            success = cv2.imwrite(str(output_file), corrected_image)
            
            if not success:
                print(f"  警告：无法保存图像 {output_file}")
                
        except Exception as e:
            print(f"  错误：处理图像 {img_file} 时发生异常: {str(e)}")
            continue

def process_single_sequence(seq_name, input_root, output_root, save_params=True, method='robust'):
    """
    处理单个序列
    
    Args:
        seq_name: 序列名称
        input_root: 输入根目录
        output_root: 输出根目录
        save_params: 是否保存变换参数
        method: 对齐方法 ('robust', 'multi_scale', 'temporal_smooth', 'hybrid')
    """
    print(f"\n处理序列: {seq_name} (方法: {method})")
    
    # 定义路径
    input_seq_dir = Path(input_root) / seq_name
    output_seq_dir = Path(output_root) / seq_name
    
    input_img_dir = input_seq_dir / 'img'
    output_img_dir = output_seq_dir / 'img'
    
    # 变换参数文件路径
    params_dir = output_seq_dir / 'transform_params'
    params_dir.mkdir(parents=True, exist_ok=True)
    transform_params_file = params_dir / 'alignment_params.json'
    
    # 检查输入目录
    if not input_img_dir.exists():
        print(f"  错误：输入img目录不存在 {input_img_dir}")
        return False
    
    # 创建输出目录
    output_img_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 1. 从img序列提取变换参数
        print("  步骤1: 从img序列提取变换参数...")
        transform_params = get_transform_parameters_from_img_enhanced(
            str(input_img_dir), alignment_mode='previous', method=method
        )
        
        if not transform_params:
            print("  错误：无法提取变换参数")
            return False
        
        # 2. 保存变换参数（如果需要）
        if save_params:
            print("  步骤2: 保存变换参数...")
            save_transform_params(transform_params, str(transform_params_file))
        
        # 3. 应用变换到img序列
        print("  步骤3: 应用变换到img序列...")
        apply_transforms_to_sequence(str(input_img_dir), str(output_img_dir), transform_params)
        
        # 验证img输出
        output_img_files = list(output_img_dir.glob('*.png'))
        if not output_img_files:
            print("  错误：img序列处理失败，未生成输出文件")
            return False
        
        print(f"  ✓ 序列 {seq_name} 处理完成")
        print(f"    - img输出: {len(output_img_files)} 张图像")
        if save_params:
            print(f"    - 变换参数已保存: {transform_params_file}")
        return True
        
    except Exception as e:
        print(f"  ✗ 序列 {seq_name} 处理失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    # 定义要处理的序列列表
    target_sequences = [
        '000197_05',
        '000197_06',
        '000197_07',
        '000198_01',
        '000198_02',
        '000198_03',
        '000198_04',
        '000198_05',
        '000198_06',
        '000198_07',
        '000198_08',
        '000198_09',
        '000199_01',
        '000199_02',
        '000199_03',
        '000199_04',
        '000199_05',
        '000199_06'
    ]
    
    # 定义路径
    input_root = '/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/test_aligned'  # train目录
    output_root = '/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/tmp'   # 输出到val目录
    
    parser = argparse.ArgumentParser(description="批量图像序列对齐处理脚本")
    parser.add_argument('--input_root', default=input_root,
                       help='输入根目录（train目录）')
    parser.add_argument('--output_root', default=output_root,
                       help='输出根目录（val目录）')
    parser.add_argument('--sequences', nargs='*', default=target_sequences,
                       help='要处理的序列列表')
    parser.add_argument('--no_save_params', action='store_true', 
                       help='不保存变换参数')
    parser.add_argument('--method', choices=['robust', 'multi_scale', 'temporal_smooth', 'hybrid'], 
                       default='hybrid', help='对齐方法选择')
    
    args = parser.parse_args()
    
    # 检查输入根目录
    if not Path(args.input_root).exists():
        print(f"错误：输入根目录不存在 {args.input_root}")
        return
    
    # 检查OpenCV是否支持SIFT
    try:
        sift = cv2.SIFT_create()
        print("SIFT特征检测器初始化成功")
    except Exception as e:
        print(f"错误：SIFT特征检测器初始化失败 - {e}")
        print("请确保安装了支持SIFT的OpenCV版本")
        return
    
    # 创建输出根目录
    Path(args.output_root).mkdir(parents=True, exist_ok=True)
    
    print(f"开始批量对齐处理 {len(args.sequences)} 个序列...")
    print(f"输入根目录: {args.input_root}")
    print(f"输出根目录: {args.output_root}")
    print(f"对齐方法: {args.method}")
    
    # 统计处理结果
    success_count = 0
    failed_sequences = []
    
    # 批量处理
    for seq_name in args.sequences:
        success = process_single_sequence(
            seq_name, args.input_root, args.output_root, 
            save_params=not args.no_save_params, method=args.method
        )
        if success:
            success_count += 1
        else:
            failed_sequences.append(seq_name)
    
    # 输出处理结果统计
    print(f"\n{'='*60}")
    print(f"批量对齐处理完成!")
    print(f"总序列数: {len(args.sequences)}")
    print(f"成功处理: {success_count}")
    print(f"失败处理: {len(failed_sequences)}")
    
    if failed_sequences:
        print(f"失败序列: {', '.join(failed_sequences)}")
    
    print(f"结果保存在: {args.output_root}")

if __name__ == '__main__':
    main()