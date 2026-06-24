#!/usr/bin/env python3
"""
批量图像序列还原处理脚本
=========================
专门用于使用val目录下的变换参数JSON文件，对visual目录的检测掩码进行逆变换还原
将对齐后的图像恢复到原始尺度

用法示例：
    python batch_frame_alignment_restore.py
    python batch_frame_alignment_restore.py --sequences 000201_01 000201_02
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
from frame_alignment import apply_scale_correction

def load_transform_params(input_file):
    """
    从文件加载变换参数
    
    Args:
        input_file: 输入文件路径
        
    Returns:
        transform_params: 变换参数列表 [(scale_factor, transform_matrix), ...]
    """
    with open(input_file, 'r') as f:
        serializable_params = json.load(f)
    
    transform_params = []
    for param in serializable_params:
        scale_factor = param['scale_factor']
        matrix_list = param['transform_matrix']
        
        if matrix_list is not None:
            transform_matrix = np.array(matrix_list, dtype=np.float32)
        else:
            transform_matrix = None
            
        transform_params.append((scale_factor, transform_matrix))
    
    return transform_params

def get_inverse_transform_params(transform_params):
    """
    计算逆变换参数用于复原
    
    Args:
        transform_params: 原始变换参数
        
    Returns:
        inverse_params: 逆变换参数
    """
    inverse_params = []
    
    for scale_factor, transform_matrix in transform_params:
        if transform_matrix is not None:
            try:
                # 计算逆变换矩阵
                inverse_matrix = cv2.invertAffineTransform(transform_matrix)
                inverse_scale = 1.0 / scale_factor
                inverse_params.append((inverse_scale, inverse_matrix))
            except:
                # 如果无法计算逆矩阵，使用缩放因子的倒数
                inverse_scale = 1.0 / scale_factor
                inverse_params.append((inverse_scale, None))
        else:
            inverse_scale = 1.0 / scale_factor
            inverse_params.append((inverse_scale, None))
    
    return inverse_params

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
    
    # visual目录下直接是掩码图片，使用灰度读取
    for i, (img_file, (scale_factor, transform_matrix)) in enumerate(
        tqdm(zip(image_files, transform_params), desc="  应用变换", total=len(image_files))
    ):
        try:
            # 读取图像（掩码图像使用灰度读取）
            image = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            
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

def restore_sequence_from_val_params(seq_name, visual_root, val_root, restored_root):
    """
    使用val目录下的变换参数对visual目录进行逆变换还原
    
    Args:
        seq_name: 序列名称
        visual_root: visual目录根路径
        val_root: val目录根路径（包含变换参数）
        restored_root: 恢复后的输出根目录
    """
    print(f"\n使用val参数恢复序列: {seq_name}")
    
    # 定义路径
    visual_seq_dir = Path(visual_root) / seq_name
    val_seq_dir = Path(val_root) / seq_name
    restored_seq_dir = Path(restored_root) / seq_name
    
    # visual目录下直接是掩码图片，不需要img/mask子目录
    restored_seq_dir.mkdir(parents=True, exist_ok=True)
    
    # 变换参数文件路径（从val目录获取）
    params_file = val_seq_dir / 'transform_params' / 'alignment_params.json'
    
    # 检查必要文件和目录
    if not params_file.exists():
        print(f"  错误：val目录中变换参数文件不存在 {params_file}")
        return False
    
    if not visual_seq_dir.exists():
        print(f"  错误：visual序列目录不存在 {visual_seq_dir}")
        return False
    
    try:
        # 加载变换参数
        print("  加载val目录中的变换参数...")
        transform_params = load_transform_params(str(params_file))
        
        # 计算逆变换参数
        print("  计算逆变换参数...")
        inverse_params = get_inverse_transform_params(transform_params)
        
        # 应用逆变换到visual目录的掩码序列
        print("  应用逆变换到visual掩码序列...")
        apply_transforms_to_sequence(str(visual_seq_dir), str(restored_seq_dir), inverse_params)
        
        # 验证输出
        output_files = list(restored_seq_dir.glob('*.png'))
        
        if output_files:
            print(f"  ✓ 序列 {seq_name} 从visual恢复完成")
            print(f"    - 输出: {len(output_files)} 张掩码图像")
            return True
        else:
            print(f"  ✗ 序列 {seq_name} 从visual恢复失败")
            return False
            
    except Exception as e:
        print(f"  ✗ 序列 {seq_name} 从visual恢复异常: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    # 定义要处理的序列列表
    target_sequences = [
        '000197_05',
        '000197_06',
        '000197_07'
        # '000001_02',
        # '000001_03',
        # '000001_04',
        # '000001_05',
        # '000001_06',
        # '000001_07',
        # '000001_08',
        # '000001_09',
        # '001001_02',
        # '001001_03',
        # '001001_04',
        # '001001_05',
        # '001001_06',
        # '001001_07',
    ]
    
    # 定义路径
    # visual目录：包含需要还原的掩码图片
    visual_root = '/home/lihaixin/DeepPro/log/sem_seg/SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40/visual'
    
    # val目录：包含变换参数的JSON文件
    val_root = '/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/tmp'
    
    # 恢复后的输出目录
    restored_root = '/home/lihaixin/DeepPro/log/sem_seg/SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40/visual_restored'
    
    parser = argparse.ArgumentParser(description="批量图像序列还原处理脚本")
    parser.add_argument('--visual_root', default=visual_root,
                       help='visual目录根路径（包含需要还原的掩码图片）')
    parser.add_argument('--val_root', default=val_root,
                       help='val目录根路径（包含变换参数）')
    parser.add_argument('--restored_root', default=restored_root,
                       help='恢复后的输出根目录')
    parser.add_argument('--sequences', nargs='*', default=target_sequences,
                       help='要处理的序列列表')
    
    args = parser.parse_args()
    
    # 检查必要目录
    if not Path(args.visual_root).exists():
        print(f"错误：visual根目录不存在 {args.visual_root}")
        return
    
    if not Path(args.val_root).exists():
        print(f"错误：val根目录不存在 {args.val_root}")
        return
    
    # 创建恢复输出目录
    Path(args.restored_root).mkdir(parents=True, exist_ok=True)
    
    print(f"开始使用val参数恢复 {len(args.sequences)} 个visual序列...")
    print(f"visual根目录: {args.visual_root}")
    print(f"val根目录: {args.val_root}")
    print(f"恢复输出根目录: {args.restored_root}")
    
    # 统计处理结果
    success_count = 0
    failed_sequences = []
    
    # 批量恢复
    for seq_name in args.sequences:
        success = restore_sequence_from_val_params(
            seq_name, args.visual_root, args.val_root, args.restored_root
        )
        if success:
            success_count += 1
        else:
            failed_sequences.append(seq_name)
    
    # 输出处理结果统计
    print(f"\n{'='*60}")
    print(f"使用val参数恢复visual处理完成!")
    print(f"总序列数: {len(args.sequences)}")
    print(f"成功恢复: {success_count}")
    print(f"失败恢复: {len(failed_sequences)}")
    
    if failed_sequences:
        print(f"失败序列: {', '.join(failed_sequences)}")
    
    print(f"恢复结果保存在: {args.restored_root}")

if __name__ == '__main__':
    main() 