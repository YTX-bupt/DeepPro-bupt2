#!/bin/bash

# DeepPro 完整流程一键运行脚本
# 按照指定步骤顺序执行：数据对齐 -> 双向测试 -> 分辨率测试 -> 推理合并 -> 轨迹跟踪 -> 结果合并
# 所有路径都使用相对路径，确保在新环境中可以直接运行

set -e  # 遇到错误立即退出

echo "=========================================="
echo "DeepPro 完整流程一键运行脚本"
echo "=========================================="

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 打印带颜色的消息
print_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 自动整理测试集序列结构：为每个序列创建 img/ 并将图片移入
ensure_test_img_structure() {
    local test_dir="datasets/SatVideoIRSDT/test"
    if [ ! -d "$test_dir" ]; then
        print_warning "测试集目录不存在: $test_dir"
        return
    fi

    local changed=0
    shopt -s nullglob
    for seq in "$test_dir"/*; do
        [ -d "$seq" ] || continue
        if [ -d "$seq/img" ]; then
            continue
        fi
        mkdir -p "$seq/img"
        local moved_any=0
        for ext in png jpg jpeg bmp tif tiff; do
            for f in "$seq"/*.$ext; do
                [ -e "$f" ] || continue
                mv "$f" "$seq/img/"
                moved_any=1
                changed=1
            done
        done
        if [ $moved_any -eq 1 ]; then
            print_info "已整理序列: $(basename "$seq") -> 新建 img/ 并移动图片"
        fi
    done
    shopt -u nullglob
    if [ $changed -eq 0 ]; then
        print_info "测试集已是期望结构（每个序列包含 img/）"
    fi
}

# 自动检测测试集图像扩展名（.png 或 .jpg），供对齐脚本使用
detect_image_extension() {
    local test_dir="datasets/SatVideoIRSDT/test"
    if compgen -G "$test_dir/*/img/*.png" > /dev/null; then
        IMAGE_EXT=".png"
    elif compgen -G "$test_dir/*/img/*.jpg" > /dev/null || compgen -G "$test_dir/*/img/*.jpeg" > /dev/null; then
        IMAGE_EXT=".jpg"
    else
        if compgen -G "$test_dir/*/*.png" > /dev/null; then
            IMAGE_EXT=".png"
        elif compgen -G "$test_dir/*/*.jpg" > /dev/null || compgen -G "$test_dir/*/*.jpeg" > /dev/null; then
            IMAGE_EXT=".jpg"
        else
            IMAGE_EXT=".jpg"
            print_warning "未检测到测试集图片，默认使用 .jpg；如不正确请在脚本中修改 IMAGE_EXT。"
        fi
    fi
    print_info "检测到测试集图像扩展名: $IMAGE_EXT"
}

# 检查目录是否存在
check_directory() {
    if [ ! -d "$1" ]; then
        print_error "目录不存在: $1"
        exit 1
    fi
}

# 检查文件是否存在
check_file() {
    if [ ! -f "$1" ]; then
        print_error "文件不存在: $1"
        exit 1
    fi
}

# 检查Python环境
check_python() {
    if ! command -v python &> /dev/null; then
        print_error "Python 未安装或不在PATH中"
        exit 1
    fi
    print_info "Python 版本: $(python --version)"
}

# 检查必要的目录和文件
print_info "检查环境..."
check_python
check_directory "datasets"
check_directory "datasets/SatVideoIRSDT"
check_directory "tools_forSatVideoIRSTD"
check_directory "track_kalman"

print_success "环境检查完成"

# 步骤1: 检查数据格式
print_info "步骤1: 检查数据格式..."
if [ ! -d "datasets/SatVideoIRSDT/train" ] || [ ! -d "datasets/SatVideoIRSDT/val" ] || [ ! -d "datasets/SatVideoIRSDT/test" ]; then
    print_warning "请确保 datasets/SatVideoIRSDT 下包含 train、val、test 子目录"
    print_info "数据格式检查完成"
else
    print_success "数据格式检查完成"
fi

# 步骤1.5: 规范化测试集目录结构（为每个序列创建 img/ 并移动图片），并检测图片扩展名
print_info "步骤1.5: 规范化测试集目录结构并检测图片类型..."
ensure_test_img_structure
detect_image_extension

# 步骤2: 对齐测试集
print_info "步骤2: 对齐测试集..."
cd tools_forSatVideoIRSTD

# 强制重新对齐或检查对齐完整性
if [ ! -d "../datasets/SatVideoIRSDT/test_aligned" ] || [ "$(ls -A ../datasets/SatVideoIRSDT/test_aligned 2>/dev/null | wc -l)" -eq 0 ]; then
    print_info "运行测试集对齐..."
    python batch_align_val.py \
        --root ../datasets/SatVideoIRSDT/test \
        --out ../datasets/SatVideoIRSDT/test_aligned
    
    if [ $? -eq 0 ]; then
        print_success "测试集对齐完成"
    else
        print_error "测试集对齐失败"
        exit 1
    fi
else
    print_info "测试集已对齐，跳过此步骤"
fi

# 验证对齐数据的完整性
print_info "验证对齐数据完整性..."
if [ -d "../datasets/SatVideoIRSDT/test_aligned" ]; then
    aligned_count=$(find ../datasets/SatVideoIRSDT/test_aligned -type d -name "000*" | wc -l)
    original_count=$(find ../datasets/SatVideoIRSDT/test -type d -name "000*" | wc -l)
    
    print_info "原始测试集序列数: $original_count"
    print_info "对齐后序列数: $aligned_count"
    
    if [ $aligned_count -eq 0 ]; then
        print_error "对齐数据为空，重新执行对齐..."
        rm -rf ../datasets/SatVideoIRSDT/test_aligned
        python batch_align_val.py \
            --root ../datasets/SatVideoIRSDT/test \
            --out ../datasets/SatVideoIRSDT/test_aligned
        
        if [ $? -eq 0 ]; then
            print_success "重新对齐完成"
        else
            print_error "重新对齐失败"
            exit 1
        fi
    elif [ $aligned_count -lt $original_count ]; then
        print_warning "对齐数据不完整，原始: $original_count, 对齐: $aligned_count"
        print_info "等待对齐完成或检查对齐过程..."
        sleep 10
    else
        print_success "对齐数据完整性验证通过"
    fi
else
    print_error "对齐目录不存在"
    exit 1
fi

cd ..

# 步骤3: 256分辨率双向测试
print_info "步骤3: 256分辨率双向测试..."

# 确保对齐数据完全准备好
print_info "确保对齐数据完全准备好..."
if [ -d "datasets/SatVideoIRSDT/test_aligned" ]; then
    original_count=$(ls datasets/SatVideoIRSDT/test/ | wc -l)
    aligned_count=$(ls datasets/SatVideoIRSDT/test_aligned/ | wc -l)
    
    print_info "原始测试集序列数: $original_count"
    print_info "当前对齐序列数: $aligned_count"
    
    # 等待对齐完全完成
    if [ $aligned_count -lt $original_count ]; then
        print_warning "对齐数据不完整，等待对齐完成..."
        print_info "原始: $original_count, 当前: $aligned_count, 缺少: $((original_count - aligned_count))"
        
        # 持续检查直到对齐完成
        while [ $aligned_count -lt $original_count ]; do
            sleep 30  # 每30秒检查一次
            aligned_count=$(ls datasets/SatVideoIRSDT/test_aligned/ | wc -l)
            print_info "当前对齐序列数: $aligned_count / $original_count"
            
            # 如果超过10分钟还没有进展，给出警告
            if [ $((SECONDS % 600)) -eq 0 ] && [ $SECONDS -gt 600 ]; then
                print_warning "对齐过程可能卡住，请检查对齐脚本..."
            fi
        done
        
        print_success "对齐数据完整，共 $aligned_count 个序列"
    else
        print_success "对齐数据已完整"
    fi
    
    # 简化验证：只要序列数量相同即可
    print_info "验证对齐数据完整性..."
    if [ $aligned_count -eq $original_count ]; then
        print_success "对齐数据完整，序列数量匹配 ($aligned_count = $original_count)"
    else
        print_error "对齐数据不完整，序列数量不匹配 (原始: $original_count, 对齐: $aligned_count)"
        exit 1
    fi
fi

if [ ! -d "log/sem_seg/best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40" ]; then
    print_warning "请先训练256分辨率模型或确保模型路径正确"
    print_info "跳过256分辨率测试"
else
    print_info "运行256分辨率双向测试..."
    python test_bidirection.py \
        --datapath datasets/SatVideoIRSDT \
        --dataset SatVideoIRSDT256 \
        --log_dir best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40
    
    if [ $? -eq 0 ]; then
        print_success "256分辨率双向测试完成"
    else
        print_error "256分辨率双向测试失败"
        exit 1
    fi
fi

# 步骤4: 640*512分辨率测试
print_info "步骤4: 640*512分辨率测试..."
if [ ! -d "log/sem_seg/best_SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40" ]; then
    print_warning "请先训练640分辨率模型或确保模型路径正确"
    print_info "跳过640分辨率测试"
else
    print_info "运行640分辨率测试..."
    python test.py \
        --datapath datasets/SatVideoIRSDT \
        --dataset SatVideoIRSDT640 \
        --log_dir best_SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40
    
    if [ $? -eq 0 ]; then
        print_success "640分辨率测试完成"
    else
        print_error "640分辨率测试失败"
        exit 1
    fi
fi

# 步骤5: 256分辨率正向反向推理合并
print_info "步骤5: 256分辨率正向反向推理合并..."
cd tools_forSatVideoIRSTD
if [ -f "fuse_visual_masks.py" ]; then
    print_info "运行推理合并..."
    python fuse_visual_masks.py
    
    if [ $? -eq 0 ]; then
        print_success "256分辨率推理合并完成"
    else
        print_error "256分辨率推理合并失败"
        exit 1
    fi
else
    print_error "fuse_visual_masks.py 文件不存在"
    exit 1
fi
cd ..

# 步骤5.5: 640分辨率检测结果预处理（转换为追踪脚本可识别的格式）
print_info "步骤5.5: 640分辨率检测结果预处理..."
if [ -d "log/sem_seg/best_SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40/visual" ]; then
    print_info "检查640分辨率检测结果..."
    
    # 检查是否有检测结果
    visual_count=$(find log/sem_seg/best_SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40/visual -name "*.png" | wc -l)
    if [ $visual_count -gt 0 ]; then
        print_success "640分辨率检测结果已生成，共 $visual_count 个文件"
        print_info "检测结果位置: log/sem_seg/SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40/visual/"
    else
        print_warning "640分辨率检测结果为空，可能检测失败"
    fi
else
    print_warning "640分辨率检测结果目录不存在"
fi

# 步骤6: 开启追踪合并
print_info "步骤6: 开启追踪合并..."

# 256分辨率追踪
print_info "运行256分辨率追踪..."
cd track_kalman
python 256track_and_merge.py

if [ $? -eq 0 ]; then
    print_success "256分辨率追踪完成"
else
    print_error "256分辨率追踪失败"
    exit 1
fi

# 640分辨率追踪
print_info "运行640分辨率追踪..."
python 640track_and_merge.py

if [ $? -eq 0 ]; then
    print_success "640分辨率追踪完成"
else
    print_error "640分辨率追踪失败"
    exit 1
fi
cd ..

# 步骤7: 合并结果
print_info "步骤7: 合并结果..."
if [ ! -d "output" ]; then
    print_error "output 目录不存在，请检查前面的步骤是否成功"
    exit 1
fi

# 确保output目录存在
mkdir -p output

# 创建统一的结果文件夹
mkdir -p output/final_results

# 生成空的txt文件（基于常见的序列命名模式）
print_info "生成空的txt文件..."
generate_empty_txt_files() {
    local base_dir="output/final_results"
    
    # 生成197序列的txt文件 (05-07)
    for i in {5..7}; do
        filename=$(printf "000197_%02d.txt" $i)
        touch "$base_dir/$filename"
        print_info "生成文件: $filename"
    done
    
    # 生成198序列的txt文件 (01-09)
    for i in {1..9}; do
        filename=$(printf "000198_%02d.txt" $i)
        touch "$base_dir/$filename"
        print_info "生成文件: $filename"
    done
    
    # 生成199序列的txt文件 (01-06)
    for i in {1..6}; do
        filename=$(printf "000199_%02d.txt" $i)
        touch "$base_dir/$filename"
        print_info "生成文件: $filename"
    done
    
    print_success "空txt文件生成完成"
}

# 调用生成函数
generate_empty_txt_files

# 移动256分辨率结果到统一文件夹
if [ -d "output/256track_and_merge/txt" ]; then
    print_info "移动256分辨率结果到统一文件夹..."
    mv output/256track_and_merge/txt/*.txt output/final_results/
    
    # 显示移动的文件数量
    txt_count=$(ls output/256track_and_merge/txt/*.txt | wc -l)
    print_success "移动了 $txt_count 个256分辨率txt文件到 output/final_results/"
else
    print_warning "256分辨率txt目录不存在"
fi

# 移动640分辨率结果到统一文件夹
if [ -d "output/640track_and_merge/txt" ]; then
    print_info "移动640分辨率结果到统一文件夹..."
    mv output/640track_and_merge/txt/*.txt output/final_results/
    
    # 显示移动的文件数量
    txt_count=$(ls output/640track_and_merge/txt/*.txt | wc -l)
    print_success "移动了 $txt_count 个640分辨率txt文件到 output/final_results/"
else
    print_warning "640分辨率txt目录不存在"
fi

# 创建结果汇总文件
if [ -d "output/final_results" ]; then
    print_info "创建结果汇总..."
    
    # 统计总文件数
    total_files=$(ls output/final_results/*.txt 2>/dev/null | wc -l)
    
    # 创建汇总说明文件
    cat > output/final_results/README.txt << EOF
DeepPro 结果汇总
================

生成时间: $(date)
总txt文件数: $total_files

文件列表:
EOF

    # 列出所有txt文件
    ls output/final_results/*.txt 2>/dev/null | sed 's/.*\//  - /' >> output/final_results/README.txt
    
    print_success "结果汇总文件已创建: output/final_results/README.txt"
    print_info "总共生成了 $total_files 个txt文件到 output/final_results/"
else
    print_warning "final_results目录不存在"
fi

print_success "=========================================="
print_success "DeepPro 完整流程执行完成！"
print_success "=========================================="
print_info "结果文件位置:"
print_info "  - 统一结果文件夹: output/final_results/"
print_info "  - 所有txt文件: output/final_results/*.txt"
print_info "  - 结果汇总说明: output/final_results/README.txt"
print_info "  - 可视化结果: output/*/compare/"
print_info "  - 轨迹掩膜: output/*/mask/"
print_info "  - 原始txt文件: output/*/txt/" 