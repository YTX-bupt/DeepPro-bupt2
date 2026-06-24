#!/bin/bash

# DeepPro 一键运行脚本配置文件
# 请根据你的实际环境修改以下配置

# ==================== 数据集路径配置 ====================
# 数据集根目录
DATASET_ROOT="datasets/SatVideoIRSDT"

# 训练集、验证集、测试集子目录
TRAIN_DIR="train"
VAL_DIR="val"
TEST_DIR="test"
TEST_ALIGNED_DIR="test_aligned"

# ==================== 模型路径配置 ====================
# 256分辨率模型路径
MODEL_256="best_SatVideoIRSDT256__2025-08-05_11-24__SoftIoULoss_DeepPro-Plus_DataL40"

# 640分辨率模型路径
MODEL_640="SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40"

# ==================== 输出路径配置 ====================
# 输出根目录
OUTPUT_ROOT="output"

# 256分辨率输出目录
OUTPUT_256="256track_and_merge"

# 640分辨率输出目录
OUTPUT_640="640track_and_merge"

# 最终结果目录
FINAL_RESULTS_DIR="final_results"

# ==================== 工具路径配置 ====================
# 工具目录
TOOLS_DIR="tools_forSatVideoIRSTD"

# 轨迹跟踪目录
TRACK_DIR="track_kalman"

# ==================== 执行控制配置 ====================
# 是否跳过已存在的步骤 (true/false)
SKIP_EXISTING=true

# 是否启用详细日志 (true/false)
VERBOSE_LOGGING=true

# 是否在出错时继续执行 (true/false)
CONTINUE_ON_ERROR=false

# ==================== 测试参数配置 ====================
# 256分辨率测试参数
TEST_256_PARAMS="--datapath datasets/SatVideoIRSDT --dataset SatVideoIRSDT256"

# 640分辨率测试参数
TEST_640_PARAMS="--datapath datasets/SatVideoIRSDT --dataset SatVideoIRSDT640"

# ==================== 轨迹跟踪参数配置 ====================
# 256分辨率轨迹跟踪参数 (如果需要自定义参数，可以在这里添加)
TRACK_256_PARAMS=""

# 640分辨率轨迹跟踪参数 (如果需要自定义参数，可以在这里添加)
TRACK_640_PARAMS=""

# ==================== 环境检查配置 ====================
# 需要检查的Python包
REQUIRED_PACKAGES=("torch" "cv2" "numpy" "pathlib")

# 需要检查的目录
REQUIRED_DIRS=("datasets" "tools_forSatVideoIRSTD" "track_kalman" "networks")

# ==================== 日志配置 ====================
# 日志文件路径
LOG_FILE="pipeline.log"

# 是否保存日志到文件 (true/false)
SAVE_LOG_TO_FILE=true

# ==================== 性能配置 ====================
# 并行处理数量 (如果支持的话)
PARALLEL_JOBS=1

# 内存限制 (MB，0表示不限制)
MEMORY_LIMIT=0

# ==================== 自定义函数配置 ====================
# 在主要步骤执行前后可以添加自定义函数
# 例如：数据预处理、结果后处理、通知等

# 步骤执行前的自定义函数
pre_step_hook() {
    local step_name="$1"
    echo "准备执行步骤: $step_name"
    # 在这里添加自定义逻辑
}

# 步骤执行后的自定义函数
post_step_hook() {
    local step_name="$1"
    local exit_code="$2"
    echo "步骤 $step_name 执行完成，退出码: $exit_code"
    # 在这里添加自定义逻辑
}

# 成功完成后的自定义函数
on_success() {
    echo "所有步骤执行成功！"
    # 在这里添加成功后的自定义逻辑，比如发送通知、备份结果等
}

# 失败后的自定义函数
on_failure() {
    local step_name="$1"
    local exit_code="$2"
    echo "步骤 $step_name 执行失败，退出码: $exit_code"
    # 在这里添加失败后的自定义逻辑，比如错误报告、清理等
} 