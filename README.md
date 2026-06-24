# DeepPro: 多尺度红外目标检测网络

## 项目简介

DeepPro是一个基于深度学习的红外目标检测网络，专门设计用于处理红外视频序列中的目标检测任务。该项目采用多尺度架构和注意力机制，能够有效检测红外视频中的运动目标。

## 主要特性

- **多尺度检测**: 采用三个不同分辨率的并行分支，提高检测精度
- **CBAM注意力机制**: 集成通道注意力和空间注意力，增强特征表示
- **时序建模**: 使用TPro模块进行时序特征建模
- **多种损失函数**: 支持HAM、HPM、SLS、SoftIoU、BCEFocal等多种损失函数
- **红外视频专用**: 针对红外视频序列优化，支持多种红外数据集

## 项目结构

```
DeepPro/
├── networks/                 # 网络模型定义
│   ├── models/              # 主要模型架构
│   │   ├── DeepPro_MultiScale_CBAM.py    # 多尺度CBAM模型
│   │   ├── DeepPro-Plus.py               # DeepPro增强版
│   │   └── DeepPro.py                    # 基础DeepPro模型
│   ├── losses/              # 损失函数实现
│   └── layers/              # 网络层实现
├── data_utils/              # 数据加载和预处理
├── datasets/                # 数据集目录
│   └── SatVideoIRSDT/      # 卫星视频红外数据集
├── tools_forSatVideoIRSTD/  # 卫星视频专用工具
├── track_kalman/            # 卡尔曼滤波跟踪模块 (详见 [track_kalman/README.md](track_kalman/README.md))
├── metric_plots/            # 评估指标图表
├── output/                  # 输出结果
├── log/                     # 训练日志
├── train.py                 # 训练脚本
├── test.py                  # 测试脚本
├── test_val.py              # 验证测试脚本
├── test_bidirection.py      # 双向测试脚本
├── write_results.py         # 结果写入工具
├── ShootingRules.py         # 射击规则
└── requirements.txt          # 环境依赖
```

## 环境要求

- Python 3.7+
- PyTorch 1.8+
- CUDA 10.0+ (GPU训练)
- 其他依赖见 `requirements.txt`

## 安装

1. 克隆项目
```bash
git clone <repository-url>
cd DeepPro
```

2. 安装依赖
```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型

```bash
python train.py \
    --model DeepPro-Plus \
    --dataset SatVideoIRSDT640 \
    --batch_size 16 \
    --epoch 400 \
    --learning_rate 0.002 \
    --gpu 0 \
    --seqlen 40 \
    --loss_function BCEFocal \
    --datapath /path/to/your/dataset
```

### 测试模型

```bash
python test.py \
    --dataset SatVideoIRSDT640 \
    --log_dir your_experiment_name \
    --gpu 0 \
    --seqlen 40 \
    --datapath /path/to/your/dataset \
    --visual
```

### 主要参数说明

- `--model`: 模型名称 (DeepPro, DeepPro-Plus, DeepPro_MultiScale_CBAM)
- `--dataset`: 数据集名称
- `--batch_size`: 批次大小
- `--epoch`: 训练轮数
- `--learning_rate`: 学习率
- `--gpu`: GPU设备ID
- `--seqlen`: 输入序列长度
- `--loss_function`: 损失函数类型
- `--datapath`: 数据集路径

## 支持的损失函数

- **HAM**: 高精度匹配损失
- **HPM**: 高精度匹配损失变体
- **SLS**: 软IoU损失
- **SoftIoU**: 软IoU损失
- **BCEFocal**: BCE焦点损失

## 数据集支持

- **SatVideoIRSDT**: 卫星视频红外数据集
- **NUDT-MIRSDT**: 国防科技大学红外数据集
- **RGB-T**: RGB-热红外数据集
- **IRDST-simulation**: 红外目标检测仿真数据集

## 模型架构

### DeepPro_MultiScale_CBAM

主要特点：
- 三个并行分支处理不同分辨率
- CBAM注意力机制增强特征表示
- 时序差分卷积提高运动敏感性
- TPro模块进行时序建模

### DeepPro-Plus

- 增强版DeepPro模型
- 优化的网络结构
- 改进的特征提取

## 训练配置

- 支持多GPU训练
- 学习率衰减策略
- 多种优化器选择 (Adam/SGD)
- 可配置的评估频率

## 评估指标

- IoU (Intersection over Union)
- 检测精度
- 召回率
- F1分数

## 结果可视化

测试时使用 `--visual` 参数可以生成可视化结果，包括：
- 检测结果叠加在原视频上
- 置信度热力图
- 时序检测曲线

## 注意事项

1. 确保数据集路径正确配置
2. GPU内存要求根据批次大小和序列长度调整
3. 训练时建议使用验证集监控过拟合
4. 测试时注意模型权重文件路径

