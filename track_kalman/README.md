# 轨迹跟踪与合并模块 (track_kalman)

DeepPro项目集成了完整的轨迹跟踪与后处理pipeline，支持多种分辨率的红外视频序列处理。

## 主要功能

- **多目标跟踪**: 基于卡尔曼滤波的在线目标跟踪
- **轨迹合并**: 智能合并断开的轨迹片段
- **后处理优化**: 轨迹过滤、插值、孤立点去除
- **可视化输出**: 生成对比图和轨迹可视化

## 支持的分辨率

### 640分辨率跟踪 (`640track_and_merge.py`)
- 适用于640×640分辨率视频
- 保守的关联距离设置 (DIST_T1=25, DIST_T2=35)
- 智能轨迹合并 (TIME_GAP=80, DIST_GAP=40)
- 最终过滤阈值: 最小长度150帧，最小面积9像素

### 256分辨率跟踪 (`256track_and_merge.py`)
- 适用于256×256分辨率视频
- 紧凑的关联距离设置 (DIST_T1=5, DIST_T2=10)
- 轨迹合并参数 (TIME_GAP=20, DIST_GAP=30)
- 最终过滤阈值: 最小长度5帧

### 1024分辨率跟踪 (`1024track_and_merge.py`)
- 适用于1024×1024分辨率视频
- 完整的pipeline: mask→质心→跟踪→合并→可视化
- 可配置的跟踪参数和合并阈值
- 支持抖动补偿和评估指标计算

## 核心算法

### 卡尔曼滤波器
- **2D恒定加速度模型**: 状态向量 [x, y, vx, vy, ax, ay]
- **自适应协方差**: 动态调整过程噪声和观测噪声
- **预测-更新循环**: 提高跟踪稳定性和精度

### 轨迹关联
- **两阶段关联**: 先严格后宽松的关联策略
- **匈牙利算法**: 最优分配检测结果到现有轨迹
- **距离阈值**: 基于分辨率的自适应距离设置

### 轨迹合并
- **时空条件**: 时间间隔和空间距离双重约束
- **方向一致性**: 考虑轨迹运动方向的一致性
- **智能插值**: 填补轨迹中的短暂缺失

## 使用方法

### 640分辨率跟踪
```bash
python 640track_and_merge.py \
    --dataset_root /path/to/dataset \
    --pred_root /path/to/predictions \
    --out /path/to/output
```

### 256分辨率跟踪
```bash
python 256track_and_merge.py \
    --dataset_root /path/to/dataset \
    --pred_root /path/to/predictions \
    --out /path/to/output
```

### 1024分辨率跟踪
```bash
python 1024track_and_merge.py \
    --mask_root_dir /path/to/masks \
    --centroid_txt_dir /path/to/centroids \
    --track_dir /path/to/tracks \
    --merge_dir /path/to/merged \
    --compare_dir /path/to/compare
```

## 输出结构

```
output/
├── txt/         # 过滤+合并后的轨迹文件
├── mask/        # 过滤后的轨迹mask
└── compare/     # 对比图 (原图 | Track | Detect)
```

## 可调参数

### 基础参数
- **BIN_THR**: 二值化阈值
- **MIN_AREA**: 最小面积要求

### 跟踪参数
- **DIST_T1**: 第一阶段关联距离阈值
- **DIST_T2**: 第二阶段关联距离阈值
- **max_age**: 跟踪器最大未匹配帧数
- **min_hits**: 确认目标所需最小命中数

### 合并参数
- **TIME_GAP**: 合并时间间隔
- **DIST_GAP**: 合并距离间隔
- **COS_THRESH**: 方向一致性阈值

### 过滤参数
- **MIN_LEN**: 过滤孤立点的最小长度
- **FINAL_MIN_LEN**: 最终轨迹长度过滤
- **FINAL_AREA**: 最终面积过滤

## 功能开关

- **ENABLE_ADVANCED_PROCESSING**: 是否启用高级处理功能
  - `True`: 启用插值、孤立点过滤等智能功能
  - `False`: 最大化保留检测点，仅做基础轨迹合并

## 算法流程

1. **检测结果预处理**: 二值化、面积过滤
2. **轨迹初始化**: 为新的检测结果创建跟踪器
3. **轨迹预测**: 使用卡尔曼滤波器预测下一帧位置
4. **数据关联**: 将检测结果与现有轨迹关联
5. **轨迹更新**: 更新匹配的轨迹状态
6. **轨迹管理**: 删除过期的跟踪器
7. **轨迹合并**: 智能合并断开的轨迹片段
8. **后处理**: 过滤、插值、可视化
