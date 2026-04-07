# DRCBAM: Dynamic Rotation-aware CBAM for YOLOv8 OBB

## 概述

DRCBAM (Dynamic Rotation-aware Convolutional Block Attention Module) 是一个专为YOLOv8 OBB (Oriented Bounding Box) 设计的动态注意力模块。该模块结合了角度预测和注意力机制，能够根据预测的旋转角度动态调整注意力权重，从而提升旋转目标检测的性能。

## 主要特性

- **角度预测**: 自动预测特征图中的旋转角度
- **动态通道注意力**: 基于预测角度调整通道注意力权重
- **动态空间注意力**: 基于预测角度调整空间注意力权重
- **端到端训练**: 与YOLOv8 OBB模型完全集成，支持端到端训练
- **高效设计**: 轻量级设计，对计算开销影响最小

## 模块架构

### 1. AnglePredictor (角度预测器)
- 从特征图中预测旋转角度
- 结合全局和局部特征进行角度预测
- 输出角度范围: [-π/4, 3π/4]

### 2. DynamicChannelAttention (动态通道注意力)
- 基于预测角度调整通道注意力权重
- 结合标准通道注意力和角度调制
- 自适应调整特征通道的重要性

### 3. DynamicSpatialAttention (动态空间注意力)
- 基于预测角度调整空间注意力权重
- 结合标准空间注意力和角度调制
- 自适应调整空间位置的重要性

### 4. DRCBAM (主模块)
- 整合角度预测和动态注意力机制
- 包含残差连接和特征细化
- 输出增强特征和预测角度

## 使用方法

### 1. 基本使用

```python
from ultralytics.nn.modules.drcbam import DRCBAM, DRCBAMBlock
import torch

# 创建DRCBAM模块
drcbam = DRCBAM(in_channels=256, reduction=16, kernel_size=7)

# 前向传播
x = torch.randn(2, 256, 32, 32)
enhanced_features, predicted_angle = drcbam(x)

print(f"Enhanced features shape: {enhanced_features.shape}")
print(f"Predicted angle shape: {predicted_angle.shape}")
```

### 2. 集成到YOLOv8 OBB

```python
from ultralytics.models.yolo.obb.yolov8_obb_drcbam import create_yolov8_obb_drcbam

# 创建带DRCBAM的YOLOv8 OBB模型
model = create_yolov8_obb_drcbam(
    cfg='ultralytics/ultralytics/cfg/models/v8/yolov8n-obb-drcbam.yaml',
    ch=3,
    nc=80,
    verbose=True
)

# 前向传播
x = torch.randn(1, 3, 640, 640)
output = model(x)

# 获取预测角度
predicted_angles = model.get_predicted_angles()
print(f"Number of DRCBAM modules: {len(model.drcbam_modules)}")
```

### 3. 训练模型

```python
# 使用提供的训练脚本
python train_obb_drcbam.py
```

### 4. 测试模块

```python
# 运行测试脚本
python test_drcbam.py
```

## 配置文件

使用 `yolov8n-obb-drcbam.yaml` 配置文件，该文件在以下位置集成了DRCBAM模块：

- **Backbone**: 在最后一个特征层后添加DRCBAM
- **Head**: 在每个检测头前添加DRCBAM

```yaml
# Backbone中的DRCBAM
- [-1, 1, DRCBAMBlock, [1024, 1024]] # 10-DRCBAM attention

# Head中的DRCBAM
- [-1, 1, DRCBAMBlock, [512, 512]] # 14-DRCBAM attention
- [-1, 1, DRCBAMBlock, [256, 256]] # 18-DRCBAM attention
- [-1, 1, DRCBAMBlock, [512, 512]] # 22-DRCBAM attention
- [-1, 1, DRCBAMBlock, [1024, 1024]] # 26-DRCBAM attention
```

## 性能优势

1. **提升检测精度**: 通过动态注意力机制提升旋转目标检测精度
2. **角度感知**: 自动学习目标的角度信息，提升OBB预测准确性
3. **计算高效**: 轻量级设计，对推理速度影响最小
4. **端到端训练**: 与现有YOLOv8 OBB训练流程完全兼容

## 技术细节

### 角度预测
- 使用全局平均池化和局部卷积特征
- 结合全局和局部信息进行角度预测
- 输出角度范围与OBB head保持一致

### 动态注意力
- 通道注意力: 基于预测角度调制通道权重
- 空间注意力: 基于预测角度调制空间权重
- 残差连接: 保持原始特征信息

### 集成方式
- 在backbone和head的关键位置插入DRCBAM模块
- 支持多尺度特征增强
- 与现有YOLOv8架构完全兼容

## 实验建议

1. **数据集**: 建议在旋转目标检测数据集上测试（如DOTA、HRSC2016等）
2. **训练策略**: 使用与标准YOLOv8 OBB相同的训练策略
3. **超参数**: 可以调整reduction参数来平衡性能和计算开销
4. **评估指标**: 使用mAP、角度精度等指标评估性能

## 文件结构

```
ultralytics/ultralytics/nn/modules/
├── drcbam.py                    # DRCBAM模块实现
├── __init__.py                  # 模块导入
└── ...

ultralytics/ultralytics/cfg/models/v8/
└── yolov8n-obb-drcbam.yaml     # 配置文件

ultralytics/ultralytics/models/yolo/obb/
└── yolov8_obb_drcbam.py        # 模型类

train_obb_drcbam.py             # 训练脚本
test_drcbam.py                  # 测试脚本
README_DRCBAM.md                # 说明文档
```

## 注意事项

1. **内存使用**: DRCBAM模块会增加一定的内存使用，建议在GPU上训练
2. **训练时间**: 由于增加了注意力计算，训练时间会略有增加
3. **模型大小**: 模型参数量会有所增加，但增加幅度较小
4. **兼容性**: 与现有YOLOv8 OBB代码完全兼容

## 未来改进

1. **多尺度注意力**: 支持多尺度特征融合
2. **自适应权重**: 根据任务自动调整注意力权重
3. **轻量化设计**: 进一步减少计算开销
4. **其他任务**: 扩展到其他旋转目标检测任务

