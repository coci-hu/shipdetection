# P2R-OBB · 旋转目标检测实验

基于 YOLOv8-OBB 的船舶检测实验代码。仓库当前实现的核心组件是 **DRCBAM**（Dynamic Rotation-aware Convolutional Block Attention Module，旋转感知动态注意力），并在 SSDD 数据集上完成训练、验证与预测链路。

> 仓库描述中的 P2R-OBB 是上层框架命名，DRCBAM 是其组件之一；框架全称与整体设计文档尚未随仓库提供。

## 组件

DRCBAM 由四部分组成：

1. **AnglePredictor**：从特征图预测旋转角度，输出范围 `[-π/4, 3π/4]`，融合全局池化与局部卷积特征
2. **DynamicChannelAttention**：用预测角度调制通道注意力权重
3. **DynamicSpatialAttention**：用预测角度调制空间注意力权重
4. **DRCBAM / DRCBAMBlock**：整合上述模块，带残差连接与特征细化，输出增强特征与预测角度

`yolov8s-db.yaml` 中在 backbone 末层与各检测头前插入 `DRCBAMBlock`。`Synergistic Feedback.txt` 记录两阶段角度反馈思路（初始角度 → 精修角度反馈，配合 ADDO 双分支头），属于伪代码说明。

## 数据集

- 主数据集：SSDD（SAR 船舶检测）
- 冒烟验证：COCO128
- DOTA、HRSC2016 等旋转检测数据集尚未在本仓库验证

## 环境

- Python + PyTorch 2.7.1+cu118
- Ultralytics 8.3
- 包名：`remote_sensing_ship`

```bash
pip install -e .
```

`requirements.txt` 已随仓库提供，但当前通过 GitHub API 读取时返回文件异常，建议本地直接查看后安装。

## 训练与预测

| 脚本 | 用途 | 关键设置 |
|---|---|---|
| `train_ssdd.py` | SSDD 主实验（YOLOv8n + RCBAM） | 50 epoch，batch 16 |
| `val_ssdd.py` | 验证 | — |
| `predict_ssdd.py` | 单图/批量预测 | — |
| `train_coco128.py` | 环境冒烟测试 | 10 epoch |
| `train_obb_drcbam.py` | DRCBAM + OBB 训练 | 100 epoch |
| `test_drcbam.py` | 模块前向与形状测试 | — |

```bash
python train_ssdd.py
python val_ssdd.py
python predict_ssdd.py
```

## 结果

`training_comparison.png` 为对比曲线，显示 P2R-OBB 在 AP50 与 AP50-95 上全程略高于 YOLOv8-OBB 基线。仓库未提供完整实验日志与逐种子结果，引用该结论时请注明来源为仓库内图片。

## 目录结构

```text
shipdetection/
├── train_ssdd.py / val_ssdd.py / predict_ssdd.py   # SSDD 实验三件套
├── train_coco128.py                                # 冒烟训练
├── train_obb_drcbam.py / test_drcbam.py            # DRCBAM 训练与测试
├── setup.py                                        # 包安装入口
├── requirements.txt
├── yolov8s-db.yaml                                 # DRCBAM + OBBDetect 结构配置
├── Synergistic Feedback.txt                        # 两阶段角度反馈伪代码
├── training_comparison.png
├── runs/                                           # 训练输出与权重
├── dist/、remote_sensing_ship.egg-info/            # 打包产物
└── *.pt                                            # 预训练权重
```

## 复现边界

- `train_obb_drcbam.py` 依赖 Ultralytics 包内的 `drcbam` 模块，该源码未随仓库提供，直接运行会失败；需先把模块文件放回 ultralytics 目录后才能复现 DRCBAM 训练。
- 早期版本的 `README_DRCBAM.md` 描述的路径（如 `ultralytics/ultralytics/nn/modules/drcbam.py`）不在本仓库中，该文件已合并到本 README。
- 权重、`runs/`、`dist/` 与 IDE 配置均已入库，权重与训练输出占仓库主要体积；建议后续改用 Release 或外部存储发布权重。

## 许可

仓库未声明 License。
