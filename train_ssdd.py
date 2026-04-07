from ultralytics import YOLO
import torch
import torch.nn as nn
from ultralytics.nn.modules import C2f  # 导入YOLOv8的CSP模块

# 1. 定义RCBAM注意力模块
class RCBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        # 通道注意力
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        # 空间注意力
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )
        # 角度预测分支（动态方向核心）
        self.angle_pred = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.Tanh()  # 输出角度范围映射
        )

    def forward(self, x):
        theta = self.angle_pred(x)  # 预测船舶方向角
        
        # 通道注意力（受角度调制）
        ca = self.channel_att(x) * (1 + torch.sin(theta))
        x = x * ca
        
        # 空间注意力（受角度调制）
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = self.spatial_att(torch.cat([avg_out, max_out], dim=1)) * (1 + torch.cos(theta))
        x = x * sa
        
        return x

# 2. 向YOLOv8插入注意力模块
def add_attention(model):
    # 遍历Backbone的C2f模块，在其后插入RCBAM
    for i, module in enumerate(model.backbone):
        if isinstance(module, C2f):
            new_module = nn.Sequential(
                module,
                RCBAM(channels=module.out_channels)  # 自动匹配通道数
            )
            model.backbone[i] = new_module
    return model

def train_dataset(data_yaml, project_name, exp_name, epochs=50):
    # 检查GPU
    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("警告：使用CPU训练，速度会很慢！")
    else:
        print(f"使用GPU：{torch.cuda.get_device_name(device)}")

    # 加载基础模型并添加注意力
    model = YOLO('yolov8n.pt')  # 基础模型
    model.model = add_attention(model.model)  # 插入注意力机制

    # 开始训练
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=16 if device != 'cpu' else 4,  # CPU批次减小
        imgsz=640,
        device=device,
        project=project_name,
        name=exp_name,
        workers=0 if device == 'cpu' else 4,  # Windows用0
        exist_ok=True  # 允许覆盖已有结果
    )
    return model

def main():
    # SSDD数据集训练
    train_dataset(
        data_yaml='datasets/SSDD+(YOLO)/data.yaml',  # 你的SSDD配置文件
        project_name='runs/ssdd_train',
        exp_name='yolov8n_ssdd_rcbam',  # 区分带注意力的实验
        epochs=50
    )

if __name__ == '__main__':
    main()
    