import torch
from ultralytics import YOLO
# 导入YOLOv8的检测模型类（关键：解决安全加载限制）
from ultralytics.nn.tasks import DetectionModel

def train_and_validate():
    # 关键步骤：将YOLOv8的检测模型类添加到PyTorch的安全全局变量列表
    torch.serialization.add_safe_globals([DetectionModel])
    
    # 1. 加载YOLOv8 nano模型（现在会正常加载）
    model = YOLO('yolov8n.pt')  
    
    # 2. 训练模型（使用COCO128小数据集）
    model.train(
        data='coco128.yaml',
        epochs=10,
        imgsz=640,
        batch=4,  # 降低批次大小，避免显存问题（笔记本推荐4-8）
        device=0,
        project='runs/coco128',
        name='yolov8n_coco128',
        workers=0  # Windows系统禁用多进程，避免额外错误
    )
    
    # 3. 验证模型
    metrics = model.val()
    print("验证集mAP@0.5:", metrics.box.map50)

if __name__ == '__main__':
    train_and_validate()
    