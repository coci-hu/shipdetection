from ultralytics import YOLO

def main():
    # 加载训练好的模型（路径对应 runs/ssdd_train/yolov8n_ssdd/weights/best.pt）
    model = YOLO('runs/ssdd_train/yolov8n_ssdd/weights/best.pt')

    # 在验证集上评估模型
    results = model.val(
        data='datasets/SSDD+(YOLO)/data.yaml',  # 数据集配置文件路径
        imgsz=640,  # 输入图像尺寸
        device=0,  # 使用第 0 块 GPU，无 GPU 设为 'cpu'
        save=True,  # 保存验证集检测结果图像
        save_txt=True,  # 保存预测的标注文件（可选）
        project='runs/ssdd_train',  # 训练结果保存的项目文件夹，与训练时一致
        name='yolov8n_ssdd'  # 本次验证的名称，与训练时模型保存的子文件夹名一致
    )

    # 打印验证结果中的关键指标，mAP@0.5 是目标检测核心指标，越高越好
    print(f"验证集 mAP@0.5: {results.box.map50}")
    print(f"验证集 mAP@0.5:0.95: {results.box.map}")
    # 输出检测结果图像保存路径，可直接前往查看
    print(f"检测结果图像保存在：{results.save_dir}")

if __name__ == '__main__':
    main()