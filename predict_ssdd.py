from ultralytics import YOLO
import cv2  # 需安装：pip install opencv-python

def main():
    # 加载最佳模型
    model = YOLO('runs/ssdd_train/yolov8n_ssdd/weights/best.pt')

    # 待检测的图像路径（可从验证集或测试集中选择）
    img_path = 'datasets/SSDD+(YOLO)/val/images/00001.jpg'  # 替换为你的图像路径

    # 预测
    results = model(img_path)

    # 可视化检测结果
    for r in results:
        im_array = r.plot()  # 绘制检测框、类别和置信度
        cv2.imshow('Ship Detection Result', im_array)  # 临时显示
        cv2.waitKey(0)  # 按任意键关闭窗口
        cv2.destroyAllWindows()

    # 保存检测结果图像（用于论文配图）
    save_path = 'ssdd_detection_example.jpg'  # 保存到项目根目录
    cv2.imwrite(save_path, im_array)
    
    # 预测结果保存位置说明：
    # 1. 上述代码将结果保存到项目根目录：ssdd_detection_example.jpg
    # 2. 若想批量保存，可修改save_path为具体文件夹，如：
    #    save_path = 'runs/ssdd_predictions/example1.jpg'
    print(f"检测结果已保存到：{save_path}")

if __name__ == '__main__':
    main()
    