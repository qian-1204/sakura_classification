"""
将错误案例导出到Excel表格
"""
import os
import torch
import pandas as pd
from PIL import Image
from torchvision import transforms

# 配置
CLASS_NAMES = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']
NUM_CLASSES = 5
MODEL_PATH = './checkpoints/best_model.pth'
DEVICE = 'cpu'
DATASET_DIR = './dataset'

def load_model():
    from model import get_model
    model = get_model(num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    return model

def get_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def test_single_image(model, img_path, transform):
    img = Image.open(img_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = outputs.max(1)
        prob = torch.nn.functional.softmax(outputs, dim=1).cpu().numpy()[0]
    
    return pred.item(), prob

def export_errors_to_excel():
    print("正在导出错误案例到Excel...")
    
    # 加载模型和变换
    model = load_model()
    transform = get_transform()
    
    # 收集错误案例
    error_cases = []
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATASET_DIR, class_name)
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for filename in files:
                img_path = os.path.join(class_dir, filename)
                pred, prob = test_single_image(model, img_path, transform)
                
                if pred != class_idx:
                    error_cases.append({
                        '文件名': filename,
                        '真实类别': class_name,
                        '预测类别': CLASS_NAMES[pred],
                        '预测置信度': f"{prob[pred]:.2%}",
                        '图片路径': img_path
                    })
    
    # 创建DataFrame
    df = pd.DataFrame(error_cases)
    
    # 按真实类别排序
    df = df.sort_values('真实类别')
    
    # 保存到Excel
    excel_path = './checkpoints/error_cases.xlsx'
    df.to_excel(excel_path, index=False)
    
    print(f"\n导出完成！")
    print(f"错误案例数量: {len(error_cases)} 个")
    print(f"Excel文件保存到: {excel_path}")
    
    # 打印错误案例摘要
    if error_cases:
        print("\n错误案例摘要:")
        for case in error_cases:
            print(f"  {case['真实类别']} -> {case['预测类别']}: {case['文件名']}")
    
    return excel_path

if __name__ == "__main__":
    export_errors_to_excel()

