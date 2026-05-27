"""
樱花分类系统详细测试报告生成工具
"""
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
from collections import Counter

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

def generate_report():
    print("正在生成详细测试报告...")
    
    # 加载模型和变换
    model = load_model()
    transform = get_transform()
    
    # 遍历所有图片
    all_results = []
    error_cases = []
    
    for class_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATASET_DIR, class_name)
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            for filename in files:
                img_path = os.path.join(class_dir, filename)
                pred, prob = test_single_image(model, img_path, transform)
                
                result = {
                    'filename': filename,
                    'true_class': class_name,
                    'true_idx': class_idx,
                    'pred_class': CLASS_NAMES[pred],
                    'pred_idx': pred,
                    'confidence': prob[pred],
                    'is_correct': (pred == class_idx)
                }
                
                all_results.append(result)
                
                if not result['is_correct']:
                    error_cases.append(result)
    
    # 计算统计
    correct = sum(1 for r in all_results if r['is_correct'])
    total = len(all_results)
    accuracy = correct / total * 100
    
    # 按类别统计
    class_stats = {}
    for class_name in CLASS_NAMES:
        class_results = [r for r in all_results if r['true_class'] == class_name]
        class_correct = sum(1 for r in class_results if r['is_correct'])
        class_total = len(class_results)
        class_accuracy = class_correct / class_total * 100 if class_total > 0 else 0
        class_stats[class_name] = {
            'total': class_total,
            'correct': class_correct,
            'accuracy': class_accuracy
        }
    
    # 分析错误模式
    error_patterns = Counter()
    for e in error_cases:
        pattern = f"{e['true_class']} -> {e['pred_class']}"
        error_patterns[pattern] += 1
    
    # 生成报告文本
    report_lines = []
    report_lines.append("="*70)
    report_lines.append("樱花分类识别系统 - 详细测试报告")
    report_lines.append("="*70)
    report_lines.append("")
    report_lines.append("总体统计")
    report_lines.append("-"*70)
    report_lines.append(f"测试图片总数: {total} 张")
    report_lines.append(f"正确识别: {correct} 张")
    report_lines.append(f"错误识别: {len(error_cases)} 张")
    report_lines.append(f"总体准确率: {accuracy:.2f}%")
    report_lines.append("")
    report_lines.append("各类别准确率")
    report_lines.append("-"*70)
    for class_name in CLASS_NAMES:
        stats = class_stats[class_name]
        report_lines.append(f"{class_name}: {stats['correct']}/{stats['total']} ({stats['accuracy']:.2f}%)")
    report_lines.append("")
    report_lines.append("错误模式分析")
    report_lines.append("-"*70)
    if error_patterns:
        for pattern, count in error_patterns.most_common(10):
            report_lines.append(f"  {pattern}: {count} 次")
    else:
        report_lines.append("  无错误案例")
    report_lines.append("")
    report_lines.append("详细识别结果")
    report_lines.append("-"*70)
    
    # 按类别分组显示
    for class_name in CLASS_NAMES:
        report_lines.append(f"\n【{class_name}】")
        class_results = [r for r in all_results if r['true_class'] == class_name]
        
        for r in class_results:
            status = "正确" if r['is_correct'] else "错误"
            report_lines.append(f"  [{status}] {r['filename']} -> 预测: {r['pred_class']} ({r['confidence']:.2%})")
    
    report_lines.append("\n" + "="*70)
    report_lines.append("报告生成完成")
    report_lines.append("="*70)
    
    # 保存报告
    report_text = "\n".join(report_lines)
    report_path = './checkpoints/test_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    
    # 打印报告
    for line in report_lines:
        print(line.encode('utf-8').decode('utf-8', errors='replace'))
    
    print(f"\n报告已保存到: {report_path}")
    
    return report_path

if __name__ == "__main__":
    generate_report()

