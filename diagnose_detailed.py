"""
樱花分类详细诊断工具
分析训练集和测试集的识别情况
"""
import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

# 导入项目模块
from data import get_dataloaders
from model import get_model

# 配置
CLASS_NAMES = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']
NUM_CLASSES = 5
MODEL_PATH = './checkpoints/best_model.pth'
DEVICE = 'cpu'

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def load_model():
    """加载模型"""
    model = get_model(num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()
    print("✅ 模型加载成功")
    return model

def evaluate_on_dataset(model, dataloader, dataset_name):
    """在数据集上评估并返回详细结果"""
    print(f"\n{'='*60}")
    print(f"📊 {dataset_name} 评估")
    print(f"{'='*60}")
    
    all_preds = []
    all_labels = []
    all_img_paths = []
    
    with torch.no_grad():
        for i, (inputs, labels) in enumerate(dataloader):
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算准确率
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\n🎯 {dataset_name} 准确率: {accuracy*100:.2f}%")
    
    # 打印分类报告
    print("\n📋 详细分类报告:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, zero_division=0))
    
    # 绘制混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel('预测类别', fontsize=14)
    plt.ylabel('真实类别', fontsize=14)
    plt.title(f'{dataset_name} - 混淆矩阵', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'./checkpoints/confusion_matrix_{dataset_name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"📈 混淆矩阵已保存: ./checkpoints/confusion_matrix_{dataset_name}.png")
    
    # 分析错误案例
    error_counts = Counter()
    for true, pred in zip(all_labels, all_preds):
        if true != pred:
            error_counts[(CLASS_NAMES[true], CLASS_NAMES[pred])] += 1
    
    if error_counts:
        print("\n❌ 最常见的识别错误:")
        for (true, pred), count in error_counts.most_common(10):
            print(f"   {true} → {pred}: {count} 次")
    
    return accuracy, all_preds, all_labels

def check_dataset_quality():
    """检查数据集质量"""
    print(f"\n{'='*60}")
    print("📂 数据集质量检查")
    print(f"{'='*60}")
    
    for class_name in CLASS_NAMES:
        class_dir = f'./dataset/{class_name}'
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            # 检查损坏的图片
            corrupted = []
            for f in files[:20]:  # 只检查前20张
                try:
                    img = Image.open(os.path.join(class_dir, f))
                    img.verify()
                except:
                    corrupted.append(f)
            
            print(f"\n{'' if not corrupted else '⚠️ '}{class_name}: {len(files)} 张")
            if corrupted:
                print(f"   发现 {len(corrupted)} 张可能损坏的图片")
    print(f"\n{'='*60}")

def main():
    print("🌸 樱花分类诊断工具")
    print("="*60)
    
    # 检查数据集
    check_dataset_quality()
    
    # 加载模型
    model = load_model()
    
    # 获取数据
    train_loader, val_loader, test_loader = get_dataloaders(
        './dataset', batch_size=32
    )
    
    # 评估训练集
    train_acc, _, _ = evaluate_on_dataset(model, train_loader, "训练集")
    
    # 评估验证集
    val_acc, _, _ = evaluate_on_dataset(model, val_loader, "验证集")
    
    # 评估测试集
    test_acc, _, _ = evaluate_on_dataset(model, test_loader, "测试集")
    
    print("\n" + "="*60)
    print("📊 诊断总结")
    print("="*60)
    print(f"训练集准确率: {train_acc*100:.2f}%")
    print(f"验证集准确率: {val_acc*100:.2f}%")
    print(f"测试集准确率: {test_acc*100:.2f}%")
    print("="*60)
    print("\n💡 建议:")
    print("1. 如果训练集很高但测试集低 -> 过拟合，增加数据或使用更强的数据增强")
    print("2. 如果训练集和测试集都低 -> 模型欠拟合，增加训练轮数或检查数据标注")
    print("3. 如果特定类别表现差 -> 检查该类别的数据质量")

if __name__ == "__main__":
    main()

