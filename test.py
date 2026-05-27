import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm
import argparse

from model import get_model
from data import get_dataloaders, CLASS_NAMES, NUM_CLASSES

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def evaluate_model(model_path, data_dir, batch_size=32, device='cuda'):
    """
    评估模型在测试集上的性能
    """
    # 获取数据加载器
    _, _, test_loader = get_dataloaders(data_dir, batch_size=batch_size)
    
    # 加载模型
    model = get_model(num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print("Evaluating model...")
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing'):
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算指标
    accuracy = accuracy_score(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4)
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    print(f"\nTest Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(report)
    
    # 绘制混淆矩阵
    plot_confusion_matrix(conf_matrix, CLASS_NAMES, os.path.dirname(model_path))
    
    return accuracy, report, conf_matrix

def plot_confusion_matrix(conf_matrix, class_names, save_dir):
    """
    绘制混淆矩阵
    """
    plt.figure(figsize=(10, 8))
    
    # 归一化混淆矩阵
    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(conf_matrix_norm, annot=conf_matrix, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': '比例'})
    
    plt.title('混淆矩阵', fontsize=16)
    plt.xlabel('预测类别', fontsize=12)
    plt.ylabel('真实类别', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    save_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Confusion matrix saved to {save_path}")

def predict_single_image(model_path, image_path, device='cuda'):
    """
    预测单张图像
    """
    from data import preprocess_image
    
    # 加载模型
    model = get_model(num_classes=NUM_CLASSES, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 预处理图像
    image = preprocess_image(image_path).to(device)
    
    # 预测
    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = probabilities.max(1)
    
    class_name = CLASS_NAMES[predicted.item()]
    confidence = confidence.item() * 100
    
    print(f"\nPrediction for {image_path}:")
    print(f"  Class: {class_name}")
    print(f"  Confidence: {confidence:.2f}%")
    
    # 打印所有类别的概率
    print("\nAll class probabilities:")
    for i, prob in enumerate(probabilities[0]):
        print(f"  {CLASS_NAMES[i]}: {prob.item() * 100:.2f}%")
    
    return class_name, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test Sakura Classification Model')
    parser.add_argument('--model_path', type=str, default='./checkpoints/best_model.pth', help='Model checkpoint path')
    parser.add_argument('--data_dir', type=str, default='./dataset', help='Dataset directory')
    parser.add_argument('--image_path', type=str, default=None, help='Single image path for prediction')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    
    args = parser.parse_args()
    
    if args.image_path:
        # 单张图像预测
        predict_single_image(args.model_path, args.image_path, args.device)
    else:
        # 完整测试集评估
        evaluate_model(args.model_path, args.data_dir, device=args.device)
