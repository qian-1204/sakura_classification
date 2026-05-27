"""
樱花分类详细诊断工具
分析模型性能和错误案例
"""
import os
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from pathlib import Path

# 导入项目模块
from model import get_model
from data import get_dataloaders, NUM_CLASSES, CLASS_NAMES

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

class DiagnosisTool:
    def __init__(self, model_path, data_dir, device='cpu'):
        self.device = device
        self.data_dir = data_dir
        self.model_path = model_path
        
        # 加载模型
        self.model = get_model(num_classes=NUM_CLASSES, pretrained=False)
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        print("模型加载完成")
        
    def analyze_errors(self, test_loader):
        """分析测试错误案例"""
        print("\n" + "="*60)
        print("错误案例分析")
        print("="*60)
        
        all_labels = []
        all_preds = []
        error_cases = []
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                _, preds = outputs.max(1)
                
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                
                # 记录错误案例
                for i, (label, pred) in enumerate(zip(labels, preds)):
                    if label != pred:
                        error_cases.append({
                            'true_label': CLASS_NAMES[label.item()],
                            'pred_label': CLASS_NAMES[pred.item()]
                        })
        
        # 打印错误统计
        print(f"\n总测试样本: {len(all_labels)}")
        print(f"错误样本: {len(error_cases)}")
        print(f"错误率: {len(error_cases)/len(all_labels)*100:.2f}%")
        
        if error_cases:
            print("\n错误案例统计:")
            error_pairs = Counter((e['true_label'], e['pred_label']) for e in error_cases)
            for (true, pred), count in error_pairs.most_common():
                print(f"  {true} -> {pred}: {count} 次")
        
        return all_labels, all_preds
    
    def plot_confusion_matrix(self, labels, preds, save_path='confusion_matrix_detailed.png'):
        """绘制详细的混淆矩阵"""
        cm = confusion_matrix(labels, preds)
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.xlabel('预测类别', fontsize=14)
        plt.ylabel('真实类别', fontsize=14)
        plt.title('混淆矩阵', fontsize=16)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n混淆矩阵已保存到: {save_path}")
    
    def print_detailed_report(self, labels, preds):
        """打印详细的分类报告"""
        print("\n" + "="*60)
        print("详细分类报告")
        print("="*60)
        print(classification_report(labels, preds, target_names=CLASS_NAMES))
    
    def predict_single_image(self, image_path):
        """预测单张图片"""
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model(img_tensor)
            probs = torch.softmax(output, dim=1)[0]
            _, pred_idx = output.max(1)
        
        pred_class = CLASS_NAMES[pred_idx.item()]
        confidence = probs[pred_idx.item()].item() * 100
        
        # 显示Top 3预测
        top3_probs, top3_indices = torch.topk(probs, 3)
        
        print(f"\n图片: {os.path.basename(image_path)}")
        print(f"预测: {pred_class} (置信度: {confidence:.2f}%)")
        print("Top 3 预测:")
        for i, (prob, idx) in enumerate(zip(top3_probs, top3_indices)):
            print(f"  {i+1}. {CLASS_NAMES[idx.item()]}: {prob.item()*100:.2f}%")
        
        return pred_class, confidence
    
    def run_full_diagnosis(self):
        """运行完整诊断"""
        print("="*60)
        print("樱花分类系统诊断工具")
        print("="*60)
        
        # 获取数据
        _, _, test_loader = get_dataloaders(self.data_dir, batch_size=32)
        
        # 分析错误
        labels, preds = self.analyze_errors(test_loader)
        
        # 绘制混淆矩阵
        self.plot_confusion_matrix(labels, preds)
        
        # 打印详细报告
        self.print_detailed_report(labels, preds)
        
        print("\n" + "="*60)
        print("诊断完成！")
        print("="*60)
        print("""
建议的改进措施:

1. 如果主要是大岛樱和染井吉野樱混淆:
   - 检查这两个类别的标注是否正确
   - 增加更多能区分它们的特征图片（关注叶片和花瓣颜色）

2. 如果是所有类别都有问题:
   - 增加更多训练数据
   - 检查数据质量，删除低质量图片
   - 尝试更多的训练轮数

3. 如果某些类别特别差:
   - 检查该类别的训练样本数量
   - 增加该类别的样本

4. 通用改进:
   - 使用更强的数据增强
   - 尝试预训练模型微调
   - 增加训练轮数
        """)

def main():
    model_path = './checkpoints/best_model.pth'
    data_dir = './dataset'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    tool = DiagnosisTool(model_path, data_dir, device)
    tool.run_full_diagnosis()

if __name__ == "__main__":
    main()
