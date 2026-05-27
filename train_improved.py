"""
樱花分类改进训练脚本
包含多种提升准确率的策略
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models, transforms
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import argparse
from collections import Counter

# 导入项目模块
from data import get_dataloaders, NUM_CLASSES, CLASS_NAMES

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

def get_improved_model(num_classes):
    """使用预训练的ResNet作为改进模型"""
    model = models.resnet18(pretrained=True)
    # 冻结前几层
    for param in list(model.parameters())[:-10]:
        param.requires_grad = False
    # 替换最后一层
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, num_classes)
    )
    return model

def get_improved_data_transforms():
    """改进的数据增强"""
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.3, 
            contrast=0.3, 
            saturation=0.3, 
            hue=0.1
        ),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return train_transform, val_transform

def train_improved_model(data_dir, save_dir, epochs=100, batch_size=16, lr=0.001, device='cpu'):
    """改进的训练函数"""
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 获取数据加载器
    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir, batch_size=batch_size
    )
    
    # 替换数据变换
    train_transform, val_transform = get_improved_data_transforms()
    train_loader.dataset.dataset.transform = train_transform
    val_loader.dataset.dataset.transform = val_transform
    test_loader.dataset.dataset.transform = val_transform
    
    # 获取改进模型
    model = get_improved_model(NUM_CLASSES)
    model = model.to(device)
    
    # 计算类别权重
    train_labels = []
    for batch in train_loader:
        _, labels = batch
        train_labels.extend(labels.numpy())
    label_counts = Counter(train_labels)
    class_weights = torch.tensor(
        [len(train_labels) / (len(CLASS_NAMES) * label_counts.get(i, 1)) 
         for i in range(NUM_CLASSES)], 
        dtype=torch.float32
    ).to(device)
    print(f"类别权重: {class_weights.cpu().numpy()}")
    
    # 损失函数（加权）
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    
    # 优化器和学习率调度
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    
    # 训练记录
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_acc = 0.0
    patience_counter = 0
    patience = 20
    
    print(f"开始改进训练，设备: {device}")
    print(f"类别数: {NUM_CLASSES}, 类别: {CLASS_NAMES}")
    
    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for inputs, labels in train_pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            train_pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * train_correct / train_total
            })
        
        train_loss = train_loss / train_total
        train_acc = 100. * train_correct / train_total
        
        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for inputs, labels in val_pbar:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                val_pbar.set_postfix({
                    'loss': loss.item(),
                    'acc': 100. * val_correct / val_total
                })
        
        val_loss = val_loss / val_total
        val_acc = 100. * val_correct / val_total
        
        # 更新学习率
        scheduler.step(val_acc)
        
        # 记录
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f'Epoch {epoch+1}/{epochs}:')
        print(f'  Train Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')
        
        # 保存最好的模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
            }, os.path.join(save_dir, 'best_model_improved.pth'))
            print(f'  Saved improved model with acc: {best_acc:.2f}%')
            patience_counter = 0
        else:
            patience_counter += 1
        
        # 早停
        if patience_counter >= patience:
            print(f"Early stopping triggered after {patience} epochs without improvement")
            break
    
    # 测试集评估
    print("\nEvaluating improved model on test set...")
    checkpoint = torch.load(os.path.join(save_dir, 'best_model_improved.pth'), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    
    test_acc = 100. * test_correct / test_total
    print(f'Improved model Test Accuracy: {test_acc:.2f}%')
    
    # 绘制训练曲线
    plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir, suffix='_improved')
    
    return test_acc

def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir, suffix=''):
    """绘制训练曲线"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss曲线
    ax1.plot(train_losses, label='训练损失', linewidth=2)
    ax1.plot(val_losses, label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('训练和验证损失曲线', fontsize=14)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy曲线
    ax2.plot(train_accs, label='训练准确率', linewidth=2)
    ax2.plot(val_accs, label='验证准确率', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('训练和验证准确率曲线', fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'training_curves{suffix}.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"改进训练曲线已保存")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Improved Sakura Classification Training')
    parser.add_argument('--data_dir', type=str, default='./dataset', help='Dataset directory')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Save directory')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help='Device')
    
    args = parser.parse_args()
    
    print(f"使用设备: {args.device}")
    test_acc = train_improved_model(
        data_dir=args.data_dir,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device
    )
    
    print(f"\n改进训练完成！最终测试准确率: {test_acc:.2f}%")
