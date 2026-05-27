import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.model_selection import train_test_split

# 樱花类别定义
SAKURA_CLASSES = {
    '染井吉野樱': 0,
    '关山樱': 1,
    '寒绯樱': 2,
    '大岛樱': 3,
    '阳光樱': 4
}

CLASS_NAMES = list(SAKURA_CLASSES.keys())
NUM_CLASSES = len(SAKURA_CLASSES)

class SakuraDataset(Dataset):
    """
    樱花分类数据集
    加载本地的樱花图像数据
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        # 遍历每个类别文件夹
        for class_name, class_idx in SAKURA_CLASSES.items():
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        img_path = os.path.join(class_dir, img_name)
                        self.image_paths.append(img_path)
                        self.labels.append(class_idx)
        
        print(f"Loaded {len(self.image_paths)} images from {data_dir}")
        print(f"Class distribution: {np.bincount(self.labels)}")
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        # 数据变换
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_data_transforms():
    """
    获取数据变换，包含训练和验证的不同增强策略
    """
    # 训练集数据增强
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(
            brightness=0.2, 
            contrast=0.2, 
            saturation=0.2, 
            hue=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # 验证/测试集数据变换
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return train_transform, val_transform

def get_dataloaders(data_dir, batch_size=32, val_split=0.1, test_split=0.1, seed=42):
    """
    获取训练、验证、测试数据加载器
    按照 8:1:1 的比例划分数据集
    """
    train_transform, val_transform = get_data_transforms()

    # 首先加载所有数据
    full_dataset = SakuraDataset(data_dir, transform=None)
    total_samples = len(full_dataset)

    # 检查数据集大小，调整划分比例以确保每个类别都有样本
    if total_samples < 50:
        # 小数据集：使用更合理的划分
        samples_per_class = {}
        for idx in range(total_samples):
            label = full_dataset.labels[idx]
            if label not in samples_per_class:
                samples_per_class[label] = []
            samples_per_class[label].append(idx)

        # 计算每个类别有多少样本
        min_samples_per_class = min(len(samples) for samples in samples_per_class.values())

        # 根据样本数量调整划分
        if min_samples_per_class < 3:
            # 每个类别少于3张图片：80%训练，20%测试
            train_data = []
            test_data = []
            for label, indices in samples_per_class.items():
                n_train = max(1, int(len(indices) * 0.8))
                train_data.extend(indices[:n_train])
                test_data.extend(indices[n_train:])
            val_data = train_data[:len(test_data)]  # 从训练集中取一些作为验证
            train_data = train_data[len(test_data):]
        else:
            # 每个类别3-5张图片：70%训练，15%验证，15%测试
            train_data = []
            val_data = []
            test_data = []
            for label, indices in samples_per_class.items():
                n_train = max(1, int(len(indices) * 0.7))
                n_val = max(1, int(len(indices) * 0.15))
                train_data.extend(indices[:n_train])
                val_data.extend(indices[n_train:n_train+n_val])
                test_data.extend(indices[n_train+n_val:])

        train_data = sorted(list(set(train_data)))
        val_data = sorted(list(set(val_data)))
        test_data = sorted(list(set(test_data)))
    else:
        # 大数据集：使用标准的8:1:1划分
        train_val_data, test_data = train_test_split(
            range(len(full_dataset)),
            test_size=test_split,
            random_state=seed,
            stratify=full_dataset.labels
        )

        train_data, val_data = train_test_split(
            train_val_data,
            test_size=val_split/(1-test_split),
            random_state=seed,
            stratify=[full_dataset.labels[i] for i in train_val_data]
        )

    # 创建子集
    train_dataset = torch.utils.data.Subset(full_dataset, train_data)
    val_dataset = torch.utils.data.Subset(full_dataset, val_data)
    test_dataset = torch.utils.data.Subset(full_dataset, test_data)

    # 应用不同的变换
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    test_dataset.dataset.transform = val_transform

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )


    print(f"Train set: {len(train_dataset)} samples")
    print(f"Val set: {len(val_dataset)} samples")
    print(f"Test set: {len(test_dataset)} samples")

    return train_loader, val_loader, test_loader

def preprocess_image(image_path):
    """
    预处理单张图像，用于推理
    """
    _, val_transform = get_data_transforms()
    image = Image.open(image_path).convert('RGB')
    image = val_transform(image)
    return image.unsqueeze(0)  # 添加batch维度

if __name__ == "__main__":
    # 测试数据加载
    data_dir = "./dataset"  # 数据集根目录
    if os.path.exists(data_dir):
        train_loader, val_loader, test_loader = get_dataloaders(data_dir)
        print("Data loaders created successfully!")
    else:
        print(f"Dataset directory {data_dir} not found. Please prepare your dataset first.")
