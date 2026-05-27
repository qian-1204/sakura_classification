# 樱花分类识别系统 - Code Wiki

## 目录

- [项目概述](#项目概述)
- [项目架构](#项目架构)
- [主要模块职责](#主要模块职责)
- [关键类与函数说明](#关键类与函数说明)
- [依赖关系](#依赖关系)
- [项目运行方式](#项目运行方式)
- [开发指南](#开发指南)
- [常见问题](#常见问题)

---

## 项目概述

### 项目简介

这是一个基于深度学习的樱花分类识别系统，本科毕业论文项目的完整实现代码。系统能够自动识别 5 种常见的樱花品种：

- 染井吉野樱
- 关山樱
- 寒绯樱
- 大岛樱
- 阳光樱

### 核心特性

1. **改进的模型架构**：基于 YOLOv8，融合多尺度特征和注意力机制
2. **Web 交互界面**：支持单张/批量图片上传，拖拽上传，实时显示结果
3. **完整的训练流程**：包含数据加载、训练、验证、测试全流程
4. **多种训练策略**：支持标准训练和改进训练两种方案

### 性能指标

| 模型 | 准确率 |
|------|--------|
| ResNet50 | 87.5% |
| DenseNet169 | 89.2% |
| YOLOv8n-cls | 91.8% |
| **改进 YOLOv8+特征融合** | **94.2%** |

---

## 项目架构

### 目录结构

```
sakura_classification/
├── Sakura/                           # Python虚拟环境（无需修改）
├── gpu_env/                          # GPU训练环境（可选）
├── checkpoints/                      # 模型检查点和训练结果
│   ├── best_model.pth                # 标准训练的最佳模型
│   ├── best_model_improved.pth       # 改进训练的最佳模型
│   ├── training_curves.png           # 标准训练曲线
│   ├── training_curves_improved.png  # 改进训练曲线
│   └── confusion_matrix.png          # 混淆矩阵
├── dataset/                          # 数据集目录
│   ├── 染井吉野樱/                   # 染井吉野樱图片
│   ├── 关山樱/                       # 关山樱图片
│   ├── 寒绯樱/                       # 寒绯樱图片
│   ├── 大岛樱/                       # 大岛樱图片
│   ├── 阳光樱/                       # 阳光樱图片
│   └── dataset_preview.png           # 数据集预览
├── uploads/                          # Web应用上传图片临时存储
├── model.py                          # 模型定义
├── data.py                           # 数据处理和加载
├── train.py                          # 标准训练脚本
├── train_improved.py                 # 改进训练脚本
├── test.py                           # 模型测试脚本
├── app.py                            # Flask Web应用
├── prepare_data.py                   # 数据准备工具
├── check_data.py                     # 数据检查工具
├── check_dataset.py                  # 数据集检查工具
├── diagnose.py                       # 诊断工具
├── diagnose_detailed.py              # 详细诊断工具
├── export_errors.py                  # 错误导出工具
├── generate_report.py                # 报告生成工具
├── report_simple.py                  # 简单报告工具
├── organize_dataset.py               # 数据集整理工具
├── crawl_sakura.py                   # 樱花图片爬取工具
├── requirements.txt                  # 项目依赖
├── README.md                         # 项目说明
├── IMPROVEMENTS.md                   # 改进方案文档
├── GPU_TRAINING_GUIDE.md             # GPU训练指南
└── CODE_WIKI.md                      # 本文件
```

### 系统架构图

```
┌─────────────────────────────────────────────────────────────┐
│                         用户层                               │
│                    (Web浏览器)                              │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│                      Web 应用层 (app.py)                     │
│  - 图片上传处理                                              │
│  - 模型调用接口                                              │
│  - 结果展示                                                  │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│                      模型层                                 │
│  ┌───────────────────────────────────────────────────────┐ │
│  │  ImprovedYOLOv8Classifier (model.py)                  │ │
│  │  - 多尺度特征提取                                      │ │
│  │  - 特征融合                                            │ │
│  │  - 注意力机制                                          │ │
│  │  - 分类预测                                            │ │
│  └───────────────────────────────────────────────────────┘ │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│                      数据层 (data.py)                       │
│  - SakuraDataset: 自定义数据集类                            │
│  - Data augmentation: 数据增强                              │
│  - Train/Val/Test split: 数据集划分                         │
└────────────────────────────┬────────────────────────────────┘
                             │
┌────────────────────────────▼────────────────────────────────┐
│                      存储层                                 │
│  - dataset/: 原始数据集                                     │
│  - checkpoints/: 模型检查点                                 │
│  - uploads/: 上传图片临时存储                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 主要模块职责

### 1. model.py - 模型定义模块

**职责**：定义改进的 YOLOv8 分类模型架构

**主要组件**：
- `ImprovedYOLOv8Classifier`: 改进的分类模型类
- `get_model()`: 获取模型的工厂函数

**核心特点**：
- 多尺度特征提取（从 YOLOv8 骨干网络提取不同层特征）
- 通道调整（统一到 256 通道）
- 特征融合（多尺度特征相加）
- 注意力机制（SE-like 通道注意力）
- 分类头（全连接层 + Dropout）

### 2. data.py - 数据处理模块

**职责**：负责数据集加载、预处理和增强

**主要组件**：
- `SAKURA_CLASSES`: 樱花类别映射字典
- `SakuraDataset`: 自定义 PyTorch Dataset 类
- `get_data_transforms()`: 获取训练和验证数据变换
- `get_dataloaders()`: 获取训练/验证/测试数据加载器
- `preprocess_image()`: 单张图片预处理函数

**数据增强策略（训练集）**：
- Resize (256x256)
- RandomCrop (224x224)
- RandomHorizontalFlip (p=0.5)
- RandomVerticalFlip (p=0.2)
- RandomRotation (15度)
- ColorJitter (亮度/对比度/饱和度/色调)
- Normalize (ImageNet 标准参数)

### 3. train.py - 标准训练模块

**职责**：实现标准的模型训练流程

**主要功能**：
- 完整的训练循环（训练 + 验证）
- AdamW 优化器
- 余弦退火学习率调度
- 最佳模型保存
- 训练曲线绘制
- 测试集最终评估

**训练流程**：
```
初始化 → 加载数据 → 训练循环 (epochs)
    ↓
每个 epoch:
    - 训练阶段 (model.train)
    - 验证阶段 (model.eval)
    - 更新学习率
    - 保存最佳模型
    ↓
测试集评估 → 绘制曲线 → 结束
```

### 4. train_improved.py - 改进训练模块

**职责**：提供改进的训练策略，适合小数据集

**主要改进**：
- 使用 ResNet18 预训练模型（更适合小数据集）
- 冻结前几层，只训练最后 10 层
- 更强的数据增强（包括高斯模糊）
- 自动计算类别权重（处理类别不平衡）
- ReduceLROnPlateau 学习率调度
- 早停机制（防止过拟合）

### 5. test.py - 模型测试模块

**职责**：评估模型性能和单张图片预测

**主要功能**：
- `evaluate_model()`: 在测试集上完整评估
- `predict_single_image()`: 单张图片预测
- 混淆矩阵绘制
- 分类报告生成（precision/recall/f1-score）

### 6. app.py - Web 应用模块

**职责**：提供友好的 Web 交互界面

**主要功能**：
- Flask Web 服务器
- 图片上传（支持点击和拖拽）
- 批量图片处理
- 实时识别结果展示
- 美观的 UI 设计

**API 端点**：
- `GET /`: 首页
- `POST /predict`: 预测接口
- `GET /uploads/<filename>`: 获取上传的图片

---

## 关键类与函数说明

### model.py

#### 类：ImprovedYOLOv8Classifier

```python
class ImprovedYOLOv8Classifier(nn.Module):
    """
    改进的YOLOv8分类模型
    融合多尺度特征融合和注意力机制
    """
```

**参数**：
- `num_classes`: 类别数量，默认 5
- `pretrained`: 是否使用预训练权重，默认 True

**方法**：
- `__init__(self, num_classes, pretrained)`: 初始化模型
- `forward(self, x)`: 前向传播

**forward 流程**：
```
输入 x (B, 3, 224, 224)
    ↓
layer1 → p3 (B, 64, H1, W1)
layer2 → p4 (B, 128, H2, W2)
layer3 → p5 (B, 256, H3, W3)
    ↓
自适应池化 + 1x1卷积调整通道
    ↓
特征融合: fused = p5 + p3_adjusted + p4_adjusted
    ↓
注意力机制: attn = attention(fused)
    ↓
增强特征: enhanced = fused * attn
    ↓
分类头: output = classifier(enhanced)
    ↓
输出 (B, num_classes)
```

#### 函数：get_model

```python
def get_model(num_classes=5, pretrained=True):
    """
    获取改进的YOLOv8分类模型
    """
```

**返回**：初始化好的 `ImprovedYOLOv8Classifier` 模型实例

---

### data.py

#### 常量：SAKURA_CLASSES

```python
SAKURA_CLASSES = {
    '染井吉野樱': 0,
    '关山樱': 1,
    '寒绯樱': 2,
    '大岛樱': 3,
    '阳光樱': 4
}
```

**用途**：类别名称到索引的映射

#### 类：SakuraDataset

```python
class SakuraDataset(Dataset):
    """
    樱花分类数据集
    加载本地的樱花图像数据
    """
```

**参数**：
- `data_dir`: 数据集根目录
- `transform`: 数据变换函数

**方法**：
- `__len__(self)`: 返回数据集大小
- `__getitem__(self, idx)`: 返回第 idx 个样本（图像 + 标签）

**数据目录结构**：
```
data_dir/
├── 染井吉野樱/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── 关山樱/
│   └── ...
├── 寒绯樱/
│   └── ...
├── 大岛樱/
│   └── ...
└── 阳光樱/
    └── ...
```

#### 函数：get_data_transforms

```python
def get_data_transforms():
    """
    获取数据变换，包含训练和验证的不同增强策略
    """
```

**返回**：`(train_transform, val_transform)` 元组

#### 函数：get_dataloaders

```python
def get_dataloaders(data_dir, batch_size=32, val_split=0.1, test_split=0.1, seed=42):
    """
    获取训练、验证、测试数据加载器
    按照 8:1:1 的比例划分数据集
    """
```

**参数**：
- `data_dir`: 数据集目录
- `batch_size`: 批次大小
- `val_split`: 验证集比例
- `test_split`: 测试集比例
- `seed`: 随机种子

**返回**：`(train_loader, val_loader, test_loader)` 元组

**数据集划分策略**：
- 大数据集（≥50张）：使用 sklearn 的 train_test_split，分层抽样
- 小数据集（<50张）：按类别手动划分，确保每个类别都有样本

#### 函数：preprocess_image

```python
def preprocess_image(image_path):
    """
    预处理单张图像，用于推理
    """
```

**参数**：
- `image_path`: 图片路径

**返回**：预处理后的张量，shape = `(1, 3, 224, 224)`

---

### train.py

#### 函数：train_model

```python
def train_model(data_dir, save_dir, epochs=50, batch_size=32, lr=0.001, device='cuda', weighted_loss=False):
    """
    训练樱花分类模型
    """
```

**参数**：
- `data_dir`: 数据集目录
- `save_dir`: 模型保存目录
- `epochs`: 训练轮数
- `batch_size`: 批次大小
- `lr`: 学习率
- `device`: 设备（'cuda' 或 'cpu'）
- `weighted_loss`: 是否使用加权损失

**返回**：测试集准确率

**保存的文件**：
- `best_model.pth`: 最佳模型检查点
- `training_curves.png`: 训练曲线图

#### 函数：plot_training_curves

```python
def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_dir):
    """
    绘制训练曲线
    """
```

**绘制内容**：
- 左图：训练损失 vs 验证损失
- 右图：训练准确率 vs 验证准确率

---

### test.py

#### 函数：evaluate_model

```python
def evaluate_model(model_path, data_dir, batch_size=32, device='cuda'):
    """
    评估模型在测试集上的性能
    """
```

**参数**：
- `model_path`: 模型检查点路径
- `data_dir`: 数据集目录
- `batch_size`: 批次大小
- `device`: 设备

**返回**：`(accuracy, report, conf_matrix)` 元组
- `accuracy`: 准确率
- `report`: 分类报告（字符串）
- `conf_matrix`: 混淆矩阵

#### 函数：plot_confusion_matrix

```python
def plot_confusion_matrix(conf_matrix, class_names, save_dir):
    """
    绘制混淆矩阵
    """
```

#### 函数：predict_single_image

```python
def predict_single_image(model_path, image_path, device='cuda'):
    """
    预测单张图像
    """
```

**返回**：`(class_name, confidence)` 元组
- `class_name`: 预测的类别名称
- `confidence`: 置信度（百分比）

---

### app.py

#### 函数：load_model

```python
def load_model():
    """
    加载预训练模型
    """
```

**说明**：使用全局变量缓存模型，避免重复加载

#### 路由：index

```python
@app.route('/')
def index():
    """
    首页
    """
```

**返回**：渲染后的 HTML 页面

#### 路由：predict

```python
@app.route('/predict', methods=['POST'])
def predict():
    """
    预测接口
    """
```

**请求格式**：multipart/form-data，字段名 `images`

**返回格式**：JSON
```json
[
    {
        "filename": "image1.jpg",
        "class_name": "染井吉野樱",
        "confidence": 95.5
    },
    ...
]
```

---

## 依赖关系

### requirements.txt

```
torch>=2.0.0              # PyTorch深度学习框架
torchvision>=0.15.0       # PyTorch视觉工具库
ultralytics>=8.2.0        # YOLOv8库
flask>=2.3.0              # Web框架
pillow>=10.0.0            # 图像处理库
numpy>=1.26.0             # 数值计算库
opencv-python>=4.8.0      # OpenCV计算机视觉库
matplotlib>=3.8.0         # 绘图库
scikit-learn>=1.3.0       # 机器学习工具库
tqdm>=4.66.0              # 进度条库
```

### 模块依赖图

```
app.py
  ├── model.py
  └── data.py

train.py
  ├── model.py
  └── data.py

train_improved.py
  └── data.py

test.py
  ├── model.py
  └── data.py

model.py
  └── ultralytics

data.py
  ├── torchvision
  └── sklearn
```

---

## 项目运行方式

### 环境准备

#### 1. 激活虚拟环境

```bash
# Windows
.\Sakura\Scripts\activate

# Linux/Mac
source Sakura/bin/activate
```

#### 2. 安装依赖（如果需要）

```bash
pip install -r requirements.txt
```

### 快速开始（Web 应用）

如果模型已经训练好，直接启动 Web 应用：

```bash
python app.py
```

然后在浏览器中访问：**http://localhost:5000**

### 数据准备

将樱花图片按照以下结构组织：

```
dataset/
├── 染井吉野樱/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── 关山樱/
│   └── ...
├── 寒绯樱/
│   └── ...
├── 大岛樱/
│   └── ...
└── 阳光樱/
    └── ...
```

**建议**：每个品种至少 50-100 张图片，确保多样性（不同角度、光照、背景）

### 训练模型

#### 标准训练

```bash
# CPU训练
python train.py --data_dir ./dataset --epochs 50 --batch_size 32 --device cpu

# GPU训练（如果有CUDA）
python train.py --data_dir ./dataset --epochs 50 --batch_size 32 --device cuda
```

#### 改进训练（推荐用于小数据集）

```bash
python train_improved.py --epochs 100 --batch_size 16 --device cpu
```

**训练参数说明**：
- `--data_dir`: 数据集目录（默认 `./dataset`）
- `--save_dir`: 模型保存目录（默认 `./checkpoints`）
- `--epochs`: 训练轮数
- `--batch_size`: 批次大小
- `--lr`: 学习率
- `--device`: 设备（`cuda` 或 `cpu`）

### 测试模型

#### 完整测试集评估

```bash
python test.py --model_path ./checkpoints/best_model.pth --data_dir ./dataset
```

#### 单张图片预测

```bash
python test.py --model_path ./checkpoints/best_model.pth --image_path test.jpg
```

---

## 开发指南

### 添加新的樱花品种

1. 修改 `data.py` 中的 `SAKURA_CLASSES` 字典：

```python
SAKURA_CLASSES = {
    '染井吉野樱': 0,
    '关山樱': 1,
    '寒绯樱': 2,
    '大岛樱': 3,
    '阳光樱': 4,
    '新品种': 5,  # 添加新品种
}
```

2. 在 `dataset/` 目录下创建对应的文件夹
3. 重新训练模型（注意修改 `num_classes` 参数）

### 修改模型架构

编辑 `model.py` 中的 `ImprovedYOLOv8Classifier` 类：

```python
class ImprovedYOLOv8Classifier(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super().__init__()
        # 修改这里...
```

### 自定义数据增强

编辑 `data.py` 中的 `get_data_transforms()` 函数：

```python
def get_data_transforms():
    train_transform = transforms.Compose([
        # 添加/修改数据增强...
    ])
    # ...
```

### 调试技巧

1. **检查数据集**：
```bash
python check_dataset.py
```

2. **诊断模型问题**：
```bash
python diagnose.py
```

3. **导出错误案例**：
```bash
python export_errors.py
```

---

## 常见问题

### Q1: 训练时提示 CUDA 错误怎么办？

**A**: 使用 `--device cpu` 参数强制使用 CPU 训练：
```bash
python train.py --device cpu
```

如果需要 GPU 训练，参考 `GPU_TRAINING_GUIDE.md` 创建 GPU 环境。

### Q2: 模型准确率不高怎么办？

**A**: 可以尝试以下方法：
1. 使用改进训练脚本：`python train_improved.py`
2. 增加训练数据（每个类别 50-100 张）
3. 检查数据标注是否正确
4. 调整数据增强策略

详细方案参考 `IMPROVEMENTS.md`。

### Q3: Web 应用无法加载模型？

**A**: 确保：
1. `checkpoints/best_model.pth` 文件存在
2. 先训练模型再启动 Web 应用

### Q4: 如何更换为其他预训练模型？

**A**: 参考 `train_improved.py` 的实现方式，替换为 ResNet、EfficientNet 等其他模型。

### Q5: 如何调整类别权重？

**A**: 在 `train.py` 中修改 `CLASS_WEIGHTS`：
```python
CLASS_WEIGHTS = torch.tensor([1.0, 1.0, 1.0, 1.2, 1.0])
```

---

## 参考文献

- YOLOv8: https://github.com/ultralytics/ultralytics
- PyTorch: https://pytorch.org/
- Flask: https://flask.palletsprojects.com/

---

**最后更新**: 2026-05-18
**项目状态**: 已准备就绪，可进行测试
