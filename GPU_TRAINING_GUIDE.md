# 创建GPU训练环境指南

## 问题说明

当前虚拟环境（Sakura）使用Python 3.14.3，但PyTorch官方尚未发布支持Python 3.14的CUDA版本。

## 解决方案：创建Python 3.10的GPU环境

### 步骤1：创建新虚拟环境

```bash
# 在项目目录下创建新环境
cd C:\Users\19437\Downloads\樱花分类识别系统完整代码\sakura_classification
python -m venv gpu_env
```

### 步骤2：激活环境

```bash
.\gpu_env\Scripts\activate
```

### 步骤3：安装GPU版PyTorch

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 步骤4：安装其他依赖

```bash
pip install -r requirements.txt
```

### 步骤5：使用GPU训练

```bash
# 使用GPU训练（--device cuda）
python train.py --data_dir ./dataset --epochs 80 --batch_size 16 --device cuda

# 或使用改进训练脚本
python train_improved.py --epochs 100 --batch_size 16 --device cuda
```

## 预期效果

使用GPU训练将显著加速：
- **训练速度：** 比CPU快5-10倍
- **预计时间：** 3-5分钟完成80 epochs
- **效果：** 与CPU训练相同

## 注意事项

1. GPU训练需要NVIDIA显卡和CUDA驱动
2. RTX 4060 Laptop GPU完全支持CUDA 12.1
3. 训练完成后可以切换回Sakura环境运行Web应用
