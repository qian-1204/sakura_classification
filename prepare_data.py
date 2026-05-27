"""
樱花数据集下载脚本
用于下载公开的樱花图片数据集
"""
import os
import requests
from pathlib import Path
from tqdm import tqdm
import urllib.parse

def download_image(url, save_path):
    """下载单张图片"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(response.content)
            return True
    except Exception as e:
        print(f"下载失败: {e}")
    return False

def create_sakura_dataset():
    """创建樱花数据集结构 - 5个品种"""
    dataset_dir = Path('dataset')
    categories = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']

    print("创建数据集目录结构...")
    for category in categories:
        category_dir = dataset_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)
        print(f"  [OK] {category} 目录已创建")

    print("\n数据集目录结构已创建！")
    print("\n请将樱花图片放入以下目录：")
    for category in categories:
        print(f"  dataset/{category}/")
    print("\n准备好后，运行以下命令开始训练：")
    print("  python train.py --data_dir ./dataset --epochs 10 --batch_size 32")

def create_minimal_dataset():
    """创建最小测试数据集（使用随机噪声图片测试流程）"""
    import numpy as np
    from PIL import Image

    dataset_dir = Path('dataset')
    categories = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']

    print("创建最小测试数据集...")

    for idx, category in enumerate(categories):
        category_dir = dataset_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        # 为每个类别创建5个简单的彩色方块图片作为测试
        for i in range(5):
            # 创建一个简单的随机颜色图片
            img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

            # 为不同品种设置不同的基础颜色（便于区分）
            colors = [
                [255, 182, 193],  # 染井吉野樱 - 粉色
                [255, 105, 180],  # 关山樱 - 深粉色
                [255, 0, 0],      # 寒绯樱 - 红色
                [255, 250, 205],  # 大岛樱 - 淡黄色
                [255, 255, 0]     # 阳光樱 - 黄色
            ]

            base_color = colors[idx]
            img_array[:, :, 0] = base_color[0]  # R
            img_array[:, :, 1] = base_color[1]  # G
            img_array[:, :, 2] = base_color[2]  # B

            # 添加一些随机噪声使其不完全相同
            noise = np.random.randint(-20, 20, (224, 224, 3), dtype=np.int16)
            img_array = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            img = Image.fromarray(img_array)
            img.save(category_dir / f'test_{i+1}.jpg', 'JPEG')

        print(f"  [OK] {category}: 5张测试图片已创建")

    print("\n最小测试数据集已创建！")
    print("注意：这些只是测试图片，实际训练时请替换为真实的樱花图片。")
    print("\n每个品种使用不同的基础颜色：")
    print("  - 染井吉野樱: 粉色")
    print("  - 关山樱: 深粉色")
    print("  - 寒绯樱: 红色")
    print("  - 大岛樱: 淡黄色")
    print("  - 阳光樱: 黄色")

if __name__ == '__main__':
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == '--minimal':
            create_minimal_dataset()
        elif sys.argv[1] == '--structure':
            create_sakura_dataset()
        else:
            print("用法:")
            print("  python prepare_data.py --structure  # 创建目录结构")
            print("  python prepare_data.py --minimal  # 创建最小测试数据集")
    else:
        print("樱花分类系统 - 数据准备工具")
        print("\n使用方法:")
        print("  python prepare_data.py --structure  # 创建5个品种的目录结构")
        print("  python prepare_data.py --minimal    # 创建最小测试数据集")
        print("\n建议:")
        print("  1. 先使用 --minimal 创建测试数据集验证流程")
        print("  2. 然后手动收集5个品种的樱花图片放入对应目录")
        print("  3. 准备充分后，运行训练: python train.py --data_dir ./dataset")
