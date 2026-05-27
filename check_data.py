"""
樱花数据检查和清洗工具
帮助检查和修正标注错误的图片
"""
import os
import shutil
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

SAKURA_CLASSES = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']

def check_dataset_structure(data_dir='./dataset'):
    """检查数据集结构"""
    print("=" * 60)
    print("数据集结构检查")
    print("=" * 60)
    
    total_images = 0
    for cls in SAKURA_CLASSES:
        cls_dir = os.path.join(data_dir, cls)
        if os.path.exists(cls_dir):
            images = [f for f in os.listdir(cls_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
            print(f"{cls}: {len(images)} 张图片")
            total_images += len(images)
        else:
            print(f"{cls}: 目录不存在")
    
    print(f"\n总计: {total_images} 张图片")
    print("=" * 60)
    return total_images

def preview_samples(data_dir='./dataset', samples_per_class=5):
    """预览每个类别的样本图片"""
    print("\n" + "=" * 60)
    print("预览样本图片")
    print("=" * 60)
    
    fig, axes = plt.subplots(len(SAKURA_CLASSES), samples_per_class, 
                            figsize=(3 * samples_per_class, 3 * len(SAKURA_CLASSES)))
    
    for i, cls in enumerate(SAKURA_CLASSES):
        cls_dir = os.path.join(data_dir, cls)
        if os.path.exists(cls_dir):
            images = [f for f in os.listdir(cls_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
            images = images[:samples_per_class]
            
            for j, img_file in enumerate(images):
                img_path = os.path.join(cls_dir, img_file)
                try:
                    img = Image.open(img_path)
                    img = img.convert('RGB')
                    img.thumbnail((200, 200))
                    
                    axes[i, j].imshow(img)
                    axes[i, j].axis('off')
                    if j == 0:
                        axes[i, j].set_title(cls, fontsize=12, fontweight='bold')
                except Exception as e:
                    print(f"无法打开 {img_path}: {e}")
                    axes[i, j].axis('off')
    
    plt.tight_layout()
    save_path = os.path.join(data_dir, 'dataset_preview.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"样本预览已保存到: {save_path}")
    return save_path

def move_image(source_path, target_class, data_dir='./dataset'):
    """移动图片到正确的类别目录"""
    target_dir = os.path.join(data_dir, target_class)
    os.makedirs(target_dir, exist_ok=True)
    
    filename = os.path.basename(source_path)
    target_path = os.path.join(target_dir, filename)
    
    # 如果目标文件已存在，添加后缀
    counter = 1
    while os.path.exists(target_path):
        name, ext = os.path.splitext(filename)
        target_path = os.path.join(target_dir, f"{name}_{counter}{ext}")
        counter += 1
    
    shutil.move(source_path, target_path)
    print(f"已移动: {os.path.basename(source_path)} -> {target_class}")
    return target_path

def interactive_check(source_dir='C:/Users/19437/Desktop/樱花照片', 
                     data_dir='./dataset'):
    """交互式检查和修正标注"""
    print("\n" + "=" * 60)
    print("交互式数据检查")
    print("=" * 60)
    
    print("""
数据检查指南:
1. 大岛樱: 纯白色花瓣，开花时已有大叶片
2. 染井吉野樱: 淡粉色花瓣，开花时叶片还小
3. 关山樱: 粉红色重瓣，花朵密集
4. 寒绯樱: 深红色单瓣，向下开放
5. 阳光樱: 浅黄色/淡绿色，新叶黄绿色

检查步骤:
1. 先查看生成的dataset_preview.png概览图
2. 如果发现标注错误，告诉我需要移动的文件
3. 我可以帮你重新整理数据
    """)
    
    preview_samples(data_dir)
    print("\n样本预览已生成，请查看 dataset/dataset_preview.png")
    print("\n如果需要修正标注，请告诉我具体的图片路径和正确的类别。")

def suggest_next_steps():
    """建议的下一步操作"""
    print("\n" + "=" * 60)
    print("建议的下一步操作")
    print("=" * 60)
    print("""
方案1: 人工检查（推荐）
    1. 打开 dataset/dataset_preview.png
    2. 检查大岛樱和染井吉野樱的图片
    3. 如果发现标错的图片，告诉我路径
    4. 我帮你移动到正确的目录

方案2: 增加更多数据
    1. 每个品种增加更多高质量图片（50-100张）
    2. 确保图片多样性（不同角度、光照、背景）
    3. 重新训练模型

方案3: 使用更简单的模型
    1. 对于相似品种，可以尝试更简单的架构
    2. 或者使用专门针对樱花的预训练模型

方案4: 减少类别数量
    1. 如果两个品种确实太相似，可以合并为一个类别
    2. 或者只保留最有代表性的品种

推荐: 先进行方案1的人工检查，然后考虑方案2增加数据。
    """)

if __name__ == "__main__":
    check_dataset_structure()
    interactive_check()
    suggest_next_steps()
