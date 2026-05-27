"""
查看数据集样本图片
"""
import os
import random
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

CLASS_NAMES = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']
DATASET_DIR = './dataset'

def view_samples(num_samples=4):
    """查看每个类别的样本"""
    fig, axes = plt.subplots(len(CLASS_NAMES), num_samples, figsize=(4*num_samples, 3*len(CLASS_NAMES)))
    
    for i, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATASET_DIR, class_name)
        files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # 随机选择样本
        selected = random.sample(files, min(num_samples, len(files)))
        
        for j, filename in enumerate(selected):
            img_path = os.path.join(class_dir, filename)
            img = mpimg.imread(img_path)
            
            if len(CLASS_NAMES) > 1:
                ax = axes[i, j]
            else:
                ax = axes[j]
            
            ax.imshow(img)
            ax.set_title(f'{class_name}\n{filename}', fontsize=10)
            ax.axis('off')
    
    plt.tight_layout()
    save_path = './checkpoints/dataset_samples.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 样本图片已保存: {save_path}")
    
    # 打印统计
    print("\n📊 数据集统计:")
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATASET_DIR, class_name)
        count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"  {class_name}: {count} 张")

if __name__ == "__main__":
    print("🌸 查看数据集样本")
    view_samples(4)
    print("\n💡 建议:")
    print("1. 检查每个类别的图片是否标注正确")
    print("2. 特别注意染井吉野樱和大岛樱的区别")
    print("3. 增加每个类别的图片数量（建议每个类别至少100张）")

