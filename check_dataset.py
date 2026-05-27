"""
樱花数据集检查与清洗工具
帮助识别和解决数据污染问题
"""
import os
import shutil
import json

class DatasetChecker:
    def __init__(self, data_dir='./dataset'):
        self.data_dir = data_dir
        self.classes = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']
        
    def analyze_dataset(self):
        """分析数据集分布"""
        print("="*60)
        print("樱花数据集分析报告")
        print("="*60)
        
        total_files = 0
        class_stats = {}
        
        for class_name in self.classes:
            class_dir = os.path.join(self.data_dir, class_name)
            if os.path.exists(class_dir):
                files = [f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))]
                class_stats[class_name] = len(files)
                total_files += len(files)
                print(f"{class_name}: {len(files)} 张图片")
            else:
                class_stats[class_name] = 0
                print(f"{class_name}: 目录不存在")
        
        print(f"\n总计: {total_files} 张图片")
        print("="*60)
        
        # 检查数据平衡
        min_count = min(class_stats.values())
        max_count = max(class_stats.values())
        print(f"\n数据平衡分析:")
        print(f"  最少类别: {min_count} 张")
        print(f"  最多类别: {max_count} 张")
        if max_count > min_count * 2:
            print("  ⚠️ 警告: 数据不平衡，可能影响模型性能")
        else:
            print("  ✅ 数据分布较为均衡")
        
        return class_stats
    
    def check_corrupted_images(self):
        """检查损坏的图片文件"""
        print("\n检查损坏的图片文件...")
        
        corrupted_files = []
        from PIL import Image
        
        for class_name in self.classes:
            class_dir = os.path.join(self.data_dir, class_name)
            if os.path.exists(class_dir):
                for filename in os.listdir(class_dir):
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
                        filepath = os.path.join(class_dir, filename)
                        try:
                            img = Image.open(filepath)
                            img.verify()
                        except Exception as e:
                            corrupted_files.append((class_name, filename, str(e)))
        
        if corrupted_files:
            print(f"发现 {len(corrupted_files)} 个损坏文件:")
            for class_name, filename, error in corrupted_files:
                print(f"  {class_name}/{filename}: {error}")
        else:
            print("✅ 未发现损坏文件")
        
        return corrupted_files
    
    def suggest_fixes(self):
        """提供修复建议"""
        print("\n" + "="*60)
        print("修复建议")
        print("="*60)
        
        print("""
📌 问题分析:
1. 大岛樱和染井吉野樱视觉特征非常相似（大岛樱是染井吉野樱的亲本）
2. 测试集样本太少，结果波动大
3. 模型可能过度拟合了某些特征

🔧 解决方案:

1. 数据清洗:
   • 检查大岛樱文件夹中是否混有染井吉野樱图片
   • 检查染井吉野樱文件夹中是否混有大岛樱图片
   • 删除低质量或重复的图片

2. 数据增强:
   • 添加更多角度、光照、背景变化的图片
   • 确保每个品种至少有50张高质量图片

3. 训练调整:
   • 使用类别权重平衡损失函数
   • 增加训练轮数
   • 使用学习率调度

4. 模型改进:
   • 尝试不同的模型架构
   • 使用迁移学习预训练模型

📋 操作步骤建议:
1. 手动检查大岛樱和染井吉野樱文件夹中的图片
2. 删除明显标注错误的图片
3. 增加每个类别的图片到50张以上
4. 重新训练模型

💡 快速修复:
运行 train.py 时添加 --weighted_loss 参数启用类别权重
""")

def main():
    checker = DatasetChecker()
    
    # 分析数据集
    checker.analyze_dataset()
    
    # 检查损坏图片
    checker.check_corrupted_images()
    
    # 提供建议
    checker.suggest_fixes()

if __name__ == '__main__':
    main()