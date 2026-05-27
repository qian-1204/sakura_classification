"""
简化版诊断报告
"""
import os
import sys

CLASS_NAMES = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']
DATASET_DIR = './dataset'

def main():
    print("="*60)
    print("樱花分类系统诊断报告")
    print("="*60)
    
    # 数据集统计
    print("\n1. 数据集统计")
    print("-"*60)
    total = 0
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATASET_DIR, class_name)
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            count = len(files)
            total += count
            print(f"{class_name}: {count} 张")
    
    print(f"\n总计: {total} 张图片")
    
    # 问题分析
    print("\n" + "="*60)
    print("2. 问题分析")
    print("="*60)
    
    print("\n主要问题:")
    print("  1. 数据量太少 - 总共只有138张图片")
    print("  2. 染井吉野樱和大岛樱互相混淆")
    print("  3. 训练集85.45%准确率，测试集85.71%准确率")
    
    print("\n" + "="*60)
    print("3. 解决方案")
    print("="*60)
    
    print("\n方案A: 增加数据量（强烈推荐）")
    print("  - 每个类别至少需要100-200张图片")
    print("  - 目前数据量不足以充分学习")
    
    print("\n方案B: 检查标注质量")
    print("  - 检查染井吉野樱和大岛樱的图片是否标注正确")
    print("  - 染井吉野樱特征: 淡粉色花瓣，开花时叶片小")
    print("  - 大岛樱特征: 白色花瓣，开花时已有大叶片")
    
    print("\n方案C: 使用更强的数据增强")
    print("  - 调整数据增强策略")
    print("  - 但数据量少的问题仍然存在")
    
    print("\n" + "="*60)
    print("4. 下一步建议")
    print("="*60)
    print("\n  1. 首先检查数据标注是否正确")
    print("  2. 增加每个类别的图片数量")
    print("  3. 重新训练模型")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()

