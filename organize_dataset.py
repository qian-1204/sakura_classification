"""
樱花图片分类工具
帮助将混在一起的樱花图片按品种分类到对应的数据集中
"""
import os
import shutil
from pathlib import Path
from PIL import Image
import sys

CLASS_NAMES = ['染井吉野樱', '关山樱', '寒绯樱', '大岛樱', '阳光樱']

def create_dataset_structure(dataset_dir):
    """创建数据集目录结构"""
    print("创建数据集目录结构...")

    for class_name in CLASS_NAMES:
        class_dir = os.path.join(dataset_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        print(f"  [OK] {class_name} 目录已创建")

    print("\n数据集目录结构已创建！")
    return True

def organize_images_by_filename(source_dir, dataset_dir):
    """
    通过文件名自动分类图片
    假设文件名包含品种信息（如：染井吉野樱_001.jpg）
    """
    print(f"\n从 {source_dir} 扫描图片...")

    source_path = Path(source_dir)
    image_files = list(source_path.glob('**/*.jpg')) + \
                  list(source_path.glob('**/*.jpeg')) + \
                  list(source_path.glob('**/*.png'))

    print(f"找到 {len(image_files)} 张图片")

    categorized = {class_name: 0 for class_name in CLASS_NAMES}

    for img_file in image_files:
        filename = img_file.stem  # 不带扩展名的文件名

        # 尝试在文件名中找到品种名称
        found_class = None
        for class_name in CLASS_NAMES:
            if class_name in filename:
                found_class = class_name
                break

        if found_class:
            # 复制到对应目录
            dest_path = os.path.join(dataset_dir, found_class, img_file.name)
            # 如果目标文件已存在，添加序号
            if os.path.exists(dest_path):
                base, ext = os.path.splitext(img_file.name)
                counter = 1
                while os.path.exists(dest_path):
                    dest_path = os.path.join(dataset_dir, found_class, f"{base}_{counter}{ext}")
                    counter += 1

            shutil.copy2(img_file, dest_path)
            categorized[found_class] += 1
            print(f"  [移动] {img_file.name} -> {found_class}")
        else:
            print(f"  [跳过] {img_file.name} - 未识别出品种")

    print("\n分类完成！统计：")
    for class_name, count in categorized.items():
        print(f"  {class_name}: {count} 张图片")

    return categorized

def interactive_organize(source_dir, dataset_dir):
    """
    交互式分类工具
    逐个显示图片，让用户手动选择类别
    """
    from model import get_model
    from data import preprocess_image
    import torch

    print(f"\n从 {source_dir} 扫描图片...")

    source_path = Path(source_dir)
    image_files = list(source_path.glob('**/*.jpg')) + \
                  list(source_path.glob('**/*.jpeg')) + \
                  list(source_path.glob('**/*.png'))

    print(f"找到 {len(image_files)} 张未分类的图片\n")

    # 加载模型进行初步预测（作为参考）
    model = get_model(num_classes=5, pretrained=False)
    model_path = './checkpoints/best_model.pth'
    if os.path.exists(model_path):
        print("加载预训练模型作为参考...")
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        use_ai_suggest = True
    else:
        print("未找到预训练模型，将完全手动分类")
        use_ai_suggest = False

    categorized = {class_name: 0 for class_name in CLASS_NAMES}

    for idx, img_file in enumerate(image_files, 1):
        print(f"\n[{idx}/{len(image_files)}] 处理: {img_file.name}")

        # 显示AI建议
        ai_suggestion = "未知"
        if use_ai_suggest:
            try:
                image = preprocess_image(str(img_file))
                with torch.no_grad():
                    outputs = model(image)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = probabilities.max(1)
                    ai_suggestion = CLASS_NAMES[predicted.item()]
                    ai_confidence = confidence.item() * 100
                    print(f"  AI建议: {ai_suggestion} ({ai_confidence:.1f}%)")
            except Exception as e:
                print(f"  AI预测失败: {e}")

        # 显示类别选项
        print("\n请选择品种类别：")
        for i, class_name in enumerate(CLASS_NAMES, 1):
            marker = " <-- AI建议" if class_name == ai_suggestion else ""
            print(f"  {i}. {class_name}{marker}")
        print(f"  0. 跳过此图片")

        # 获取用户输入
        try:
            choice = input("请输入数字 (1-5, 0跳过): ").strip()
            if choice == '0':
                print("  [跳过]")
                continue

            choice_num = int(choice)
            if 1 <= choice_num <= 5:
                selected_class = CLASS_NAMES[choice_num - 1]
            else:
                print("  无效输入，跳过")
                continue
        except ValueError:
            print("  无效输入，跳过")
            continue

        # 复制图片到目标目录
        dest_path = os.path.join(dataset_dir, selected_class, img_file.name)
        if os.path.exists(dest_path):
            base, ext = os.path.splitext(img_file.name)
            counter = 1
            while os.path.exists(dest_path):
                dest_path = os.path.join(dataset_dir, selected_class, f"{base}_{counter}{ext}")
                counter += 1

        shutil.copy2(img_file, dest_path)
        categorized[selected_class] += 1
        print(f"  [OK] 已保存到 {selected_class}")

    print("\n" + "="*50)
    print("分类完成！统计：")
    for class_name, count in categorized.items():
        print(f"  {class_name}: {count} 张图片")
    print("="*50)

    return categorized

def batch_copy_with_mapping(source_dir, dataset_dir, class_mapping):
    """
    批量复制，mapping格式: {源文件夹名: 目标类别}
    例如: {"吉野": "染井吉野樱", "关山": "关山樱"}
    """
    source_path = Path(source_dir)
    categorized = {class_name: 0 for class_name in CLASS_NAMES}

    print(f"批量复制图片...")

    for src_name, dest_class in class_mapping.items():
        src_path = source_path / src_name
        if not src_path.exists():
            print(f"  [跳过] {src_name} 目录不存在")
            continue

        image_files = list(src_path.glob('*.jpg')) + \
                      list(src_path.glob('*.jpeg')) + \
                      list(src_path.glob('*.png'))

        for img_file in image_files:
            dest_path = os.path.join(dataset_dir, dest_class, img_file.name)
            if os.path.exists(dest_path):
                base, ext = os.path.splitext(img_file.name)
                counter = 1
                while os.path.exists(dest_path):
                    dest_path = os.path.join(dataset_dir, dest_class, f"{base}_{counter}{ext}")
                    counter += 1

            shutil.copy2(img_file, dest_path)
            categorized[dest_class] += 1

        print(f"  [OK] {src_name} -> {dest_class}: {len(image_files)} 张")

    print("\n分类完成！统计：")
    for class_name, count in categorized.items():
        print(f"  {class_name}: {count} 张图片")

    return categorized

if __name__ == '__main__':
    print("="*50)
    print("樱花图片分类工具")
    print("="*50)

    print("\n使用方法:")
    print("\n1. 交互式分类（推荐）：")
    print("   python organize_dataset.py --interactive --source 你的图片文件夹路径")

    print("\n2. 按文件名自动分类：")
    print("   python organize_dataset.py --auto --source 你的图片文件夹路径")
    print("   （需要文件名包含品种名称，如：染井吉野樱_001.jpg）")

    print("\n3. 批量复制（已有分类好的文件夹）：")
    print("   python organize_dataset.py --batch --source 你的图片文件夹路径")
    print("   （会复制source下所有文件到对应的品种目录）")

    print("\n支持的品种类别：")
    for i, class_name in enumerate(CLASS_NAMES, 1):
        print(f"  {i}. {class_name}")

    print("\n" + "="*50)

    # 解析命令行参数
    if len(sys.argv) > 1:
        import argparse
        parser = argparse.ArgumentParser(description='樱花图片分类工具')
        parser.add_argument('--mode', type=str, default='interactive',
                          choices=['interactive', 'auto', 'batch'],
                          help='分类模式')
        parser.add_argument('--source', type=str, required=True,
                          help='源图片文件夹路径')
        parser.add_argument('--dataset', type=str, default='./dataset',
                          help='目标数据集目录')

        args = parser.parse_args()

        # 确保数据集目录存在
        create_dataset_structure(args.dataset)

        if args.mode == 'interactive':
            interactive_organize(args.source, args.dataset)
        elif args.mode == 'auto':
            organize_images_by_filename(args.source, args.dataset)
        elif args.mode == 'batch':
            # 简单批量复制到第一个类别作为示例
            class_mapping = {'染井吉野樱': '染井吉野樱', '关山樱': '关山樱',
                           '寒绯樱': '寒绯樱', '大岛樱': '大岛樱', '阳光樱': '阳光樱'}
            # 根据实际情况调整mapping
            batch_copy_with_mapping(args.source, args.dataset, class_mapping)
    else:
        print("\n请指定参数运行，或参考上述使用方法")
