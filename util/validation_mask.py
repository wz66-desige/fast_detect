import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

# ================= 配置区域 =================
DATA_ROOT = r'/media/wz/ssd1/project/model_20260202/data'


# ===========================================

def check_dataset(data_root):
    root_path = Path(data_root)

    if not root_path.exists():
        print(f"❌ 路径不存在: {root_path}")
        return

    # 统计数据
    stats = {
        'total_imgs': 0,
        'missing_label': 0,
        'good_folder_dirty': 0,  # Good文件夹里 mask 有东西 (严重错误)
        'ng_folder_clean': 0,  # NG文件夹里 mask 全黑 (常见，称为假NG)
        'good_match': 0,
        'ng_match': 0
    }

    # 记录异常文件路径以便查看
    dirty_good_files = []
    clean_ng_files = []
    missing_label_files = []

    # 遍历所有产品
    products = [d for d in root_path.iterdir() if d.is_dir()]
    print(f"🔍 开始扫描 {len(products)} 个产品...")

    for product in products:
        for split in ['train', 'test']:
            split_dir = product / split
            if not split_dir.exists(): continue

            for category in ['good', 'ng']:
                img_dir = split_dir / category / 'img'
                label_dir = split_dir / category / 'label'

                if not img_dir.exists(): continue

                # 获取所有图片
                img_files = list(img_dir.glob('*.jpg'))

                for img_file in tqdm(img_files, desc=f"{product.name}/{split}/{category}", leave=False):
                    stats['total_imgs'] += 1

                    # 寻找对应的 label
                    label_path = label_dir / (img_file.stem + '.png')

                    if not label_path.exists():
                        stats['missing_label'] += 1
                        missing_label_files.append(str(img_file))
                        continue

                    # 读取 Label (灰度模式)
                    label_img = cv2.imread(str(label_path), cv2.IMREAD_GRAYSCALE)

                    if label_img is None:
                        print(f"❌ 无法读取标签文件: {label_path}")
                        continue

                    # 计算像素和
                    pixel_sum = np.sum(label_img)

                    # === 核心逻辑判断 ===
                    if category == 'good':
                        if pixel_sum > 0:
                            # ❌ 错误：Good 文件夹里的 Mask 竟然有白色像素！
                            stats['good_folder_dirty'] += 1
                            dirty_good_files.append(str(label_path))
                        else:
                            # ✅ 正常
                            stats['good_match'] += 1

                    elif category == 'ng':
                        if pixel_sum == 0:
                            #  警告：NG 文件夹里的 Mask 是全黑的！
                            # 这意味着训练时它会被当作 OK 样本
                            stats['ng_folder_clean'] += 1
                            clean_ng_files.append(str(label_path))
                        else:
                            # ✅ 正常
                            stats['ng_match'] += 1

    # ================= 打印报告 =================
    print("\n" + "=" * 50)
    print(" 数据标签一致性检查报告")
    print("=" * 50)
    print(f"总图片数: {stats['total_imgs']}")
    print(f"标签文件缺失: {stats['missing_label']}")
    print("-" * 30)
    print(f"✅ [Good] 匹配 (全黑): {stats['good_match']}")
    print(f"❌ [Good] 异常 (Mask不黑): {stats['good_folder_dirty']}  <-- 必须修复！")
    print("-" * 30)
    print(f" [NG] 匹配 (有缺陷): {stats['ng_match']}")
    print(f" [NG] 异常 (Mask全黑): {stats['ng_folder_clean']}  <-- 训练时会被当作OK")
    print("=" * 50)

    # 打印具体异常文件
    if stats['good_folder_dirty'] > 0:
        print("\n❌ 严重错误！以下 'good' 图片的 Label 含有白色像素 (请检查是否分错文件夹)：")
        for f in dirty_good_files[:10]:  # 只打印前10个
            print(f"  - {f}")
        if len(dirty_good_files) > 10: print("  ... 等")

    if stats['ng_folder_clean'] > 0:
        print("\n 注意！以下 'ng' 图片的 Label 是全黑的 (它们实际上是良品)：")
        # 这些图会导致训练时的标签变成0，这是导致你测试结果混淆的主要原因
        for f in clean_ng_files[:10]:
            print(f"  - {f}")
        if len(clean_ng_files) > 10: print("  ... 等")

    if stats['missing_label'] > 0:
        print("\n❌ 缺失标签文件的图片：")
        for f in missing_label_files[:10]:
            print(f"  - {f}")


if __name__ == '__main__':
    check_dataset(DATA_ROOT)