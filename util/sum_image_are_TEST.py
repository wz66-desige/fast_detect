import os
import cv2
import numpy as np
from pathlib import Path


def get_max_component_ratio(label_path):
    """计算单张标签图中最大连通域的面积占比"""
    try:
        # 使用 imdecode 兼容中文路径读取
        label_img = cv2.imdecode(np.fromfile(str(label_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if label_img is None: return 0.0

        total_pixels = label_img.size
        # 二值化确保只有 0 和 255
        _, binary = cv2.threshold(label_img, 0, 255, cv2.THRESH_BINARY)

        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1: return 0.0  # 只有背景

        # stats 索引 0 是背景，取索引 1 之后的最大面积
        max_area = np.max(stats[1:, cv2.CC_STAT_AREA])
        return max_area / total_pixels
    except:
        return 0.0


def count_split_stats_with_area(data_root, area_threshold=1 / 400):
    data_root = Path(data_root)
    if not data_root.exists():
        print(f"❌ 路径不存在: {data_root}")
        return

    total_stats = {
        'train': {'good': 0, 'ng_real': 0, 'ng_false': 0},
        'test': {'good': 0, 'ng_total': 0, 'ng_large': 0}  # 新增：大面积缺陷统计
    }

    product_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])

    # --- 1. 训练集统计 ---
    print(f"\n{'=' * 35} 1. TRAIN STATS {'=' * 35}")
    print(f"{'机位文件夹':<30} | {'Good':<10} | {'Real NG':<10} | {'Fake NG':<10}")
    print("-" * 75)
    for p_dir in product_dirs:
        tr_g = len(list((p_dir / 'train/good/img').glob('*.jpg')))
        all_tr_ng = list((p_dir / 'train/ng/img').glob('*.jpg'))
        tr_n_f = sum(1 for f in all_tr_ng if 'false_ng' in f.name)
        tr_n_r = len(all_tr_ng) - tr_n_f
        print(f"{p_dir.name[:30]:<30} | {tr_g:<10} | {tr_n_r:<10} | {tr_n_f:<10}")
        total_stats['train']['good'] += tr_g
        total_stats['train']['ng_real'] += tr_n_r
        total_stats['train']['ng_false'] += tr_n_f

    # --- 2. 测试集统计 (带面积过滤) ---
    print(f"\n{'=' * 35} 2. TEST STATS (Area > {area_threshold * 100:.2f}%) {'=' * 35}")
    header_test = f"{'机位文件夹':<30} | {'Good':<10} | {'Total NG':<10} | {'Large NG':<10}"
    print(header_test)
    print("-" * len(header_test))

    for p_dir in product_dirs:
        te_g = len(list((p_dir / 'test/good/img').glob('*.jpg')))
        te_ng_imgs = list((p_dir / 'test/ng/img').glob('*.jpg'))

        large_ng_count = 0
        for img_p in te_ng_imgs:
            # 自动寻找对应的 label 文件 (.png)
            label_p = p_dir / 'test/ng/label' / img_p.name.replace('.jpg', '.png')
            if label_p.exists():
                if get_max_component_ratio(label_p) >= area_threshold:
                    large_ng_count += 1

        print(f"{p_dir.name[:30]:<30} | {te_g:<10} | {len(te_ng_imgs):<10} | {large_ng_count:<10}")
        total_stats['test']['good'] += te_g
        total_stats['test']['ng_total'] += len(te_ng_imgs)
        total_stats['test']['ng_large'] += large_ng_count

    # --- 3. 汇总 ---
    print(f"\n{'=' * 30} 3. GRAND TOTAL {'=' * 30}")
    print(f"{'分类':<20} | {'数量':<10}")
    print("-" * 35)
    print(f"{'Train Good':<20} | {total_stats['train']['good']}")
    print(f"{'Train Real NG':<20} | {total_stats['train']['ng_real']}")
    print(f"{'Train Fake NG':<20} | {total_stats['train']['ng_false']}")
    print(f"{'Test Good':<20} | {total_stats['test']['good']}")
    print(f"{'Test Total NG':<20} | {total_stats['test']['ng_total']}")
    print(f"{'Test Large NG':<20} | {total_stats['test']['ng_large']} (>{area_threshold * 100:.2f}%)")
    print("-" * 35)
    print(
        f"🔥 全量总计: {sum(total_stats['train'].values()) + total_stats['test']['good'] + total_stats['test']['ng_total']} 张")


if __name__ == "__main__":
    count_split_stats_with_area(r'../data/fold_0', area_threshold=1 / 400)
    count_split_stats_with_area(r'../data/fold_1', area_threshold=1 / 400)
    count_split_stats_with_area(r'../data/fold_2', area_threshold=1 / 400)