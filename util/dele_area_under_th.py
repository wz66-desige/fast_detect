import os
import cv2
import numpy as np
from pathlib import Path


def get_max_component_ratio(label_path):
    """计算单张标签图中最大连通域的面积占比"""
    try:
        # imdecode 兼容中文路径
        label_img = cv2.imdecode(np.fromfile(str(label_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if label_img is None: return 0.0

        total_pixels = label_img.size
        _, binary = cv2.threshold(label_img, 0, 255, cv2.THRESH_BINARY)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num_labels <= 1: return 0.0

        max_area = np.max(stats[1:, cv2.CC_STAT_AREA])
        return max_area / total_pixels
    except:
        return 0.0


def clean_small_defect_data(data_root, area_threshold=1 / 400):
    data_root = Path(data_root)
    delete_count = 0

    # 获取所有机位文件夹
    product_dirs = [d for d in data_root.iterdir() if d.is_dir()]

    print(f"🧹 开始清理面积小于 {area_threshold * 100:.2f}% 的数据...")

    # 需要检查的子目录：通常只有 ng 类别才有面积问题
    # 格式：(图片目录, 标签目录, 残差目录)
    for p_dir in product_dirs:
        sub_paths = [
            (p_dir / 'train/ng/img', p_dir / 'train/ng/label', p_dir / 'train/ng/residual'),
            (p_dir / 'test/ng/img', p_dir / 'test/ng/label', p_dir / 'test/ng/residual')
        ]

        for img_dir, lbl_dir, res_dir in sub_paths:
            if not img_dir.exists(): continue

            # 遍历 img 文件夹下的所有 jpg
            for img_p in list(img_dir.glob('*.jpg')):
                label_p = lbl_dir / img_p.name.replace('.jpg', '.png')

                # 判定逻辑：如果标签不存在，或最大连通域面积小于阈值
                is_too_small = False
                if not label_p.exists():
                    is_too_small = True
                    reason = "Missing Label"
                elif get_max_component_ratio(label_p) < area_threshold:
                    is_too_small = True
                    reason = f"Area too small ({get_max_component_ratio(label_p) * 100:.4f}%)"

                if is_too_small:
                    # 1. 删除图片 (.jpg)
                    img_p.unlink(missing_ok=True)

                    # 2. 删除标签 (.png)
                    if label_p.exists(): label_p.unlink()

                    # 3. 删除残差特征 (.npy)
                    npy_p = res_dir / img_p.name.replace('.jpg', '.npy')
                    if npy_p.exists(): npy_p.unlink()

                    delete_count += 1
                    print(f"🗑️ 已删除: {p_dir.name} | {img_p.name} | 原因: {reason}")

    print("-" * 60)
    print(f"✅ 清理完成！共联动删除 {delete_count} 组无效数据。")


if __name__ == "__main__":
    # 执行前建议先备份重要数据！
    DATA_PATH = r'../data/fold_0'
    clean_small_defect_data(DATA_PATH, area_threshold=1 / 400)