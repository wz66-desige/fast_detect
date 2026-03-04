import os
import cv2
import numpy as np
from tqdm import tqdm


# ==============================
# 参数配置
# ==============================
DATA_ROOT = "/media/wz/ssd1/project/model_20260202/data"
SAVE_ROOT = "/media/wz/ssd1/project/model_20260202/vis_all"

IMG_SUBDIR = "img"
LABEL_SUBDIR = "label"

PAD_VALUE = 0        # label padding 值（0=背景，128=灰）
LABEL_THRESHOLD = 0  # >0 视为前景


# ==============================
# 工具函数
# ==============================
def pad_to_square(label, pad_value=0):
    """
    将 label (H,W) padding 成正方形
    """
    h, w = label.shape
    size = max(h, w)

    padded = np.full((size, size), pad_value, dtype=label.dtype)

    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    padded[y_offset:y_offset + h, x_offset:x_offset + w] = label
    return padded


def process_one_folder(img_dir, label_dir, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    img_files = sorted([
        f for f in os.listdir(img_dir)
        if f.lower().endswith((".jpg", ".png", ".bmp"))
    ])

    for name in tqdm(img_files, desc=f"Processing {save_dir}", leave=False):
        img_path = os.path.join(img_dir, name)

        # label 名字：同名 png
        base = os.path.splitext(name)[0]
        label_path = os.path.join(label_dir, base + ".png")

        if not os.path.exists(label_path):
            print(f"⚠️ label 缺失: {label_path}")
            continue

        img = cv2.imread(img_path)
        label = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)

        if img is None or label is None:
            print(f"❌ 读取失败: {name}")
            continue

        # --------------------------
        # label 二值化
        # --------------------------
        label_bin = (label > LABEL_THRESHOLD).astype(np.uint8) * 255

        # --------------------------
        # label padding → resize
        # --------------------------
        label_pad = pad_to_square(label_bin, pad_value=PAD_VALUE)

        h, w = img.shape[:2]
        label_resized = cv2.resize(
            label_pad,
            (w, h),
            interpolation=cv2.INTER_NEAREST
        )

        label_vis = cv2.cvtColor(label_resized, cv2.COLOR_GRAY2BGR)

        # --------------------------
        # 拼接可视化
        # --------------------------
        vis = np.concatenate([img, label_vis], axis=1)

        save_path = os.path.join(save_dir, name)
        cv2.imwrite(save_path, vis)


# ==============================
# 主流程
# ==============================
def main():
    os.makedirs(SAVE_ROOT, exist_ok=True)

    for dataset in sorted(os.listdir(DATA_ROOT)):
        dataset_path = os.path.join(DATA_ROOT, dataset)
        if not os.path.isdir(dataset_path):
            continue

        print(f"\n📦 数据集: {dataset}")

        for split in ["train", "test"]:
            split_path = os.path.join(dataset_path, split)
            if not os.path.exists(split_path):
                continue

            for cls in ["good", "ng"]:
                print(f"  ▶ {split}/{cls}")

                img_dir = os.path.join(split_path, cls, IMG_SUBDIR)
                label_dir = os.path.join(split_path, cls, LABEL_SUBDIR)

                if not os.path.exists(img_dir) or not os.path.exists(label_dir):
                    print(f"    ⚠️ 跳过（目录不存在）")
                    continue

                save_dir = os.path.join(
                    SAVE_ROOT, dataset, split, cls
                )

                process_one_folder(img_dir, label_dir, save_dir)

    print("\n✅ 全部可视化完成")


if __name__ == "__main__":
    main()
