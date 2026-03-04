import os
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm


# ===========================================

def process_pair(img_path_str):
    """
    单个文件处理逻辑：
    1. 填充原图 (灰色 127) 到正方形
    2. 处理 Label: 存在的就填充边界(0); 不存在的就生成 (NG=全白255, Good/Bank=全黑0)
    """
    try:
        img_path = Path(img_path_str)

        # 1. 读取原图
        img = cv2.imread(img_path_str, cv2.IMREAD_UNCHANGED)
        if img is None:
            return 0

        h, w = img.shape[:2]
        longest_side = max(h, w)

        # 2. 计算居中填充参数
        top, bottom, left, right = 0, 0, 0, 0
        if h < longest_side:
            diff = longest_side - h
            top = diff // 2
            bottom = diff - top
        elif w < longest_side:
            diff = longest_side - w
            left = diff // 2
            right = diff - left

        # 3. 填充原图 (灰色 127)
        # 如果是彩色图使用 (127, 127, 127)，单通道灰度图使用 127
        fill_val = (127, 127, 127) if len(img.shape) == 3 else 127

        # 只有在非正方形时才需要 Padding
        if top > 0 or bottom > 0 or left > 0 or right > 0:
            img_padded = cv2.copyMakeBorder(
                img, top, bottom, left, right,
                cv2.BORDER_CONSTANT, value=fill_val
            )
            # 覆盖原图保存
            cv2.imwrite(img_path_str, img_padded)

        # -------------------------------------------------
        # 4. 处理 Label
        # -------------------------------------------------

        # 推导 Label 路径: .../good/img/1.jpg -> .../good/label/1.png
        # 父级是 'img'，爷爷级是类别名 ('bank', 'good', 'ng')
        category_dir = img_path.parent.parent
        category_name = category_dir.name.lower()  # 精准获取类别名

        label_dir = category_dir / "label"

        # 确保 label 文件夹存在
        if not label_dir.exists():
            os.makedirs(label_dir, exist_ok=True)

        label_name = img_path.stem + ".png"
        label_path = label_dir / label_name

        # 判断 Label 是否存在
        if label_path.exists():
            # === 情况 A: Label 存在 ===
            label = cv2.imread(str(label_path), cv2.IMREAD_UNCHANGED)
            if label is None:
                return 0  # 读取失败跳过

            # 填充 Label (黑色 0) - 无论原来是什么，扩展的边缘必须是背景 0
            if top > 0 or bottom > 0 or left > 0 or right > 0:
                label_padded = cv2.copyMakeBorder(
                    label, top, bottom, left, right,
                    cv2.BORDER_CONSTANT, value=0
                )
                cv2.imwrite(str(label_path), label_padded)

        else:
            # === 情况 B: Label 不存在 (需生成) ===
            # 只有明确放在 ng 文件夹下的才是 ng，其他的(bank/good)全按良品处理
            is_ng = (category_name == 'ng')

            if is_ng:
                # NG: 生成全白 (255)
                new_label = np.full((longest_side, longest_side), 255, dtype=np.uint8)
            else:
                # Good/Bank: 生成全黑 (0)
                new_label = np.full((longest_side, longest_side), 0, dtype=np.uint8)

            cv2.imwrite(str(label_path), new_label)

        return 1

    except Exception as e:
        print(f"[ERROR] 处理失败 {img_path_str}: {e}")
        return 0


def padding_gray(DATA_ROOT=r"../data", NUM_THREADS=8):
    root = Path(DATA_ROOT)
    if not root.exists():
        print(f"[ERROR] Directory not found: {DATA_ROOT}")
        return

    print(f"[INFO] Scanning images in: {root.absolute()}")

    # 更安全地递归查找所有的原图：必须在 'img' 文件夹下
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    img_files = [
        p for p in root.rglob('*')
        if p.parent.name == 'img' and p.suffix.lower() in valid_exts
    ]

    total_files = len(img_files)
    if total_files == 0:
        print("[WARN] No images found in the specified directory.")
        return

    print(f"[INFO] Found {total_files} images. Processing...")

    # 将 Path 对象转为字符串传给函数，避免多线程 Pickling 报错
    img_files_str = [str(p) for p in img_files]

    success_count = 0
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        results = list(tqdm(executor.map(process_pair, img_files_str), total=total_files, unit="img"))
        success_count = sum(results)

    print("-" * 50)
    print(f"[DONE] Processed {success_count} / {total_files} images.")
    print("[INFO] Images padded with 127. Missing labels generated (NG=255, OK/Bank=0).")


if __name__ == "__main__":
    # ================= 配置区域 =================
    # 1. 数据集根目录 (指向你划分好的 data 文件夹)
    DATA_ROOT = r"../data"

    # 2. 线程数量
    NUM_THREADS = 8

    # 这里统计的总数没有算label，但是因为增加了假缺陷，所以和resize的总数不一样。
    padding_gray(DATA_ROOT=DATA_ROOT, NUM_THREADS=NUM_THREADS)