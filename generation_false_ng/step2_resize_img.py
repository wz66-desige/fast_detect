import os
import cv2
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from functools import partial


# ===========================================

def process_single_file(file_path, target_size):
    """
    单个文件的处理函数，用于线程池调用
    """
    try:
        # 安全校验：只处理放在 img 或 label 文件夹下的图片
        parent_name = file_path.parent.name
        if parent_name not in ['img', 'label']:
            return 0  # 跳过不在标准结构内的图片

        path_str = str(file_path)
        img = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)

        if img is None:
            return 0

        h, w = img.shape[:2]
        longest_side = max(h, w)

        # 如果最长边已经是 target_size，则跳过不处理
        if longest_side == target_size:
            return 1

        scale = target_size / float(longest_side)

        # 使用 round 进行四舍五入，避免 255.999 变成 255
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        # 强制兜底：消除一切潜在误差，确保最长边绝对是 target_size
        if w == longest_side:
            new_w = target_size
        if h == longest_side:
            new_h = target_size

        # 针对 label 使用最近邻插值（防止产生新的类别标签），针对 img 使用区域插值（适合缩小图片）
        if parent_name == 'label':
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        else:
            resized_img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # 覆盖原图保存
        cv2.imwrite(path_str, resized_img)
        return 1

    except Exception as e:
        print(f"[ERROR] Failed to process {file_path}: {e}")
        return 0


def run_resize(DATA_ROOT, TARGET_SIZE, NUM_THREADS):
    root = Path(DATA_ROOT)
    if not root.exists():
        print(f"[ERROR] Directory not found: {DATA_ROOT}")
        return

    print(f"[INFO] Root Directory: {root.absolute()}")
    print(f"[INFO] Target Size: {TARGET_SIZE}")
    print(f"[INFO] Threads: {NUM_THREADS}")

    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    # 递归获取所有符合后缀的文件
    files = [p for p in root.rglob('*') if p.suffix.lower() in extensions]

    total_files = len(files)
    if total_files == 0:
        print("[WARN] No images found in the specified directory.")
        return

    print(f"[INFO] Found {total_files} files. Starting processing...")

    # 使用 partial 将 TARGET_SIZE 绑定到函数上
    process_func = partial(process_single_file, target_size=TARGET_SIZE)

    processed_count = 0
    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        # 传入绑定好参数的 process_func
        results = list(tqdm(executor.map(process_func, files), total=total_files, unit="img"))
        processed_count = sum(results)

    print("-" * 50)
    print(f"[DONE] Processing complete.")
    print(f"[RESULT] Successfully processed: {processed_count} / {total_files} files.")


if __name__ == "__main__":
    # ================= 配置区域 =================
    # 1. 目标数据根目录 (指向你划分好 train/test 的那个 data 文件夹)
    DATA_ROOT = r"../data"

    # 2. 目标长边尺寸
    TARGET_SIZE = 256

    # 3. 线程数量 (根据你的CPU核心数调整，通常设置 4-8 即可)
    NUM_THREADS = 8

    run_resize(DATA_ROOT=DATA_ROOT, TARGET_SIZE=TARGET_SIZE, NUM_THREADS=NUM_THREADS)