import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# ================= 配置区域 =================
SOURCE_ROOT = r"/media/wz/ssd1/project/model_20260202/fpc-data-clean"
# 目标根目录 (会自动在下面生成 fold_0, fold_1, fold_2)
TARGET_ROOT = r"../data"

# 参数设置
K_FOLDS = 3  # 做几折交叉验证
BANK_SIZE = 10  # Bank 需要抽取的 Good 图片数量


# ===========================================

def make_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_image_label_pairs(category_dir):
    img_dir = category_dir / "img"
    label_dir = category_dir / "label"
    pairs = []
    if not img_dir.exists():
        return pairs

    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in valid_exts:
            continue
        label_path = label_dir / f"{img_path.stem}.png"
        if label_path.exists():
            pairs.append((img_path, label_path))

    return pairs


def copy_pairs(pairs, target_category_dir):
    if not pairs:
        return
    target_img_dir = target_category_dir / "img"
    target_label_dir = target_category_dir / "label"
    make_dir(target_img_dir)
    make_dir(target_label_dir)

    for img_src, label_src in pairs:
        shutil.copy2(img_src, target_img_dir / img_src.name)
        shutil.copy2(label_src, target_label_dir / label_src.name)


def main():
    print(f"🚀 开始生成 {K_FOLDS} 折数据集...")
    source_path = Path(SOURCE_ROOT)

    if not source_path.exists():
        print(f"❌ 错误: 源路径不存在")
        return

    subsets = [d for d in source_path.iterdir() if d.is_dir()]
    stats_list = []

    for subset in tqdm(subsets, desc="处理各个机位数据"):
        subset_name = subset.name

        # --- 1. 读取并打乱数据 ---
        good_pairs = get_image_label_pairs(subset / "good")
        ng_pairs = get_image_label_pairs(subset / "ng")

        random.shuffle(good_pairs)
        random.shuffle(ng_pairs)

        # --- 2. 抽取统一的 Bank 集 ---
        if len(good_pairs) <= BANK_SIZE:
            bank_slice = good_pairs
            remaining_good = []
        else:
            bank_slice = good_pairs[:BANK_SIZE]
            remaining_good = good_pairs[BANK_SIZE:]

        # --- 3. 将剩余的 Good 和所有 NG 切分为 K 份 (Round-Robin切分) ---
        good_chunks = [remaining_good[i::K_FOLDS] for i in range(K_FOLDS)]
        ng_chunks = [ng_pairs[i::K_FOLDS] for i in range(K_FOLDS)]

        # 记录单个机位的数据量用于统计
        stats = {
            "name": subset_name,
            "orig_g": len(good_pairs),
            "orig_n": len(ng_pairs),
            "bank": len(bank_slice)
        }

        # --- 4. 生成每一个 Fold 的数据 ---
        for fold in range(K_FOLDS):
            fold_target_path = Path(TARGET_ROOT) / f"fold_{fold}"

            # 目标路径定义
            dest_bank_good = fold_target_path / subset_name / "bank" / "good"
            dest_train_good = fold_target_path / subset_name / "train" / "good"
            dest_train_ng = fold_target_path / subset_name / "train" / "ng"
            dest_test_good = fold_target_path / subset_name / "test" / "good"
            dest_test_ng = fold_target_path / subset_name / "test" / "ng"

            # 组装 Train 和 Test 的切片
            test_good_slice = good_chunks[fold]
            train_good_slice = [item for i, chunk in enumerate(good_chunks) if i != fold for item in chunk]

            test_ng_slice = ng_chunks[fold]
            train_ng_slice = [item for i, chunk in enumerate(ng_chunks) if i != fold for item in chunk]

            # 执行拷贝
            copy_pairs(bank_slice, dest_bank_good)
            copy_pairs(train_good_slice, dest_train_good)
            copy_pairs(test_good_slice, dest_test_good)
            copy_pairs(train_ng_slice, dest_train_ng)
            copy_pairs(test_ng_slice, dest_test_ng)

            # 把每个 fold 的分配情况记录下来（只需记录 fold 0 的作为示例，因为其他 fold 数量基本对称）
            if fold == 0:
                stats["train_g_avg"] = len(train_good_slice)
                stats["train_n_avg"] = len(train_ng_slice)
                stats["test_g_avg"] = len(test_good_slice)
                stats["test_n_avg"] = len(test_ng_slice)

        stats_list.append(stats)

    # --- 5. 打印报表 ---
    print("\n" + "=" * 90)
    print(
        f"{'机位名称 (Subset)':<20} | {'总计 (Good/NG)':<15} | {'Bank':<5} | {'单折 Train (G/N)':<18} | {'单折 Test (G/N)':<15}")
    print("-" * 90)

    for s in stats_list:
        orig_str = f"{s['orig_g']}/{s['orig_n']}"
        train_str = f"{s['train_g_avg']}/{s['train_n_avg']}"
        test_str = f"{s['test_g_avg']}/{s['test_n_avg']}"

        print(f"{s['name']:<20} | {orig_str:<15} | {s['bank']:<5} | {train_str:<18} | {test_str:<15}")

    print("-" * 90)
    print(f"✅ 处理完成！已在 {os.path.abspath(TARGET_ROOT)} 目录下生成 fold_0, fold_1, fold_2。")


if __name__ == "__main__":
    # 固定随机种子，确保每次运行划分结果一致
    random.seed(42)
    main()