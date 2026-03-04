import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm


# ===========================================

def make_dir(path):
    """创建文件夹，如果存在则忽略"""
    if not os.path.exists(path):
        os.makedirs(path)


def get_image_label_pairs(category_dir):
    """
    获取 img 和 label 的配对列表。
    返回: List of (img_path, label_path)
    """
    img_dir = category_dir / "img"
    label_dir = category_dir / "label"

    pairs = []
    if not img_dir.exists():
        return pairs

    # 支持常见的图片后缀
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}

    # 遍历所有图片
    for img_path in img_dir.iterdir():
        if img_path.suffix.lower() not in valid_exts:
            continue

        stem = img_path.stem  # 文件名不带后缀
        label_path = label_dir / f"{stem}.png"

        # 必须同时有图片和标签才算有效数据
        if label_path.exists():
            pairs.append((img_path, label_path))

    return pairs


def copy_pairs(pairs, target_category_dir):
    """
    将配词的文件复制到目标目录
    target_category_dir: 例如 .../train/roi_name/bank
    """
    if not pairs:
        return

    target_img_dir = target_category_dir / "img"
    target_label_dir = target_category_dir / "label"

    make_dir(target_img_dir)
    make_dir(target_label_dir)

    for img_src, label_src in pairs:
        shutil.copy2(img_src, target_img_dir / img_src.name)
        shutil.copy2(label_src, target_label_dir / label_src.name)


def process_data(SOURCE_ROOT, TARGET_ROOT, BANK_SIZE=10, ROI_TRAIN_RATIO=0.8, seed=42):
    random.seed(seed)
    print(f"🚀 开始处理数据集...")
    print(f"📂 源路径: {SOURCE_ROOT}")
    print(f"📂 目标路径: {TARGET_ROOT}")
    print(f"📊 训练集 ROI 比例: {ROI_TRAIN_RATIO * 100}%")

    source_path = Path(SOURCE_ROOT)
    target_path = Path(TARGET_ROOT)

    if not source_path.exists():
        print(f"❌ 错误: 源路径不存在")
        return

    # 获取所有子集 (ROI文件夹)
    subsets = [d for d in source_path.iterdir() if d.is_dir()]

    # 随机打乱 ROI 列表并进行 Train/Test 划分
    random.shuffle(subsets)
    num_train_rois = int(len(subsets) * ROI_TRAIN_RATIO)
    train_subsets = subsets[:num_train_rois]
    test_subsets = subsets[num_train_rois:]

    # 将划分好的 ROI 组合成任务列表 (subset_path, split_name)
    all_tasks = [(s, "train") for s in train_subsets] + [(s, "test") for s in test_subsets]

    # 用于打印最后的统计表格
    stats_list = []

    for subset, split_name in tqdm(all_tasks, desc="Processing ROIs"):
        subset_name = subset.name

        # === 1. 准备目标路径 ===
        # 结构变成: data/train(或test)/roi/bank, good, ng
        dest_base = target_path / split_name / subset_name
        dest_bank = dest_base / "bank"
        dest_good = dest_base / "good"
        dest_ng = dest_base / "ng"

        # === 2. 处理 Good 图片 (分配给 Bank 和 Good) ===
        good_pairs = get_image_label_pairs(subset / "good")
        random.shuffle(good_pairs)  # 内部图片打乱

        # 抽取 Bank，剩下的全给 Good
        bank_slice = good_pairs[:BANK_SIZE]
        good_slice = good_pairs[BANK_SIZE:]

        # 执行复制
        copy_pairs(bank_slice, dest_bank)
        copy_pairs(good_slice, dest_good)

        # === 3. 处理 NG 图片 (全部分配给 NG) ===
        ng_pairs = get_image_label_pairs(subset / "ng")

        # 执行复制
        copy_pairs(ng_pairs, dest_ng)

        # === 4. 记录统计信息 ===
        stats_list.append({
            "split": split_name,
            "name": subset_name,
            "orig_good": len(good_pairs),
            "orig_ng": len(ng_pairs),
            "bank": len(bank_slice),
            "good": len(good_slice),
            "ng": len(ng_pairs)
        })

    # === 5. 打印漂亮的统计表格 ===
    print("\n" + "=" * 95)
    print(f"{'Split':<8} | {'ROI / Subset':<20} | {'Orig(G/N)':<12} | {'Bank':<8} | {'Good':<8} | {'NG':<8}")
    print("-" * 95)

    total_files = 0
    # 先按 train/test 排序，再按名称排序，方便查看
    stats_list.sort(key=lambda x: (x['split'], x['name']))

    for s in stats_list:
        orig_str = f"{s['orig_good']}/{s['orig_ng']}"
        print(
            f"{s['split'].upper():<8} | {s['name']:<20} | {orig_str:<12} | {s['bank']:<8} | {s['good']:<8} | {s['ng']:<8}")
        total_files += (s['bank'] + s['good'] + s['ng'])

    print("-" * 95)
    print(f"✅ 处理完成！总计划分了 {len(train_subsets)} 个 Train ROI, {len(test_subsets)} 个 Test ROI。")
    print(f"✅ 总计生成图片文件: {total_files} 对 (图片+标签)")
    print(f"📂 数据保存在: {os.path.abspath(TARGET_ROOT)}")


if __name__ == "__main__":
    # ================= 配置区域 =================
    # 1. 源数据根目录
    SOURCE_ROOT = r"/media/wz/ssd1/project/model_20260202/fpc-data-clean"

    # 2. 目标数据根目录 (新生成的文件夹)
    TARGET_ROOT = r"../data"

    # 3. 参数设置
    BANK_SIZE = 10  # 每个 ROI 下 Bank 需要抽取的 Good 图片数量
    ROI_TRAIN_RATIO = 0.8  # 抽取 80% 的 ROI 作为训练集，20% 作为测试集

    # 固定随机种子，确保每次运行抽取结果一致
    process_data(SOURCE_ROOT=SOURCE_ROOT, TARGET_ROOT=TARGET_ROOT,
                 BANK_SIZE=BANK_SIZE, ROI_TRAIN_RATIO=ROI_TRAIN_RATIO, seed=42)