import os
from pathlib import Path


def count_split_stats(data_root):
    data_root = Path(data_root)
    if not data_root.exists():
        print(f"❌ 路径不存在: {data_root}")
        return

    # 支持的图片后缀
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}

    def get_img_count(folder_path):
        """辅助函数：获取指定目录下符合后缀的图片数量并返回文件列表"""
        if not folder_path.exists():
            return 0, []
        files = [f for f in folder_path.glob('*') if f.is_file() and f.suffix.lower() in valid_exts]
        return len(files), files

    # 定义汇总数据结构 (加入了 bank)
    total_stats = {
        'train': {'bank': 0, 'good': 0, 'ng_real': 0, 'ng_false': 0},
        'test': {'bank': 0, 'good': 0, 'ng': 0}
    }

    train_dir = data_root / 'train'
    test_dir = data_root / 'test'

    # ==========================================
    # 1. 训练集统计 (TRAIN)
    # ==========================================
    print(f"\n{'=' * 45} 1. 训练集统计 (TRAIN) {'=' * 45}")
    header_train = f"{'ROI 文件夹':<25} | {'Bank(G)':<8} | {'Good':<8} | {'Real NG':<8} | {'Fake NG':<8} | {'小计':<8}"
    print(header_train)
    print("-" * len(header_train))

    if train_dir.exists():
        train_rois = sorted([d for d in train_dir.iterdir() if d.is_dir()])
        for p_dir in train_rois:
            tr_bank, _ = get_img_count(p_dir / 'bank' / 'img')
            tr_g, _ = get_img_count(p_dir / 'good' / 'img')

            # 区分 Real NG 和 Fake NG
            _, all_tr_ng = get_img_count(p_dir / 'ng' / 'img')
            tr_n_f = sum(1 for f in all_tr_ng if 'false_ng' in f.name.lower())
            tr_n_r = len(all_tr_ng) - tr_n_f

            subtotal = tr_bank + tr_g + tr_n_r + tr_n_f
            print(f"{p_dir.name[:25]:<25} | {tr_bank:<8} | {tr_g:<8} | {tr_n_r:<8} | {tr_n_f:<8} | {subtotal:<8}")

            total_stats['train']['bank'] += tr_bank
            total_stats['train']['good'] += tr_g
            total_stats['train']['ng_real'] += tr_n_r
            total_stats['train']['ng_false'] += tr_n_f
    else:
        print("⚠️ 未找到训练集目录 (train)")

    # ==========================================
    # 2. 测试集统计 (TEST)
    # ==========================================
    print(f"\n{'=' * 38} 2. 测试集统计 (TEST) {'=' * 38}")
    header_test = f"{'ROI 文件夹':<25} | {'Bank(G)':<8} | {'Good':<8} | {'NG':<8} | {'小计':<8}"
    print(header_test)
    print("-" * len(header_test))

    if test_dir.exists():
        test_rois = sorted([d for d in test_dir.iterdir() if d.is_dir()])
        for p_dir in test_rois:
            te_bank, _ = get_img_count(p_dir / 'bank' / 'img')
            te_g, _ = get_img_count(p_dir / 'good' / 'img')
            te_n, _ = get_img_count(p_dir / 'ng' / 'img')

            subtotal = te_bank + te_g + te_n
            print(f"{p_dir.name[:25]:<25} | {te_bank:<8} | {te_g:<8} | {te_n:<8} | {subtotal:<8}")

            total_stats['test']['bank'] += te_bank
            total_stats['test']['good'] += te_g
            total_stats['test']['ng'] += te_n
    else:
        print("⚠️ 未找到测试集目录 (test)")

    # ==========================================
    # 3. 最终汇总 (GRAND TOTAL)
    # ==========================================
    print(f"\n{'=' * 30} 3. 最终汇总 (GRAND TOTAL) {'=' * 30}")

    tr_total = sum(total_stats['train'].values())
    te_total = sum(total_stats['test'].values())
    grand_total = tr_total + te_total

    # 分类汇总表
    print(f"{'数据集类型':<15} | {'分类':<15} | {'数量':<10}")
    print("-" * 45)
    print(f"{'训练集(Train)':<15} | {'图库良品(Bank)':<15} | {total_stats['train']['bank']:<10}")
    print(f"{'训练集(Train)':<15} | {'普通良品(Good)':<15} | {total_stats['train']['good']:<10}")
    print(f"{'训练集(Train)':<15} | {'真缺陷(Real)':<15} | {total_stats['train']['ng_real']:<10}")
    print(f"{'训练集(Train)':<15} | {'合成缺陷(Fake)':<15} | {total_stats['train']['ng_false']:<10}")
    print("-" * 45)
    print(f"{'测试集(Test)':<15} | {'图库良品(Bank)':<15} | {total_stats['test']['bank']:<10}")
    print(f"{'测试集(Test)':<15} | {'普通良品(Good)':<15} | {total_stats['test']['good']:<10}")
    print(f"{'测试集(Test)':<15} | {'缺陷(NG)':<15} | {total_stats['test']['ng']:<10}")
    print("-" * 45)

    print(f"🏆 训练集总计: {tr_total} 张 (含 Bank)")
    print(f"🏆 测试集总计: {te_total} 张 (含 Bank)")
    print(f"🔥 全量总图片数: {grand_total} 张")
    print("=" * 87)


if __name__ == "__main__":
    # ================= 配置区域 =================
    # 指向你的 data 根目录
    DATA_ROOT = r'../data'

    count_split_stats(DATA_ROOT)