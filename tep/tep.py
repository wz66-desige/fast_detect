import os
from pathlib import Path
from termcolor import colored  # 如果没有安装 termcolor，可以去掉这个库，或者 pip install termcolor
import sys

# 如果不想安装 termcolor，定义一个简单的替代函数
try:
    from termcolor import colored
except ImportError:
    def colored(text, color=None, attrs=None):
        return text


def check_integrity(data_root):
    root = Path(data_root)

    if not root.exists():
        print(colored(f"❌ 错误: 数据集路径不存在 -> {data_root}", 'red'))
        return

    print(f"{'=' * 80}")
    print(f"🔍 开始检查数据集完整性: {data_root}")
    print(f"{'=' * 80}")

    # 全局统计
    total_images = 0
    total_residuals = 0
    total_missing_res = 0  # 有图没特征
    total_orphan_res = 0  # 有特征没图
    dirs_checked = 0

    # 1. 遍历产品文件夹
    products = [d for d in root.iterdir() if d.is_dir()]

    for product in products:
        print(colored(f"\n📁 产品: {product.name}", 'blue', attrs=['bold']))

        # 2. 遍历 split (train/test)
        for split in ['train', 'test']:
            split_dir = product / split
            if not split_dir.exists():
                continue

            # 3. 遍历 category (good/ng)
            for category in ['good', 'ng']:
                cat_dir = split_dir / category
                img_dir = cat_dir / 'img'
                res_dir = cat_dir / 'residual'

                # 检查 img 文件夹是否存在
                if not img_dir.exists():
                    # 有些情况可能没有 NG 训练数据，这是正常的，跳过
                    continue

                dirs_checked += 1

                # 获取所有文件名（去掉后缀）
                # 支持常见的图片格式
                img_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
                img_stems = {f.stem for f in img_dir.iterdir() if f.suffix.lower() in img_extensions}

                # 获取所有 residual 文件名 (.npy)
                if res_dir.exists():
                    res_stems = {f.stem for f in res_dir.iterdir() if f.suffix == '.npy'}
                else:
                    res_stems = set()

                # === 核心比对逻辑 ===
                count_img = len(img_stems)
                count_res = len(res_stems)

                # 1. 找出缺失特征的图片 (图片有，npy没有)
                missing_stems = img_stems - res_stems

                # 2. 找出多余的特征 (npy有，图片没有 - 可能是删图后没删特征)
                orphan_stems = res_stems - img_stems

                # === 打印结果 ===
                header = f"  ├─ [{split}/{category}]"

                if len(missing_stems) == 0 and len(orphan_stems) == 0:
                    # 完美匹配
                    status = colored("✅ 完美匹配", 'green')
                    info = f"Images: {count_img} | Residuals: {count_res}"
                    print(f"{header:<30} {status} | {info}")
                else:
                    # 存在不匹配
                    status = colored("❌ 数量不符", 'red')
                    print(f"{header:<30} {status}")
                    print(f"     └─ 图片数量: {count_img}")
                    print(f"     └─ 特征数量: {count_res}")

                    if missing_stems:
                        print(colored(f"     ⚠️  缺失特征 (需重新生成): {len(missing_stems)} 个", 'yellow'))
                        # 如果缺失少，打印名字；多的话只打印数量
                        if len(missing_stems) < 5:
                            print(f"         Files: {list(missing_stems)}")

                    if orphan_stems:
                        print(colored(f"     🗑️  多余特征 (建议清理): {len(orphan_stems)} 个", 'magenta'))

                # 更新全局统计
                total_images += count_img
                total_residuals += count_res
                total_missing_res += len(missing_stems)
                total_orphan_res += len(orphan_stems)

    # === 最终总结 ===
    print(f"\n{'=' * 80}")
    print("📊 最终检查报告")
    print(f"{'=' * 80}")
    print(f"检查文件夹数: {dirs_checked}")
    print(f"总图片数:     {total_images}")
    print(f"总特征数:     {total_residuals}")
    print("-" * 40)

    if total_missing_res == 0 and total_orphan_res == 0:
        print(colored("🎉 恭喜！所有数据一一对应，可以直接开始训练！", 'green', attrs=['bold']))
    else:
        if total_missing_res > 0:
            print(colored(f"🚫 严重问题: 共有 {total_missing_res} 张图片缺少 residual 特征！", 'red', attrs=['bold']))
            print("   -> 解决方案: 请重新运行 step1_generate_residuals.py")

        if total_orphan_res > 0:
            print(colored(f"⚠️ 轻微问题: 共有 {total_orphan_res} 个残留的 .npy 文件没有对应的图片。", 'yellow'))
            print("   -> 解决方案: 可以手动删除，或忽略（不影响训练，只占硬盘）。")


# ==========================================
# 运行入口
# ==========================================
if __name__ == '__main__':
    # 修改为你的数据路径
    data_root_path = r'/home/wz/Documents/xwechat_files/wxid_opztf2azofzj22_67e8/msg/file/2026-02/model_20260202/data'

    check_integrity(data_root_path)