import os
import argparse
import shutil
import cv2
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import concurrent.futures  # 引入线程池库

# 导入模型
from swin_classifier import SwinClassifier


# ==========================================
# 👇 配置区域 👇
# ==========================================
class Config:
    # 1. 数据集根目录
    data_root = r'../data'

    # 2. 训练好的分类器权重
    checkpoint_path = r'./checkpoints_residual/best_residual_model.pth'

    # 3. 结果保存目录
    save_result_dir = r'./test_results_fast'

    # 4. 性能参数
    batch_size = 32  # 批量推理，GPU利用率更高
    num_workers = 4  # DataLoader 读取线程数
    io_threads = 8  # 后台保存图片的线程数 (根据CPU核数调整)

    # 5. 其他参数
    vis_size = 256
    residual_method = 'sub'  # 一定要和训练过程使用的残差处理方法一致
    print('当前残差拼接方式：sub，请确认训练过程是否一致')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    threshold = 0.35  # NG 判定阈值


# ==========================================

class FastTestDataset(Dataset):
    """
    专门读取 .npy 特征并匹配原图
    适配新结构: data/[train|test]/ROI_name/[good|ng]/residual/*.npy
    """

    def __init__(self, data_root, split='test'):
        self.data_root = Path(data_root)
        self.samples = []
        self._load_data(split)

    def _load_data(self, split):
        # 1. 优先进入 test 或 train 目录
        split_dir = self.data_root / split
        if not split_dir.exists():
            print(f"[{split}]  找不到目录: {split_dir}")
            return

        # 2. 遍历 split 下的 ROI 文件夹
        product_dirs = [d for d in split_dir.iterdir() if d.is_dir()]

        for product_dir in product_dirs:
            for category in ['good', 'ng']:
                residual_dir = product_dir / category / 'residual'
                img_dir = product_dir / category / 'img'

                if not residual_dir.exists() or not img_dir.exists():
                    continue

                valid_exts = ['.jpg', '.jpeg', '.png', '.bmp']

                for npy_file in residual_dir.glob('*.npy'):
                    # 动态匹配原图后缀
                    img_path = None
                    for ext in valid_exts:
                        temp_path = img_dir / (npy_file.stem + ext)
                        if temp_path.exists():
                            img_path = temp_path
                            break

                    # 找不到对应原图就跳过
                    if img_path is None:
                        continue

                    is_ng = 1 if category == 'ng' else 0

                    self.samples.append({
                        'npy_path': str(npy_file),
                        'img_path': str(img_path),
                        'label': is_ng,
                        'product_name': product_dir.name
                    })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        feature_np = np.load(sample['npy_path'])
        feature_tensor = torch.from_numpy(feature_np).float()

        return feature_tensor, sample['label'], sample['img_path'], sample['product_name']


def draw_and_save(img_path, score, save_path, vis_size, label_str):
    """
    画图函数 (在子线程中运行)
    """
    try:
        # cv2.imread 在多线程中通常是安全的，但要注意内存压力
        img = cv2.imread(img_path)
        if img is None: return

        img = cv2.resize(img, (vis_size, vis_size))

        # 颜色逻辑：预测NG(红), 预测OK(绿)
        color = (0, 0, 255) if label_str == "NG" else (0, 255, 0)

        # 绘制文字
        text = f"{label_str}: {score:.4f}"
        font_scale = max(0.6, vis_size / 600.0)

        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(img, (0, 0), (w + 10, h + 20), (0, 0, 0), -1)
        cv2.putText(img, text, (5, h + 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

        # 保存
        cv2.imencode(".jpg", img)[1].tofile(save_path)
    except Exception as e:
        print(f"Error processing {img_path}: {e}")


def main():
    print(f"\n 启动多线程极速测试 (Batch Size={Config.batch_size}, Threads={Config.io_threads})...")

    # 1. 准备目录
    dirs = {
        'TP': os.path.join(Config.save_result_dir, 'TP_正确_NG'),
        'TN': os.path.join(Config.save_result_dir, 'TN_正确_OK'),
        'FP': os.path.join(Config.save_result_dir, 'FP_过杀_误报'),
        'FN': os.path.join(Config.save_result_dir, 'FN_漏失_漏报')
    }
    for d in dirs.values():
        if os.path.exists(d): shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    # 2. 加载数据
    dataset = FastTestDataset(Config.data_root, split='test')
    if len(dataset) == 0:
        print("❌ 错误：未找到测试数据。")
        return

    # ⚡ 开启多进程数据读取
    dataloader = DataLoader(dataset, batch_size=Config.batch_size, shuffle=False, num_workers=Config.num_workers)
    print(f"📊 成功加载了 {len(dataset)} 个测试样本")

    # 3. 加载模型
    classifier = SwinClassifier(
        img_size=(32, 32), patch_size=1, in_chans=1024, num_classes=2,
        embed_dim=1024, depths=[4], num_heads=[32], window_size=8,
        residual_method=Config.residual_method, image_cls=True
    ).to(Config.device)

    state_dict = torch.load(Config.checkpoint_path, map_location=Config.device)
    classifier.load_state_dict(state_dict)
    classifier.eval()

    # 4. 初始化统计和线程池
    stats = {'TP': 0, 'TN': 0, 'FP': 0, 'FN': 0}

    # ⚡ 创建线程池处理图片保存
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=Config.io_threads)
    futures = []

    print("⚡ 开始推理...")
    with torch.no_grad():
        for feature_tensors, labels, img_paths, product_names in tqdm(dataloader):
            feature_tensors = feature_tensors.to(Config.device)

            # --- GPU 批量推理 ---
            logits = classifier(feature_tensors)
            probs = torch.softmax(logits, dim=1)

            # 获取 NG 分数 (batch_size, )
            scores_ng = probs[:, 1].cpu().numpy()
            labels_np = labels.numpy()

            # --- 遍历 Batch 中的每一个样本 ---
            batch_len = feature_tensors.size(0)

            for i in range(batch_len):
                score = float(scores_ng[i])
                gt = int(labels_np[i])

                # 预测
                pred = 1 if score > Config.threshold else 0

                # 统计
                if gt == 1 and pred == 1:
                    cat = 'TP'
                elif gt == 0 and pred == 0:
                    cat = 'TN'
                elif gt == 0 and pred == 1:
                    cat = 'FP'
                elif gt == 1 and pred == 0:
                    cat = 'FN'
                stats[cat] += 1

                # 准备路径
                src_path = img_paths[i]  # tuple element
                fname = os.path.basename(src_path)
                p_name = product_names[i]

                dst_name = f"conf{score:.3f}_{p_name}_{fname}"
                dst_path = os.path.join(dirs[cat], dst_name)

                label_str = "NG" if pred == 1 else "OK"

                # ⚡ 提交任务到线程池 (异步执行，不阻塞主线程)
                futures.append(executor.submit(draw_and_save, src_path, score, dst_path, Config.vis_size, label_str))

    # 5. 等待所有图片保存完成
    print("⏳ 推理完成，等待后台图片保存...")
    concurrent.futures.wait(futures)
    executor.shutdown()

    # 6. 报告
    total = sum(stats.values())
    acc = (stats['TP'] + stats['TN']) / total * 100 if total > 0 else 0

    print("\n" + "=" * 45)
    print(f"✅ TP (抓出缺陷): {stats['TP']}")
    print(f"✅ TN (放过良品): {stats['TN']}")
    print(f"❌ FP (误杀良品): {stats['FP']}")
    print(f"❌ FN (漏检缺陷): {stats['FN']}")
    print("-" * 45)

    # 计算总数
    total_good = stats['TN'] + stats['FP']  # 实际良品总数
    total_bad = stats['TP'] + stats['FN']  # 实际缺陷总数

    # 计算比例
    overkill_rate = (stats['FP'] / total_good * 100) if total_good > 0 else 0
    escape_rate = (stats['FN'] / total_bad * 100) if total_bad > 0 else 0
    accuracy = (stats['TP'] + stats['TN']) / (total_good + total_bad) * 100 if (total_good + total_bad) > 0 else 0

    print(f" 总体准确率: {accuracy:.2f}%")
    print(f" 过杀率 (Overkill Rate): {overkill_rate:.2f}% (良品被误判为NG)")
    print(f" 漏失率 (Escape Rate): {escape_rate:.2f}% (缺陷未被检出)")
    print("=" * 45)
    print(f" 结果分类图保存在: {os.path.abspath(Config.save_result_dir)}")


if __name__ == '__main__':
    # 解决多进程在某些系统下的兼容性问题
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()