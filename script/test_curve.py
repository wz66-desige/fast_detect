import os
import argparse
import shutil
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import concurrent.futures

# 导入模型
from swin_classifier import SwinClassifier
import matplotlib.pyplot as plt
# 强制使用无界面后端，防止 Qt 报错
plt.switch_backend('agg')

# ==========================================
# 👇 配置区域 👇
# ==========================================
class Config:
    data_root = r'../data'
    checkpoint_path = r'./checkpoints_residual/best_residual_model.pth'
    save_result_dir = r'./test_results_fast'

    # 性能参数
    batch_size = 32
    num_workers = 4
    io_threads = 8

    # 算法参数
    vis_size = 256
    residual_method = 'sub'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    threshold = 0.38  # 默认 NG 判定阈值


# ==========================================

class FastTestDataset(Dataset):
    def __init__(self, data_root, split='test'):
        self.data_root = Path(data_root)
        self.samples = []
        self._load_data(split)

    def _load_data(self, split):
        if not self.data_root.exists(): return
        product_dirs = [d for d in self.data_root.iterdir() if d.is_dir()]
        for product_dir in product_dirs:
            split_dir = product_dir / split
            if not split_dir.exists(): continue
            for category in ['good', 'ng']:
                residual_dir = split_dir / category / 'residual'
                img_dir = split_dir / category / 'img'
                if not residual_dir.exists() or not img_dir.exists(): continue
                for npy_file in residual_dir.glob('*.npy'):
                    img_path = img_dir / (npy_file.stem + '.jpg')
                    if img_path.exists():
                        self.samples.append({
                            'npy_path': str(npy_file),
                            'img_path': str(img_path),
                            'label': 1 if category == 'ng' else 0,
                            'product_name': product_dir.name
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        feat = torch.from_numpy(np.load(s['npy_path'])).float()
        return feat, s['label'], s['img_path'], s['product_name']


def draw_and_save(img_path, score, save_path, vis_size, label_str):
    try:
        img = cv2.imread(img_path)
        if img is None: return
        img = cv2.resize(img, (vis_size, vis_size))
        color = (0, 0, 255) if label_str == "NG" else (0, 255, 0)
        text = f"{label_str}: {score:.4f}"
        font_scale = max(0.5, vis_size / 500.0)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(img, (0, 0), (w + 10, h + 20), (0, 0, 0), -1)
        cv2.putText(img, text, (5, h + 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
        cv2.imencode(".jpg", img)[1].tofile(save_path)
    except Exception as e:
        print(f"Save Error: {e}")


def plot_curves(thresholds, overkill_rates, escape_rates, save_dir):
    """绘制过杀漏失曲线"""
    plt.figure(figsize=(10, 6), dpi=100)
    plt.plot(thresholds, overkill_rates, label='Overkill Rate (过杀率 %)', color='red', linewidth=2)
    plt.plot(thresholds, escape_rates, label='Escape Rate (漏失率 %)', color='blue', linewidth=2)

    # 标注当前配置阈值
    plt.axvline(x=Config.threshold, color='green', linestyle='--', alpha=0.5,
                label=f'Current Threshold ({Config.threshold})')

    plt.title('Overkill vs Escape Rate Curve')
    plt.xlabel('Threshold')
    plt.ylabel('Rate (%)')
    plt.legend()
    plt.grid(True, which='both', linestyle='--', alpha=0.5)

    curve_path = os.path.join(save_dir, 'metrics_curve.png')
    plt.savefig(curve_path)
    plt.close()
    print(f"📈 曲线图已保存至: {curve_path}")


def main():
    print(f"🚀 启动推理与性能分析 (Threshold={Config.threshold})")

    # 1. 准备目录
    dirs = {k: os.path.join(Config.save_result_dir, v) for k, v in
            {'TP': 'TP_正确_NG', 'TN': 'TN_正确_OK', 'FP': 'FP_过杀_误报', 'FN': 'FN_漏失_漏报'}.items()}
    for d in dirs.values():
        if os.path.exists(d): shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    # 2. 数据与模型
    dataset = FastTestDataset(Config.data_root)
    dataloader = DataLoader(dataset, batch_size=Config.batch_size, num_workers=Config.num_workers)

    classifier = SwinClassifier(
        img_size=(32, 32), patch_size=1, in_chans=1024, num_classes=2,
        embed_dim=1024, depths=[4], num_heads=[32], window_size=8,
        residual_method=Config.residual_method, image_cls=True
    ).to(Config.device)
    classifier.load_state_dict(torch.load(Config.checkpoint_path, map_location=Config.device))
    classifier.eval()

    # 3. 推理收集数据
    all_scores, all_gt = [], []
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=Config.io_threads)
    futures = []

    with torch.no_grad():
        for feats, labels, img_paths, p_names in tqdm(dataloader, desc="Inference"):
            probs = torch.softmax(classifier(feats.to(Config.device)), dim=1)
            scores_ng = probs[:, 1].cpu().numpy()

            all_scores.extend(scores_ng)
            all_gt.extend(labels.numpy())

            # 多线程异步保存结果图
            for i in range(len(scores_ng)):
                score, gt = float(scores_ng[i]), int(labels[i])
                pred = 1 if score > Config.threshold else 0
                cat = 'TP' if gt == 1 and pred == 1 else 'TN' if gt == 0 and pred == 0 else 'FP' if gt == 0 and pred == 1 else 'FN'
                dst_path = os.path.join(dirs[cat], f"conf{score:.3f}_{p_names[i]}_{os.path.basename(img_paths[i])}")
                futures.append(executor.submit(draw_and_save, img_paths[i], score, dst_path, Config.vis_size,
                                               "NG" if pred == 1 else "OK"))

    # 4. 计算曲线数据
    print("📊 正在生成多阈值性能曲线...")
    all_scores, all_gt = np.array(all_scores), np.array(all_gt)
    thresholds = np.linspace(0.01, 0.99, 100)
    overkill_list, escape_list = [], []

    total_good = np.sum(all_gt == 0)
    total_bad = np.sum(all_gt == 1)

    for t in thresholds:
        fp = np.sum((all_gt == 0) & (all_scores > t))
        fn = np.sum((all_gt == 1) & (all_scores <= t))
        overkill_list.append((fp / total_good * 100) if total_good > 0 else 0)
        escape_list.append((fn / total_bad * 100) if total_bad > 0 else 0)

    plot_curves(thresholds, overkill_list, escape_list, Config.save_result_dir)

    # 5. 等待并打印当前阈值报告
    concurrent.futures.wait(futures)
    executor.shutdown()

    # 计算固定阈值下的指标
    cur_preds = (all_scores > Config.threshold).astype(int)
    tp = np.sum((all_gt == 1) & (cur_preds == 1))
    tn = np.sum((all_gt == 0) & (cur_preds == 0))
    fp = np.sum((all_gt == 0) & (cur_preds == 1))
    fn = np.sum((all_gt == 1) & (cur_preds == 0))

    print("\n" + "=" * 40)
    print(f"Fixed Threshold: {Config.threshold}")
    print(f"✅ TP: {tp} | ✅ TN: {tn}")
    print(f"❌ FP: {fp} (过杀) | ❌ FN: {fn} (漏失)")
    print(f"📊 过杀率: {(fp / total_good * 100):.2f}% | 漏失率: {(fn / total_bad * 100):.2f}%")
    print(f"🎯 准确率: {((tp + tn) / len(all_gt) * 100):.2f}%")
    print("=" * 40)


if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn', force=True)
    main()