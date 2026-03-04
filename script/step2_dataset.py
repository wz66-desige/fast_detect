import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class ResidualFeatureDataset(Dataset):
    """
    从 .npy 文件加载预计算的残差特征
    适配新结构: data/[train|test]/ROI_name/[good|ng]/residual/*.npy
    """

    def __init__(self, data_root, split='train'):
        self.data_root = Path(data_root)
        self.split = split
        self.samples = []
        self._load_data()

    def _load_data(self):
        # 1. 先定位到 train 或 test 目录
        split_dir = self.data_root / self.split
        if not split_dir.exists():
            print(f"[{self.split}] 找不到目录: {split_dir}")
            return

        # 2. 遍历 split 目录下的所有 ROI(产品) 文件夹
        product_dirs = [d for d in split_dir.iterdir() if d.is_dir()]

        for product_dir in product_dirs:
            # 3. 遍历 good 和 ng
            for category in ['good', 'ng']:
                # 定位到 residual 目录
                residual_dir = product_dir / category / 'residual'

                if not residual_dir.exists():
                    continue

                # 预先计算该文件夹下的 label (ng = 1, good = 0)
                current_label = 1 if category == 'ng' else 0

                for npy_file in residual_dir.glob('*.npy'):
                    self.samples.append({
                        'feature_path': str(npy_file),
                        'label': current_label,
                        'category': category,
                        'product_name': product_dir.name
                    })

        # 统计一下 OK 和 NG 的具体数量，方便排查问题
        ok_count = sum(1 for s in self.samples if s['label'] == 0)
        ng_count = sum(1 for s in self.samples if s['label'] == 1)
        print(f"[{self.split.upper()}] 加载完成! 共 {len(self.samples)} 个特征 (OK: {ok_count}, NG: {ng_count})")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 1. 加载 .npy 特征 (shape: [1024, 32, 32])
        feature_np = np.load(sample['feature_path'])
        feature_tensor = torch.from_numpy(feature_np).float()

        # 2. 获取 Label
        # 建议加上 dtype=torch.long，PyTorch 的 CrossEntropyLoss 默认要求 target 是 long 类型
        class_label = torch.tensor(sample['label'], dtype=torch.long)

        return feature_tensor, class_label