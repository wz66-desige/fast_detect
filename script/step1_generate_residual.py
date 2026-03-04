import os
import json
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm

# 导入你的模型定义
from residual_model import PatchCoreFeatureExtractor


class FeatureGenDataset(Dataset):
    """
    专门用于特征生成的Dataset
    返回: (test_tensor, ref_tensor, save_path)
    适配新结构: data/[train|test]/ROI_name/[bank|good|ng]/img
    """

    def __init__(self, data_root, log_root, split='train', transform=None):
        self.data_root = Path(data_root)
        self.log_root = Path(log_root)
        self.split = split
        self.transform = transform
        self.samples = []
        self._load_data()

    def _load_data(self):
        # 1. 确定当前 split 的路径 (e.g., data/train)
        split_dir = self.data_root / self.split
        if not split_dir.exists():
            print(f"[{self.split}] ⚠️ 找不到目录: {split_dir}")
            return

        # 2. 获取该 split 下所有的 ROI 文件夹
        product_dirs = [d for d in split_dir.iterdir() if d.is_dir()]

        for product_dir in product_dirs:
            product_name = product_dir.name

            # JSON 检索结果保存在 log_root 下的对应 ROI 名称文件夹内
            retrieval_file = self.log_root / product_name / "r_result.json"

            if not retrieval_file.exists():
                print(f"[{self.split}] ⚠️ 跳过 {product_name}: 找不到检索结果 {retrieval_file}")
                continue

            with open(retrieval_file, 'r', encoding='utf-8') as f:
                retrieval_dict = json.load(f)

            # 3. 遍历 good 和 ng 生成残差
            for category in ['good', 'ng']:
                img_dir = product_dir / category / 'img'
                save_dir = product_dir / category / 'residual'

                if not img_dir.exists():
                    continue

                # 预先创建residual目录
                save_dir.mkdir(parents=True, exist_ok=True)

                # 支持多种后缀扫描
                valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
                for img_file in img_dir.glob('*.*'):
                    if img_file.suffix.lower() not in valid_exts:
                        continue

                    # 4. 对齐 JSON 中的相对路径 (检索代码里用的是 os.path.relpath)
                    # 可能是 "good/img/xxx.jpg" 也可能是 "good\img\xxx.jpg" (Windows)
                    rel_path_linux = f"{category}/img/{img_file.name}"
                    rel_path_win = f"{category}\\img\\{img_file.name}"

                    match_key = None
                    if rel_path_linux in retrieval_dict:
                        match_key = rel_path_linux
                    elif rel_path_win in retrieval_dict:
                        match_key = rel_path_win

                    if match_key is None:
                        # 如果这图没在 JSON 里，说明没被检索过，跳过
                        continue

                    # 定义保存路径: .jpg -> .npy
                    save_path = save_dir / (img_file.stem + '.npy')

                    self.samples.append({
                        'img_path': str(img_file),
                        'ref_path': retrieval_dict[match_key][0],  # 取 Top-1
                        'product_dir': str(product_dir),  # 保存当前 ROI 根目录用于拼 Bank 路径
                        'save_path': str(save_path)
                    })

        print(f"[{self.split.upper()}] 共收集 {len(self.samples)} 个待处理样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        test_img = Image.open(sample['img_path']).convert('RGB')

        ref_path = sample['ref_path']
        # 5. 重构 Reference (Bank) 图片路径
        if not os.path.isabs(ref_path):
            # 此时 ref_path 形如 "bank/img/xxx.jpg"
            # 我们用之前存下来的 product_dir (e.g., data/train/ROI_A) 拼接
            ref_path = str(Path(sample['product_dir']) / ref_path)

        ref_img = Image.open(ref_path).convert('RGB')

        if self.transform:
            test_img = self.transform(test_img)
            ref_img = self.transform(ref_img)

        return test_img, ref_img, sample['save_path']


def get_transform(img_size=256):
    # 生成特征时可以添加轻微的亮度和饱和度，色度不能添加，只需要Resize和归一化
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def generation_false_ng(data_root='../data',
                        log_root='../cpr_retrieval_module/log/retrieval_bank_FPC_DenseNet_features.denseblock1_256',
                        weights_path='./resnet50_a1_0-14fe96d1.pth',
                        batch_size=32):
    # 配置区域
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 加载特征提取器
    print("正在加载特征提取器...")
    feature_extractor = PatchCoreFeatureExtractor(
        backbone_name='resnet50',
        layers_to_extract=['layer2', 'layer3'],
        patch_size=3, patch_stride=1, target_embed_dim=1024,
        ref_patch_shape=[32, 32], device=device,
        weights_path=weights_path
    )
    feature_extractor.eval()

    # 处理 Train 和 Test
    for split in ['train', 'test']:
        print(f"\n🚀 正在处理 {split.upper()} 集...")
        dataset = FeatureGenDataset(data_root, log_root, split, transform=get_transform())

        if len(dataset) == 0:
            print(f"[{split.upper()}] 没有可处理的数据，跳过。")
            continue

        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

        with torch.no_grad():
            for test_imgs, ref_imgs, save_paths in tqdm(dataloader):
                test_imgs = test_imgs.to(device)
                ref_imgs = ref_imgs.to(device)

                # 1. 提取特征
                feat_test = feature_extractor(test_imgs)  # [B, 1024, 1024]
                feat_ref = feature_extractor(ref_imgs)  # [B, 1024, 1024]

                # 2. Reshape
                feat_test = feat_test.reshape(feat_test.shape[0], 1024, 32, 32)
                feat_ref = feat_ref.reshape(feat_ref.shape[0], 1024, 32, 32)

                # 3. 计算残差 (Raw Difference)
                residual = feat_test - feat_ref

                # 4. 保存为 npy
                residual_np = residual.cpu().numpy()  # [B, 1024, 32, 32]

                for i, path in enumerate(save_paths):
                    np.save(path, residual_np[i])

    print("\n✅ 所有特征残差生成并保存完成！")


if __name__ == '__main__':
    # 调用入口
    generation_false_ng(
        data_root='../data',
        log_root='../cpr_retrieval_module/log/retrieval_bank_FPC_DenseNet_features.denseblock1_256',
        weights_path='./resnet50_a1_0-14fe96d1.pth',
        batch_size=32
    )