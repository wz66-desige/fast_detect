"""
缺陷分类训练脚本
训练策略：冻结特征提取器，只训练分类头
"""

import os
import json
import argparse
from pathlib import Path
from PIL import Image
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# 严格使用给定的代码
from residual_model import PatchCoreFeatureExtractor
from swin_classifier import SwinClassifier, prepocess_residual


class DefectDataset(Dataset):
    """
    缺陷分类数据集
    返回: (测试图片, 参考图片, label)
    """

    def __init__(self, data_root, log_root, split='train', transform=None):
        """
        Args:
            data_root: 数据集根目录，如 /path/to/data/
            log_root: log目录，包含检索结果，如 /path/to/log/retrieval_xxx/
            split: 'train' or 'test'
            transform: 图片变换
        """
        self.data_root = Path(data_root)
        self.log_root = Path(log_root)
        self.split = split
        self.transform = transform

        # 收集所有产品的数据
        self.samples = []
        self.retrieval_dict = {}  # {图片路径: [最近邻图片列表]}

        self._load_data()

    def _load_data(self):
        """加载所有产品的数据和检索结果"""

        # 遍历所有产品文件夹
        product_dirs = [d for d in self.data_root.iterdir() if d.is_dir()]

        for product_dir in product_dirs:
            product_name = product_dir.name

            # 读取该产品的检索结果
            retrieval_file = self.log_root / product_name / "r_result.json"
            if not retrieval_file.exists():
                print(f"警告: {retrieval_file} 不存在，跳过产品 {product_name}")
                continue

            with open(retrieval_file, 'r') as f:
                retrieval_dict = json.load(f)

            # 收集该产品的训练/测试图片
            split_dir = product_dir / self.split
            if not split_dir.exists():
                continue

            for category in ['good', 'ng']:
                category_dir = split_dir / category
                if not category_dir.exists():
                    continue

                img_dir = category_dir / 'img'
                label_dir = category_dir / 'label'

                if not img_dir.exists() or not label_dir.exists():
                    continue

                # 收集所有图片
                for img_file in img_dir.glob('*.jpg'):
                    img_path = str(img_file)

                    # 构建相对路径来匹配json的key (train/good/img/xxx.jpg)
                    rel_path = f"{self.split}/{category}/img/{img_file.name}"

                    # 检查是否有对应的检索结果
                    if rel_path not in retrieval_dict:
                        print(f"警告: {img_path} (rel_path={rel_path}) 没有检索结果，跳过")
                        continue

                    # 检查是否有对应的label
                    label_path = str(label_dir / (img_file.stem + '.png'))
                    if not os.path.exists(label_path):
                        print(f"警告: {label_path} 不存在，跳过")
                        continue

                    self.samples.append({
                        'img_path': img_path,
                        'label_path': label_path,
                        'ref_img_path': retrieval_dict[rel_path][0],  # 取第一个最近邻
                        'product_name': product_name
                    })

        print(f"加载 {self.split} 数据完成，共 {len(self.samples)} 个样本")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 加载测试图片
        test_img = Image.open(sample['img_path']).convert('RGB')

        # 加载参考图片（从bank中检索到的最近邻good图片）
        # 路径需要加上data_root和产品名称前缀
        ref_path = sample['ref_img_path']
        if not os.path.isabs(ref_path):
            # 相对路径格式: bank/good/img/xxx.jpg
            # 需要加上产品名称前缀
            ref_path = str(self.data_root / sample['product_name'] / ref_path)
        ref_img = Image.open(ref_path).convert('RGB')

        # 加载label判断是OK还是NG
        label = Image.open(sample['label_path'])
        label_array = np.array(label)

        # 判断分类label：全黑=0(OK)，有缺陷=1(NG)
        if label_array.sum() == 0:
            class_label = 0  # OK
        else:
            class_label = 1  # NG

        # 应用transform
        if self.transform is not None:
            test_img = self.transform(test_img)
            ref_img = self.transform(ref_img)
        else:
            # 默认transform
            to_tensor = transforms.ToTensor()
            normalize = transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
            test_img = normalize(to_tensor(test_img))
            ref_img = normalize(to_tensor(ref_img))

        return test_img, ref_img, class_label


def get_transform(is_train=True, img_size=224):
    """获取数据增强transform"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            # transforms.RandomHorizontalFlip(p=0.5),
            # transforms.RandomVerticalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])


def train_one_epoch(model, feature_extractor, dataloader, criterion, optimizer, device):
    """训练一个epoch"""
    feature_extractor.eval()
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (test_img, ref_img, labels) in enumerate(dataloader):
        test_img = test_img.to(device)
        ref_img = ref_img.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        # 1. 特征提取（冻结，不计算梯度）
        with torch.no_grad():
            feat_test = feature_extractor(test_img)  # [B, 1024, 1024]
            feat_ref = feature_extractor(ref_img)      # [B, 1024, 1024]
            # Reshape: [B, 1024, 1024] -> [B, 1024, 32, 32]
            feat_test = feat_test.reshape(feat_test.shape[0], 1024, 32, 32)
            feat_ref = feat_ref.reshape(feat_ref.shape[0], 1024, 32, 32)

        # 2. 计算残差
        residual = feat_test - feat_ref  # [B, 1024, 32, 32]

        # 3. 分类
        logits = model(residual)  # [B, 2]

        # 4. 计算损失
        loss = criterion(logits, labels)

        # 5. 反向传播（只更新分类头）
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        _, predicted = torch.max(logits, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (batch_idx + 1) % 10 == 0:
            print(f"  Batch [{batch_idx+1}/{len(dataloader)}], "
                  f"Loss: {loss.item():.4f}, "
                  f"Acc: {100. * correct / total:.2f}%")

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def validate(model, feature_extractor, dataloader, criterion, device):
    """验证"""
    feature_extractor.eval()
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for test_img, ref_img, labels in dataloader:
            test_img = test_img.to(device)
            ref_img = ref_img.to(device)
            labels = labels.to(device)

            # 特征提取
            feat_test = feature_extractor(test_img)  # [B, 1024, 1024]
            feat_ref = feature_extractor(ref_img)      # [B, 1024, 1024]
            # Reshape: [B, 1024, 1024] -> [B, 1024, 32, 32]
            feat_test = feat_test.reshape(feat_test.shape[0], 1024, 32, 32)
            feat_ref = feat_ref.reshape(feat_ref.shape[0], 1024, 32, 32)

            # 残差
            residual = feat_test - feat_ref

            # 分类
            logits = model(residual)

            # 损失
            loss = criterion(logits, labels)

            total_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description='缺陷分类训练')
    parser.add_argument('--data_root', type=str,
                        default='./data',
                        help='数据集根目录')
    parser.add_argument('--log_root', type=str,
                        default='./cpr_retrieval_module/log/retrieval_bank_FPC_DenseNet_features.denseblock1_256',
                        help='log目录，包含检索结果')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='batch size')
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练epoch数')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='学习率')
    parser.add_argument('--img_size', type=int, default=256,
                        help='输入图片尺寸')
    parser.add_argument('--residual_method', type=str, default='square',
                        choices=['square', 'abs', 'sub'],
                        help='残差预处理方法')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='数据加载线程数')
    parser.add_argument('--save_dir', type=str,
                        default='./checkpoints',
                        help='保存目录')
    parser.add_argument('--weights_path', type=str,
                        default='./resnet50_a1_0-14fe96d1.pth',
                        help='ResNet50预训练权重路径')
    args = parser.parse_args()

    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 1. 创建数据集
    print("\n" + "=" * 60)
    print("加载数据集")
    print("=" * 60)

    train_dataset = DefectDataset(
        data_root=args.data_root,
        log_root=args.log_root,
        split='train',
        transform=get_transform(is_train=True, img_size=args.img_size)
    )

    val_dataset = DefectDataset(
        data_root=args.data_root,
        log_root=args.log_root,
        split='test',
        transform=get_transform(is_train=False, img_size=args.img_size)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print(f"训练集: {len(train_dataset)} 样本")
    print(f"验证集: {len(val_dataset)} 样本")

    # 2. 创建模型
    print("\n" + "=" * 60)
    print("创建模型")
    print("=" * 60)

    # 特征提取器（冻结，使用PatchCore风格）
    feature_extractor = PatchCoreFeatureExtractor(
        backbone_name='resnet50',
        layers_to_extract=['layer2', 'layer3'],
        patch_size=3,
        patch_stride=1,
        target_embed_dim=1024,
        ref_patch_shape=[32, 32],
        device=device,
        weights_path=args.weights_path
    )
    print("特征提取器已冻结（PatchCore风格）")

    # 分类头
    classifier = SwinClassifier(
        img_size=(32, 32),
        patch_size=1,
        in_chans=1024,
        num_classes=2,
        embed_dim=1024,
        depths=[4],
        num_heads=[32],
        window_size=8,
        mlp_ratio=4., #
        qkv_bias=True, #
        drop_rate=0.0, #
        drop_path_rate=0.1, #
        residual_method=args.residual_method,
        image_cls=True,
        image_cls_mode='pooling'
    ).to(device)

    print(f"分类头: residual_method={args.residual_method}")

    # 3. 优化器和损失函数
    optimizer = optim.Adam(classifier.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    # 4. 训练
    print("\n" + "=" * 60)
    print("开始训练")
    print("=" * 60)

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        print(f"\nEpoch [{epoch+1}/{args.epochs}]")
        print("-" * 60)

        # 训练
        train_loss, train_acc = train_one_epoch(
            classifier, feature_extractor, train_loader,
            criterion, optimizer, device
        )

        # 验证
        val_loss, val_acc = validate(
            classifier, feature_extractor, val_loader,
            criterion, device
        )

        print(f"\n训练 - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"验证 - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_path = os.path.join(args.save_dir, 'best_classifier.pth')
            torch.save(classifier.state_dict(), save_path)
            print(f"保存最佳模型到 {save_path} (Acc: {val_acc:.2f}%)")

        # 每25轮保存一次checkpoint
        if (epoch + 1) % 25 == 0:
            checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save(classifier.state_dict(), checkpoint_path)
            print(f"保存checkpoint到 {checkpoint_path}")

    print("\n" + "=" * 60)
    print(f"训练完成! 最佳验证准确率: {best_val_acc:.2f}%")
    print("=" * 60)


if __name__ == '__main__':
    main()
