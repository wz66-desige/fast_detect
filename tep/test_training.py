"""
测试训练流程
"""
import sys
sys.path.insert(0, '/home/hanxi/Desktop/model_20260202')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from feature_extractor import get_feature_extractor
from swin_classifier import SwinClassifier
from train import DefectDataset, get_transform

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'使用设备: {device}')

# 数据集
print('加载数据集...')
train_dataset = DefectDataset(
    data_root='/home/hanxi/Desktop/model_20260202/data',
    log_root='/home/hanxi/Desktop/model_20260202/log/retrieval_bank_FPC_DenseNet_features.denseblock1_256',
    split='train',
    transform=get_transform(is_train=True, img_size=224)
)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=0)

# 模型
print('创建特征提取器...')
feature_extractor = get_feature_extractor(
    backbone='resnet50',
    layers=['layer2', 'layer3'],
    device=device,
    output_size=(32, 32)
)

# 冻结特征提取器
for param in feature_extractor.parameters():
    param.requires_grad = False

print('创建分类头...')
classifier = SwinClassifier(
    img_size=(32, 32),
    patch_size=2,
    in_chans=1024,
    num_classes=2,
    embed_dim=96,
    depths=[2, 2, 6, 2],
    num_heads=[3, 6, 12, 24],
    window_size=4,
    mlp_ratio=4.,
    qkv_bias=True,
    drop_rate=0.0,
    drop_path_rate=0.1,
    residual_method='square',
    image_cls=True,
    image_cls_mode='pooling'
).to(device)

optimizer = optim.Adam(classifier.parameters(), lr=1e-4)
criterion = nn.CrossEntropyLoss()

# 测试一个batch
print('\n测试训练流程...')
test_img, ref_img, labels = next(iter(train_loader))
test_img = test_img.to(device)
ref_img = ref_img.to(device)
labels = labels.to(device)

print(f'测试图片: {test_img.shape}')
print(f'参考图片: {ref_img.shape}')
print(f'Labels: {labels}')

# 特征提取
print('提取特征...')
with torch.no_grad():
    feat_test = feature_extractor(test_img)
    feat_ref = feature_extractor(ref_img)

print(f'测试图片特征: {feat_test.shape}')
print(f'参考图片特征: {feat_ref.shape}')

# 残差
residual = feat_test - feat_ref
print(f'残差特征: {residual.shape}')

# 分类
logits = classifier(residual)
print(f'Logits: {logits.shape}')

# 损失
loss = criterion(logits, labels)
print(f'Loss: {loss.item():.4f}')

# 反向传播
optimizer.zero_grad()
loss.backward()
optimizer.step()

print('训练测试通过!')
