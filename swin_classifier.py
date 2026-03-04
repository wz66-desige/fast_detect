         # 文件名: model/swin_classifier.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import trunc_normal_


# --------------------
# 处理残差特征
# --------------------
def prepocess_residual(x, residual_method='square'):
    """
    对输入的残差特征进行预处理
    """
    if residual_method == 'square':
        return x ** 2
    elif residual_method == 'abs':
        return torch.abs(x)
    elif residual_method == 'sub':
        return x  # (保持原样)
    elif residual_method == 'concat_abs_square':
        x = torch.cat((torch.abs(x), x ** 2), dim=1)
        N, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(N * H * W, 1, C)
        x = torch.nn.functional.adaptive_avg_pool1d(x, C // 2).reshape(N, H, W, C // 2).permute(0, 3, 1, 2)
        return x

# --------------------
#  Swin Transformer
# --------------------
class SwinClassifier(timm.models.swin_transformer.SwinTransformer):
    """
    Swin Transformer 模型 。
    输入: 2D 残差特征图 [B, C, H, W] (e.g., [B, 1024, 32, 32])
    输出:
        - patch_logits: [B, 2, H, W] (像素/patch 级分类)
        - img_logits: [B, 2] (图像级分类) or None
    """

    def __init__(self, stride=8, residual_method='square', image_cls=False, image_cls_mode='pooling',
                 **kwargs):
        super(SwinClassifier, self).__init__(**kwargs)

        self.stride = stride
        self.patch_size = kwargs['patch_size']
        self.img_size = kwargs['img_size']
        self.residual_method = residual_method
        self.image_cls = image_cls
        self.image_cls_mode = image_cls_mode
        self.image_head = None  # 默认为 None

        # (你的 image_cls 逻辑)
        if self.image_cls:
            if self.image_cls_mode == 'flatten':
                self.image_head = nn.Sequential(
                    nn.Linear(self.num_features * self.img_size[0] * self.img_size[1], 256),
                    nn.Dropout(0.2),
                    nn.Linear(256, kwargs['num_classes'])
                )
            elif self.image_cls_mode == 'pooling':
                self.image_head = nn.Sequential(
                    nn.AdaptiveAvgPool2d(1),
                    nn.Dropout(0.2),
                    nn.Conv2d(self.num_features, kwargs['num_classes'], kernel_size=1, stride=1, padding=0)
                )

        print(
            f'SwinClassifier: residual={self.residual_method}, image_cls={self.image_cls} (mode={self.image_cls_mode})')

        # (你的权重初始化)
        # 注释掉：timm版本兼容性问题
        # if hasattr(self, 'head'):
        #     trunc_normal_(self.head.weight, std=2e-5)

    def forward_features(self, x, mask_ratio=None):
        # ( Swin.forward_features 逻辑, )
        x = self.patch_embed(x)
        if hasattr(self, 'absolute_pos_embed') and self.absolute_pos_embed is not None:
            x = x + self.absolute_pos_embed
        if hasattr(self, 'pos_drop'):
            x = self.pos_drop(x)
        x = self.layers(x)
        x = self.norm(x)  # B L C
        return x

    def forward(self, x):
        b, c, h, w = x.shape

        # 1. 预处理残差 (e.g., 平方)
        x = prepocess_residual(x, self.residual_method)

        # 2. 提取特征
        # x: [B, 1024, 32, 32] -> [B, H, W, C] 或 [B, L, C]
        x_features = self.forward_features(x)

        # 3. 计算 Patch Logits
        # x_features: [B, H, W, C] 或 [B, L, C] -> [B, 2]


        #若需要分割的输出
        # seg_logits = self.forward_head(x)

        # 分类头输出，[batch_size,2]
        # 兼容不同版本的timm返回格式
        if x_features.dim() == 4:  # [B, H, W, C]
            img_logits = self.image_head(x_features.permute(0, 3, 1, 2)).flatten(start_dim=1)
        else:  # [B, L, C]
            img_logits = self.image_head(x_features.permute(0, 2, 1).reshape(b, -1, h, w)).flatten(start_dim=1)

        return  img_logits