# 文件名: robust_feature_extractor.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math
import numpy as np
import os


# -------------------------------------------------
# 辅助类 PatchMaker (PatchCore )
# -------------------------------------------------
class PatchMaker(nn.Module):
    def __init__(self, patchsize, stride=1):
        super().__init__()
        self.patchsize = patchsize
        self.stride = stride
        self.padding = int((patchsize - 1) / 2)

        # 3x3卷积，表示每个patch块是3x3的大小
        self.unfolder = nn.Unfold(
            kernel_size=patchsize,
            stride=stride,
            padding=self.padding,
            dilation=1  # dilation（膨胀）是指卷积核元素之间的间距
        )

    def forward(self, features, return_spatial_info=False):
        """
        x: [B, C, H, W]
        返回:
            patches: [B, N_patches, C, K, K]
            patch_shapes: (H, W)
        """
        B, C, H, W = features.shape

        # feature=(8,256,64,64), unfolded_features=(8，2304，4096)
        unfolded_features = self.unfolder(features)

        # 2. 计算 patch 数量
        H_patches = (H + 2 * self.padding - (self.patchsize - 1) - 1) // self.stride + 1
        W_patches = (W + 2 * self.padding - (self.patchsize - 1) - 1) // self.stride + 1
        N_patches = H_patches * W_patches
        patch_shapes = (H_patches, W_patches)

        # 3. Reshape 和 Permute
        unfolded_features = unfolded_features.reshape(
            B, C, self.patchsize, self.patchsize, N_patches
        )
        # （8，4096，256，3，3）
        patches = unfolded_features.permute(0, 4, 1, 2, 3)

        if return_spatial_info:
            return patches, patch_shapes
        return patches


# -----------------------------------------------------------------------------------------------------------------------------------
# 辅助类 2: Preprocessing，
#           将不同层（8192，512，3，3）和（8192，1024，3，3），8192是batch x W x H，如8x32x32
#          （512，3，3）是从特征上滑窗取下的patch，512维，3x3大小。展平后（8192，4608）再用自适应平均池化统一到（8192，1024）。最后拼接起来（8192，layer层数，1024）
#           后续可以把MeanMapper换成线性层，或其他的方法。
# -------------------------------------------------------------------------------------------------------------------------------------
class MeanMapper(torch.nn.Module):
    def __init__(self, preprocessing_dim):
        super(MeanMapper, self).__init__()
        self.preprocessing_dim = preprocessing_dim

    def forward(self, features):
        features = features.reshape(len(features), 1, -1)
        return F.adaptive_avg_pool1d(features, self.preprocessing_dim).squeeze(1)


class Preprocessing(torch.nn.Module):
    def __init__(self, input_dims, output_dim):
        super(Preprocessing, self).__init__()
        self.input_dims = input_dims
        self.output_dim = output_dim  # 1024
        self.preprocessing_modules = torch.nn.ModuleList()  # ModuleList 能像 Python 的列表一样存放nn.Moduled的子模块

        # 创建3个module，都是MeanMapper(1024)，然后都加入到模块列表preprocessing_modules中
        for input_dim in input_dims:
            module = MeanMapper(output_dim)  # 一个简单模块，将输入特征平均或线性映射到 output_dim，
            self.preprocessing_modules.append(module)  # 把这个 MeanMapper 添加到 preprocessing_modules 列表。

    def forward(self, features):
        _features = []
        # features 是一个列表, e.g., [(8192, 256, 3, 3), (8192, 512, 3, 3), ...]
        for module, feature in zip(self.preprocessing_modules, features):
            _features.append(module(feature))  # e.g., MeanMapper((8192, 256, 3, 3)) -> (8192, 1024)

        # torch.stack(_list, dim=1) 会得到形状 [B*N, Num_Layers, D_target]
        return torch.stack(_features, dim=1)


# -----------------------------------------------------------------------------------------
# 辅助类 3: Aggregator，将辅助类2处理过后得到（8192，layer层数，1024）再使用平均池化得到（8192，1024）
# ----------------------------------------------------------------------------------------
class Aggregator(torch.nn.Module):
    def __init__(self, target_dim):
        super(Aggregator, self).__init__()
        self.target_dim = target_dim

    def forward(self, features):
        """Returns reshaped and average pooled features."""
        # batchsize x number_of_layers x input_dim -> batchsize x target_dim
        features = features.reshape(len(features), 1, -1)  # (8192,3,1024)-->(8192,1,3072)
        features = F.adaptive_avg_pool1d(features, self.target_dim)  # 自适应平均池化，池化后为（8192，1，1024）
        return features.reshape(len(features), -1)  # (8192, 1024)


# -------------------------------------------------
#  PatchCore 特征提取器
# -------------------------------------------------
class PatchCoreFeatureExtractor(nn.Module):
    """
     PatchCore 特征提取器。

    它执行以下操作:
    1. 使用 'timm' 加载【可调整的】骨干网络 (backbone)。
    2. 从【可调整的】多层 (layers) 中提取特征图。
    3. (PatchCore 风格) 将每一层都 patchify (切块)。
    4. (PatchCore 风格) 通过复杂的插值，将所有 patch 列表统一到【相同的 patch 数量】。
    5. (PatchCore 风格) 将多层的 patch 特征聚合 (Aggregrate, e.g., mean)。
    """

    def __init__(self,
                 backbone_name='resnet18',
                 layers_to_extract=['layer2', 'layer3'],
                 patch_size=3,
                 patch_stride=1,
                 target_embed_dim=1024,
                 ref_patch_shape=[32, 32],  # (新) 你要求的 ref_size
                 device='cuda',
                 weights_path=None):  # (新) 用于本地权重

        super().__init__()
        self.device = torch.device(device)
        self.backbone_name = backbone_name
        self.layers_to_extract = layers_to_extract
        self.target_embed_dim = target_embed_dim
        self.ref_patch_shape = (ref_patch_shape[0], ref_patch_shape[1])  # (新)

        # --- 1. 加载【可调整的】骨干网络 ---
        layer_map = {'layer1': 1, 'layer2': 2, 'layer3': 3, 'layer4': 4}
        try:
            # (确保层是按顺序的, e.g., ['layer2', 'layer3'])
            layers_to_extract.sort(key=lambda x: layer_map[x])
            out_indices = [layer_map[layer] for layer in layers_to_extract]
        except KeyError as e:
            raise ValueError(f"层名 '{e.args[0]}' 不可用。请使用 'layer1' 到 'layer4'。")

        # 1a. 创建模型结构 (无权重)
        print(f"创建骨干网络: {backbone_name} (提取层: {layers_to_extract})")
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,  # 设为 False
            features_only=True,
            out_indices=out_indices,
        ).to(self.device)

        # 1b. 手动加载权重 (处理下载问题 和 'Unexpected keys' 错误)
        if weights_path is not None:
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"权重文件未找到: {weights_path}")
            print(f"正在从本地路径加载权重: {weights_path}")
            full_state_dict = torch.load(weights_path, map_location=self.device)

            # 使用 strict=False 忽略多余的键 (如 layer4, fc)
            incompatible_keys = self.backbone.load_state_dict(
                full_state_dict,
                strict=False
            )
            print(f"  > 成功加载权重。")
            if incompatible_keys.unexpected_keys:
                print(f"  > 忽略了 {len(incompatible_keys.unexpected_keys)} 个多余的键。")
        else:
            print(f"警告: 'weights_path' 未提供。骨干网络将加载预训练权重！")
            # (你也可以在这里加一个 timm.create_model(..., pretrained=True) 作为备用)

        # 冻结骨干网络
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        # --- 2. 创建 PatchMaker ---
        self.patch_maker = PatchMaker(patchsize=patch_size, stride=patch_stride).to(self.device)

        # --- 3. 创建 Preprocessing & Aggregator (使用你提供的类) ---
        self.backbone.eval()

        # self.backbone.feature_info 是一个列表, 包含了 timm 自动推断的通道信息
        # 例如: [{'num_chs': 128, ...}, {'num_chs': 256, ...}]
        self.feature_info = self.backbone.feature_info

        # (C_i * K * K) - 这是 Preprocessing 真正需要的输入维度
        projection_input_dims = [
            info['num_chs'] * (patch_size ** 2) for info in self.feature_info
        ]

        # (为每一层创建一个独立的池化)
        self.preprocessing = Preprocessing(
            projection_input_dims,
            target_embed_dim
        ).to(self.device)

        # (你提供的 Aggregator 期望的输入是 N_Layers * D_Target)
        aggregator_input_dim = len(layers_to_extract) * target_embed_dim
        self.aggregator = Aggregator(target_dim=target_embed_dim).to(self.device)

        # self.norm = nn.LayerNorm(target_embed_dim).to(self.device)

        print(f"[Extractor] 池化层 (C_i*K*K -> D_target): {projection_input_dims} -> {target_embed_dim}")
        print(f"[Extractor] 聚合器 (N_layers*D_target -> D_target): {aggregator_input_dim} -> {target_embed_dim}")
        print(f"[Extractor] 参考 Patch 尺寸 (H, W): {self.ref_patch_shape}")

    @torch.no_grad()
    def forward(self, x):
        """
        x: 输入图像张量 [B, 3, H, W] (例如 [B, 3, 256, 256])
        返回: 批量的 patch 特征向量 [B, N_patches, D_target]
        """
        self.backbone.eval()  # 确保 BN/Dropout 处于 eval 模式

        # 1. 提取多层特征
        #    (例如: [(B, 128, 64, 64), (B, 256, 32, 32)])
        features_list = self.backbone(x)

        # 2. (PatchCore 风格) Patchify
        #    (patch_list: [(B, 4096, 128, 3, 3), (B, 1024, 256, 3, 3)])
        #    (patch_shapes: [(64, 64), (32, 32)])
        patchify_results = [self.patch_maker(f, return_spatial_info=True) for f in features_list]
        patch_list = [res[0] for res in patchify_results]
        patch_shapes = [res[1] for res in patchify_results]

        # 3. (PatchCore 风格) 在 Patch 空间插值 (8行复杂逻辑)
        for i in range(len(patch_list)):
            _features = patch_list[i]
            patch_dims = patch_shapes[i]

            # (如果当前 patch 数量 (e.g., 64x64) 与参考 (e.g., 32x32) 不符)
            if patch_dims != self.ref_patch_shape:
                B, N, C, K, K = _features.shape

                # (B, N, C, K, K) -> (B, H_patch, W_patch, C, K, K)
                _features = _features.reshape(B, patch_dims[0], patch_dims[1], C, K, K)

                # (B, H, W, C, K, K) -> (B, C, K, K, H, W)
                _features = _features.permute(0, 3, 4, 5, 1, 2)
                perm_base_shape = _features.shape

                # (B, C, K, K, H, W) -> (B*C*K*K, H, W)
                _features = _features.reshape(-1, patch_dims[0], patch_dims[1])

                # (B*C*K*K, H, W) -> (B*C*K*K, H_ref, W_ref) [插值]
                _features = F.interpolate(
                    _features.unsqueeze(1),
                    size=self.ref_patch_shape,  # 使用你指定的 ref_patch_shape
                    mode="bilinear",
                    align_corners=False,
                )
                _features = _features.squeeze(1)

                # (B*C*K*K, H_ref, W_ref) -> (B, C, K, K, H_ref, W_ref)
                _features = _features.reshape(
                    *perm_base_shape[:-2], self.ref_patch_shape[0], self.ref_patch_shape[1]
                )

                # (B, C, K, K, H_ref, W_ref) -> (B, H_ref, W_ref, C, K, K)
                _features = _features.permute(0, 4, 5, 1, 2, 3)

                # (B, H_ref, W_ref, C, K, K) -> (B, N_ref, C, K, K)
                _features = _features.reshape(B, -1, C, K, K)
                patch_list[i] = _features

        # (现在 patch_list 中所有的元素都是 [B, N_ref：eg.32x32, C_i, K, K])
        # (例如: [(B, 1024, 128, 3, 3), (B, 1024, 256, 3, 3)])

        # 4. (PatchCore 风格) 压平 Batch 和 N_patch 维度
        # (例如: [(8192, 128, 3, 3), (8192, 256, 3, 3)])
        # (假设 B=8, N_ref=1024)
        B_N = patch_list[0].shape[0] * patch_list[0].shape[1]
        features = [x.reshape(B_N, *x.shape[-3:]) for x in patch_list]

        #
        # features: [8192, layer层数, 1024]
        features = self.preprocessing(features)

        #  聚合 (Aggregator)
        # features: [8192, 1024]
        features = self.aggregator(features)

        # normalized_features = self.norm(features)
        normalized_features = features  # (不标准化直接使用)

        # 7. 恢复 Batch 维度
        # Final_Vectors: [B, N, D_target]
        # (例如: [B, 1024, 1024])
        batch_size = x.shape[0]
        num_patches = patch_list[0].shape[1]  # N_ref
        final_vectors = normalized_features.reshape(batch_size, num_patches, self.target_embed_dim)

        return final_vectors


# 假设你的代码保存在 robust_feature_extractor.py 中
# from robust_feature_extractor import PatchCoreFeatureExtractor

def run_extraction_flow():
    # 1. 硬件配置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 2. 实例化你定义好的类
    # 使用 resnet18，提取 layer2 和 layer3
    extractor = PatchCoreFeatureExtractor(
        backbone_name='resnet50',
        layers_to_extract=['layer2', 'layer3'],
        patch_size=3,
        patch_stride=1,
        target_embed_dim=1024,
        ref_patch_shape=[32, 32],  # 这是你要求的 ref_size
        device=device,
        weights_path=None  # 调试模式不加载外部权重
    )
    extractor.eval()

    # 3. 准备输入：假设 BatchSize=2, 尺寸 256x256
    B, C, H, W = 2, 3, 256, 256
    dummy_input = torch.randn(B, C, H, W).to(device)

    print(f"--- [Step 0] 输入图像尺寸: {dummy_input.shape} ---")

    # 4. 运行 forward 并观察
    with torch.no_grad():
        # A. 观察 Backbone 的输出 (对应你代码里的 Step 1)
        features_list = extractor.backbone(dummy_input)
        print(f"\n--- [Step 1] Backbone 提取出的多层特征图 ---")
        for i, f in enumerate(features_list):
            print(f"   层 {i + 1} 特征图形状: {f.shape}")

        # B. 观察 Patchify 的结果 (对应你代码里的 Step 2)
        patchify_results = [extractor.patch_maker(f, return_spatial_info=True) for f in features_list]
        print(f"\n--- [Step 2] Patchify 后的 Patch 列表 (B, N, C, K, K) ---")
        for i, res in enumerate(patchify_results):
            p, shape = res
            print(f"   层 {i + 1} Patch 形状: {p.shape}, 空间网格形状: {shape}")

        # C. 运行完整的 forward 获取最终聚合结果
        # 这将自动执行你代码中的：插值对齐 -> 通道映射 (MeanMapper) -> 聚合 (Aggregator)
        final_vectors = extractor(dummy_input)

        print(f"\n--- [Step 3] 最终拼接后的特征结果 ---")
        print(f"   最终输出形状 [B, N_patches, D_target]: {final_vectors.shape}")

        # 验证逻辑
        expected_n = 32 * 32
        print(f"   验证: 每个样本拥有 {final_vectors.shape[1]} 个 Patch (预期: {expected_n})")
        print(f"   验证: 每个 Patch 维度为 {final_vectors.shape[2]} (预期: 1024)")


if __name__ == "__main__":
    run_extraction_flow()