import inspect
import os
import random
from functools import partial
from typing import List, Any, Union, Dict, Optional
from timm.models import densenet
from torch.utils.hooks import RemovableHandle
from torchvision.models import efficientnet, resnet
from sklearn.cluster import KMeans
import numpy as np
import torch
import sys
import torch.nn as nn
import shutil



COLORS = np.array([0, 0, 0, 0.000, 0.447, 0.741, 0.850, 0.325, 0.098, 0.929, 0.694, 0.125, 0.494, 0.184, 0.556, 0.466, 0.674, 0.188, 0.301, 0.745, 0.933, 0.635, 0.078, 0.184, 0.300, 0.300, 0.300, 0.600, 0.600, 0.600, 1.000, 0.000, 0.000, 1.000, 0.500, 0.000, 0.749, 0.749, 0.000, 0.000, 1.000, 0.000, 0.000, 0.000, 1.000, 0.667, 0.000, 1.000, 0.333, 0.333, 0.000, 0.333, 0.667, 0.000, 0.333, 1.000, 0.000, 0.667, 0.333, 0.000, 0.667, 0.667, 0.000, 0.667, 1.000, 0.000, 1.000, 0.333, 0.000, 1.000, 0.667, 0.000, 1.000, 1.000, 0.000, 0.000, 0.333, 0.500, 0.000, 0.667, 0.500, 0.000, 1.000, 0.500, 0.333, 0.000, 0.500, 0.333, 0.333, 0.500, 0.333, 0.667, 0.500, 0.333, 1.000, 0.500, 0.667, 0.000, 0.500, 0.667, 0.333, 0.500, 0.667, 0.667, 0.500, 0.667, 1.000, 0.500, 1.000, 0.000, 0.500, 1.000, 0.333, 0.500, 1.000, 0.667, 0.500, 1.000, 1.000, 0.500, 0.000, 0.333, 1.000, 0.000, 0.667, 1.000, 0.000, 1.000, 1.000, 0.333, 0.000, 1.000, 0.333, 0.333, 1.000, 0.333, 0.667, 1.000, 0.333, 1.000, 1.000, 0.667, 0.000, 1.000, 0.667, 0.333, 1.000, 0.667, 0.667, 1.000, 0.667, 1.000, 1.000, 1.000, 0.000, 1.000, 1.000, 0.333, 1.000, 1.000, 0.667, 1.000, 0.333, 0.000, 0.000, 0.500, 0.000, 0.000, 0.667, 0.000, 0.000, 0.833, 0.000, 0.000, 1.000, 0.000, 0.000, 0.000, 0.167, 0.000, 0.000, 0.333, 0.000, 0.000, 0.500, 0.000, 0.000, 0.667, 0.000, 0.000, 0.833, 0.000, 0.000, 1.000, 0.000, 0.000, 0.000, 0.167, 0.000, 0.000, 0.333, 0.000, 0.000, 0.500, 0.000, 0.000, 0.667, 0.000, 0.000, 0.833, 0.000, 0.000, 1.000, 0.000, 0.000, 0.000, 0.143, 0.143, 0.143, 0.286, 0.286, 0.286, 0.429, 0.429, 0.429, 0.571, 0.571, 0.571, 0.714, 0.714, 0.714, 0.857, 0.857, 0.857, 0.000, 0.447, 0.741, 0.314, 0.717, 0.741, 0.50, 0.5, 0]).astype(np.float32).reshape(-1, 3)

def fix_seeds(seed, with_torch=True, with_cuda=True):
    random.seed(seed)
    np.random.seed(seed)
    if with_torch:
       torch.manual_seed(seed)
    if with_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic =False
        torch.backends.cudnn.benchmark = False
    return lambda worker_id: fix_seeds(worker_id + seed)

def save_dependencies_files(root_path):
    abs_cwd = os.path.abspath(os.getcwd())
    # 获取当前加载的所有模块
    modules = list(sys.modules.values())
    # 获取所有依赖的文件的路径
    dependency_files = []
    for module in modules:
        try:
            file_path = os.path.abspath(inspect.getfile(module))
            if os.path.isfile(file_path) and os.path.commonpath([abs_cwd, file_path]) == abs_cwd:
                dependency_files.append(file_path)
        except TypeError:
            # 忽略无法获取文件路径的模块
            continue
    dependency_files = list(set(dependency_files))
    for file_path in dependency_files:
        save_path = os.path.join(root_path, os.path.relpath(file_path, abs_cwd))
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if os.path.exists(save_path):
            os.remove(save_path)
        shutil.copy(file_path, save_path)
    return dependency_files


class BaseModel(nn.Module):
    def __init__(self, layers: List[str] = None, backbone_name: str = None, input_size: int = 320, frozen: bool = True):
        super().__init__()
        self.frozen = frozen
        self.layers = layers
        self.backbone_name = backbone_name
        # from torchvision.models.feature_extraction import create_feature_extractor
        self.feature_extractor = FeatureExtractor(self.load_backbone(), self.layers).prune(input_size)
        self.shapes = list(self.feature_extractor.shapes.values())
        if self.frozen:
            self.requires_grad_(False).eval()
            self.forward = torch.no_grad()(self.forward)

    def train(self, mode: bool = True):
        if not self.frozen: return super().train(mode)
        if not isinstance(mode, bool):
            raise ValueError("training mode is expected to be boolean")
        self.training = mode
        for module in self.children():
            module.eval()  # frozen batchnorm, dropout
        return self

    def forward(self, x) -> List[torch.Tensor]:
        return list(self.feature_extractor(x).values())

    def load_backbone(self):
        raise NotImplementedError("load backbone must be implemented")


class DenseNet(BaseModel):
    def __init__(self, layers: List[str] = ['features.denseblock1', 'features.denseblock2'],
                 backbone_name: str = 'densenet201', **kwargs):
        super().__init__(layers, backbone_name, **kwargs)

    def load_backbone(self) -> densenet.DenseNet:
        return getattr(densenet, self.backbone_name)(pretrained=True)


class EfficientNet(BaseModel):
    def __init__(self, layers: List[str] = ['features.2', 'features.3'], backbone_name: str = 'efficientnet_b0',
                 **kwargs):
        super().__init__(layers, backbone_name, **kwargs)

    def load_backbone(self) -> efficientnet.EfficientNet:
        return getattr(efficientnet, self.backbone_name)(pretrained=True)


class ResNet(BaseModel):
    def __init__(self, layers: List[str] = ['layer1', 'layer2'], backbone_name: str = 'resnet18', **kwargs):
        super().__init__(layers, backbone_name, **kwargs)

    def load_backbone(self) -> resnet.ResNet:
        return getattr(resnet, self.backbone_name)(pretrained=True)


'''> https://github.com/amazon-science/patchcore-inspection/blob/fcaa92f124fb1ad74a7acf56726decd4b27cbcad/src/patchcore/common.py#L277'''
class LastLayerToExtractReachedException(Exception):
    pass


class ForwardHook:
    def __init__(self, stop: bool = False):
        self._feature = None
        self.stop = stop

    def __call__(self, module, input, output):
        self._feature = output
        if self.stop: raise LastLayerToExtractReachedException()

    @property
    def feature(self):
        try:
            return self._feature
        finally:
            self._feature = None


class FeatureExtractor(nn.Module):
    def __init__(self, backbone: nn.Module, layers: Union[List[str], Dict[str, str]]) -> None:
        super().__init__()
        self.shapes: Dict[str, torch.Size] = None
        self.backbone = backbone
        self.forward_hooks: List[ForwardHook] = []
        self.hook_handles: List[RemovableHandle] = []
        self.layers = isinstance(layers, dict) and layers or dict(zip(layers, layers))  # ordered dict
        for idx, layer in enumerate(layers):
            forward_hook = ForwardHook(idx == len(layers) - 1)  # last layer
            network_layer = backbone
            while "." in layer:
                extract_block, layer = layer.split(".", 1)
                network_layer = network_layer.__dict__["_modules"][extract_block]
            network_layer = network_layer.__dict__["_modules"][layer]
            self.hook_handles.append(network_layer.register_forward_hook(forward_hook))
            self.forward_hooks.append(forward_hook)

    def prune(self, input_size):
        example_inputs = [torch.randn(2, 3, input_size, input_size).to(next(self.backbone.parameters()).device)]
        forward_record = dict()

        def forward_hook(name, *args):
            forward_record[name] = 1
            while "." in name:
                name = name.rsplit('.', 1)[0]
                forward_record[name] = 1

        hook_handles = [[m.register_forward_hook(partial(forward_hook, name)), forward_record.__setitem__(name, 0)][0]
                        for name, m in self.backbone.named_modules()]
        with torch.no_grad():
            self.shapes = {k: v.shape for k, v in self(*example_inputs).items()}
        [hook_handle.remove() for hook_handle in hook_handles]
        for name, v in forward_record.items():
            if v >= 1 or name == '': continue
            cur_module = self.backbone
            while "." in name:
                p_name, name = name.split('.', 1)
                if not hasattr(cur_module, p_name): break
                cur_module = getattr(cur_module, p_name)
            else:
                delattr(cur_module, name)
        return self

    def forward(self, *x):
        try:
            self.backbone(*x)
        finally:
            return dict(zip(self.layers.values(), map(lambda hook: hook.feature, self.forward_hooks)))



def entropy_pytorch(pk, qk, dim=0):
    return (pk * torch.log(pk / qk)).sum(dim)


class Codebook(nn.Module):  # 创建一个词袋，存放n的聚类中心
    def __init__(self, n_clusters, in_channels) -> None:
        super().__init__()
        self.cluster_centers = nn.Parameter(torch.zeros(1, n_clusters, in_channels, 1, 1),
                                            requires_grad=False)  # 创建全0的张量， 自动扩展维度，让不同维度的张量进行数学运算

    def initialize_weights(self, kmeans: KMeans):
        self.cluster_centers.data = torch.from_numpy(kmeans.cluster_centers_).float()[
            None, :, :, None, None]  # 使用k-means算法来初始化码本， 从训练好的k-means模型种获取聚类中心

    def forward(self, x):
        return torch.square((x[:, None] - self.cluster_centers)).sum(2).argmin(1,
                                                                               keepdim=True)  # b x 1 x h x w 每个特征向量到所有聚类中心的距离，然后计算所有的距离平方，最后找到哪个最近的聚类中心


class BlockWiseHistogramEncoder(nn.Module):  # 分块直方图编码器
    def __init__(self, S: int, input_size: int, n_clusters: int) -> None:
        super().__init__()
        self.n_clusters = n_clusters  # 12
        block_size = (input_size + S - 1) // S  # 16.8 -- > 16
        padding_size = block_size * S - input_size  # padding == 0
        self.unfold = nn.Unfold(kernel_size=(block_size, block_size), stride=block_size, padding=padding_size)  # 将5*5的区

    def forward(self, x):
        x = self.unfold(x.float() + 1).long()  # b x S^2 x n, padding的id为0  预留为填充区域设置为0
        x = nn.functional.one_hot(x, self.n_clusters + 1).float().mean(1)  # 每一个块中， 类别的出现频率
        return x  # 最后输出的是一张图片的25个块， 总共13个类别， 每一个块中每一个类别出现的频率


class GlobalRetrievalBranch(nn.Module):  # 分块直方图编码器
    def __init__(self, bank_size, input_size, in_channels, n_clusters, S, d_method='kl',
                 l_ratio=4 / 5) -> None:  # 这里的是bank_size是Batch_size：32， input_size是图片第一层的张量的shape：80  用kl散度计算每一个块的得分
        super().__init__()
        self.l_ratio = l_ratio
        self.d_method = d_method
        self.codebook = Codebook(n_clusters, in_channels)
        self.block_wise_histogram_encoder = BlockWiseHistogramEncoder(S, input_size, n_clusters)
        self.refs = nn.Parameter(torch.zeros(bank_size, S ** 2, n_clusters), requires_grad=False)  # 先创建一个相同shape的全0张量
        self.register_buffer('_bank', torch.tensor(False))  # 保存为记忆库

    def initialize_weights(self, kmeans: KMeans):
        self.codebook.initialize_weights(kmeans)
        return self

    @torch.no_grad()
    def forward(self, x, return_code=False):
        code = self.codebook(x)
        x = self.block_wise_histogram_encoder(code)
        if return_code:
            return x, code
        return x

    def set_bank(self, refs):
        self.refs.data = refs
        self._bank = torch.tensor(True, device=refs.device)

    def retrieval(self, query):
        assert self._bank, f'GlobalRetrievalBranch must set bank before retrieval.'
        if self.d_method == 'kl':  # 计算查询向量和参考向量之间的距离和
            idx = torch.argsort(torch.sort(entropy_pytorch(
                query + 1e-8, self.refs + 1e-8, -1
            ), -1)[0][:, :int(query.shape[1] * self.l_ratio)].sum(-1))  # 计算kl散度分支，返回最近的索引
        else:
            idx = torch.argsort(torch.sort(torch.norm(
                query - self.refs, dim=-1
            ), -1)[0][:, :int(query.shape[1] * self.l_ratio)].sum(-1))  # 计算欧式距离分支，返回最近的索引
        return idx


def get_grb(train_features) -> GlobalRetrievalBranch:
    """
    Get the global retrieval branch.

    Args:
        train_features (torch.Tensor): The train features of shape (B, C, H, W),
            where B is the batch size, C is the number of channels, H is the height, and W is the width.

    Returns:
        GlobalRetrievalBranch
    """
    kmeans_f_num = 50000
    S = 5
    n_clusters = 12
    random_state = np.random.RandomState(66)
    kmeans = KMeans(n_clusters, n_init=10, random_state=random_state)
    B, C, H, W = train_features.shape
    kmeans.fit(train_features.permute(0, 2, 3, 1).cpu().numpy().reshape(-1, C)[
                   random_state.permutation(B * H * W)[:kmeans_f_num]])
    grb = GlobalRetrievalBranch(B, H, C, n_clusters, S).initialize_weights(kmeans).to('cuda')
    grb.set_bank(torch.cat([grb(train_features[i:i + 1]) for i in range(B)]))  # 拼接所有的维度进行，构建参考库
    return grb


MODEL_INFOS = {
    'DenseNet': {'layers': ['features.denseblock1', 'features.denseblock2'], 'cls': DenseNet, 'scales': [4, 8]},
    'EfficientNet': {'layers': ['features.2', 'features.3'], 'cls': EfficientNet, 'scales': [4, 8]},
    'ResNet': {'layers': ['layer1', 'layer2'], 'cls': ResNet, 'scales': [4, 8]},
}