"""
基于Bank的CPR检索
保留原检索方法（DenseNet + K-means + 直方图），适配最新数据集结构：
data_root / [train|test] / ROI / [bank|good|ng] / img
"""
import os
import sys
import json
import argparse
from glob import glob
from pprint import pformat
from itertools import chain

# 请确保这个路径下有 DATASETS.py 和 Autils.py
sys.path.append('./cpr部分')

import cv2 as cv
import numpy as np
import torch
from tqdm import tqdm
from loguru import logger

from DATASETS import DATASET_INFOS, read_image, test_transform
from Autils import (
    MODEL_INFOS, BaseModel, get_grb,
    fix_seeds, COLORS
)


@torch.no_grad()
def gen_retrieval_with_bank(
    save_path,
    data_root,
    dataset_name,
    model_name,
    layer,
    resize,
    knn,
    vis
):
    """
    使用bank作为检索库进行CPR检索
    每个ROI的处理流程:
    1. 自动判断ROI属于train还是test
    2. 从 .../ROI/bank/img/ 提取特征，建立检索库
    3. 为该ROI下的 good 和 ng 图片检索Top-K相似图片
    """
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    logger.info(f'基于Bank的CPR检索')
    logger.info(f'保存到: {save_path}')
    logger.info(f'参数: {dataset_name} {model_name} {layer} {resize} {knn} {vis}')

    dataset_info = DATASET_INFOS[dataset_name]
    rois = dataset_info[0]  # 所有ROI类别

    for sub_category in rois:
        # === 1. 自动寻找当前 ROI 所在的父级目录 (train 或 test) ===
        cat_train = os.path.join(data_root, 'train', sub_category)
        cat_test = os.path.join(data_root, 'test', sub_category)

        if os.path.exists(cat_train):
            category_path = cat_train
            split_name = 'train'
        elif os.path.exists(cat_test):
            category_path = cat_test
            split_name = 'test'
        else:
            logger.warning(f'跳过: {sub_category} 不存在于 train 或 test 目录中')
            continue

        # 新的 bank 路径结构: data/train/ROI/bank/img
        bank_dir = os.path.join(category_path, 'bank', 'img')
        if not os.path.exists(bank_dir):
            logger.warning(f'跳过: {sub_category} 的bank目录不存在 -> {bank_dir}')
            continue

        fix_seeds(66)
        # 加载模型
        model: BaseModel = MODEL_INFOS[model_name]['cls']([layer], input_size=resize).to(device)
        model.eval()

        logger.info(f'处理ROI: {sub_category} (位于 {split_name} 集)')

        cur_target_save_path = os.path.join(save_path, sub_category)
        os.makedirs(cur_target_save_path, exist_ok=True)

        # ========== 步骤1: 从bank建立检索库 ==========
        # 支持多种常见图片后缀
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp')
        bank_image_fns = sorted([f for f in glob(os.path.join(bank_dir, '*.*')) if f.lower().endswith(valid_exts)])

        if len(bank_image_fns) == 0:
            logger.warning(f'{sub_category} 的bank为空')
            continue

        logger.info(f'  Bank图片数: {len(bank_image_fns)}')

        valid_bank_features = []
        bank_ks = []  # bank图片的相对路径
        bank_images = {} if vis else None

        for fn in tqdm(bank_image_fns, desc='  提取bank特征', leave=False):
            k = os.path.relpath(fn, category_path)

            # 读取图片
            image = read_image(fn, (resize, resize))
            if image is None:
                logger.error(f"无法读取Bank图片: {fn}")
                continue

            image_t = test_transform(image)
            feature = model(image_t[None].to(device))[0]

            valid_bank_features.append(feature.detach())
            bank_ks.append(k)

            if vis:
                bank_images[k] = image

        if len(valid_bank_features) == 0:
            logger.error(f"{sub_category} 有效特征提取结果为空，跳过")
            continue

        # 动态拼接特征，避免预分配全0张量带来的Bug
        bank_features = torch.cat(valid_bank_features, dim=0)

        # 使用bank特征创建GRB检索器
        grb = get_grb(bank_features)

        # 计算bank的直方图（用于后续检索）
        bank_histograms = []
        bank_codes = {}

        for i in range(len(bank_ks)):
            histogram, code = grb(bank_features[i:i + 1], return_code=True)
            bank_histograms.append(histogram)
            if vis:
                bank_codes[bank_ks[i]] = code

        # ========== 步骤2: 为good和ng图片检索 ==========
        retrieval_result = {}

        # 遍历该ROI下的 good 和 ng 文件夹
        for category in ['good', 'ng']:
            img_dir = os.path.join(category_path, category, 'img')
            if not os.path.exists(img_dir):
                continue

            query_image_fns = sorted([f for f in glob(os.path.join(img_dir, '*.*')) if f.lower().endswith(valid_exts)])
            logger.info(f'  Query: {category} - {len(query_image_fns)} 张图片')

            for fn in tqdm(query_image_fns, desc=f'  检索 {category}', leave=False):
                k = os.path.relpath(fn, category_path)

                image = read_image(fn, (resize, resize))
                if image is None:
                    continue

                image_t = test_transform(image)
                feature = model(image_t[None].to(device))[0]

                # 使用GRB进行检索
                histogram, code = grb(feature, return_code=True)

                # 获取Top-K检索结果
                retrieval_indices = grb.retrieval(histogram)[:knn]
                retrieval_ks = [bank_ks[idx.item()] for idx in retrieval_indices]

                retrieval_result[k] = retrieval_ks

                # ========== 可视化部分 ==========
                if vis:
                    cur_save_dir = os.path.dirname(os.path.join(cur_target_save_path, k))
                    os.makedirs(cur_save_dir, exist_ok=True)
                    cur_image_name = os.path.basename(k).split('.', 1)[0]

                    # 准备拼接列表
                    vis_list = []

                    # 1. 处理查询图 (Query)
                    q_img = image.copy()
                    q_name = os.path.basename(k)
                    cv.rectangle(q_img, (0, 0), (resize, 30), (0, 0, 0), -1)
                    cv.putText(q_img, f"Q: {q_name}", (5, 20), cv.FONT_HERSHEY_SIMPLEX,
                               0.5, (255, 255, 255), 1, cv.LINE_AA)
                    vis_list.append(q_img)

                    # 2. 处理检索到的图 (Retrieved)
                    for idx, rk in enumerate(retrieval_ks[:knn]):
                        if rk in bank_images:
                            r_img = bank_images[rk].copy()
                            r_name = os.path.basename(rk)

                            cv.rectangle(r_img, (0, 0), (resize, 30), (0, 0, 0), -1)
                            cv.putText(r_img, f"Top{idx+1}: {r_name}", (5, 20), cv.FONT_HERSHEY_SIMPLEX,
                                       0.5, (255, 255, 255), 1, cv.LINE_AA)
                            vis_list.append(r_img)

                    # 3. 拼接图片
                    if vis_list:
                        image_vis = np.concatenate(vis_list, axis=1) # 横向拼接

                        # 4. 调整显示尺寸
                        target_h = 300
                        scale = target_h / resize
                        target_w = int(image_vis.shape[1] * scale)
                        image_vis = cv.resize(image_vis, (target_w, target_h))

                        # 5. 转回BGR并保存
                        image_vis = cv.cvtColor(image_vis, cv.COLOR_RGB2BGR)
                        cv.imwrite(os.path.join(cur_save_dir, f'r_{cur_image_name}.png'), image_vis)

        # 保存GRB模型和检索结果
        torch.save(grb, os.path.join(cur_target_save_path, f'grb.pth'))
        with open(os.path.join(cur_target_save_path, r'r_result.json'), 'w', encoding='utf-8') as f:
            json.dump(retrieval_result, f, ensure_ascii=False, indent=4)

        logger.info(f'  ✅ 完成! 检索结果数: {len(retrieval_result)}')

    logger.info('全部完成!')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 运行参数
    parser.add_argument("-lp", "--log-path", type=str, default=None, help="日志路径")

    # 数据参数
    parser.add_argument("--data-root", type=str,
                        default="../data",
                        help="数据集根目录")
    parser.add_argument("--dataset-name", type=str, default="FPC",
                        choices=["your_data", 'FPC', 'FPC_CLEAN', "mvtec"], help="数据集名称")
    parser.add_argument("--resize", type=int, default=256, help="图片尺寸")

    # 可视化
    parser.add_argument("--vis", default='./visual', help='保存可视化结果')
    parser.add_argument("-k", "--k-nearest", type=int, default=1, help="Top-K检索")

    # 模型参数
    parser.add_argument("-pm", "--pretrained-model", type=str, default='DenseNet',
                        choices=list(MODEL_INFOS.keys()),
                        help="预训练模型")
    parser.add_argument("--layer", type=str, default='features.denseblock1',
                        choices=list(chain(*[v['layers'] for k, v in MODEL_INFOS.items()])),
                        help=f'特征层: ' + ", ".join([f"{k}: {v['layers']}" for k, v in MODEL_INFOS.items()]))

    args = parser.parse_args()

    # 检查
    from itertools import chain
    if args.layer not in MODEL_INFOS[args.pretrained_model]['layers']:
        parser.error(f'{args.layer} 不在 {MODEL_INFOS[args.pretrained_model]["layers"]} 中')

    if args.log_path is None:
        args.log_path = f'log/retrieval_bank_{args.dataset_name}_{args.pretrained_model}_{args.layer}_{args.resize}'

    os.makedirs(args.log_path, exist_ok=True)
    logger.add(os.path.join(args.log_path, 'runtime.log'))
    logger.info('参数: \n' + pformat(vars(args)))

    assert torch.cuda.is_available(), 'CUDA不可用'

    gen_retrieval_with_bank(
        args.log_path,
        args.data_root,
        args.dataset_name,
        args.pretrained_model,
        args.layer,
        args.resize,
        args.k_nearest,
        args.vis
    )