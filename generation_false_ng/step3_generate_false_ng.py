import glob
import os
import random

import numpy as np
import torch
import math
import cv2
import imgaug.augmenters as iaa
from tqdm import tqdm


def lerp_np(x, y, w):
    fin_out = (y - x) * w + x
    return fin_out


def rand_perlin_2d_np(
    shape, res, fade=lambda t: 6 * t**5 - 15 * t**4 + 10 * t**3
):
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0 : res[0] : delta[0], 0 : res[1] : delta[1]].transpose(1, 2, 0) % 1

    angles = 2 * math.pi * np.random.rand(res[0] + 1, res[1] + 1)
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)
    tt = np.repeat(np.repeat(gradients, d[0], axis=0), d[1], axis=1)

    tile_grads = lambda slice1, slice2: cv2.resize(
        np.repeat(
            np.repeat(
                gradients[slice1[0] : slice1[1], slice2[0] : slice2[1]], d[0], axis=0
            ),
            d[1],
            axis=1,
        ),
        dsize=(shape[1], shape[0]),
    )
    dot = lambda grad, shift: (
        np.stack(
            (
                grid[: shape[0], : shape[1], 0] + shift[0],
                grid[: shape[0], : shape[1], 1] + shift[1],
            ),
            axis=-1,
        )
        * grad[: shape[0], : shape[1]]
    ).sum(axis=-1)

    n00 = dot(tile_grads([0, -1], [0, -1]), [0, 0])
    n10 = dot(tile_grads([1, None], [0, -1]), [-1, 0])
    n01 = dot(tile_grads([0, -1], [1, None]), [0, -1])
    n11 = dot(tile_grads([1, None], [1, None]), [-1, -1])
    t = fade(grid[: shape[0], : shape[1]])
    return math.sqrt(2) * lerp_np(
        lerp_np(n00, n10, t[..., 0]), lerp_np(n01, n11, t[..., 0]), t[..., 1]
    )


rot = iaa.Sequential([iaa.Affine(rotate=(-90, 90))])


def perlin_noise(image, dtd_image, aug_prob=2.0):
    image = np.array(image, dtype=np.float32)
    dtd_image = np.array(dtd_image, dtype=np.float32)
    shape = image.shape[:2]  # (H, W)

    min_perlin_scale = 0
    # ================= 修改开始 =================
    # 计算当前图片尺寸允许的最大 power (2^t <= side)
    # 防止图片尺寸小于噪声尺度导致除法结果为0
    limit_x = int(math.log2(shape[0]))
    limit_y = int(math.log2(shape[1]))

    # 原始设定的最大scale是6 (即2^5=32)，这里取由图片尺寸决定的上限和6之间的较小值
    # 注意：torch.randint 的上限是开区间，所以要 +1
    real_max_x = min(6, limit_x + 1)
    real_max_y = min(6, limit_y + 1)

    # 确保 max > min，防止极小图片导致报错
    real_max_x = max(real_max_x, min_perlin_scale + 1)
    real_max_y = max(real_max_y, min_perlin_scale + 1)

    t_x = torch.randint(min_perlin_scale, real_max_x, (1,)).numpy()[0]
    t_y = torch.randint(min_perlin_scale, real_max_y, (1,)).numpy()[0]

    perlin_scalex, perlin_scaley = 2**t_x, 2**t_y

    # 生成柏林噪声，值在（-1，1）范围内
    perlin_noise = rand_perlin_2d_np(shape, (perlin_scalex, perlin_scaley))
    # 旋转噪声，用 imgaug 随机旋转噪声，增强多样性
    perlin_noise = rot(images=perlin_noise)
    perlin_noise = np.expand_dims(perlin_noise, axis=2)

    # 阈值 0.5 ，
    threshold = 0.5
    # 用阈值得到一个二值 mask，决定生成噪声的区域。
    perlin_thr = np.where(
        perlin_noise > threshold,
        np.ones_like(perlin_noise),
        np.zeros_like(perlin_noise),
    )
    # 用dtd图像和mask相乘，并归一化。得到的是：perlin噪声决定生成缺陷的区域用dtd图像覆盖，也就是mask=1的部分用dtd图像覆盖
    img_thr = dtd_image * perlin_thr / 255.0
    image = image / 255.0    #将旋转后的原图归一化

    beta = torch.rand(1).numpy()[0] * 0.8

    #生成的异常图，异常区域是 dtd和原图的线性组合，正常区域是旋转后的原图，
    image_aug = (
        image * (1 - perlin_thr) + (1 - beta) * img_thr + beta * image * (perlin_thr)
    )
    image_aug = image_aug.astype(np.float32)
    no_anomaly = torch.rand(1).numpy()[0]

    # 生成一个随机数如果>aug_prob,则使用生成异常的图像，否则不做修改
    if no_anomaly > aug_prob:
        return image, np.zeros_like(perlin_thr)
    #对应的mask
    else:
        msk = (perlin_thr).astype(np.float32)
        msk = msk.transpose(2, 0, 1)

        return image_aug, msk


#生成单张假缺陷
# def generate_anomaly(img_path, dtd_root_path, save_dir, min_anomaly_ratio=0.01, max_retries=20):
#     """
#     Args:
#         min_anomaly_ratio (float): 最小缺陷面积占比 (0.01 代表 1%)
#         max_retries (int): 生成不合格时的最大重试次数
#     """
#
#     # 1. 检查路径
#     if not os.path.exists(img_path):
#         print(f"错误: 原图不存在  {img_path}")
#         return
#     if not os.path.exists(dtd_root_path):
#         print(f"错误: DTD目录不存在  {dtd_root_path}")
#         return
#
#     os.makedirs(save_dir, exist_ok=True)
#
#     # 2. 读取原图
#     image = cv2.imread(img_path)
#     if image is None:
#         print(f" 无法读取图片: {img_path}")
#         return
#     image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#     h, w, c = image.shape
#     total_pixels = h * w
#
#     # 3. 准备 DTD 文件列表
#     dtd_files = glob.glob(os.path.join(dtd_root_path, "**", "*.jpg"), recursive=True)
#     if not dtd_files:
#         print(f" 错误: 在 {dtd_root_path} 下没找到任何 .jpg 图片")
#         return
#
#     # ============================================================
#     # 重试循环
#     # ============================================================
#     success = False
#
#     for i in range(max_retries):
#         # A. 每次重试都重新随机选一张 DTD，增加多样性
#         dtd_file = random.choice(dtd_files)
#         dtd_image = cv2.imread(dtd_file)
#         if dtd_image is None: continue
#         dtd_image = cv2.cvtColor(dtd_image, cv2.COLOR_BGR2RGB)
#
#         # B. 调整大小
#         dtd_image = cv2.resize(dtd_image, (w, h))
#
#         # C. 生成缺陷
#         # perlin_noise 内部有随机性 (t_x, t_y, rotation)，所以即使同一张DTD也会生成不同形状
#         aug_img, mask = perlin_noise(image, dtd_image, aug_prob=1.0)
#
#         # D. 计算缺陷面积占比
#         # mask shape is [1, H, W], values are 0.0 or 1.0
#         defect_pixels = np.sum(mask)
#         ratio = defect_pixels / total_pixels
#
#         # E. 判断是否符合条件
#         if ratio >= min_anomaly_ratio:
#             # 满足条件，跳出循环
#             success = True
#             print(f" 生成成功 (尝试 {i + 1} 次): 缺陷占比 {ratio * 100:.2f}% (阈值 {min_anomaly_ratio * 100}%)")
#             break
#         else:
#             # 不满足，继续循环
#             # print(f" 占比过小 ({ratio*100:.4f}%)，重试中...")
#             pass
#
#     if not success:
#         print(f" 生成失败: 在 {max_retries} 次尝试后仍未生成足够大的缺陷。")
#         return
#
#     # 4. 格式转换与保存 (只有成功才执行)
#     aug_img_uint8 = (aug_img * 255).astype(np.uint8)
#     aug_img_bgr = cv2.cvtColor(aug_img_uint8, cv2.COLOR_RGB2BGR)
#
#     mask_visual = mask.transpose(1, 2, 0)
#     mask_uint8 = (mask_visual * 255).astype(np.uint8)
#
#     base_name = os.path.basename(img_path).split('.')[0]
#     save_img_path = os.path.join(save_dir, f"{base_name}_false_ng.jpg")
#     save_mask_path = os.path.join(os.path.split(save_dir)[0],'label', f"{base_name}_false_ng.png")
#
#     cv2.imwrite(save_img_path, aug_img_bgr)
#     cv2.imwrite(save_mask_path, mask_uint8)
#     print(f"   已保存 -> {save_img_path}")


# 生成单张假缺陷
def generate_anomaly(img_path, dtd_root_path, save_dir, min_anomaly_ratio=0.01, max_retries=20):
    """
    Args:
        min_anomaly_ratio (float): 最小连通域缺陷面积占比 (0.01 代表 1%)
        max_retries (int): 生成不合格时的最大重试次数
    """

    # 1. 检查路径
    if not os.path.exists(img_path):
        print(f"错误: 原图不存在  {img_path}")
        return
    if not os.path.exists(dtd_root_path):
        print(f"错误: DTD目录不存在  {dtd_root_path}")
        return

    os.makedirs(save_dir, exist_ok=True)

    # 2. 读取原图
    image = cv2.imread(img_path)
    if image is None:
        print(f" 无法读取图片: {img_path}")
        return
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w, c = image.shape
    total_pixels = h * w

    # 3. 准备 DTD 文件列表
    dtd_files = glob.glob(os.path.join(dtd_root_path, "**", "*.jpg"), recursive=True)
    if not dtd_files:
        print(f" 错误: 在 {dtd_root_path} 下没找到任何 .jpg 图片")
        return

    # ============================================================
    # 重试循环
    # ============================================================
    success = False

    for i in range(max_retries):
        dtd_file = random.choice(dtd_files)
        dtd_image = cv2.imread(dtd_file)
        if dtd_image is None: continue
        dtd_image = cv2.cvtColor(dtd_image, cv2.COLOR_BGR2RGB)
        dtd_image = cv2.resize(dtd_image, (w, h))

        # C. 生成缺陷
        # mask shape is [1, H, W], values are 0.0 or 1.0
        aug_img, mask = perlin_noise(image, dtd_image, aug_prob=1.0)

        # ================= 核心修改区域 =================
        # D. 计算连通域面积占比
        # 将 mask 转换为单通道 uint8 格式供 opencv 处理
        mask_hw = (mask[0] * 255).astype(np.uint8)

        # 连通域分析 (connectivity=8 表示对角线相邻也算连通)
        # stats 包含 [x, y, width, height, area]
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_hw, connectivity=8)

        valid_component_found = False
        max_ratio = 0.0  # 用于记录最大连通域的占比，方便打印日志

        # 遍历所有找到的连通域 (跳过索引 0，因为 0 是背景区域)
        for j in range(1, num_labels):
            area = stats[j, cv2.CC_STAT_AREA]
            ratio = area / total_pixels

            if ratio > max_ratio:
                max_ratio = ratio

            # 只要有一个连通域满足最小阈值，就判定为成功
            if ratio >= min_anomaly_ratio:
                valid_component_found = True
                break

        # E. 判断是否符合条件
        if valid_component_found:
            success = True
            # print(f" 生成成功 (尝试 {i + 1} 次): 找到符合条件的连通域，该连通域占比 {max_ratio * 100:.2f}% (阈值 {min_anomaly_ratio * 100}%)")
            break
        # ================================================

    if not success:
        # print(f" 生成失败: 在 {max_retries} 次尝试后，仍未生成包含足够大连续面积的缺陷。")
        return

    # 4. 格式转换与保存 (只有成功才执行)
    aug_img_uint8 = (aug_img * 255).astype(np.uint8)
    aug_img_bgr = cv2.cvtColor(aug_img_uint8, cv2.COLOR_RGB2BGR)

    mask_visual = mask.transpose(1, 2, 0)
    mask_uint8 = (mask_visual * 255).astype(np.uint8)

    base_name = os.path.basename(img_path).split('.')[0]
    save_img_path = os.path.join(save_dir, f"{base_name}_false_ng.jpg")

    # 动态创建 label 文件夹并保存掩码
    label_dir = os.path.join(os.path.split(save_dir)[0], 'label')
    os.makedirs(label_dir, exist_ok=True)
    save_mask_path = os.path.join(label_dir, f"{base_name}_false_ng.png")

    cv2.imwrite(save_img_path, aug_img_bgr)
    cv2.imwrite(save_mask_path, mask_uint8)
    # print(f"   已保存 -> {save_img_path}")

# ==========================================
# 测试调用
# ==========================================
if __name__ == "__main__":
    # root_list = ['18062-图像4-ROI0','18062-图像5-ROI2','18062-图像7-ROI2']
    root_list = os.listdir('../data/train')
    # 输入图片路径
    root_dir = r"../data"
    for root_path in root_list:
        img_dir = os.path.join(root_dir,'train', root_path,'good','img')
        print('processing folder:', img_dir)
        for img_path in tqdm(glob.glob(os.path.join(img_dir, '*.jpg'))):

            # DTD 数据集路径
            dtd_path = r"./dtd/images"
            # 结果保存路径
            save_path = os.path.join(root_dir,'train', root_path,'ng','img')

            # 调用函数，设置阈值为 0.25% （1/400）
            generate_anomaly(img_path, dtd_path, save_path, min_anomaly_ratio=0.0025)