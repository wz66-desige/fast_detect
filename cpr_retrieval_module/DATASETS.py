from torch.utils.data.sampler import RandomSampler
import cv2 as cv
import torch
import torchvision.transforms as T

DATASET_INFOS = {
    'my_data': [['PCB'],
                ['PCB'],
                []
                ],
    'FPC_CLEAN': [
        # FPC清洗数据集 - 18个ROI
        [
            '18062-图像2_ROI0',
            '18062-图像2_ROI1',
            '18062-图像4_ROI0',
            '18062-图像5_ROI2',
            '18062-图像7_ROI2',
            '18146-图像1_202512051550_ROI0',
            '18146-图像1_202512051550_ROI1',
            '18146-图像1_202512051550_ROI2',
            'DN2425-图像三_ROI0',
            'DN2425-图像二_ROI0',
            'DN2426-图像1_202507301322_ROI0',
            'DN2426-图像2_202507301338_ROI0',
            'ZE18509-图像3_202510301356_ROI0',
            'ZE18509-图像3_202510301356_ROI1',
            'ZE18509-图像3_202510301356_ROI2',
            'ZE18509-图像3_202510301356_ROI3',
            'ZE18509-图像3_202510301356_ROI4',
            'ZE18509-图像3_202510301356_ROI5',
        ],
        # Object类型
        [
            '18062-图像2_ROI0',
            '18062-图像2_ROI1',
            '18062-图像4_ROI0',
            '18062-图像5_ROI2',
            '18062-图像7_ROI2',
            '18146-图像1_202512051550_ROI0',
            '18146-图像1_202512051550_ROI1',
            '18146-图像1_202512051550_ROI2',
            'DN2425-图像三_ROI0',
            'DN2425-图像二_ROI0',
            'DN2426-图像1_202507301322_ROI0',
            'DN2426-图像2_202507301338_ROI0',
            'ZE18509-图像3_202510301356_ROI0',
            'ZE18509-图像3_202510301356_ROI1',
            'ZE18509-图像3_202510301356_ROI2',
            'ZE18509-图像3_202510301356_ROI3',
            'ZE18509-图像3_202510301356_ROI4',
            'ZE18509-图像3_202510301356_ROI5',
        ],
        # Texture类型（空）
        []
    ],
    'FPC': [
        # FPC数据集 - 按ROI分离（24个类别）
        ['18146-图像1_202512051550-ROI2', 'DN2426-图像1_202507301322-ROI0', 'ZE18509-图像3_202510301356-ROI0',
         'DN2425-图像二-ROI0', '18062-图像5-ROI2', 'ZE18509-图像3_202510301356-ROI5', 'DN2426-图像2_202507301338-ROI0',
         '18062-图像7-ROI2', 'ZE18509-图像3_202510301356-ROI4', '18062-图像4-ROI0', 'DN2425-图像三-ROI0',
         '18062-图像2-ROI1', '18146-图像1_202512051550-ROI0', 'ZE18509-图像3_202510301356-ROI1', '18062-图像2-ROI0'],
            # Object类型
        ['18146-图像1_202512051550-ROI2', 'DN2426-图像1_202507301322-ROI0', 'ZE18509-图像3_202510301356-ROI0',
         'DN2425-图像二-ROI0', '18062-图像5-ROI2', 'ZE18509-图像3_202510301356-ROI5', 'DN2426-图像2_202507301338-ROI0',
         '18062-图像7-ROI2', 'ZE18509-图像3_202510301356-ROI4', '18062-图像4-ROI0', 'DN2425-图像三-ROI0',
         '18062-图像2-ROI1', '18146-图像1_202512051550-ROI0', 'ZE18509-图像3_202510301356-ROI1', '18062-图像2-ROI0'],
        # Texture类型（空）
        []
    ],
    'mvtec': [
        ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile',
         'toothbrush', 'transistor', 'wood', 'zipper'],
        ['bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut', 'pill', 'screw', 'toothbrush', 'transistor', 'zipper'],
        ['carpet', 'grid', 'leather', 'tile', 'wood']
    ],  # all, obj, texture
    'mvtec_3d': [
        ["bagel", "cable_gland", "carrot", "cookie", "dowel", "foam", "peach", "potato", "rope", "tire"],
        ["bagel", "cable_gland", "carrot", "cookie", "dowel", "foam", "peach", "potato", "rope", "tire"],
        []
    ],
    'btad': [
        ["01", "02", "03"],
        ["01", "03"],
        ["02"]
    ]
}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def read_image(path, resize=None):
    """
    Read an image from the specified path and optionally resize it.

    Parameters:
        path (str): The path to the image file.
        resize (tuple, optional): Tuple containing the desired width and height to resize the image to.

    Returns:
        numpy.ndarray: The image data as a NumPy array.
    """
    img = cv.imread(path)
    img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    if resize:
        img = cv.resize(img, dsize=resize)
    return img


def read_mask(path, resize=None):
    """
    Read an mask from the specified path and optionally resize it.

    Parameters:
        path (str): The path to the mask file.
        resize (tuple, optional): Tuple containing the desired width and height to resize the image to.

    Returns:
        numpy.ndarray: The image data as a NumPy array.
    """
    mask = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if resize:
        mask = cv.resize(mask, dsize=resize, interpolation=cv.INTER_NEAREST)
    return mask


test_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def inverse_test_transform(image):
    denormalized = image * torch.tensor(IMAGENET_STD, device=image.device).view(3, 1, 1) + \
                   torch.tensor(IMAGENET_MEAN, device=image.device).view(3, 1, 1)
    img = denormalized * 255.0
    img = img.to(torch.uint8)
    return img.cpu().numpy().transpose(1, 2, 0)


class InfiniteSampler(RandomSampler):
    def __iter__(self):
        while True: yield from super().__iter__()




if __name__ == '__main__':
    import os
    print(os.listdir('../data'))

