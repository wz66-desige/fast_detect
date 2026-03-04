
import random
import os
import glob

from tqdm import tqdm

from step1_split_train_test_bank import process_data
from step2_resize_img import run_resize
from step3_generate_false_ng import generate_anomaly
from step4_padding_gray_mask_black import padding_gray

process_data(SOURCE_ROOT = r"../fpc-data-clean",TARGET_ROOT = r"../data",
               BANK_SIZE=10,seed=42)


run_resize(DATA_ROOT = r"../data",TARGET_SIZE = 256,NUM_THREADS = 8)

root_list = os.listdir('../data/train')
# 输入图片路径
root_dir = r"../data"
for root_path in root_list:
    img_dir = os.path.join(root_dir, 'train', root_path, 'good', 'img')
    print('processing folder:', img_dir)
    for img_path in tqdm(glob.glob(os.path.join(img_dir, '*.jpg'))):
        # DTD 数据集路径
        dtd_path = r"./dtd/images"
        # 结果保存路径
        save_path = os.path.join(root_dir, 'train', root_path, 'ng', 'img')

        # 调用函数，设置阈值为 0.25% （1/400）
        generate_anomaly(img_path, dtd_path, save_path, min_anomaly_ratio=0.0025)

padding_gray(DATA_ROOT=r"../data",NUM_THREADS = 8)