import os
import cv2
import numpy as np

# ================= 配置路径 =================
RESULT_DIR = r'/media/wz/ssd1/project/model_20260202/script/test_results_fast/FN_漏失_漏报'
DATA_ROOT = r'/media/wz/ssd1/project/model_20260202/data/fold_0'
# 标签保存目录
LABEL_SAVE_DIR = r'/media/wz/ssd1/project/model_20260202/script/test_results_fast/FN_Labels_Binary'


def analyze_and_save_binary(file_name):
    try:
        # 1. 解析文件名逻辑
        tag = "_ng_" if "_ng_" in file_name else "_ok_" if "_ok_" in file_name else None
        if not tag: return {"error": "No ng/ok tag"}

        tag_index = file_name.find(tag)
        prefix_part = file_name[:tag_index]
        folder_name = prefix_part.split('_', 1)[1]
        label_base_name = file_name[tag_index + 1:].replace('.jpg', '.png')

        # 2. 拼接原始标签路径
        label_path = os.path.join(DATA_ROOT, folder_name, 'test', 'ng', 'label', label_base_name)

        if not os.path.exists(label_path):
            return {"error": f"Path not found"}

        # 3. 读取灰度图 (语义标签)
        # 使用 np.fromfile 兼容中文路径
        label_img = cv2.imdecode(np.fromfile(label_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if label_img is None: return {"error": "Read failed"}

        # 4. 二值化处理 (核心修改)
        # 将所有大于 0 的像素点全部变为 255 (白色)，其余为 0 (黑色)
        _, binary_mask = cv2.threshold(label_img, 0, 255, cv2.THRESH_BINARY)

        # 5. 计算面积占比
        total_pixels = binary_mask.size
        non_zero_pixels = cv2.countNonZero(binary_mask)
        area_ratio = (non_zero_pixels / total_pixels) * 100

        # 6. 保存二值化后的标签
        if not os.path.exists(LABEL_SAVE_DIR):
            os.makedirs(LABEL_SAVE_DIR)

        # 保持与结果图同名以便一一对应
        save_name = file_name.replace('.jpg', '.png')
        save_path = os.path.join(LABEL_SAVE_DIR, save_name)

        # 使用 imencode 保证中文路径保存成功
        cv2.imencode('.png', binary_mask)[1].tofile(save_path)

        return {
            "ratio": area_ratio,
            "nz_px": non_zero_pixels,
            "label_name": label_base_name,
            "save_path": save_path
        }
    except Exception as e:
        return {"error": str(e)}


# ================= 执行 =================
print(f"🚀 开始提取二值化标签并统计面积...")
print(f"{'源标签名':<50} | {'缺陷像素':<8} | {'占比':<10}")
print("-" * 100)

all_ratios = []

for img_name in sorted(os.listdir(RESULT_DIR)):
    if img_name.endswith('.jpg'):
        res = analyze_and_save_binary(img_name)
        if "error" not in res:
            ratio = res['ratio']
            all_ratios.append(ratio)
            print(f"{res['label_name']:<50} | {res['nz_px']:<8} | {ratio:>8.4f}% | ✅ 已二值化保存")
        else:
            print(f"{img_name[:47]}... | {'N/A':<8} | ❌ {res['error']}")

if all_ratios:
    print("-" * 100)
    print(f"统计完成！所有二值化标签已存至: {LABEL_SAVE_DIR}")