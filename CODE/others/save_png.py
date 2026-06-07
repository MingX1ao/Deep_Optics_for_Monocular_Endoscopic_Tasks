import numpy as np
import cv2
import os


save_path = r'/data/WangJH/dataset/final_dataset/train/SCARED/BLUR_PNG/'
file_path = r'/data/WangJH/dataset/final_dataset/train/SCARED/BLUR/'

if not os.path.exists(save_path):
    os.makedirs(save_path)

for file_name in os.listdir(file_path):
    if file_name.endswith('.npy'):
        img_array = np.load(os.path.join(file_path, file_name)).transpose(1, 2, 0)  # 转换为 HWC 格式
        # 假设 img_array 的值在 0-255 之间，如果不是，请根据实际情况进行归一化
        img_array = img_array.astype(np.uint8)
        # 保存为 PNG 格式
        png_file_name = file_name.replace('.npy', '.png')
        cv2.imwrite(os.path.join(save_path, png_file_name), cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
        print(f'Saved {png_file_name}')

# file_path = r'/data/WangJH/dataset/final_dataset/train/changwei/RGB/01085.npy'
# img_array = np.load(file_path).transpose(1, 2, 0)  # 转换为 HWC 格式

# img_array = img_array.astype(np.uint8)
# save_name = os.path.join(save_path, '01085_ori.png')
# cv2.imwrite(save_name, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))
# print(f'Saved {save_name}')