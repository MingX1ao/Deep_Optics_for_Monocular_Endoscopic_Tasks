import numpy as np
import os

PATH_DIR = r'/data/WangJH/dataset/blender/0/DEPTH'

# 读取所有.npy文件
file_list = [f for f in os.listdir(PATH_DIR) if f.endswith('.npy')]
for file_name in file_list:
    file_path = os.path.join(PATH_DIR, file_name)
    data = np.load(file_path)
    
    # 检测NaN和Inf
    if np.isnan(data).any():
        print(f'File {file_name} contains NaN values.')
    if np.isinf(data).any():
        print(f'File {file_name} contains Inf values.')
