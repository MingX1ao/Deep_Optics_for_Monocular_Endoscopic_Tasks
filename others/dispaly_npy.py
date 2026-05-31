# %%
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import glob
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import re

IMG_DIR = Path(r'/data/WangJH/dataset/final_dataset/eval/BLENDER/RGB')
DEPTH_DIR = Path(r'/data/WangJH/dataset/final_dataset/eval/BLENDER/DEPTH')
# CLEAN_DIR = Path(r'/data/WangJH/dataset/final_dataset/train/SimCol3D/CLEAN')
SAVE_DIR = Path(r'C:\Users\25167\Desktop\tmp1')
def natural_sort(l): 
    convert = lambda text: int(text) if text.isdigit() else text.lower() 
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)] 
    return sorted(l, key=alphanum_key)

paths = natural_sort(glob.glob(os.path.join(IMG_DIR, '*.npy')))
num = 0

def display3(depth, rgb):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[1].imshow(depth)
    axes[1].set_title('RGB')
    axes[1].axis('off')
    axes[0].imshow(rgb)
    axes[0].set_title('DEPTH')
    axes[0].axis('off')
    # axes[2].imshow(clean)
    # axes[2].set_title('RGB_inpainted')
    # axes[2].axis('off')
    plt.tight_layout()
    plt.show()


flag = False

for path in paths:
    img = torch.from_numpy(np.load(path)).permute(1, 2, 0).numpy().astype(np.uint8)
    base_name = os.path.basename(path)
    dp_name = base_name.replace('.npy', '_depth.npy')
    dp_path = os.path.join(DEPTH_DIR, dp_name)
    dp = np.load(dp_path).astype(np.float16)
    # clean_name = base_name.replace('.npy', '_inpainted.npy')
    # clean_path = os.path.join(CLEAN_DIR, clean_name)
    # clean = torch.from_numpy(np.load(clean_path)).permute(1, 2, 0).numpy().astype(np.uint8)
    # if base_name == '00360.npy':
    # # if not np.all(dp):
    #     flag = True
    # if flag:
    display3(img, dp)
    # invalid_mask = (dp < 0.0) | (dp > 0.2) | np.isnan(dp) | np.isinf(dp)
    # dp[invalid_mask] = 0.0
    # print(f"{base_name}: Cleaned {np.sum(invalid_mask)} pixels")
    # np.save(dp_path, dp.astype(np.float16))
