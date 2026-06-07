import os
import numpy as np
from PIL import Image
import re

# === 用户需要修改的路径 ===
input_dir = r"/data/WangJH/dataset/blender/eval/depth_raw"  
save_dir  = r"/data/WangJH/dataset/blender/eval/DEPTH"  

# === 如果保存目录不存在，则创建 ===
os.makedirs(save_dir, exist_ok=True)
num = 0

def natural_sort(l): 
    convert = lambda text: int(text) if text.isdigit() else text.lower() 
    alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)] 
    return sorted(l, key=alphanum_key)

# === 遍历并处理所有 PNG 文件 ===
for filename in natural_sort(os.listdir(input_dir)):
    if filename.lower().endswith(".npy"):
        img_path = os.path.join(input_dir, filename)

        img = np.load(img_path)
        arr = np.array(img, dtype=np.float32)  # [H, W, C]

        resized_arr = arr.astype(np.float16)
        save_path = os.path.join(save_dir, f"{num}_depth.npy")
        num += 1
        np.save(save_path, resized_arr)

        print(f"✅ {filename} -> {save_path} ({resized_arr.shape}, {resized_arr.dtype})")

    if filename.lower().endswith(".png"):
        img_path = os.path.join(input_dir, filename)

        img = Image.open(img_path)
        arr = np.array(img, dtype=np.uint8)  # [H, W, C]
        arr = np.transpose(img, (2, 0, 1))   # [C, H, W]

        resized_arr = arr.astype(np.uint8)
        save_path = os.path.join(save_dir, f"{num}.npy")
        num += 1
        np.save(save_path, resized_arr)

        print(f"✅ {filename} -> {save_path} ({resized_arr.shape}, {resized_arr.dtype})")


print("🎯 全部 PNG 文件已转换并保存为 .npy。")

