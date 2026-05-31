import os
import numpy as np
from tqdm import tqdm

def compute_mean_std_npy(folder):
    """
    计算文件夹内所有 [3, H, W] np.uint8 的 .npy RGB 图像的 mean/std
    返回值均为 0-1 之间（除以 255）
    """

    # 用 float 累积，避免溢出
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sum_sq = np.zeros(3, dtype=np.float64)
    pixel_count = 0

    files = [f for f in os.listdir(folder) if f.endswith(".npy")]
    print(f"Found {len(files)} .npy files")

    for file in tqdm(files, desc="Processing"):
        img = np.load(os.path.join(folder, file))  # shape: [3, H, W], uint8

        if img.ndim != 3 or img.shape[0] != 3:
            raise ValueError(f"Invalid image shape: {file}")

        img = img.astype(np.float64)

        # 计算每个通道的像素总数
        _, H, W = img.shape
        pixel_count += H * W

        # 分通道累加
        channel_sum += img.sum(axis=(1, 2))
        channel_sum_sq += (img ** 2).sum(axis=(1, 2))

    # mean = sum / N
    mean = channel_sum / pixel_count

    # std = sqrt(E[x^2] - mean^2)
    std = np.sqrt(channel_sum_sq / pixel_count - mean ** 2)

    return mean, std


if __name__ == "__main__":
    folder = r"/data/WangJH/dataset/final_dataset/train/CV3D/RGB"
    mean, std = compute_mean_std_npy(folder)

    print("=== Final Result ===")
    print("Mean per channel: ", mean)
    print("Std per channel:  ", std)

