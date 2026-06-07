import os
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm


def center_crop(img, crop_h, crop_w):
    """中心裁剪"""
    h, w = img.shape[-2], img.shape[-1]
    top = (h - crop_h) // 2
    left = (w - crop_w) // 2
    if img.ndim == 3:
        return img[:, top:top+crop_h, left:left+crop_w]
    else:
        return img[top:top+crop_h, left:left+crop_w]


def process_dataset(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    out_rgb = output_dir / "RGB"
    out_depth = output_dir / "DEPTH"
    out_rgb.mkdir(parents=True, exist_ok=True)
    out_depth.mkdir(parents=True, exist_ok=True)

    rgb_dir = input_dir / "RGB"
    depth_dir = input_dir / "DEPTH"

    rgb_files = sorted([f for f in rgb_dir.glob("*.npy")])
    if len(rgb_files) == 0:
        print("未找到任何RGB文件")
        return

    for rgb_path in tqdm(rgb_files, desc="Processing"):
        name = rgb_path.stem              # 00001
        depth_path = depth_dir / f"{name}_depth.npy"

        if not depth_path.exists():
            print(f"[WARN] 找不到对应深度：{depth_path}")
            continue

        # ---------- 读取 ----------
        rgb = np.load(rgb_path)      # [C,H,W], uint8
        depth = np.load(depth_path)  # [H,W], float16

        # ---------- 中心裁剪 ----------
        crop_h, crop_w = 288, 512
        rgb_crop = center_crop(rgb, crop_h, crop_w)          # [C,288,512]
        depth_crop = center_crop(depth, crop_h, crop_w)      # [288,512]

        # ---------- 上采样回 576x1024 ----------
        # RGB: [C,H,W] → HWC → resize → CHW
        rgb_crop_HWC = np.transpose(rgb_crop, (1, 2, 0))
        rgb_up = cv2.resize(
            rgb_crop_HWC,
            (1024, 576),
            interpolation=cv2.INTER_LINEAR
        )
        rgb_up = np.transpose(rgb_up, (2, 0, 1)).astype(np.uint8)

        # DEPTH: float16 resize
        depth_up = cv2.resize(
            depth_crop.astype(np.float32),
            (1024, 576),
            interpolation=cv2.INTER_LINEAR
        ).astype(np.float16)

        # ---------- 保存 ----------
        np.save(out_rgb / f"{name}.npy", rgb_up)
        np.save(out_depth / f"{name}_depth.npy", depth_up)

    print("完成！")


if __name__ == "__main__":
    input_dir = r"/data/WangJH/dataset/final_dataset/train/changwei/tmp"      # 修改为你的输入路径
    output_dir = r"/data/WangJH/dataset/final_dataset/train/changwei/tmp1"    # 修改为你的输出路径
    process_dataset(input_dir, output_dir)