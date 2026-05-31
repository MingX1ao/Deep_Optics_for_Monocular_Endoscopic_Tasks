from full_pipe import End2EndOptical
import numpy as np
import utils.functions as uf
from utils.dataloader import ImageWithDepth_Dataset
from torch.utils.data import DataLoader
import torch
from pathlib import Path
import glob
import os
import matplotlib.pyplot as plt
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'



# ---------------- 训练参数 ----------------
LR_OPTICS = 1e-6                    # 学习率
LR_CNN = 1e-4
BATCH_SIZE = 1                     # 批大小
SEED = 7777                         # 固定种子
WARMUP_EPOCH = 5                   # 热身轮
TOTAL_EPOCH = 30                  # 总轮数
LAMBDA = 1e-6                       # 正则化权重
AMP = False                         # 是否混合精度训练
VAL_DATA_RATE = 10                   # 数据集中用于验证的百分比
NUM_WORKERS = 8                     # 读取数据的线程数
EPS = 1e-8                          # 小量
MODE = 'TRAIN'                      # 训练模式
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


# ----------------- 网络参数 -----------------
# ---------- 离散深度 -----------
NUM_DEPTH_BINS = 5
MIN_DEPTH = 0.01
MAX_DEPTH = 0.1
DEPTH_BINS = np.geomspace(MIN_DEPTH, MAX_DEPTH, NUM_DEPTH_BINS).tolist()


# ---------- 其他变量 ----------- 
PLATE_MODE = 'fourier'
PLATE_N_BIAS = 4
PLATE_TOLERANCE = None
PLATE_REGULARIZER = None
WAVE_RESOLUTION = [1600, 1600]
WAVE_LENGTHS = np.array([635e-9, 550e-9, 450e-9])
SENSOR_DISTANCE = 1.3e-3
SENSOR_RESOLUTION = [576, 1024]
OPTICAL_PIXEL_SIZE = 0.5e-6
SENSOR_PIXEL_SIZE = 3.75e-6
REFRACTIVE_INDEXS = [1.4568, 1.4599, 1.4648]
FOCAL_LENS = 2.1e-3
APERTURE_SIZE = 0.8e-3
FREQUENCY_RANGE = 0.5
NOISE_MODEL = uf.gaussian_noise
USE_PLANAR_INCIDENCE = False
DISTANCE_PLATE_LENS = 2e-3
NUM_CONV = 2
NUM_CHANNELS = 32
IN_CHANNELS = 3

IMAGE_DIR = Path(r"/data/WangJH/dataset/final_dataset/eval/SCARED/RGB")
DEPTH_DIR = Path(r"/data/WangJH/dataset/final_dataset/eval/SCARED/DEPTH")
# LOAD_DIR = Path(r"/data/WangJH/dataset/CHECKPOINT/checkpoint_epoch130.pth") 
LOAD_DIR = None                                                                     # 模型参数路径
SAVE_DIR = Path(r"/data/WangJH/dataset/final_dataset/eval/SCARED/BLUR")
if not SAVE_DIR.exists():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

# 模型参数字典
params = {
    'plate_mode': PLATE_MODE, 'plate_n_bias': PLATE_N_BIAS,
    'plate_tolerance': PLATE_TOLERANCE, 'plate_regularizer': PLATE_REGULARIZER,
    'wave_resolution': WAVE_RESOLUTION, 'wave_lengths': WAVE_LENGTHS,
    'sensor_distance': SENSOR_DISTANCE, 'sensor_resolution': SENSOR_RESOLUTION,
    'optical_pixel_size': OPTICAL_PIXEL_SIZE, 'sensor_pixel_size': SENSOR_PIXEL_SIZE,
    'refractive_indexs': REFRACTIVE_INDEXS, 'focal_lens': FOCAL_LENS,
    'frequency_range': FREQUENCY_RANGE, 'noise_model': NOISE_MODEL,
    'use_planar_incidence': USE_PLANAR_INCIDENCE, 'depth_bins': DEPTH_BINS,
    'distance_plate_lens': DISTANCE_PLATE_LENS, 'num_conv': NUM_CONV,
    'num_channels': NUM_CHANNELS, 'in_channels': IN_CHANNELS,
    'target_device': DEVICE, 'aperture_size': APERTURE_SIZE
}


def main():
    dataset = ImageWithDepth_Dataset(IMAGE_DIR, DEPTH_DIR, False, 'TRAIN')
    # 生成训练集和验证集
    loader_args = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(dataset, shuffle=False, drop_last=False, **loader_args)
    model = End2EndOptical(**params)

    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        with torch.autocast(DEVICE.type if DEVICE.type != 'mps' else 'cpu', enabled=AMP):
            for batch in val_loader:
                images = batch['image'].to(device=DEVICE, non_blocking=True)      # [B, C, H, W]
                gt_depth = batch['depth'].to(device=DEVICE, non_blocking=True)    # [B, C, H, W]
                curr_psfs, curr_phase_reg = model.optical.compute_psf_and_reg()
                defoucsed = model(images, curr_psfs, depth_map=gt_depth)                          # [B, 3, H, W]
                defoucsed = defoucsed.squeeze(0).cpu().numpy().astype(np.float32)
                # 转换为 0 - 255
                defoucsed = (defoucsed * 255.0).astype(np.uint8)
                save_path = os.path.join(SAVE_DIR, f'{batch["index"][0]}')
                np.save(save_path, defoucsed)
                print(f'file {batch["index"][0]} saved')


if __name__ == '__main__':
     main()