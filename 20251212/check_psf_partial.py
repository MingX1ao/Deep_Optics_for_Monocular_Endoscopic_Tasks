# %%
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from pathlib import Path
import logging
import torch.nn.functional as F
import pyvista as pv

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# 导入您项目中的模块
from full_pipe import End2EndOptical
from utils import functions as uf # 确保导入了uf
from utils.operation_function import TqdmLoggingHandler

# 配置 logging
logging.basicConfig(level=logging.INFO, handlers=[TqdmLoggingHandler()], format='%(levelname)s: %(message)s')


# --- 主要修改区域 ---
def analyze_and_visualize(model_path, model_params):
    """
    加载训练好的模型，并可视化其相位板、PSF和OTF。
    """
    # --- 1. 加载模型 ---
    if model_path is not None:
        logging.info("初始化模型结构...")
        model = End2EndOptical(**model_params)
        logging.info(f"从 '{model_path}' 加载已训练的权重...")
        # 只装载光学部分
        state_dict = torch.load(model_path, map_location=DEVICE)
        state_dict = {k: v for k, v in state_dict.items() if 'optical' in k}
        model.load_state_dict(state_dict, strict=False)
    else:
        logging.info("未提供模型路径，使用初始化模型进行分析...")
        model = End2EndOptical(**model_params)
    model.to(DEVICE)
    model.eval()


    # --- 3. 显式计算并可视化PSF ---
    logging.info("显式计算系统的PSF...")
    with torch.no_grad():
        psfs_tensor, _ = model.optical.compute_psf_and_reg()
    psfs_np = psfs_tensor.cpu().numpy()
    depth_bins = model.optical.depth_bins
    num_depths, num_wavelengths, H_psf, W_psf = psfs_np.shape

    # 创建一个大画布: 3行 (RGB), num_depths列
    # squeeze=False 确保 axs 总是二维数组，方便索引
    fig, axs = plt.subplots(3, num_depths-1, figsize=(3 * num_depths-3, 9), constrained_layout=True, squeeze=False)
    fig.suptitle('PSF for all Depths and Channels', fontsize=20)

    channels = ['R', 'G', 'B']
    # 中心裁剪设置
    cy, cx = H_psf // 2, W_psf // 2
    crop = 50  # 裁剪半径

    # 遍历所有深度 (列)
    for i in range(num_depths-1):
        # 设置最上面的深度值标题
        axs[0, i].set_title(f'{depth_bins[i+1]:.3f} m', fontsize=25)

        # 遍历所有通道 (行)
        for c in range(3):
            ax = axs[c, i]

            # 提取对应通道并裁剪
            psf_channel = psfs_np[i+1, c, cy-crop:cy+crop, cx-crop:cx+crop]
            
            # 显示图像
            ax.imshow(psf_channel, cmap='gray')
            
            # 在最左边一列设置通道标题
            if i == 0:
                ax.set_ylabel(channels[c], rotation=0, labelpad=20, fontsize=25, va='center')
            
            # 移除所有刻度
            ax.set_xticks([])
            ax.set_yticks([])

    # 显示大图
    plt.show()



if __name__ == "__main__":
    #  --- 参数配置 (与训练时保持一致) ---
    MODEL_PATH = Path(r"/data/WangJH/dataset/CHECKPOINT/baseline+fully joint+SL1_SCARED.pth") 
    # MODEL_PATH = None
    NUM_DEPTH_BINS = 6
    MIN_DEPTH = 0.025
    MAX_DEPTH = 0.15
    DEPTH_BINS = np.geomspace(MIN_DEPTH, MAX_DEPTH, NUM_DEPTH_BINS).tolist()
    dataset_mean = [159.28653593/255.0, 102.76386838/255.0, 78.81136143/255.0]
    dataset_std = [55.84643063/255.0, 46.94756794/255.0, 39.04466893/255.0]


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
    FREQUENCY_RANGE = 0.6
    NOISE_MODEL = uf.gaussian_noise
    USE_PLANAR_INCIDENCE = False
    DISTANCE_PLATE_LENS = 2.0e-3
    NUM_CONV = 2
    NUM_CHANNELS = 32
    IN_CHANNELS = 3
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # DEVICE = torch.device('cpu')


    params = {
        'plate_mode': PLATE_MODE, 'plate_n_bias': PLATE_N_BIAS,
        'plate_tolerance': PLATE_TOLERANCE, 'plate_regularizer': PLATE_REGULARIZER,
        'wave_resolution': WAVE_RESOLUTION, 'wave_lengths': WAVE_LENGTHS,
        'sensor_distance': SENSOR_DISTANCE, 'sensor_resolution': SENSOR_RESOLUTION,
        'optical_pixel_size': OPTICAL_PIXEL_SIZE, 'sensor_pixel_size': SENSOR_PIXEL_SIZE,
        'refractive_indexs': REFRACTIVE_INDEXS, 'focal_lens': FOCAL_LENS, 'aperture_size': APERTURE_SIZE,
        'frequency_range': FREQUENCY_RANGE, 'noise_model': NOISE_MODEL,
        'use_planar_incidence': USE_PLANAR_INCIDENCE, 'depth_bins': DEPTH_BINS,
        'distance_plate_lens': DISTANCE_PLATE_LENS, 'num_conv': NUM_CONV,
        'num_channels': NUM_CHANNELS, 'in_channels': IN_CHANNELS,
        'target_device': DEVICE, 'dataset_mean': dataset_mean, 'dataset_std': dataset_std
    }

    if MODEL_PATH is not None and not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到指定的模型文件: {MODEL_PATH}")
        
    Z_AXIS_SCALE = 5e6
    
    analyze_and_visualize(MODEL_PATH, params)


# %%
