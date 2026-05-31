# %%
import torch
import numpy as np
import logging
from tqdm import tqdm
from torch.utils.data import DataLoader
from pathlib import Path
import torchvision.transforms as transforms
import wandb
from pathlib import Path

from full_pipe import End2EndOptical
from utils import functions as uf
from utils.dataloader import ImageWithDepth_Dataset
from utils.operation_function import setup_seed, TqdmLoggingHandler

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import matplotlib.pyplot as plt


# ================ 参数设置 ==================

# ---------------- 文件路径 ----------------
# SCARED
# changwei

IMAGE_DIR = Path(r"/data/WangJH/dataset/final_dataset/eval/changwei/RGB")
DEPTH_DIR = Path(r"/data/WangJH/dataset/final_dataset/eval/changwei/DEPTH")

MODEL_PATH = Path(r"/data/WangJH/dataset/CHECKPOINT/baseline+SL1_changwei.pth") 
SAVE_DIR = Path(r"/data/WangJH/dataset/pred")
SAVE_DIR_IMG = Path(r"/data/WangJH/dataset/CMOS")

# 获取数据集的统计指标，已经得到
# # changwei
dataset_mean = [159.28653593/255.0, 102.76386838/255.0, 78.81136143/255.0]
dataset_std = [55.84643063/255.0, 46.94756794/255.0, 39.04466893/255.0]

# SCARED
# dataset_mean = [136.8467108/255.0, 92.66655782/255.0, 107.38089526/255.0]
# dataset_std = [56.6034892/255.0, 54.73729874/255.0, 61.06290023/255.0]


# ---------------- 训练参数 ----------------
LR_OPTICS = 1e-5                    # 学习率
LR_CNN = 1e-4
BATCH_SIZE = 6                     # 批大小
SEED = 7777                         # 固定种子
WARMUP_EPOCH = 5                   # 热身轮
TOTAL_EPOCH = 30                  # 总轮数
LAMBDA = 1e-6                       # 正则化权重
AMP = False                         # 是否混合精度训练
VAL_DATA_RATE = 10                   # 数据集中用于验证的百分比
NUM_WORKERS = 8                     # 读取数据的线程数
EPS = 1e-8                          # 小量
MODE = 'TRAIN'                      # 训练模式
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



# ----------------- 网络参数 -----------------
# ---------- 离散深度 -----------
NUM_DEPTH_BINS = 6
MIN_DEPTH = 0.01
MAX_DEPTH = 0.10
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
FREQUENCY_RANGE = 0.8
NOISE_MODEL = uf.gaussian_noise
USE_PLANAR_INCIDENCE = False
DISTANCE_PLATE_LENS = 2e-3
NUM_CONV = 2
NUM_CHANNELS = 32
IN_CHANNELS = 3


# ----------------- 参数字典 ------------------
# 训练参数字典
hyper_param = {
    'LEARNING_RATE_OPTICS': LR_OPTICS,   
    'LEARNING_RATE_CNN': LR_CNN,   
    'BATCH_SIZE': BATCH_SIZE,            
    'SEED': SEED,                        
    'WARMUP_EPOCH': WARMUP_EPOCH,                  
    'TOTAL_EPOCH': TOTAL_EPOCH,                
    'LAMBDA': LAMBDA,                   
    'AMP': AMP,                         
    'VAL_DATA_RATE': VAL_DATA_RATE,              
    'NUM_WORKERS': NUM_WORKERS,                  
    'EPS': EPS,
    'DEVICE': DEVICE,
}

# 模型参数字典
params = {
    'plate_mode': PLATE_MODE,
    'plate_n_bias': PLATE_N_BIAS,
    'plate_tolerance': PLATE_TOLERANCE,
    'plate_regularizer': PLATE_REGULARIZER,
    'wave_resolution': WAVE_RESOLUTION,
    'wave_lengths': WAVE_LENGTHS,
    'sensor_distance': SENSOR_DISTANCE,
    'sensor_resolution': SENSOR_RESOLUTION,
    'optical_pixel_size': OPTICAL_PIXEL_SIZE,
    'sensor_pixel_size': SENSOR_PIXEL_SIZE,
    'refractive_indexs': REFRACTIVE_INDEXS,
    'focal_lens': FOCAL_LENS,
    'aperture_size': APERTURE_SIZE,
    'frequency_range': FREQUENCY_RANGE,
    'noise_model': NOISE_MODEL,
    'use_planar_incidence': USE_PLANAR_INCIDENCE,
    'depth_bins': DEPTH_BINS,
    'distance_plate_lens': DISTANCE_PLATE_LENS,
    'num_conv': NUM_CONV,
    'num_channels': NUM_CHANNELS,
    'in_channels': IN_CHANNELS,
    'target_device': DEVICE,
    'dataset_mean': dataset_mean,
    'dataset_std': dataset_std
}



# 配置 logging 使用 tqdm 兼容输出
logging.basicConfig(level=logging.INFO, handlers=[TqdmLoggingHandler()], format='%(levelname)s: %(message)s')




if __name__ == "__main__":

    setup_seed(SEED)


    # ======================= 获取数据集 =======================
    
    # 获取数据集
    infer_set = ImageWithDepth_Dataset(IMAGE_DIR, DEPTH_DIR, AMP, MODE)

    logging.info(f'dataset prepared: {len(infer_set)} for inference')
    
    # 生成验证集
    loader_args = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    infer_loader = DataLoader(infer_set, shuffle=False, **loader_args)

    # ======================= 获取数据集 =======================




    # ======================== 模型设置 =========================

    # 模型初始化
    model = End2EndOptical(**params)
    
    logging.info(f'Using device {DEVICE}')

    # 如有则装载预训练模型
    if MODEL_PATH is not None and Path(MODEL_PATH).exists():
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        # 在前方加上前缀
        model.load_state_dict(state_dict)

        logging.info(f'Model loaded from {MODEL_PATH}')
    else:
        logging.info(f'no model chose')
        
    model.to(device=DEVICE)

    # ======================== 模型设置 ==========================



    # ========================= 执行预测 =========================

    idx = 0
    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        with torch.autocast(DEVICE.type if DEVICE.type != 'mps' else 'cpu', enabled=AMP):

            # GPU 预热
            for batch in infer_loader:
                images = batch['image'].to(DEVICE)
                gt_depth = batch['depth'].to(device=DEVICE)
                curr_psfs, curr_phase_reg = model.optical.compute_psf_and_reg()
                pred_depth = model(images, curr_psfs, depth_map=gt_depth)
                break  # 只跑一次预热

            for batch in infer_loader:
                images = batch['image'].to(DEVICE)
                gt_depth = batch['depth'].to(device=DEVICE)
                file_names = batch['index']
                curr_psfs, curr_phase_reg = model.optical.compute_psf_and_reg()

                pred_depth, cmos_img = model(images, curr_psfs, depth_map=gt_depth)
                pred_depth = torch.exp(pred_depth) - EPS

                # 保存预测结果
                for i in range(pred_depth.size(0)):
                    depth_np = pred_depth[i].squeeze(0).cpu().numpy().astype(np.float16)
                    idx += 1
                    save_path = SAVE_DIR / file_names[i].replace('.npy', '_predicted_depth.npy')
                    np.save(save_path, depth_np)
                    logging.info(f'{idx} / {len(infer_set)} infered depth saved')

                    # if file_names[i] == "00003.npy" or file_names[i] == "00153.npy" \
                    # or file_names[i] == "00229.npy" or file_names[i] == "00317.npy" \
                    # or file_names[i] == "00423.npy" or file_names[i] == "00426.npy": 
                    if file_names[i] == "00090.npy" or file_names[i] == "00330.npy" \
                    or file_names[i] == "00432.npy":

                        gt_dp_path = os.path.join(DEPTH_DIR, file_names[i].replace('.npy', '_depth.npy'))
                        gt_depth = np.load(gt_dp_path).astype(np.float32)

                        save_path1 = SAVE_DIR_IMG / file_names[i].replace('.npy', '_cmos.npy')
                        save_path2 = SAVE_DIR_IMG / file_names[i].replace('.npy', '_depth.npy')

                        depth_np[gt_depth <= 0] = 0  # 将无效区域的预测深度设为0
                        # vmin, vmax = np.percentile(gt_depth, [1, 99])
                        # plt.imsave(save_path2, depth_np, cmap='magma', vmin=vmin, vmax=vmax)

                        # cmos_img_np = cmos_img[i].permute(1, 2, 0).cpu().numpy()
                        # plt.imsave(save_path1, cmos_img_np)
                        np.save(save_path1, cmos_img[i].permute(1, 2, 0).cpu().numpy())
                        np.save(save_path2, depth_np)
                        


    # ======================= 执行预测 =======================