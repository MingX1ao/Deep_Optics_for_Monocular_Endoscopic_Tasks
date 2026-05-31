from utils.dataloader import ImageWithDepth_Dataset
import torch
import logging
from pathlib import Path
from torch.utils.data import DataLoader
import time
import torchvision.transforms as transforms
import numpy as np

from utils.operation_function import setup_seed, TqdmLoggingHandler
from recons_cnns.baseline import U_net as EndoDepthNet
import utils.functions as uf

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import matplotlib.pyplot as plt

# =================== 参数设置 =====================

# ------------------- 文件路径 ---------------------
IMAGE_DIR = Path(r"/data/WangJH/dataset/final_dataset/train/realexp/RGB")
DEPTH_DIR = Path(r"/data/WangJH/dataset/final_dataset/train/realexp/DEPTH")
MODEL_PATH = Path(r"/data/WangJH/dataset/CHECKPOINT/real_exp/checkpoint_epoch5.pth")
# MODEL_PATH = None
SAVE_DIR = Path(r"/data/WangJH/dataset/pred")       
SAVE_DIR_IMG = Path(r"/data/WangJH/dataset/CMOS")
# 输入格式 [C, H, W] / [H, W, C], np.float32, [0, 1]

if not SAVE_DIR.exists():
    SAVE_DIR.mkdir(parents=True)
if not SAVE_DIR_IMG.exists():
    SAVE_DIR_IMG.mkdir(parents=True)


# 获取数据集的统计指标，已经得到
# # changwei
dataset_mean = [159.28653593/255.0, 102.76386838/255.0, 78.81136143/255.0]
dataset_std = [55.84643063/255.0, 46.94756794/255.0, 39.04466893/255.0]

# # SCARED
# dataset_mean = [136.8467108/255.0, 92.66655782/255.0, 107.38089526/255.0]
# dataset_std = [56.6034892/255.0, 54.73729874/255.0, 61.06290023/255.0]


# ------------------- 预测参数 ---------------------
BATCH_SIZE = 1                  # 批大小
SEED = 7777                     # 固定种子
NUM_WORKERS = 0                 # 读取数据的线程数
MODE = 'INFERENCE'              # 推理模式
AMP = False                     # 是否开启混合精度
EPS = 1e-8                      # 小量，要和训练时一致
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

dataset_mean = torch.tensor(dataset_mean).view(1, 3, 1, 1).to(device=DEVICE)
dataset_std = torch.tensor(dataset_std).view(1, 3, 1, 1).to(device=DEVICE)
# ----------------- 网络参数 -----------------
# 推理不需要前面的光学系统，只需要解码的网络
NUM_CONV = 2
NUM_CHANNELS = 32
IN_CHANNELS = 3
# 模型参数字典
params = {
    'num_conv': NUM_CONV,
    'num_channels': NUM_CHANNELS,
    'in_channels': IN_CHANNELS,
    'dataset_mean': dataset_mean,
    'dataset_std': dataset_std,
}



# 配置 logging 使用 tqdm 兼容输出
logging.basicConfig(level=logging.INFO, handlers=[TqdmLoggingHandler()], format='%(levelname)s: %(message)s')


if __name__ == '__main__':

    setup_seed(SEED)


    # ===================== 获取数据集 ====================

    infer_set = ImageWithDepth_Dataset(IMAGE_DIR, None, AMP, MODE)

    logging.info(f'dataset prepared: {len(infer_set)} for inference')
    
    # 生成训练集和验证集
    loader_args = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    infer_loader = DataLoader(infer_set, shuffle=False, **loader_args)

    # ===================== 获取数据集 ====================


    # ====================== 装载模型 =====================
    # 加载保存的整个 End2EndOptical 的权重
    state_dict = torch.load(MODEL_PATH, map_location='cpu')

    # 取出 recons_net 部分
    recons_dict = {k.replace('recons_net.', ''): v
                for k, v in state_dict.items()
                if k.startswith('recons_net.')}

    model = EndoDepthNet(**params)  # 按原来的构造参数实例化

    # 加载筛选出来的权重
    model.load_state_dict(state_dict)

    logging.info(
        f'Network:\n'
        f'\tNum conv: {NUM_CONV}\n'
        f'\tNum channels: {NUM_CHANNELS}\n'
        f'\tIn channels: {IN_CHANNELS}\n'
    )
    
    # ====================== 装载模型 =====================


    # ====================== 执行预测 =====================

    # ====================== 执行预测 ======================

    sum_time = 0.0
    idx = 0
    model.to(DEVICE)
    model.eval()

    with torch.no_grad():
        with torch.autocast(DEVICE.type if DEVICE.type != 'mps' else 'cpu', enabled=AMP):

            # GPU 预热
            for batch in infer_loader:
                images = batch['image'].to(DEVICE)
                _ = model(images)
                break  # 只跑一次预热

            for batch in infer_loader:
                images = batch['image'].to(DEVICE)
                file_names = batch['file_name']

                torch.cuda.synchronize()   # 确保前面的操作完成
                start_time = time.time()

                pred_depth = torch.exp(model(images)) - EPS

                torch.cuda.synchronize()   # 等待 GPU 完全完成
                end_time = time.time()

                duration = end_time - start_time
                sum_time += duration

                logging.info(f'Batch inference ended, avg {duration / pred_depth.size(0):.3f}s per pic')

                # 保存预测结果
                for i in range(pred_depth.size(0)):
                    depth_np = pred_depth[i].squeeze(0).cpu().numpy().astype(np.float16)
                    idx += 1
                    save_path = SAVE_DIR / file_names[i].replace('.npy', '_predicted_depth.npy')
                    np.save(save_path, depth_np)
                    # logging.info(f'{idx} / {len(infer_set)} infered depth saved')

                    # if file_names[i] == "00090.npy" \
                    # or file_names[i] == "00330.npy" \
                    # or file_names[i] == "00432.npy" : 
                    # # if file_names[i] == "00003.npy" or file_names[i] == "00024.npy" \
                    # # or file_names[i] == "00076.npy" or file_names[i] == "00122.npy" \
                    # # or file_names[i] == "00174.npy" or file_names[i] == "00180.npy" \
                    # # or file_names[i] == "00203.npy" or file_names[i] == "00053.npy":

                    #     gt_dp_path = os.path.join(DEPTH_DIR, file_names[i].replace('.npy', '_depth.npy'))
                    #     gt_depth = np.load(gt_dp_path).astype(np.float32)

                    #     save_path1 = SAVE_DIR_IMG / file_names[i].replace('.npy', '_cmos.npy')
                    #     save_path2 = SAVE_DIR_IMG / file_names[i].replace('.npy', '_depth.npy')

                    #     depth_np[gt_depth <= 0] = 0  # 将无效区域的预测深度设为0
                    #     # vmin, vmax = np.percentile(gt_depth, [1, 99])
                    #     # plt.imsave(save_path2, depth_np, cmap='magma', vmin=vmin, vmax=vmax)

                    #     # plt.imsave(save_path1, images[i].permute(1, 2, 0).cpu().numpy())
                    #     np.save(save_path1, images[i].permute(1, 2, 0).cpu().numpy())
                    #     np.save(save_path2, depth_np)

    logging.info(f'Total time: {sum_time:.3f}s, avg {sum_time / len(infer_set):.3f}s per pic')
