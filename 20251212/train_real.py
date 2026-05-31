# %%
import torch
import numpy as np
import logging
from tqdm import tqdm
from torch.utils.data import DataLoader, random_split
from pathlib import Path
from pathlib import Path

from utils.detect_nan import check_and_clean_gradients
from evaluate import evaluate
from utils.dataloader import ImageWithDepth_Dataset
from utils.operation_function import setup_seed, lr_adjust, TqdmLoggingHandler
from recons_cnns.baseline import U_net

import matplotlib.pyplot as plt
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'


# ================ 参数设置 ==================

# ---------------- 文件路径 ----------------
IMAGE_DIR = Path(r"/data/WangJH/dataset/final_dataset/train/realexp/RGB")
DEPTH_DIR = Path(r"/data/WangJH/dataset/final_dataset/train/realexp/DEPTH")
LOAD_DIR = Path(r"dataset/CHECKPOINT/baseline+pretrain+SL1_changwei.pth")
SAVE_DIR = Path(r"dataset/CHECKPOINT/real_exp")
if not SAVE_DIR.exists():
    SAVE_DIR.mkdir(parents=True)

# --------------- 数据集统计指标 -----------------
# 获取数据集的统计指标，已经得到
# # changwei
dataset_mean = [159.28653593/255.0, 102.76386838/255.0, 78.81136143/255.0]
dataset_std = [55.84643063/255.0, 46.94756794/255.0, 39.04466893/255.0]



# ---------------- 训练参数 ----------------
LR_CNN = 1e-5
BATCH_SIZE = 5                     # 批大小
SEED = 7777                         # 固定种子
WARMUP_EPOCH = 5                 # 热身轮
TOTAL_EPOCH = 30                  # 总轮数
LAMBDA = 1e-6                       # 正则化权重
AMP = False                         # 是否混合精度训练
VAL_DATA_RATE = 10                   # 数据集中用于验证的百分比
NUM_WORKERS = 8                     # 读取数据的线程数
EPS = 1e-8                          # 小量
MODE = 'TRAIN'                      # 训练模式
DEVICE = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")


# ----------------- 网络参数 -----------------
NUM_CONV = 2
NUM_CHANNELS = 32
IN_CHANNELS = 3


# ----------------- 参数字典 ------------------
# 训练参数字典
hyper_param = {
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
    dataset = ImageWithDepth_Dataset(IMAGE_DIR, DEPTH_DIR, AMP, MODE)

    # 划分训练集和验证集
    num_val = int(len(dataset) * VAL_DATA_RATE / 100)
    num_train = len(dataset) - num_val
    train_set, val_set = random_split(dataset, [num_train, num_val], generator=torch.Generator().manual_seed(SEED))
    
    logging.info(f'dataset prepared: {num_train} for training, {num_val} for validation')

    # 生成训练集和验证集
    loader_args = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **loader_args)

    # ======================= 获取数据集 =======================




    # ======================== 模型设置 =========================

    # 模型初始
    model = U_net(num_conv=NUM_CONV, num_channels=NUM_CHANNELS, in_channels=IN_CHANNELS, 
                  dataset_mean=dataset_mean, dataset_std=dataset_std, device=DEVICE)
    logging.info(f'Using device {DEVICE}')

    # 如有则装载预训练模型
    if LOAD_DIR is not None and Path(LOAD_DIR).exists():
        state_dict = torch.load(LOAD_DIR, map_location=DEVICE)
        recons_dict = {k.replace('recons_net.', ''): v
                for k, v in state_dict.items()
                if k.startswith('recons_net.')}
        model.load_state_dict(recons_dict)

        logging.info(f'Model loaded from {LOAD_DIR}')
    
    logging.info(
        f'Network:\n'
        f'\tNum conv: {NUM_CONV}\n'
        f'\tNum channels: {NUM_CHANNELS}\n'
        f'\tIn channels: {IN_CHANNELS}\n'
    )
    
    model.to(device=DEVICE)

    # ======================== 模型设置 ==========================





    # ======================= 初始化训练器 =======================

    # 损失函数初始化
    criterion = torch.nn.SmoothL1Loss(reduction='mean')

    optimizer_groups = [
        {'params': filter(lambda p: p.requires_grad, model.parameters()), 'lr': LR_CNN, 'name': 'cnn'}
    ]

    # 优化器初始化
    optimizer = torch.optim.Adam(optimizer_groups, weight_decay=LAMBDA, foreach=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_adjust(WARMUP_EPOCH, TOTAL_EPOCH))
    grad_scaler = torch.amp.GradScaler(enabled=AMP)

    # 计数器，记录当前训练次数，按batch记
    global_step = 0

    # ======================= 初始化训练器 =======================




    # ========================= 训练网络 =========================

    for epoch in range(1, TOTAL_EPOCH+1):
        model.train()
        epoch_loss = 0
    
        with tqdm(total=num_train, desc=f'Epoch {epoch}/{TOTAL_EPOCH}', unit='batch') as pbar:
            for batch in train_loader:
                images = batch['image'].to(device=DEVICE, non_blocking=True)      # [B, C, H, W]
                gt_depth = batch['depth'].to(device=DEVICE, non_blocking=True)    # [B, 1, H, W]

                # 保证C与模型一致
                assert images.shape[1] == IN_CHANNELS, \
                    f'Expected {IN_CHANNELS} input channels but got {images.shape[1]}'
                
                # 保证深度图是单通道
                assert gt_depth.shape[1] == 1, \
                f'Depth map should have 1 channel, but got {gt_depth.shape[1]}'
                
                # 混合精度训练
                with torch.autocast(DEVICE.type, enabled=AMP):
                    pred_depth = model(images)           # [B, 1, H, W]
                    loss = criterion(pred_depth, gt_depth)
                    # print(loss, loss_dict)
                    
                # 反向传播
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)

                # 检查是否存在NaN
                check_and_clean_gradients(model, clip_value=1.0)

                # 更新参数
                grad_scaler.step(optimizer)
                grad_scaler.update()                
                optimizer.zero_grad(set_to_none=True)
                # 进度条更新，计数器更新
                pbar.update(images.shape[0])
                global_step += 1
                epoch_loss += loss.item()
                pbar.set_postfix(**{'loss': loss.item()})

            # 更新学习率
            scheduler.step()

            # # 验证
            # if epoch % 5 == 0:
            #     val_score = evaluate(model, val_loader, DEVICE, AMP, criterion)
            #     logging.info(f'Validation MAE in ln depth: {val_score}')
            #     logging.info(f"phase plate and cnn lr: {optimizer.param_groups[1]['lr'], optimizer.param_groups[0]['lr']}")

        # 保存模型
        if epoch % 5 == 0 or epoch == TOTAL_EPOCH:
            Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
            state_dict = model.state_dict()
            torch.save(state_dict, str(SAVE_DIR / f'checkpoint_epoch{epoch}.pth'))
            logging.info(f'Checkpoint {epoch} saved!')
    
    # ======================= 训练网络 =======================