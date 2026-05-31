# %%
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import glob
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import torch
from scipy.interpolate import griddata


# ================= 配置路径 =================
IMAGE_DIR = Path(r"/data/WangJH/dataset/final_dataset/train/realexp/RGB")
# IMAGE_DIR = Path(r"/data/WangJH/dataset/CMOS")
DEPTH_DIR = Path(r"/data/WangJH/dataset/final_dataset/train/realexp/DEPTH")
PREDICTED_DIR = Path(r"/data/WangJH/dataset/pred")
SAVE_DIR = Path(r"/data/WangJH/dataset/pred_visualization")

if not SAVE_DIR.exists():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

def display_paper_style(gt, pred, rgb, filename):
    """
    修复版：增加了类型安全检查和数值范围打印
    """
    # 1. 强制转为 float32 防止 float16 溢出
    gt = np.asarray(gt).astype(np.float32)
    pred = np.asarray(pred).astype(np.float32)
    rgb = np.asarray(rgb)

    # 2. 创建有效掩码 (排除 0, NaN, 和 Inf)
    # np.isfinite 会同时排除 NaN 和 Inf
    valid_mask = (gt > 0) & (np.isfinite(gt))
    
    # 如果没有有效像素，直接跳过
    if np.sum(valid_mask) == 0:
        print(f"Error: {filename} - GT is empty or all invalid!")
        return

    # 3. 安全计算动态色阶
    try:
        valid_pixels = gt[valid_mask]
        
        vmin = np.percentile(valid_pixels, 1)
        vmax = np.percentile(valid_pixels, 99)
        
            
    except Exception as e:
        print(f"Error calculating percentile: {e}")
        vmin, vmax = 0, 1

    # 4. 准备绘图数据
    gt_plot = gt.copy()
    gt_plot[~valid_mask] = np.nan  

    pred_masked = pred.copy()
    pred_masked[~valid_mask] = np.nan 

    # 5. 设置绘图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    cmap = plt.get_cmap('magma')
    cmap.set_bad(color='black') 

    # --- Subplot 1: GT ---
    im1 = axes[0].imshow(gt_plot, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0].set_title('GT_DEPTH', fontsize=14)
    axes[0].axis('off')

    # --- Subplot 2: Pred ---
    im2 = axes[1].imshow(pred_masked, cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title(f'Pred_DEPTH', fontsize=14)
    axes[1].axis('off')
    
    # --- Subplot 3: RGB ---
    axes[2].imshow(rgb)
    axes[2].set_title('ORI_RGB', fontsize=14)
    axes[2].axis('off')

    plt.suptitle(f"{filename}", fontsize=10)
    plt.tight_layout()
    # plt.show()
    # 保存图像完整的图像
    plt.savefig(os.path.join(SAVE_DIR, filename.replace('_predicted_depth.npy', '_visualization.png')), dpi=300)
    plt.close()

if __name__ == '__main__':

    pred_paths = sorted(glob.glob(os.path.join(PREDICTED_DIR, '*.npy')))

    i = 0

    for pred_path in pred_paths:
        base_name = os.path.basename(pred_path)
        # if base_name == "00003_predicted_depth.npy" or base_name == "00153_predicted_depth.npy" \
        # or base_name == "00229_predicted_depth.npy" or base_name == "00317_predicted_depth.npy" \
        # or base_name == "00423_predicted_depth.npy" or base_name == "00426_predicted_depth.npy": 
        # if base_name == "00003_predicted_depth.npy" or base_name == "00024_predicted_depth.npy" \
        # or base_name == "00076_predicted_depth.npy" or base_name == "00122_predicted_depth.npy" \
        # or base_name == "00174_predicted_depth.npy" or base_name == "00180_predicted_depth.npy" \
        # or base_name == "00203_predicted_depth.npy" or base_name == "00053_predicted_depth.npy":

        i = i + 1
        if i % 1 == 0:
            gt_name = base_name.replace('_predicted_depth.npy', '_depth.npy')
            rgb_name = base_name.replace('_predicted_depth.npy', '.npy')
            
            gt_path = os.path.join(DEPTH_DIR, gt_name)
            rgb_path = os.path.join(IMAGE_DIR, rgb_name)
            
            if not os.path.exists(gt_path):
                continue

            print(f"Processing: {base_name}")

            # 加载数据并立即转 float32
            gt = np.load(gt_path).astype(np.float32)
            # gt = fill_depth_colorization(gt, gt > 0)
            pred = np.load(pred_path).astype(np.float32)
            

            if pred.ndim == 3:
                pred = np.squeeze(pred)

            # ================= 核心修正：更稳健的中值缩放 =================
            # 同样加上 isfinite 检查
            mask_valid = (gt > 0) & (np.isfinite(gt))
            
            if np.sum(mask_valid) > 10: 
                gt_median = np.median(gt[mask_valid])
                pred_median = np.median(pred[mask_valid])
                
                if pred_median > 1e-6: # 防止除以0
                    s = gt_median / pred_median
                    # pred *= s
                    print(f"  -> Scale Factor: {s:.4f}")
                else:
                    print("  -> Warning: Pred median too small.")
            
            # 加载 RGB
            rgb_raw = np.load(rgb_path)
            if rgb_raw.max() <= 1.0:
                rgb_raw = rgb_raw * 255.0
            
            if rgb_raw.shape[0] == 3:
                rgb = torch.from_numpy(rgb_raw).permute(1, 2, 0).numpy().astype(np.uint8)
            else:
                rgb = rgb_raw.astype(np.uint8)

            if rgb_name == "00220.npy":
                display_paper_style(gt, pred, rgb, base_name)
# %%
