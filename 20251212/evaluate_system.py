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


def get_height_map(model):
    # ... (此函数无需修改) ...
    model.eval()
    with torch.no_grad():
        phase_plate_module = model.optical.optical_plate
        if phase_plate_module.mode == 'pixel':
            height_map = phase_plate_module.params.squeeze(0).squeeze(0)
        elif phase_plate_module.mode == 'zernike':
            height_map = torch.einsum('b, bhw -> hw', phase_plate_module.params, phase_plate_module.bases)
            print("Zernike Coeffs (params):", phase_plate_module.params)
        elif phase_plate_module.mode == 'fourier':
            fourier_coeffs = torch.complex(phase_plate_module.params_real, phase_plate_module.params_imag)
            padding = phase_plate_module.padding_width
            fourier_coeffs_padded = F.pad(fourier_coeffs, [padding, padding, padding, padding])
            height_map_complex = torch.fft.ifft2(torch.fft.ifftshift(fourier_coeffs_padded))
            height_map = height_map_complex.real.squeeze(0).squeeze(0)
        else:
            raise ValueError(f"未知的相位板模式: {phase_plate_module.mode}")
    return height_map.cpu().detach().numpy()

# --- [新增] 辅助函数：计算相位图 ---
def get_phase_map_from_height(height_map_np, wavelength, refractive_index):
    """根据高度图、波长和折射率计算相位图（以弧度为单位）。"""
    
    # 转换为 PyTorch 张量以便计算
    height_map_tensor = torch.from_numpy(height_map_np)
    
    # 使用 uf.phaseshifts_from_height_map 计算复数形式的相移
    # 注意：需要将波长和折射率包装成列表或数组
    phase_shifts_complex = uf.phaseshifts_from_height_map(
        height_map_tensor,
        wave_lengths=[wavelength],
        refractive_indexs=[refractive_index]
    )
    
    # 从复数形式提取角度（相位）
    phase_map_tensor = torch.angle(phase_shifts_complex)
    
    # squeeze来移除多余的维度，并转换为Numpy
    return phase_map_tensor.squeeze().numpy()


# --- 主要修改区域 ---
def analyze_and_visualize(model_path, model_params, z_scale_factor=50000):
    """
    加载训练好的模型，并可视化其相位板、PSF和OTF。
    """
    # --- 1. 加载模型 (逻辑不变) ---
    if model_path is not None:
        logging.info("初始化模型结构...")
        model = End2EndOptical(**model_params)
        logging.info(f"从 '{model_path}' 加载已训练的权重...")
        state_dict = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
    else:
        logging.info("未提供模型路径，使用初始化模型进行分析...")
        model = End2EndOptical(**model_params)
    model.to(DEVICE)
    model.eval()
    
    # --- 2. 提取高度图并计算相位图 ---
    logging.info("提取相位板高度图...")
    height_map = get_height_map(model)
    print(f"Height map max: {height_map.max():.3e} m, min: {height_map.min():.3e} m")
    # np.save('height_map', height_map)
    
    # 选择一个中心波长来可视化相位（例如，绿光）
    center_wavelength = model_params['wave_lengths'][1] # 550e-9
    center_refractive_index = model_params['refractive_indexs'][1] # 1.4599
    
    logging.info(f"为波长 {center_wavelength*1e9:.0f} nm 计算相位图...")
    phase_map = get_phase_map_from_height(height_map, center_wavelength, center_refractive_index)

    # --- 2a. [核心修改] 将 2D 高度图和相位图并排绘制 ---
    fig2d, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6)) # 创建一个 1x2 的子图布局
    fig2d.suptitle('Phase Plate Analysis', fontsize=16)

    # 子图1: 高度图
    im1 = ax1.imshow(height_map[600:1000, 600:1000], cmap='viridis')
    ax1.set_title("Height Map (Top View)")
    ax1.set_xlabel("Width (pixels)")
    ax1.set_ylabel("Height (pixels)")
    fig2d.colorbar(im1, ax=ax1, label="Height (meters)", fraction=0.046, pad=0.04)

    # 子图2: 相位图
    # 使用 'twilight_shifted' colormap，它在 -pi 和 pi 处是白色，0处是中间色，非常适合可视化相位
    im2 = ax2.imshow(phase_map[600:1000, 600:1000], cmap='twilight_shifted', vmin=-np.pi, vmax=np.pi)
    ax2.set_title(f"Phase Map (for λ={center_wavelength*1e9:.0f} nm)")
    ax2.set_xlabel("Width (pixels)")
    ax2.set_ylabel("Height (pixels)")
    fig2d.colorbar(im2, ax=ax2, label="Phase (radians)", fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # --- 2b. 3D 曲面图 ---
    logging.info("使用 PyVista 生成 3D 曲面图...")
    h, w = height_map.shape
    plane = pv.Plane(center=(w/2, h/2, 0), i_size=w, j_size=h, i_resolution=w-1, j_resolution=h-1)
    plane.point_data['height'] = height_map.flatten(order='F')
    surface = plane.warp_by_scalar('height', factor=1)
    plotter = pv.Plotter(window_size=[1000, 800])
    plotter.add_mesh(surface, scalars='height', cmap='coolwarm', smooth_shading=True, scalar_bar_args={'title': 'Height (meters)'})
    plotter.set_scale(zscale=z_scale_factor)
    plotter.add_text("3D Surface Plot", font_size=15, position='upper_edge')
    logging.info("正在打开 PyVista 交互式窗口...")
    plotter.show()


    # --- 3. 显式计算并可视化PSF和OTF (替换块：将这段替换原脚本相应部分) ---
    import matplotlib.colors as mcolors

    logging.info("显式计算系统的PSF和OTF...")
    with torch.no_grad():
        psfs_tensor, _ = model.optical.compute_psf_and_reg()
    psfs_np = psfs_tensor.cpu().numpy()
    depth_bins = model.optical.depth_bins
    wave_lengths = model.optical.wave_lengths
    num_depths, num_wavelengths, H_psf, W_psf = psfs_np.shape

    # 只取前三个深度
    num_show_depths = min(3, num_depths)

    # 预先计算所有要显示的 PSF RGB 和 OTF magnitude（log）用于统一归一化和 colorbar 范围
    psf_rgb_list = []
    psf_lum_list = []   # 用于 colorbar 的亮度量（这里用 max over channels）
    otf_lum_list = []   # 用于 OTF colorbar（log 幅值的亮度量）

    for i in range(num_show_depths):
        # 取三个波长通道（假定顺序为 [R, G, B]）
        psf_r = psfs_np[i, 0, :, :]
        psf_g = psfs_np[i, 1, :, :]
        psf_b = psfs_np[i, 2, :, :]
        psf_rgb = np.stack([psf_r, psf_g, psf_b], axis=-1).astype(np.float64)

        # 为计算 OTF，我们先为每个通道单独做 psf -> otf（注意这里使用原始强度，不做 rgb 归一化）
        otf_channels = []
        for c in range(3):
            # 使用 uf.psf2otf （接收 torch Tensor，并返回 complex/real 复数频域）
            otf_tensor = uf.psf2otf(torch.from_numpy(psf_rgb[..., c]).unsqueeze(0))
            otf_np = otf_tensor.squeeze(0).cpu().numpy()
            otf_magnitude = np.abs(otf_np)
            otf_mag_shifted = np.fft.fftshift(otf_magnitude)
            otf_channels.append(otf_mag_shifted)

        otf_rgb = np.stack(otf_channels, axis=-1)

        # 存储：对于显示 PSF 我们需要做统一归一化（使用在下面的 global max）
        psf_rgb_list.append(psf_rgb)
        # 亮度参考：使用每个像素三个通道的最大值作为亮度（便于 colorbar）
        psf_lum_list.append(psf_rgb.max(axis=2))
        # OTF 亮度参考：使用 log 幅值最大值（跨通道）
        otf_lum_list.append(np.max(otf_rgb, axis=2))


    # 开始绘图：2 行 x 3 列（每列对应一个深度）
    fig, axs = plt.subplots(2, num_show_depths, figsize=(5 * num_show_depths, 10))
    fig.suptitle('System Response — Top: PSF (RGB) | Bottom: OTF Magnitude (RGB log) — Depths (left→right)', fontsize=16)

    for col in range(num_show_depths):
        # PSF 显示：先对 RGB 做统一归一化（以该张的最大值），然后显示 RGB
        psf_rgb = psf_rgb_list[col]
        # 防止全零
        psf_max = psf_rgb.max()
        if psf_max <= 0:
            psf_disp = np.clip(psf_rgb, 0, 1)
        else:
            psf_disp = psf_rgb / (psf_max + 1e-12)

        ax_psf = axs[0, col] if num_show_depths > 1 else axs[0]
        ax_psf.imshow(psf_disp[288-25:288+26, 512-25:512+26, :])
        ax_psf.set_title(f'PSF RGB — Depth {col} ({depth_bins[col]:.3f} m)')
        ax_psf.axis('off')

        # OTF 显示：根据之前计算的 otf_rgb（需要重新计算一次 otf_rgb 以保证对应）
        # 这里重新计算以确保变量作用域清晰（或者可以在上面缓存 otf_rgb_list）
        # 重新计算 otf_rgb for column:
        psf_r = psf_rgb_list[col][..., 0]
        psf_g = psf_rgb_list[col][..., 1]
        psf_b = psf_rgb_list[col][..., 2]
        otf_channels = []
        for ch_psf in (psf_r, psf_g, psf_b):
            otf_tensor = uf.psf2otf(torch.from_numpy(ch_psf).unsqueeze(0))
            otf_np = otf_tensor.squeeze(0).cpu().numpy()
            otf_magnitude = np.abs(otf_np)
            otf_mag_shifted = np.fft.fftshift(otf_magnitude)
            otf_channels.append(otf_mag_shifted)
        otf_rgb = np.stack(otf_channels, axis=-1)

        # 归一化 otf_rgb 以便作为 RGB 显示（用当前 otf_rgb 的 min/max）
        otf_min = otf_rgb.min()
        otf_max = otf_rgb.max()
        otf_disp = (otf_rgb - otf_min) / (otf_max - otf_min + 1e-12)

        ax_otf = axs[1, col] if num_show_depths > 1 else axs[1]
        im = ax_otf.imshow(otf_disp)
        ax_otf.set_title(f'OTF Magnitude RGB — Depth {col}')
        ax_otf.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()



if __name__ == "__main__":
    #  --- 参数配置 (与训练时保持一致) ---
    MODEL_PATH = Path(r"/data/WangJH/dataset/CHECKPOINT/baseline+pretrain+SL1_changwei.pth") 
    
    # MODEL_PATH = None
    # ----------------- 网络参数 -----------------
    # ---------- 离散深度 -----------
    NUM_DEPTH_BINS = 3
    MIN_DEPTH = 0.02
    MAX_DEPTH = 0.1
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
    DEVICE = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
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
        'target_device': DEVICE,
        'dataset_mean': dataset_mean,
        'dataset_std': dataset_std
    }

    if MODEL_PATH is not None and not MODEL_PATH.exists():
        raise FileNotFoundError(f"找不到指定的模型文件: {MODEL_PATH}")
        
    Z_AXIS_SCALE = 5e6
    
    analyze_and_visualize(MODEL_PATH, params, z_scale_factor=Z_AXIS_SCALE)


# %%
