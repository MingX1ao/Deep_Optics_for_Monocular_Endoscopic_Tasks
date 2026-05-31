'''
项目使用到但是不常用的辅助函数库
'''

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import abc
import logging

# 生成一组指定大小的Zernike基底
def generate_zernike_bases(n_modes, height, width):
    """
    生成前n_modes个Zernike基 [n_modes, H, W]
    """
    y = torch.linspace(-1, 1, height)
    x = torch.linspace(-1, 1, width)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    rho = torch.sqrt(xx**2 + yy**2)
    theta = torch.atan2(yy, xx)
    bases = []

    count = 0
    n = 0
    while count < n_modes:
        for m in range(-n, n+1, 2):
            if count >= n_modes:
                break
            R = torch.zeros_like(rho)
            for k in range((n - abs(m)) // 2 + 1):
                c = ((-1) ** k) * math.factorial(n - k) / (
                    math.factorial(k)
                    * math.factorial((n + abs(m)) // 2 - k)
                    * math.factorial((n - abs(m)) // 2 - k)
                )
                R += c * rho ** (n - 2 * k)
            Z = torch.zeros_like(rho)
            mask = rho <= 1.0
            if m >= 0:
                Z[mask] = R[mask] * torch.cos(m * theta[mask])
            else:
                Z[mask] = R[mask] * torch.sin(abs(m) * theta[mask])
            bases.append(Z)
            count += 1
        n += 1

    return torch.stack(bases)  # [n_modes, H, W]


# 生成一组傅里叶基
def generate_fourier_bases(n_basis, height, width):
    """
    简单二维Fourier基 [n_basis, H, W]
    """
    y = torch.linspace(-math.pi, math.pi, height)
    x = torch.linspace(-math.pi, math.pi, width)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    bases = []
    for k in range(1, n_basis+1):
        bases.append(torch.sin(k*xx) * torch.sin(k*yy))
    return torch.stack(bases)  # [n_basis,H,W]




# Laplace滤波
def laplacian_filter(a_tensor):
    '''
    a_tensor: [B, C, H, W]
    '''
    target_device = a_tensor.device
    kernel = torch.tensor([[1, 1, 1],
                           [1, -8, 1],
                           [1, 1, 1]], dtype=torch.float32, device=target_device)

    # reshape 成 conv2d 所需的形状 [out_channels, in_channels, kH, kW]
    C = a_tensor.shape[1]
    kernel = kernel.view(1, 1, 3, 3)      # [1,1,3,3]
    kernel = kernel.repeat(C, 1, 1, 1)    # [C,1,3,3]

    filtered = F.conv2d(a_tensor, kernel, 
                        bias=None, stride=1, 
                        padding=1, groups=C)
    # 这里groups=C是使用了深度卷积，即在卷积过程中三个通道独立，kernel = [out, 1, kH, KW]
    # 而普通卷积groups=1，是三个通道混合，此时kernel = [out, in, kH, KW]

    return filtered


# Laplace L1 正则化
def laplace_l1_regularizer(scale=1e5):
    '''
    scale: 控制正则化强度，=0关闭
    '''
    # if torch.allclose(scale, 0.):
    #     logging.info("Scale of zero disables the laplace_l1_regularizer.")

    def laplace_l1(a_tensor):
        '''
        a_tensor: [B, C, H, W]
        '''
        if a_tensor.dim() == 2:
            a_tensor = a_tensor.unsqueeze(0).unsqueeze(0)
        laplace_filtered = laplacian_filter(a_tensor)

        # 去掉边缘 1 像素
        laplace_filtered = laplace_filtered[:, :, 1:-1, 1:-1]
        # L1 norm
        l1_norm = scale * laplace_filtered.abs().mean()
        return l1_norm

    return laplace_l1


# Laplace L2 正则化
def laplace_l2_regularizer(scale=1e5):
    '''
    scale: 控制正则化强度，=0关闭
    '''
    # if np.allclose(scale, 0.):
    #     logging.info("Scale of zero disables the laplace_l1_regularizer.")

    def laplace_l2(a_tensor):
        '''
        a_tensor: [B, C, H, W]
        '''
        if a_tensor.dim() == 2:
            a_tensor = a_tensor.unsqueeze(0).unsqueeze(0)

        laplace_filtered = laplacian_filter(a_tensor)
        # 去掉边缘 1 像素
        laplace_filtered = laplace_filtered[:, :, 1:-1, 1:-1]
        # L2 norm，可以不开根号，更稳定
        l2_norm = scale * laplace_filtered.square().mean()
        return laplace_l2
    

# 光线由于透镜厚度产生的相位偏移
def phaseshifts_from_height_map(height_map, wave_lengths, refractive_indexs):
    '''
    height_map: 透镜的高度图，[H, W]
    wave_lengths: 光波长,[c]
    refractive_indexs: 透镜折射率[C]
    由于这是要更新的参数，需要在tensor上计算
    '''
    
    # 转为tensor
    if not isinstance(wave_lengths, torch.Tensor):
        wave_lengths = torch.tensor(wave_lengths, dtype=height_map.dtype, device=height_map.device)
    if not isinstance(refractive_indexs, torch.Tensor):
        refractive_indexs = torch.tensor(refractive_indexs, dtype=height_map.dtype, device=height_map.device)

    # [1, C, 1, 1]
    delta_N = (refractive_indexs - 1).view(1, -1, 1, 1)

    # [1, C, 1, 1]
    wave_number = (2.0 * torch.pi / wave_lengths).view(1, -1, 1, 1)

    # [1, C, H, W] 广播计算相位
    phi = wave_number * delta_N * height_map.unsqueeze(0).unsqueeze(1)

    # 返回复振幅
    return torch.exp(1j * phi)  # [1, C, H, W]


# 计算相位差对应的光程差
def calc_one_delta_optical_length(wave_lengths, refractive_index):
    if not isinstance(wave_lengths, torch.Tensor):
        wave_lengths = torch.tensor(wave_lengths)
    if not isinstance(refractive_index, torch.Tensor):
        refractive_index = torch.tensor(refractive_index)

    delta_N = refractive_index - 1.
    wave_number = 2. * torch.pi / wave_lengths
    delta_optical_length = (2. * torch.pi) / (wave_number * delta_N)
    return delta_optical_length



# 将PSF变为OTF，后者是PSF在频域上的表示
def psf2otf(input_filter):
    '''
    input_filter : [C, H, W]
    '''
    c, fh, fw = input_filter.shape

    # 填充为以其最大边长为边长的正方形
    if fh != fw:
        square_dim = max(fh, fw)
        pad_h = square_dim - fh
        pad_w = square_dim - fw
        
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        # 将非正方形的PSF填充为正方形
        square_psf = F.pad(input_filter, (pad_left, pad_right, pad_top, pad_bottom))
    else:
        square_psf = input_filter
    
    # 计算OTF
    square_otf = torch.fft.fft2(torch.fft.ifftshift(square_psf, dim=(-2, -1)), dim=(-2, -1))
    otf_shifted = torch.fft.fftshift(square_otf, dim=(-2, -1))

    # 剪裁回fh, fw大小
    top = (otf_shifted.shape[-2] - fh) // 2
    left = (otf_shifted.shape[-1] - fw) // 2
    otf_cropped_shifted = otf_shifted[:, top:top + fh, left:left + fw]
    final_otf = torch.fft.ifftshift(otf_cropped_shifted, dim=(-2, -1))

    return final_otf

# 输入图像和PSF做卷积，产生解码器的输入
def img_psf_conv(img, psf, otf=None):
    '''
    img: [B, C, H, W]
    psf: [L, H, W]
    otf: [L, H, W]
    '''
    B, C, H, W = img.shape

    img_fft = torch.fft.fft2(img, dim=(-2,-1))  # [B, C, H, W]

    if otf is None:
        otf = psf2otf(psf)  # [L, H, W]

    # multiply each channel
    result_fft = img_fft * otf[None, :, :, :]

    result = torch.fft.ifft2(result_fft, dim=(-2,-1)).real

    return result


# 在不同深度的PSF与原始图像的卷积
def depth_depend_conv(image_batch, psfs, disc_depth_map):
    '''
    image_batch: [B, C, H, W]
    psfs: [K, L, H, W]
    depth_map: [K, 1, H, W]
    '''
    B, C, H, W = image_batch.shape
    dtype = image_batch.dtype

    disc_depth_map = disc_depth_map.to(torch.long)
    if disc_depth_map.shape[1] == 1:
        disc_depth_map = disc_depth_map.expand(-1, C, -1, -1)  # [B, C, H, W]

    zeros_tensor = torch.zeros_like(image_batch, dtype=dtype)

    blurred_imgs = []       # [K, B, C, H, W]
    for depth_idx, psf in enumerate(psfs):
        # convolution for this depth index
        blurred_img = img_psf_conv(image_batch, psf)  # [B, C, H, W]

        # build condition mask
        condition = (disc_depth_map == depth_idx)

        # select pixels belonging to this depth
        blurred_imgs.append(torch.where(condition, blurred_img, zeros_tensor))

    # sum over all depths
    result = torch.stack(blurred_imgs, dim=0).sum(dim=0)    # [B, C, H, W]
    return result


# 获取球面波波前
def get_spherical_wavefront(resolution,
                            pixel_size,
                            wave_lengths,
                            source_distances,
                            device=None):
    '''
    resolution: [H, W]，平面采样点数
    pixel_size: 单个像素的物理尺寸
    wave_lengths: [L] 波长
    source_distances: [K] 光源到平面的距离
    '''
    # 转为 torch
    source_distances = torch.as_tensor(source_distances, dtype=torch.float32, device=device)  # [K]
    pixel_size = torch.as_tensor(pixel_size, dtype=torch.float32, device=device)
    wave_lengths = torch.as_tensor(wave_lengths, dtype=torch.float32, device=device)  # [n]

    K = source_distances.numel()
    n = wave_lengths.numel()
    H, W = resolution

    # 中心为原点的像素索引
    x_idx, y_idx = np.mgrid[-H//2:H//2, -W//2:W//2].astype(np.float32)  # [H, W]
    x = torch.from_numpy(x_idx).to(device) * pixel_size  # [H, W]
    y = torch.from_numpy(y_idx).to(device) * pixel_size  # [H, W]

    # curvature: [K, H, W]
    curvature = torch.sqrt(x**2 + y**2 + source_distances[:, None, None]**2)

    # wave numbers: [n, 1, 1]
    wave_nos = 2.0 * np.pi / wave_lengths[:, None, None]

    # phase: [K, n, H, W] 利用广播
    phi = curvature[:, None, :, :] * wave_nos[None, :, :, :]

    # 振幅 1/curvature: [K, 1, H, W] -> 广播到 [K, n, H, W]
    amp = 1.0 / curvature[:, None, :, :]

    # 复振幅波前
    wavefront = amp * torch.exp(1j * phi)

    return wavefront  # [K, n, H, W]


def downsample_psf(high_res_psf, target_sensor_res, optical_pixel_size, sensor_pixel_size):
    """
    基于物理像素尺寸的比例，通过上采样至最小公倍分辨率再下采样的方式，
    稳健地将高分辨率PSF转换为传感器分辨率。

    Args:
        high_res_psf (torch.Tensor): [K, L, H_wave, W_wave], 高分辨率PSF。
        target_sensor_res (tuple or list): 目标传感器的像素数量 [H_sensor, W_sensor]。
        optical_pixel_size (float): 光学仿真像素大小。
        sensor_pixel_size (float): 传感器像素大小。

    Returns:
        torch.Tensor: 下采样并裁剪后，匹配传感器分辨率的PSF。
    """
    K, L, H_wave, W_wave = high_res_psf.shape
    device = high_res_psf.device
    
    # 直接使用 F.interpolate 的 scale_factor
    scale_factor = optical_pixel_size / sensor_pixel_size

    # 计算重采样后的目标尺寸
    target_dim = int(round(H_wave * scale_factor))
    
    resampled_square = F.interpolate(high_res_psf, 
                                     size=(target_dim, target_dim),
                                     mode='area') # 'area' is crucial for anti-aliasing downsampling
    
    H_down, W_down = resampled_square.shape[-2:]

    # --- 3. 中心裁剪或填充至目标传感器分辨率 ---
    target_H, target_W = target_sensor_res

    if H_down < target_H or W_down < target_W:
        # 如果重采样后的尺寸小于目标，需要填充
        pad_H_total = target_H - H_down
        pad_W_total = target_W - W_down
        pad_top = pad_H_total // 2
        pad_bottom = pad_H_total - pad_top
        pad_left = pad_W_total // 2
        pad_right = pad_W_total - pad_left
        final_psf = F.pad(resampled_square, (pad_left, pad_right, pad_top, pad_bottom), mode='constant', value=0)
        


    else:
        # 正常情况是中心裁剪
        top = (H_down - target_H) // 2
        left = (W_down - target_W) // 2
        final_psf = resampled_square[:, :, top:top + target_H, left:left + target_W]
        # 对最终尺寸的PSF应用平滑窗函数，并重新归一化
        K, L, H, W = final_psf.shape
        
        # 创建一个与PSF尺寸匹配的二维余弦窗
        # 使用 torch.linspace 创建归一化坐标 [-1, 1]
        # 需要保证正圆形
        if H > W:
            y = torch.linspace(-H/W, H/W, H, device=final_psf.device)
            x = torch.linspace(-1, 1, W, device=final_psf.device)
        else:
            y = torch.linspace(-1, 1, H, device=final_psf.device)
            x = torch.linspace(-W/H, W/H, W, device=final_psf.device)

        yy, xx = torch.meshgrid(y, x, indexing='ij')
        
        # 计算到中心的半径
        r = torch.sqrt(xx**2 + yy**2)
        
        # 创建一个平滑的余弦衰减窗
        window = torch.cos(r * (torch.pi / 2))
        
        # 确保半径大于1的区域严格为0
        window[r > 1] = 0
        window = window.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]

        # 将窗应用到所有PSF上
        final_psf = final_psf * window

    # --- 4. 最终归一化 ---
    # 确保能量守恒
    sum_of_psf = torch.sum(final_psf, dim=(-2, -1), keepdim=True)
    final_psf_normalized = final_psf / (sum_of_psf)

    return final_psf_normalized



# 获取归一化场强
def get_intensities(input_field):
    return torch.square(torch.abs(input_field)) / torch.sum(torch.square(torch.abs(input_field)))



# 产生高斯噪声
def gaussian_noise(image, std=0.001):
    noise = torch.randn_like(image) * std
    return image + noise



# 光场传播的基类
class Propagation(abc.ABC):
    def __init__(self, 
                 input_shape, 
                 distance, 
                 physical_pixel,
                 wave_lengths):
        '''
        input_shape: 图像的形状，[K, L, H, W]
        distance: 光源距离
        physical_pixel: 每个像素的物理大小
        wave_lengths: 波长，[L]
        '''
        self.input_shape = input_shape
        self.distance = distance
        self.wave_lengths = wave_lengths
        self.wave_numbers = 2. * torch.pi / wave_lengths
        self.physical_pixel = physical_pixel
        super().__init__()

    @abc.abstractmethod
    def _propagate(self, input_field):
        '''
        仿真光场传播过程
        '''
    def __call__(self, input_field, n=None):
        return self._propagate(input_field, n)
    

class ExactAsmPropagation(Propagation): # 改个名字以示区别
    def _propagate(self, input_field, n=None):
        """
        Propagate the input_field using angular spectrum method.
        n: refractive index for each wavelength, shape = (num_wavelengths,)
        If None, defaults to 1.0 for all wavelengths.
        """
        B, C, H_orig, W_orig = input_field.shape
        device = input_field.device

        # Padding
        Hpad, Wpad = H_orig//2, W_orig//2
        H, W = H_orig + 2 * Hpad, W_orig + 2 * Wpad
        padded_input = F.pad(input_field, (Wpad, Wpad, Hpad, Hpad))

        # Create frequency grid
        y = torch.arange(-H // 2, H // 2, device=device)
        x = torch.arange(-W // 2, W // 2, device=device)
        fy, fx = torch.meshgrid(y, x, indexing='ij')
        fx = torch.fft.ifftshift(fx) / (self.physical_pixel * W)
        fy = torch.fft.ifftshift(fy) / (self.physical_pixel * H)

        # Wavelengths
        wave_lengths = torch.as_tensor(self.wave_lengths, device=device, dtype=torch.float32)

        # Handle n
        if n is None:
            n = torch.ones_like(wave_lengths, device=device, dtype=torch.float32)
        else:
            n = torch.as_tensor(n, device=device, dtype=torch.float32)
        n = n[None, :, None, None]  # reshape for broadcasting over B,H,W

        wave_lengths = wave_lengths[None, :, None, None]

        # (n/λ)^2
        k_div_2pi_sq = (n / wave_lengths) ** 2

        # fx^2 + fy^2
        f_sq = fx**2 + fy**2

        # (n/λ)^2 - (fx^2 + fy^2)
        term_in_sqrt = k_div_2pi_sq - f_sq

        # Mask evanescent waves
        mask = (term_in_sqrt > 0).to(torch.float32)

        # kz = 2π * sqrt(...)
        kz = 2 * torch.pi * torch.sqrt(torch.abs(term_in_sqrt))

        # Propagation kernel
        H_kernel = torch.exp(1j * kz * self.distance) * mask
        H_kernel = H_kernel.to(torch.complex64)

        # Fourier propagation
        objFT = torch.fft.fft2(padded_input)
        outFT = objFT * H_kernel
        out_field = torch.fft.ifft2(outFT)

        # Remove padding
        return out_field[:, :, Hpad:Hpad + H_orig, Wpad:Wpad + W_orig]
    


# 基于精确传播
def propagate_exact(input_field,
                      distance,
                      physical_pixel,
                      wave_lengths,
                      refractive_indexs=None):
    '''
    input_field: [K, L, H, W]
    distance: scalar, pixel length in meter
    physical_pixel: scalar
    wave_lengths: [L]
    '''

    input_shape = input_field.shape
    propagate = ExactAsmPropagation(input_shape=input_shape, 
                                   distance=distance, 
                                   physical_pixel=physical_pixel, 
                                   wave_lengths=wave_lengths)
    out_field = propagate(input_field, refractive_indexs)
    return out_field        # [K, L, H, W]



# 打印详细信息
def get_detailed_repr(module: nn.Module, indent_level=0):
    """
    为任何 nn.Module 生成一个详细的、包含参数和缓冲区的字符串表示。
    """
    indent = '  ' * indent_level
    child_indent = '  ' * (indent_level + 1)
    
    # 模块自己的名字
    repr_str = module.__class__.__name__ + '(\n'

    # 打印子模块
    for name, child in module._modules.items():
        if child is not None:
            child_repr = get_detailed_repr(child, indent_level + 1)
            repr_str += f'{child_indent}({name}): {child_repr}\n'

    # 打印可学习参数 (Parameters)
    for name, param in module._parameters.items():
        if param is not None:
            repr_str += (f'{child_indent}({name}): Parameter containing: '
                         f'tensor(shape={list(param.shape)}, '
                         f'dtype={param.dtype}, '
                         f'requires_grad={param.requires_grad})\n')
            
    # 打印缓冲区 (Buffers) - 非可学习的状态张量
    for name, buf in module._buffers.items():
        if buf is not None:
            repr_str += (f'{child_indent}({name}): Buffer containing: '
                         f'tensor(shape={list(buf.shape)}, '
                         f'dtype={buf.dtype})\n')

    repr_str += indent + ')'
    return repr_str


def get_depth_indices(continuous_depth_map, depth_bins):
    """
    将连续深度图转换为离散类别索引
    """
    if not isinstance(depth_bins, torch.Tensor):
        depth_bins = torch.tensor(depth_bins, device=continuous_depth_map.device, dtype=continuous_depth_map.dtype)
    
    if continuous_depth_map.dim() == 4:
        continuous_depth_map = continuous_depth_map.squeeze(1)

    if len(depth_bins) > 1:
        boundaries = (depth_bins[:-1] + depth_bins[1:]) / 2
    else:
        boundaries = torch.tensor([], device=depth_bins.device, dtype=depth_bins.dtype)

    indices = torch.bucketize(continuous_depth_map, boundaries, right=False)
    return indices # [B, H, W]


# 边缘抗混敝
def create_antialiased_circular_mask(
    height: int, 
    width: int, 
    radius: float, 
    device: torch.device = None
) -> torch.Tensor:
    """
    在一个矩形网格上创建一个边缘经过抗混叠处理的圆形掩模。
    """
    bund = 5

    y_idx = torch.arange(height, device=device, dtype=torch.float32)
    x_idx = torch.arange(width, device=device, dtype=torch.float32)
    
    y_centered_idx = y_idx - (height - 1) / 2.0
    x_centered_idx = x_idx - (width - 1) / 2.0
    yy, xx = torch.meshgrid(y_centered_idx, x_centered_idx, indexing='ij')
    
    r = torch.sqrt(xx**2 + yy**2)
    
    # 创建基础掩模并计算过渡区域
    mask = torch.zeros((height, width), device=device, dtype=torch.float32)
    
    # 内部区域
    mask[r <= radius-bund] = 1.0
    
    # 过渡带
    transition_zone = (r > radius - bund) & (r <= radius + bund)
    
    # 在过渡带内进行线性插值
    mask[transition_zone] = (radius - r[transition_zone]) / 2 / bund + 0.5
    
    return mask