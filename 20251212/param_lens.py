'''
使用波动光学仿真的透镜，参数化为可训练的变量
输入：原始图像
输出：模拟的CMOS上的图像
'''

import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np

import utils.functions as uf
import logging


# 产生额外相位延迟的相位板，返回一个投射后的光场
class PhasePlate():
    def __init__(self,
                 wave_lengths,
                 height_map,
                 refractive_indexs,
                 height_tolerance=None,
                 lateral_tolerance=None):
        '''
        wave_lengths: 波长，[C]
        height_map: 透镜高度图, [H, W]
        refractive_indexs: 波长对应的折射率，[C]
        height_tolerance=None,
        lateral_tolerance=None:
        '''
        self.wave_lengths = wave_lengths
        self.height_map = height_map
        self.refractive_indexs = refractive_indexs
        self.height_tolerance = height_tolerance
        self.lateral_tolerance = lateral_tolerance

        self._build()   # 某些变量类型未知，在第一次调用时才知道

    
    def _build(self):
        if self.height_tolerance is not None:
            noise = (torch.rand_like(self.height_map) * 2 - 1) * self.height_tolerance
            self.height_map = self.height_map + noise
            logging.info(f"Phase plate with manufacturing tolerance {self.height_tolerance:.2e}")

        # [1, C, H, W]
        self.phase_shifts = uf.phaseshifts_from_height_map(
            self.height_map,
            self.wave_lengths,
            self.refractive_indexs
        )

    
    def __call__(self, input_field):
        if not torch.is_complex(input_field):
            input_field = input_field.to(torch.complex64)
        # 都是复指数形式表示
        return input_field * self.phase_shifts



# 生成一个特定表示的相位板并进行光场传播
class HeightMapElement(nn.Module):
    def __init__(self, resolution, mode='pixel', n_basis=None,
             wave_lengths=None, refractive_indexs=None,
             height_tolerance=None, height_map_regularizer=None,
             frequency_range=0.8):
        """
        Args:
            mode (str): 'pixel' | 'zernike' | 'fourier'
            n_basis (int): 'zernike'模式下的基底数量.
            frequency_range (float): 'fourier'模式下，控制学习的频率范围 (0到1)。
                                    值越小，生成的高度图越平滑。
       """
        super().__init__()
        self.mode = mode
        self.height = resolution[0]
        self.width = resolution[1]
        self.wave_lengths = wave_lengths
        self.refractive_indexs = refractive_indexs
        self.height_tolerance = height_tolerance
        self.height_map_regularizer = height_map_regularizer

        if self.mode == 'pixel':
            # 像素模式：每个像素都是一个可学习参数
            init = torch.zeros(1, 1, self.height, self.width, dtype=torch.float32) # [B, C, H, W]
            self.params = nn.Parameter(init)
            self.register_buffer('bases', None)

        elif self.mode == 'zernike':
            # Zernike模式：学习基底的线性组合系数
            bases = uf.generate_zernike_bases(n_basis, self.height, self.width)
            self.register_buffer('bases', bases.to(torch.float32))
            # 初始化为小的随机值或零
            self.params = nn.Parameter(torch.ones(bases.shape[0], dtype=torch.float32) * 1e-3)
        
        elif self.mode == 'fourier':
            # 新模式：直接在频域学习傅里叶系数
            if self.height != self.width:
                raise ValueError("fourier 模式当前要求 height == width")
            
            # 计算频域参数的尺寸
            side_length = self.height
            freq_dim = int(side_length * frequency_range)
            
            # 创建实部和虚部的可学习参数
            # 初始化为0，确保初始高度图是平坦的
            fourier_vars_real = torch.zeros(1, 1, freq_dim, freq_dim, dtype=torch.float32)
            fourier_vars_imag = torch.zeros(1, 1, freq_dim, freq_dim, dtype=torch.float32)

            self.params_real = nn.Parameter(fourier_vars_real)
            self.params_imag = nn.Parameter(fourier_vars_imag)
            
            # 计算填充量，用于将低频系数放置到完整的频域网格中心
            self.padding_width = (side_length - freq_dim) // 2
            
        else:
            raise ValueError("mode 必须是 'pixel', 'zernike' 或 'fourier_freq'")

    def forward(self, input_field):
        """
        input_field: [B, C, H, W] 复振幅场
        返回: 相位板调制后的光场和正则化项
        """
        if self.mode == 'pixel':
            # 使用ReLU确保高度为非负
            height_map = self.params.squeeze(0).squeeze(0) # [H, W]
        elif self.mode == 'zernike':
            # 使用ReLU确保高度为非负
            height_map = torch.einsum('b, bhw -> hw', self.params, self.bases)
        
        elif self.mode == 'fourier':
            # 组合实部和虚部，形成复数形式的傅里叶系数
            fourier_coeffs = torch.complex(self.params_real, self.params_imag)
            
            # 将学习的低频系数填充到完整的频域网格的中心
            fourier_coeffs_padded = F.pad(fourier_coeffs,
                                        [self.padding_width, self.padding_width,
                                        self.padding_width, self.padding_width])
            
            # 进行ifftshift和逆傅里叶变换，得到空间域的高度图
            height_map_complex = torch.fft.ifft2(torch.fft.ifftshift(fourier_coeffs_padded))
            
            # 使用ReLU确保高度为非负
            height_map = height_map_complex.real.squeeze(0).squeeze(0) # [H, W]
        # print(height_map.shape)

        # 构建相位板并调制
        phaseplate = PhasePlate(
            wave_lengths=self.wave_lengths,
            height_map=height_map,
            refractive_indexs=self.refractive_indexs,
            height_tolerance=self.height_tolerance
        )

        if self.height_map_regularizer is not None:
            reg = self.height_map_regularizer(height_map)
        else:
            reg = torch.tensor(0.0, device=input_field.device)

        return phaseplate(input_field), reg  
    
        # 打印参数
    def __repr__(self):
        # 创建一个更简洁的基础信息字符串
        info = f'mode={self.mode}, height={self.height}, width={self.width}'
        # 获取由辅助函数生成的详细参数/缓冲区列表
        details = uf.get_detailed_repr(self)
        # 将它们组合起来
        return f'HeightMapElement({info})\n{details}'



# 一个普通的固定的透镜,不再依赖近轴近似条件
class FixedLens:
    def __init__(self, wave_resolution, aperture_size, focal_length, pixel_size):
        """ 
        wave_resolution: [H, W] 
        aperture_size: aperture size in meter 
        focal_length: scalar 
        """
        self.grid_size = min(wave_resolution)
        self.radius = aperture_size / 2
        self.focal_length = focal_length

        x = torch.linspace(-self.grid_size*pixel_size/2, self.grid_size*pixel_size/2, self.grid_size)
        xx, yy = torch.meshgrid(x, x, indexing='ij')
        self.r2 = xx**2 + yy**2
        self.lens_mask = (self.r2 <= (self.radius)**2).float()

    def __call__(self, input_field, wave_lengths):
        """ 
        input_field: [K, L, H, W] 复振幅 
        wave_lengths: [L] 
        """
        target_device = input_field.device
        wave_nos = (2.0 * torch.pi / torch.as_tensor(wave_lengths, dtype=torch.float32)).view(1, -1, 1, 1).to(device=target_device)

        # 精确球面相位
        lens_phase = - wave_nos * (torch.sqrt(self.focal_length**2 + self.r2.to(target_device)) - self.focal_length)
        lens_phase = lens_phase * self.lens_mask.to(target_device)

        t_lens = torch.exp(1j * lens_phase)
        out_field = t_lens * input_field * self.lens_mask.to(target_device)

        return out_field



# 完整波动光学系统设置
class OpticalSystemSetup(nn.Module):
    def __init__(self,
                 plate_mode,
                 plate_n_bias,
                 plate_tolerance,
                 plate_regularizer,
                 wave_resolution,
                 wave_lengths,
                 sensor_distance,
                 sensor_resolution,
                 optical_pixel_size,
                 sensor_pixel_size,
                 refractive_indexs,
                 focal_lens,
                 aperture_size,
                 frequency_range=0.5,
                 noise_model=uf.gaussian_noise,
                 use_planar_incidence=True,
                 depth_bins=None,
                 distance_plate_lens=None,
                 target_device=None):
        '''
        plate_mode: 光学板表示模式, str: 'pixel' | 'fourier' | 'zernike'
        plate_n_bias: 光学板表示项数, int
        plate_tolerance: 高度容差, float
        plate_regularizer: 正则项
        wave_resolution: 波前分辨率，[H, W]
        wave_lengths: [L]
        sensor_distance: scalar
        sensor_resolution: [H, W]
        optical_pixel_size: 光学仿真的像素大小
        sensor_pixel_size: 传感器的像素大小
        refractive_indexs: [L]
        focal_length: scalar
        aperture_size: 光圈大小
        resolution_factor: 光学仿真分辨率相对于传感器分辨率的倍率，scalar
        frequency_range: 傅里叶模式的频率范围
        noise_model: function
        use_planar_incidence: 是否使用平面波入射，否则球面波
        depth_bins: 物体距离光学系统的深度，离散值, [K]
        distance_plate_lens: 相位板和透镜之间的距离, scalar
        '''
        super().__init__()
        self.target_decive = target_device

        # 板和透镜设置
        self.plate_mode = plate_mode
        self.plate_n_bias = plate_n_bias
        self.plate_regularizer = plate_regularizer
        self.plate_tolerance = plate_tolerance
        self.distance_plate_lens = distance_plate_lens
        self.focal_length = focal_lens
        self.aperture_size = aperture_size
        self.frequency_range = frequency_range

        # CMOS设置
        self.sensor_pixel_size = sensor_pixel_size
        self.sensor_distance = sensor_distance
        self.sensor_resolution = sensor_resolution
        self.noise_model = noise_model

        # 光线设置
        self.wave_lengths = wave_lengths
        self.refractive_indexs = refractive_indexs
        self.depth_bins = depth_bins
        self.optical_pixel_size = optical_pixel_size

        # 波动光学仿真设置
        self.wave_resolution = wave_resolution

        # 模式设置
        self.use_planar_incidence = use_planar_incidence

        # 创建相位板
        self.optical_plate = HeightMapElement(resolution=self.wave_resolution,
                                                mode=self.plate_mode,
                                                n_basis=self.plate_n_bias,
                                                wave_lengths=self.wave_lengths,
                                                refractive_indexs=[1.52, 1.52, 1.52], # 固定折射率
                                                height_tolerance=self.plate_tolerance,
                                                height_map_regularizer=self.plate_regularizer,
                                                frequency_range=self.frequency_range)

        # 创建固定的透镜
        self.lens = FixedLens(self.wave_resolution, self.aperture_size, self.focal_length, self.optical_pixel_size)

        
    # 得到psf
    def compute_psf_and_reg(self):
        target_device = self.target_decive

        # 平面波入射
        if self.use_planar_incidence:
            wave_before_lens = torch.ones(self.wave_resolution, dtype=torch.float32, device=target_device)  # [H, W]
        else:
            H, W = self.wave_resolution
            # 传播到光学元件前的波， [K, L, H, W]
            wave_before_lens = uf.get_spherical_wavefront(self.wave_resolution, 
                                                                     self.optical_pixel_size,
                                                                     self.wave_lengths,
                                                                     self.depth_bins,
                                                                     device=target_device)

        # 传播过透镜的波，[K, L, H, W]
        wave_after_lens = self.lens(wave_before_lens, self.wave_lengths)


        # 传播到相位板前的波，[K, L, H, W]
        wave_before_plate = uf.propagate_exact(wave_after_lens, 
                                               self.distance_plate_lens,
                                               self.optical_pixel_size, 
                                               self.wave_lengths)

        # 传播过相位板的波，[K, L, H, W]
        wave_after_plate, phase_reg = self.optical_plate(wave_before_plate)

        # 传播到CMOS上的波
        wave_in_cmos = uf.propagate_exact(wave_after_plate, 
                                            self.sensor_distance,
                                            self.optical_pixel_size,
                                            self.wave_lengths,
                                            self.refractive_indexs
                                            )

        # 在高分辨率下计算强度
        high_res_psfs = uf.get_intensities(wave_in_cmos)
        # -------------------------- 到此为止 以上全是高分辨率PSF -----------------------------

        # 检查是否需要下采样
        downsampled_psfs = uf.downsample_psf(
            high_res_psf=high_res_psfs,
            target_sensor_res=self.sensor_resolution,
            optical_pixel_size=self.optical_pixel_size,
            sensor_pixel_size=self.sensor_pixel_size
        )
        final_psfs = downsampled_psfs

        
        # 对加窗后的PSF进行能量归一化
        sum_of_psfs = torch.sum(final_psfs, dim=(-2, -1), keepdim=True)
        psfs_finalized = final_psfs / (sum_of_psfs + 1e-9) # 加上小量防止除以0

        # 返回, [K, L, H, W]
        return psfs_finalized, phase_reg


    # 得到传感器上的图像
    def get_cmos_image(self,
                       image_batch,
                       psfs,
                       noise_sigma=0.05,
                       depth_map=None):
        '''
        imag_batch: [B, C, Hi, Wi]
        noise_sigma: scalar
        depth_map: [B, 1, Hi, Wi], 离散深度图
        otfs: [K, L, Hp, Wp]
        '''

        # 判断使用哪种卷积方式
        if depth_map is not None:
            # 有深度图，使用深度相关卷积
            cmos_image = uf.depth_depend_conv(image_batch, psfs, depth_map)
        else:
            # 没有深度图，使用第一个PSF进行标准卷积
            cmos_image = uf.img_psf_conv(image_batch, psfs[0])

        cmos_image = torch.clip(cmos_image, 0.0, 1.0)
        
        # 加噪声
        noisy_image = self.noise_model(cmos_image, noise_sigma)

        # 归一化
        noisy_image = torch.clip(noisy_image, 0.0, 1.0)

        return noisy_image
