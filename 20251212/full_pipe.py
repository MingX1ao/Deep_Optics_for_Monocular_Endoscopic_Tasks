import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from utils import functions as uf
from param_lens import OpticalSystemSetup
from recons_cnns.baseline import U_net as EndoDepthNet
# from recons_cnns.chromatic_feat import EndoDepthNet

def display4(original, changed, ori_rgb, rgb):
    vmin = min(original.min(), changed.min())
    vmax = max(original.max(), changed.max())

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(original, cmap='turbo', vmin=vmin, vmax=vmax)
    axes[0].set_title('GT')
    axes[0].axis('off')
    axes[1].imshow(changed, cmap='turbo', vmin=vmin, vmax=vmax)
    axes[1].set_title('pred')
    axes[1].axis('off')
    axes[2].imshow(ori_rgb)
    axes[2].set_title('ori_RGB')
    axes[2].axis('off')
    axes[3].imshow(rgb)
    axes[3].set_title('cmos_RGB')
    axes[3].axis('off')
    plt.tight_layout()
    plt.show()



# 完整的模型
class End2EndOptical(nn.Module):
    def __init__(self,
                 # -------- 光学系统参数 --------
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
                 # -------- 深度重建参数 -------
                 num_conv=2, 
                 num_channels=64, 
                 in_channels=3,
                 target_device=None,
                 dataset_mean=None,
                 dataset_std=None):
        '''
        参数的含义见各自定义
        '''
        super().__init__()

        # 初始化光学系统
        self.optical = OpticalSystemSetup(plate_mode,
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
                                          frequency_range,
                                          noise_model,
                                          use_planar_incidence,
                                          depth_bins,
                                          distance_plate_lens,
                                          target_device)
        
        # 初始化重建网络
        self.recons_net = EndoDepthNet(num_conv, num_channels, in_channels)

        # 注册标准化参数 buffer (会自动随模型移动到 GPU)
        if dataset_mean is not None and dataset_std is not None:
            self.register_buffer('dataset_mean', torch.tensor(dataset_mean).view(1, 3, 1, 1))
            self.register_buffer('dataset_std', torch.tensor(dataset_std).view(1, 3, 1, 1))
        else:
            self.dataset_mean = None
            self.dataset_std = None

    def forward(self, image_batch, psfs, depth_map=None):
        '''
        image_batch: [B, C, H, W]
        psfs: [K, C, H, W]
        depth_map: [B, 1, H, W], 连续的未经处理的原始深度图
        '''
        
        if depth_map is None:
            raise ValueError("depth map is empty")

        # 获取用于卷积的硬掩膜索引
        hard_mask_indices = uf.get_depth_indices(depth_map, np.log(self.optical.depth_bins))
     
        # 得到CMOS图像, [B, 3, H, W], 0-1
        cmos_img = self.optical.get_cmos_image(image_batch, psfs, depth_map=hard_mask_indices.unsqueeze(1))     

        # 重建深度
        pred_depth = self.recons_net(cmos_img, self.dataset_mean, self.dataset_std)
        # pred_depth = cmos_img

        # display4(depth_map[0, 0].cpu().numpy(), 
        #          hard_mask_indices[0].cpu().numpy(),
        #         #  pred_depth[0, 0].detach().cpu().numpy(),
        #          image_batch.permute(0, 2, 3, 1)[0].cpu().numpy(),
        #          cmos_img.permute(0, 2, 3, 1)[0].cpu().detach().numpy(),
        # )
        # 返回预测值和目标值
        return pred_depth, cmos_img