import os
import glob
import re
import numpy as np
from tqdm import tqdm
import logging
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import torchvision.transforms.functional as F_trans
import torch.nn.functional as F

import matplotlib.pyplot as plt


class ImageWithDepth_Dataset(Dataset):

    def __init__(self, image_dir, depth_dir, amp, mode):
        super().__init__()
        self.depth_dir = depth_dir
        self.mode = mode
        self.amp = amp
        self.dtype = np.float16 if self.amp else np.float32
        
        # 获取所有图像的路径，并进行自然数排序
        unsorted_paths = glob.glob(os.path.join(image_dir, '*.npy'))
        if not unsorted_paths:
            raise FileNotFoundError(f"错误：在图像目录 {image_dir} 中未找到任何 .npy 文件。")
        self.image_paths = self.natural_sort(unsorted_paths)
    
        # 预定义Sobel算子核
        sobel_kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]])
        sobel_kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]])
        self.sobel_kernel_x = sobel_kernel_x.reshape(1, 1, 3, 3)
        self.sobel_kernel_y = sobel_kernel_y.reshape(1, 1, 3, 3)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        # 获取并加载图像
        image_path = self.image_paths[index]
        image_np = np.load(image_path).astype(self.dtype)
        
        # 确保图像格式为 [C, H, W]
        if image_np.ndim == 3 and image_np.shape[2] == 3: # H, W, C
            image_np = image_np.transpose(2, 0, 1) # -> C, H, W
        elif not (image_np.ndim == 3 and image_np.shape[0] == 3):
             raise ValueError(f"图像 {os.path.basename(image_path)} 的形状不正确，应为 [3, H, W] 或 [H, W, 3]。")
        
        if self.mode == 'TRAIN':
            # 获取并加载对应的深度图
            base_name = os.path.basename(image_path)
            depth_name = base_name.replace('.npy', '_depth.npy') 
            depth_path = os.path.join(self.depth_dir, depth_name)
            
            if not os.path.exists(depth_path):
                raise FileNotFoundError(f"找不到与 {image_path} 对应的深度图: {depth_path}")
                
            depth_np = np.load(depth_path).astype(self.dtype)
            
            # wash depth data
            depth_np[depth_np >= 0.2] = 2 * torch.e
            depth_np[depth_np <= 0.0] = 2 * torch.e
            # depth_mean = np.mean(depth_np[(depth_np >= 0.0) & (depth_np <= 0.2)])
            # depth_np[depth_np >= 0.2] = depth_mean
            # depth_np[depth_np <= 0.0] = depth_mean

            # 为深度图增加一个通道维度，以匹配模型输出 [1, H, W]
            if depth_np.ndim == 2:
                depth_np = np.expand_dims(depth_np, axis=0)
            
            # 将Numpy数组转换为Torch Tensor
            image_tensor = torch.from_numpy(image_np) / 255.0
            depth_tensor = torch.log(torch.from_numpy(depth_np) + 1e-8)

            return {
                    'image': image_tensor, 
                    'depth': depth_tensor,
                    'index': base_name,
                   }
            

        elif self.mode == 'INFERENCE':
            # 将Numpy数组转换为Torch Tensor
            image_tensor = torch.from_numpy(image_np) / 255.0
            file_name = os.path.basename(image_path)

            return {'image': image_tensor, 'file_name': file_name}
        

        else:
            raise ValueError(f"Wrong mode, only 'TRAIN' and 'INFERENCE' are accepted")

    @staticmethod
    def natural_sort(l): 
        convert = lambda text: int(text) if text.isdigit() else text.lower() 
        alphanum_key = lambda key: [convert(c) for c in re.split('([0-9]+)', key)] 
        return sorted(l, key=alphanum_key)
    
