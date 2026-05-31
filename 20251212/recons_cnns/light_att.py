'''
用于深度重建
输入：虚拟传感器得到的图像
输出：重建的深度图
'''

import torch
import torch.nn as nn
from torch.nn import functional as F

import time
import matplotlib.pyplot as plt
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ========= 参数设置 ===========
EPS = 1e-8

# ========= 初始化参数 =========
def init_weight(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
        if m.weight.requires_grad:
            nn.init.kaiming_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    elif isinstance(m, nn.GroupNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)

# ========= 网络定义 =========

# 单个conv_block，可以组成encoder和decoder
class conv_block(nn.Module):
    def __init__(self, num_conv, in_channels, out_channels, kernel_size=3):
        super().__init__()
        layers = []
        for i in range(num_conv):
            in_c = in_channels if i == 0 else out_channels
            layers.append(nn.Conv2d(in_c, out_channels, kernel_size=kernel_size, padding=kernel_size//2))
            layers.append(nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=EPS))
            layers.append(nn.ReLU(inplace=True))
        
        self.conv_block = nn.Sequential(*layers)

    def forward(self, X):
        return self.conv_block(X)
    
    
# 单个DECODER
class DECODER(nn.Module):
    def __init__(self, num_conv, in_channels, skip_channels, out_channels, up_mode='bilinear'):
        super().__init__()
        self.up_mode = up_mode
        
        # 上采样 + 1x1卷积
        self.upsample = nn.Upsample(scale_factor=2, mode=up_mode, align_corners=False)
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

        # 拼接后再卷积
        self.block = conv_block(num_conv, out_channels + skip_channels, out_channels)

    def forward(self, X_in, X_shortcut):
        X_in = self.upsample(X_in)
        X_in = self.conv1x1(X_in)
        X_in = F.leaky_relu(X_in, inplace=True)

        # 拼接skip connection
        X = torch.cat((X_in, X_shortcut), dim=1)
        return self.block(X)
    
# 空间注意力
class SpatialAtt(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, X):
        max_pooled = torch.max(X, dim=1, keepdim=True)[0]       # 不要下标
        mean_pooled = torch.mean(X, dim=1, keepdim=True)

        cat = torch.cat([max_pooled, mean_pooled], dim=1)
        covned = self.conv(cat)

        spatial_att = torch.sigmoid(covned) * self.gamma
        out = spatial_att * X + X
        return out



# 空间注意力
class LightSpatialAtt(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.local_conv = nn.Conv2d(in_channels, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, X:torch.Tensor):
        V = (0.299*X[:, 0]**2.2 + 0.587*X[:, 1]**2.2 + 0.114*X[:, 2]**2.2).unsqueeze(1) ** (1/2.2)
        max_pooled = torch.max(X, dim=1, keepdim=True)[0]       # 不要下标
        mean_pooled = torch.mean(X, dim=1, keepdim=True)

        X_in = torch.cat([max_pooled, mean_pooled, V], dim=1)
        light_att = torch.sigmoid(self.local_conv(X_in))


        # plt.imshow(att[0, 0].detach().cpu().numpy(), cmap='turbo')
        # plt.title('ATT MAP')
        # plt.axis('off')
        # plt.show()

        return light_att


    
# 完整网络
class EndoDepthNet(nn.Module):
    def __init__(self, num_conv, num_channels, in_channels):
        '''
        num_conv: 每一层卷积次数
        num_channels: 每一层层数基数，中间层都是它的倍数
        in_channels: 输入图像通道数
        '''
        super().__init__()

        self.num_conv = num_conv
        self.num_channels = num_channels
        self.in_channels = in_channels

        # 特征提取
        self.spatial_att = LightSpatialAtt(in_channels)
        self.feat_conv = conv_block(1, in_channels, num_channels, kernel_size=7)
        
        # 编码器（下采样路径）
        self.encoder0 = conv_block(num_conv, num_channels, num_channels)
        self.pool0 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder1 = conv_block(num_conv, num_channels, num_channels*2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder2 = conv_block(num_conv, num_channels*2, num_channels*4)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder3 = conv_block(num_conv, num_channels*4, num_channels*8)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 瓶颈层
        self.bottom = conv_block(num_conv, num_channels*8, num_channels*16)

        # 解码器（上采样路径）
        self.decoder3 = DECODER(num_conv, num_channels*16, num_channels*8, num_channels*8)
        self.decoder2 = DECODER(num_conv, num_channels*8, num_channels*4, num_channels*4)
        self.decoder1 = DECODER(num_conv, num_channels*4, num_channels*2, num_channels*2)
        self.decoder0 = DECODER(num_conv, num_channels*2, num_channels, num_channels)

        # 输出层
        self.output = nn.Conv2d(num_channels, 1, kernel_size=1) # 使用1x1卷积进行最终输出

        self.apply(init_weight)


    def forward(self, X, dataset_mean=None, dataset_std=None):    
        # 特征提取
        light_att = self.spatial_att(X)
        if dataset_mean is not None:
            X = (X - dataset_mean) / dataset_std
        
        X = X * light_att + X
        X_atted_feature = self.feat_conv(X)
        
        # 编码器路径
        X_down0_pre = self.encoder0(X_atted_feature)
        X_down0 = self.pool0(X_down0_pre)

        X_down1_pre = self.encoder1(X_down0)
        X_down1 = self.pool1(X_down1_pre)

        X_down2_pre = self.encoder2(X_down1)
        X_down2 = self.pool2(X_down2_pre)

        X_down3_pre = self.encoder3(X_down2)
        X_down3 = self.pool3(X_down3_pre)
        
        # 瓶颈层
        X_bottom = self.bottom(X_down3)

        # 解码器路径
        X_up3 = self.decoder3(X_bottom, X_down3_pre)
        X_up2 = self.decoder2(X_up3, X_down2_pre)
        X_up1 = self.decoder1(X_up2, X_down1_pre)
        X_up0 = self.decoder0(X_up1, X_down0_pre)

        # 1卷积
        X_out = self.output(X_up0)

        return X_out



if __name__ == "__main__":
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X = torch.abs(torch.randn(1, 3, 576, 1024)).to(device=DEVICE)
    model = EndoDepthNet(num_conv=2, num_channels=32, in_channels=3).to(device=DEVICE)
    # 打印模型结构
    print(model)
    # 预热（重要，第一次 GPU 调用会包含编译和内存分配开销）
    for _ in range(10):
        _ = model(X, None, None)

    # 测试推理时间
    # torch.cuda.synchronize()  # 确保前面的操作完成
    start = time.time()
    out = model(X, None, None)
    # torch.cuda.synchronize()  # 等待 GPU 完全执行完
    end = time.time()
    print(f'Inference time: {end - start:.4f} s')