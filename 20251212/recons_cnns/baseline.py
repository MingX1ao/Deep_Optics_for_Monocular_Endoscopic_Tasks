'''
5层的U-net网络，用于深度重建
输入：虚拟传感器得到的图像
输出：重建的深度图
'''

import torch
import torch.nn as nn
from torch.nn import functional as F

# ========= 参数设置 ===========
EPS = 1e-8

# ========= 初始化参数 =========

def init_weight(m):
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)    # 初始化权重
        if m.bias is not None:
            nn.init.zeros_(m.bias)          # 初始化偏置


# ========= 网络定义 =========

# 单个conv_block，可以组成encoder和decoder
class conv_block(nn.Module):
    def __init__(self, num_conv, in_channels, out_channels):
        super().__init__()
        layers = []
        for i in range(num_conv):
            in_c = in_channels if i == 0 else out_channels
            layers.append(nn.Conv2d(in_c, out_channels, kernel_size=3, padding=1))
            layers.append(nn.GroupNorm(num_groups=32, num_channels=out_channels, eps=EPS))
            layers.append(nn.ReLU(inplace=True))
        
        self.conv_block = nn.Sequential(*layers)

    def forward(self, X):
        return self.conv_block(X)
    
# 单个ENCODER
class ENCODER(nn.Module):
    def __init__(self, num_conv, in_channels, out_channels):
        super().__init__()
        self.block = conv_block(num_conv, in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # 使用MaxPool2d
        self.sqe = nn.Sequential(self.block, self.pool)

    def forward(self, X):
        return self.sqe(X)
    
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
    
# U-net
class U_net(nn.Module):
    def __init__(self, num_conv, num_channels, in_channels, dataset_mean=None, dataset_std=None, device=None):
        '''
        num_conv: 每一层卷积次数
        num_channels: 每一层层数基数，中间层都是它的倍数
        in_channels: 输入图像通道数
        '''
        super().__init__()
        self.num_conv = num_conv
        self.num_channels = num_channels
        self.in_channels = in_channels
        self.dataset_mean = torch.tensor(dataset_mean).view(1, 3, 1, 1).to(device=device)
        self.dataset_std = torch.tensor(dataset_std).view(1, 3, 1, 1).to(device=device)
        self.DEVICE = device


        # 编码器（下采样路径）
        self.encoder0 = conv_block(num_conv, in_channels, num_channels)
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


    def forward(self, X):
        if self.dataset_mean is not None and self.dataset_std is not None:
            # 标准化输入
            X = (X - self.dataset_mean) / self.dataset_std

        # 编码器路径
        X_down0_pre = self.encoder0(X)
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
        # 修正：确保每一层都使用对应的解码器和跳跃连接
        X_up3 = self.decoder3(X_bottom, X_down3_pre)
        X_up2 = self.decoder2(X_up3, X_down2_pre)
        X_up1 = self.decoder1(X_up2, X_down1_pre)
        X_up0 = self.decoder0(X_up1, X_down0_pre)

        X_out = self.output(X_up0)

        return X_out



if __name__ == "__main__":
    import time
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X = torch.randn(1, 3, 576, 1024).to(device=DEVICE)
    model = U_net(num_conv=2, num_channels=32, in_channels=3).to(device=DEVICE)
    print(model) # 打印模型结构
    # 预热（重要，第一次 GPU 调用会包含编译和内存分配开销）
    for _ in range(10):
        _ = model(X)

    # 测试推理时间
    torch.cuda.synchronize()  # 确保前面的操作完成
    start = time.time()
    out = model(X)
    torch.cuda.synchronize()  # 等待 GPU 完全执行完
    end = time.time()
    print(f'Inference time: {end - start:.4f} s')