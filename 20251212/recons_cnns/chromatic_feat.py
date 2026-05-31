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

# 色差差异模块
class ChromaticDifferenceBlock(nn.Module):
    def __init__(self, in_planes, out_channels):
        super().__init__()
        # 定义固定的 Sobel 算子用于提取梯度
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
        
        # 输入: 3对组合(RG, GB, RB) * 2个方向(x, y) = 6通道
        # 输出: 提取的色差特征
        self.conv1 = nn.Conv2d(6, in_planes, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(4, in_planes, eps=EPS)
        self.conv2 = nn.Conv2d(in_planes, out_channels, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        # x: [B, 3, H, W]
        # 分离通道
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        
        # 计算梯度
        rx = F.conv2d(r, self.sobel_x, padding=1)
        ry = F.conv2d(r, self.sobel_y, padding=1)
        gx = F.conv2d(g, self.sobel_x, padding=1)
        gy = F.conv2d(g, self.sobel_y, padding=1)
        bx = F.conv2d(b, self.sobel_x, padding=1)
        by = F.conv2d(b, self.sobel_y, padding=1)
        
        # R - G
        d_rg_x, d_rg_y = rx - gx, ry - gy
        # G - B
        d_gb_x, d_gb_y = gx - bx, gy - by
        # R - B
        d_rb_x, d_rb_y = rx - bx, ry - by
        
        diffs = torch.cat([d_rg_x, d_rg_y, d_gb_x, d_gb_y, d_rb_x, d_rb_y], dim=1)
        
        # 特征提取
        out = self.conv2(self.act(self.gn1(self.conv1(diffs))))
        return out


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
class EndoDepthNet(nn.Module):
    def __init__(self, num_conv=2, num_channels=32, in_channels=3):
        '''
        num_conv: 每一层卷积次数
        num_channels: 每一层层数基数，中间层都是它的倍数
        in_channels: 输入图像通道数
        '''
        super().__init__()

        self.num_conv = num_conv
        self.num_channels = num_channels
        self.in_channels = in_channels

        # 色差提取器
        self.chromatic_diff_block = ChromaticDifferenceBlock(in_planes=num_channels, out_channels=num_channels)

        # 编码器（下采样路径）
        self.encoder0 = conv_block(num_conv, in_channels, num_channels)
        self.pool0 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.encoder1 = conv_block(num_conv, num_channels*2, num_channels*2)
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

        # 色差特征提取
        chromatic_diff_feat = self.chromatic_diff_block(X)

        # 编码器路径
        if dataset_mean is not None and dataset_std is not None:
            X_norm = (X - dataset_mean) / dataset_std
        X_down0_pre = self.encoder0(X_norm)
        X_feated = torch.cat((X_down0_pre, chromatic_diff_feat), dim=1)
        X_down0 = self.pool0(X_feated)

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

        X_out = self.output(X_up0)

        return X_out



if __name__ == "__main__":
    # 简单的测试代码
    import time

    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    # 模拟输入 (Batch=1, RGB, 576, 1024)
    img = torch.randn(1, 3, 576, 1024).to(DEVICE)
    
    model = EndoDepthNet().to(DEVICE)
    print(f"Model Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")
    
    # 预热
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            _ = model(img)
            
        # 测速
        torch.cuda.synchronize()
        start = time.time()
        for i in range(10):
            output = model(img)
        torch.cuda.synchronize()
        end = time.time()
        
    print(f"Output shape: {output.shape}")
    print(f"Inference Time: {(end-start)*100:.2f} ms")