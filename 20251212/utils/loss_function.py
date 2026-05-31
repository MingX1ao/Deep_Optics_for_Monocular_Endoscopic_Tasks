import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

class LossUtils:
    """
    工具类：封装通用的梯度计算和软反光检测逻辑
    """
    @staticmethod
    def gradient_x(img: torch.Tensor) -> torch.Tensor:
        gx = img[:, :, :, :-1] - img[:, :, :, 1:]
        return F.pad(gx, (0, 1, 0, 0))

    @staticmethod
    def gradient_y(img: torch.Tensor) -> torch.Tensor:
        gy = img[:, :, :-1, :] - img[:, :, 1:, :]
        return F.pad(gy, (0, 0, 0, 1))

    @staticmethod
    def compute_soft_reflection_map(image: torch.Tensor, temp=20.0) -> torch.Tensor:
        """计算软反光概率图"""
        # 亮度 Y
        Y = (0.299 * image[:, 0:1]**2.2 + 
             0.587 * image[:, 1:2]**2.2 + 
             0.114 * image[:, 2:3]**2.2) ** (1/2.2)

        # 软阈值
        prob_bright = torch.sigmoid((Y - 0.85) * temp)

        return prob_bright



# ==============================================================================
# 适用于稠密深度图 (合成数据)
# ==============================================================================
class DenseDepthLoss(nn.Module):
    def __init__(self, 
                 w_l1=1.0, 
                 w_grad=1.0, 
                 depth_range: list[float] = None,
                 roi_weight=5.0, # ROI区域的权重倍数
                 beta=0.1):
        super().__init__()
        self.w_l1 = w_l1
        self.w_grad = w_grad
        self.roi_weight = roi_weight
        self.beta = beta
        
        if depth_range:
            self.depth_range = torch.log(torch.tensor(depth_range))
        else:
            self.depth_range = None

    def forward(self, pred_depth: torch.Tensor, gt_depth: torch.Tensor):
        
        # 基础权重为 1.0
        weight_map = torch.ones_like(gt_depth)
        
        # 如果定义了工作范围，增加该范围内的权重
        if self.depth_range is not None:
            range_min = self.depth_range[0].to(gt_depth.device)
            range_max = self.depth_range[1].to(gt_depth.device)
            
            roi_mask = (gt_depth >= range_min) & (gt_depth <= range_max)
            weight_map[roi_mask] = self.roi_weight

        # 归一化
        weight_sum = weight_map.sum() + 1e-6

        # smooth L1 Loss
        L_pixel = F.smooth_l1_loss(pred_depth, gt_depth, beta=self.beta, reduction='none')
        L_pixel = (L_pixel * weight_map).sum() / weight_sum

        # Gradient Loss
        grad_pred_x = LossUtils.gradient_x(pred_depth)
        grad_pred_y = LossUtils.gradient_y(pred_depth)
        grad_gt_x = LossUtils.gradient_x(gt_depth)
        grad_gt_y = LossUtils.gradient_y(gt_depth)

        L_grad_x = torch.abs(torch.exp(-grad_gt_x) * grad_pred_x)
        L_grad_y = torch.abs(torch.exp(-grad_gt_y) * grad_pred_y)
        L_grad = (L_grad_x + L_grad_y) * weight_map  # 同样应用 ROI 权重
        L_grad = L_grad.sum() / weight_sum

        # === 总损失 ===
        total_loss = (self.w_l1 * L_pixel +
                      self.w_grad * L_grad)

        return total_loss, {
            "dense_l1": L_pixel.item(),
            "dense_grad": L_grad.item()
        }



# ==============================================================================
# 适用于稀疏深度图
# ==============================================================================
class SparseDepthLoss(nn.Module):
    def __init__(self, 
                 w_sparse=1.0, 
                 w_smooth=1.0,
                 depth_range: list[float] = None,
                 roi_weight=5.0, 
                 beta=0.1):
        super().__init__()
        self.w_sparse = w_sparse
        self.w_smooth = w_smooth
        self.roi_weight = roi_weight
        self.beta = beta
        
        if depth_range:
            self.depth_range = torch.log(torch.tensor(depth_range))
        else:
            self.depth_range = None

    def forward(self, pred_depth: torch.Tensor, gt_depth: torch.Tensor, image: torch.Tensor):
        
        device = image.device
        
        # SCARED
        dataset_mean = torch.tensor([136.8467108/255.0, 92.66655782/255.0, 107.38089526/255.0], device=device).view(1, 3, 1, 1)
        dataset_std = torch.tensor([56.6034892/255.0, 54.73729874/255.0, 61.06290023/255.0], device=device).view(1, 3, 1, 1)

        image = image * dataset_std + dataset_mean

        # 防止浮点误差
        image = image.clamp(0.0, 1.0)


        # 基础有效性 Mask (过滤 0 和 NaN, 在 dataloader 中被处理为 ln2e)
        valid_mask = gt_depth < 1

        # 构建权重图 (Weight Map)
        weight_map = torch.ones_like(gt_depth)
        if self.depth_range is not None:
            range_min = self.depth_range[0].to(gt_depth.device)
            range_max = self.depth_range[1].to(gt_depth.device)
            roi_mask = (gt_depth >= range_min) & (gt_depth <= range_max)
            weight_map[roi_mask] = self.roi_weight
        
        # 无效点的权重必须强制为 0
        weight_map[~valid_mask] = 0.0
        
        weight_sum = weight_map.sum() + 1e-6

        # plt.imshow(weight_map[0, 0].detach().cpu().numpy())
        # plt.title('mask')
        # plt.show()

        # 稀疏监督
        diff = F.smooth_l1_loss(pred_depth, gt_depth, beta=self.beta, reduction='none')
        L_sparse = (diff * weight_map).sum() / weight_sum

        gray = image.mean(dim=1, keepdim=True)
        grad_img_x = torch.abs(LossUtils.gradient_x(gray))
        grad_img_y = torch.abs(LossUtils.gradient_y(gray))
        
        weight_image_x = torch.exp(-grad_img_x)
        weight_image_y = torch.exp(-grad_img_y)

        # 预测梯度
        grad_pred_x = torch.abs(LossUtils.gradient_x(pred_depth))
        grad_pred_y = torch.abs(LossUtils.gradient_y(pred_depth))

        L_smooth = (weight_image_x * grad_pred_x + weight_image_y * grad_pred_y).mean()

        # === 总损失 ===
        total = (self.w_sparse * L_sparse + self.w_smooth * L_smooth)

        return total, {
            "sparse_l1": L_sparse.item(),
            "smooth_soft": L_smooth.item()
        }
    