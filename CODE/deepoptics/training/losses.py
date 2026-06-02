import torch
import torch.nn as nn
import torch.nn.functional as F


def gradient_x(tensor: torch.Tensor) -> torch.Tensor:
    grad = tensor[:, :, :, :-1] - tensor[:, :, :, 1:]
    return F.pad(grad, (0, 1, 0, 0))


def gradient_y(tensor: torch.Tensor) -> torch.Tensor:
    grad = tensor[:, :, :-1, :] - tensor[:, :, 1:, :]
    return F.pad(grad, (0, 0, 0, 1))


class DenseDepthLoss(nn.Module):
    def __init__(
        self,
        w_l1: float = 1.0,
        w_grad: float = 1.0,
        depth_range_m: list[float] | None = None,
        roi_weight: float = 5.0,
        beta: float = 0.1,
    ):
        super().__init__()
        self.w_l1 = w_l1
        self.w_grad = w_grad
        self.roi_weight = roi_weight
        self.beta = beta
        self.depth_range_log = torch.log(torch.tensor(depth_range_m)) if depth_range_m else None

    def forward(self, pred_depth_log: torch.Tensor, gt_depth_log: torch.Tensor) -> torch.Tensor:
        weight = torch.ones_like(gt_depth_log)
        if self.depth_range_log is not None:
            depth_range = self.depth_range_log.to(gt_depth_log.device)
            roi = (gt_depth_log >= depth_range[0]) & (gt_depth_log <= depth_range[1])
            weight[roi] = self.roi_weight

        weight_sum = weight.sum().clamp_min(1e-6)
        pixel = F.smooth_l1_loss(pred_depth_log, gt_depth_log, beta=self.beta, reduction="none")
        pixel = (pixel * weight).sum() / weight_sum

        pred_grad = gradient_x(pred_depth_log).abs() + gradient_y(pred_depth_log).abs()
        gt_grad = gradient_x(gt_depth_log).abs() + gradient_y(gt_depth_log).abs()
        grad = (torch.exp(-gt_grad) * pred_grad * weight).sum() / weight_sum
        return self.w_l1 * pixel + self.w_grad * grad


class SparseDepthLoss(nn.Module):
    def __init__(
        self,
        w_sparse: float = 1.0,
        w_smooth: float = 1.0,
        depth_range_m: list[float] | None = None,
        roi_weight: float = 5.0,
        beta: float = 0.1,
    ):
        super().__init__()
        self.w_sparse = w_sparse
        self.w_smooth = w_smooth
        self.roi_weight = roi_weight
        self.beta = beta
        self.depth_range_log = torch.log(torch.tensor(depth_range_m)) if depth_range_m else None

    def forward(self, pred_depth_log: torch.Tensor, gt_depth_log: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        valid = gt_depth_log < 1
        weight = torch.ones_like(gt_depth_log)
        if self.depth_range_log is not None:
            depth_range = self.depth_range_log.to(gt_depth_log.device)
            roi = (gt_depth_log >= depth_range[0]) & (gt_depth_log <= depth_range[1])
            weight[roi] = self.roi_weight
        weight[~valid] = 0.0
        weight_sum = weight.sum().clamp_min(1e-6)

        sparse = F.smooth_l1_loss(pred_depth_log, gt_depth_log, beta=self.beta, reduction="none")
        sparse = (sparse * weight).sum() / weight_sum

        gray = image.mean(dim=1, keepdim=True)
        image_weight_x = torch.exp(-gradient_x(gray).abs())
        image_weight_y = torch.exp(-gradient_y(gray).abs())
        smooth = image_weight_x * gradient_x(pred_depth_log).abs() + image_weight_y * gradient_y(pred_depth_log).abs()
        return self.w_sparse * sparse + self.w_smooth * smooth.mean()
