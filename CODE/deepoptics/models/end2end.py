import torch
import torch.nn as nn

from deepoptics.optics.math_utils import depth_indices
from deepoptics.optics.system import OpticalSystem

from .unet import UNet


class End2EndOptical(nn.Module):
    def __init__(self, optical: OpticalSystem, reconstruction_net: UNet):
        super().__init__()
        self.optical = optical
        self.reconstruction_net = reconstruction_net

    def forward(self, image: torch.Tensor, depth_log: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        depth_index = depth_indices(depth_log, self.optical.depth_bins_m).unsqueeze(1)
        psfs, phase_regularization = self.optical.compute_psf_and_reg(image.device)
        cmos_image = self.optical.form_cmos_image(image, psfs, depth_index)
        pred_depth_log = self.reconstruction_net(cmos_image)
        return pred_depth_log, cmos_image, phase_regularization
