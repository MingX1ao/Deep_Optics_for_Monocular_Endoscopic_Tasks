"""Native model loading and differentiable depth conversion, without test labels."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F


def load_state(path):
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "model" in payload:
        payload = payload["model"]
    if not isinstance(payload, dict):
        raise TypeError(f"Not a state dictionary: {path}")
    return {key.removeprefix("module."): value for key, value in payload.items()}


class DepthAdapter(nn.Module):
    relative = False
    streaming = False

    def __init__(self, config, method):
        super().__init__()
        self.config = config
        self.method = method
        self.size = config["input_size"] or (288 if method == "prism" else 518)
        # Calibration is fitted after zero-shot, using training data only.
        self.register_buffer("depth_scale", torch.ones(()))

    def resize(self, image):
        return F.interpolate(image, (self.size, self.size), mode="bicubic", align_corners=False).clamp(0, 1)

    def normalize(self, image):
        mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        return (image - mean) / std

    def reset_sequence(self):
        pass

    def detach_sequence(self):
        pass

    def forward(self, image, shading=None):
        # Interpolate inverse depth before inversion, matching the upstream evaluators.
        native = self.native_prediction(image, shading).float()
        native = F.interpolate(native, image.shape[-2:], mode="bilinear", align_corners=False)
        depth = native.clamp_min(1e-6).reciprocal() if self.relative else native
        return depth * self.depth_scale


class Prism(DepthAdapter):
    relative = True

    def __init__(self, config):
        super().__init__(config, "prism")
        import networks
        checkpoint = Path(config["prism_checkpoint"]) / "dlpe"
        self.encoder = networks.ResnetEncoder(18, False, channels_per_image=4)
        self.decoder = networks.DepthDecoder(self.encoder.num_ch_enc, scales=range(4))
        for name, model in (("encoder", self.encoder), ("depth", self.decoder)):
            state = load_state(checkpoint / f"{name}.pth")
            # The upstream encoder checkpoints also contain resolution metadata.
            state = {key: value for key, value in state.items() if key in model.state_dict()}
            model.load_state_dict(state, strict=True)

    def native_prediction(self, image, shading):
        if shading is None:
            raise ValueError("PRISM requires its pretrained shading generator output")
        rgb = self.resize(image)
        shading = F.interpolate(shading, (self.size, self.size), mode="bilinear", align_corners=False)
        disparity = self.decoder(self.encoder(torch.cat((rgb, shading), dim=1)))[("disp", 0)]
        # Original disp_to_depth(disp, 0.1, 100.0), in ambiguous native units.
        return 0.01 + 9.99 * disparity


class EndoOmni(DepthAdapter):
    relative = True

    def __init__(self, config):
        super().__init__(config, "endoomni")
        from models.depth_anything.dpt import DepthAnything
        state = load_state(config["endoomni_checkpoint"])
        embedding = state["pretrained.patch_embed.proj.weight"].shape[0]
        encoder = {384: "vits", 768: "vitb", 1024: "vitl"}[embedding]
        self.network = DepthAnything(encoder=encoder, localhub=True)
        self.network.load_state_dict(state, strict=True)
        self.encoder_name = encoder

    def native_prediction(self, image, shading):
        return self.network(self.normalize(self.resize(image)))[:, None]


class EndoStreamDepth(DepthAdapter):
    streaming = True

    def __init__(self, config):
        super().__init__(config, "endostreamdepth")
        import yaml
        from endostreamdepth.model import EndoStreamDepth as NativeModel
        settings = yaml.safe_load(Path(config["endostreamdepth_config"]).read_text())
        if not settings["model"]["use_mamba"] or settings["hybrid_configs"]["use_hybrid"]:
            raise ValueError("This adapter expects the released Mamba model without hybrid fusion")
        if settings["model"].get("use_xlstm") or settings["model"].get("use_transformer_rnn"):
            raise ValueError("Use the original Mamba configuration for the supplied checkpoint")
        self.network = NativeModel(batch_size=1, hybrid_configs=None, training=True, **settings["model"])
        self.network.load_state_dict(load_state(config["endostreamdepth_checkpoint"]), strict=True)

    def reset_sequence(self):
        self.network.mamba.start_new_sequence()

    def detach_sequence(self):
        # Truncate gradients across frames while retaining the streaming context.
        # Clone because the native first-frame path updates its cache in place.
        for params in self.network.mamba.inference_params:
            params.key_value_memory_dict = {
                key: tuple(value.detach().clone() for value in values)
                for key, values in params.key_value_memory_dict.items()
            }

    def native_prediction(self, image, shading):
        if image.shape[0] != 1:
            raise ValueError("Streaming inference requires one ordered frame at a time")
        rgb = self.normalize(self.resize(image))
        features = self.network.get_dpt_features(rgb, input_shape=tuple(rgb.shape))
        # Native C3VD head returns millimetres. Avoid the upstream plotting/DDP path.
        return self.network.multi_level_final_head(features, c3vd=True)[0][:, None] * 1e-3


def build_adapter(config, method):
    directory = {"prism": "PRISM", "endoomni": "EndoOmni", "endostreamdepth": "EndoStreamDepth"}[method]
    repo = Path(config["project_root"]) / "external_repo" / directory
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    return {"prism": Prism, "endoomni": EndoOmni, "endostreamdepth": EndoStreamDepth}[method](config)
