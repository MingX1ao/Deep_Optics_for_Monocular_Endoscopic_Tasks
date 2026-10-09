#!/usr/bin/env python3
"""Display synchronized camera RGB and reconstructed depth without optical simulation."""

import argparse
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepoptics.training.runtime import (
    build_unet,
    load_config,
    load_model_checkpoint_state,
    resolve_checkpoint_path,
)


class LatestCamera:
    """Drain the camera continuously and retain only the latest complete frame."""

    def __init__(self, source):
        self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Cannot open camera: {source}")
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.condition = threading.Condition()
        self.stopped = False
        self.frame = None
        self.sequence = 0
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            while not self.stopped:
                ok, frame = self.capture.read()
                if not ok:
                    break
                with self.condition:
                    self.frame = frame
                    self.sequence += 1
                    self.condition.notify()
        finally:
            self.capture.release()
            with self.condition:
                self.stopped = True
                self.condition.notify()

    def latest(self, previous_sequence):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence != previous_sequence or self.stopped, timeout=0.02,
            )
            if self.sequence == previous_sequence:
                return None
            return self.sequence, self.frame

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        self.thread.join(timeout=1)


def load_decoder(checkpoint, checkpoint_name, device):
    checkpoint = resolve_checkpoint_path(checkpoint, checkpoint_name)
    # Ablation arm checkpoints share the config in their parent run directory.
    config_path = next(
        (folder / "config.yaml" for folder in (checkpoint.parent, checkpoint.parent.parent)
         if (folder / "config.yaml").is_file()),
        checkpoint.parent / "config.yaml",
    )
    config = load_config(config_path)
    state = load_model_checkpoint_state(checkpoint, torch.device("cpu"))
    prefix = "reconstruction_net."
    decoder_state = {key.removeprefix(prefix): value for key, value in state.items() if key.startswith(prefix)}
    model = build_unet(config)
    model.load_state_dict(decoder_state or state)
    return model.to(device).eval(), config


@torch.inference_mode()
def estimate_depth(model, frame, device):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
    height, width = frame.shape[:2]
    pad_height, pad_width = (-height) % 16, (-width) % 16
    top, left = pad_height // 2, pad_width // 2
    if pad_height or pad_width:
        image = F.pad(image, (left, pad_width - left, top, pad_height - top), mode="reflect")
    depth_log = model(image)[0, 0, top:top + height, left:left + width]
    return (depth_log.exp() - 1e-8).cpu().numpy()


def render_pair(frame, depth_m, depth_range_mm, sequence, fps):
    near, far = depth_range_mm
    depth_mm = depth_m * 1000.0
    valid = np.isfinite(depth_mm) & (depth_mm > 0)
    normalized = np.clip((np.where(valid, depth_mm, near) - near) / (far - near), 0, 1)
    colored = cv2.applyColorMap((normalized * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    pair = np.concatenate((frame, colored), axis=1)
    if frame.shape[1] < 320:
        pair = cv2.resize(pair, (640, round(frame.shape[0] * 320 / frame.shape[1])))
    panel_width = pair.shape[1] // 2
    header = np.full((40, pair.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(header, f"RGB | Frame {sequence} | {fps:.1f} FPS", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(header, f"Depth | {near:g}-{far:g} mm", (panel_width + 10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    return np.concatenate((header, pair), axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", required=True, help="Camera index (e.g. 0), device path, or stream URL.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Run directory or .pt file with config.yaml.")
    parser.add_argument("--checkpoint-name", default="best.pt")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"), help="Resize input before inference.")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"), help="Crop camera input before resizing.")
    parser.add_argument("--depth-range-mm", nargs=2, type=float, metavar=("MIN", "MAX"), help="Fixed depth color scale; default 0 to configured maximum.")
    args = parser.parse_args()

    device = torch.device(args.device)
    model, config = load_decoder(args.checkpoint, args.checkpoint_name, device)
    depth_range = args.depth_range_mm or (0, config["data"]["max_valid_depth_m"] * 1000)
    if depth_range[1] <= depth_range[0]:
        parser.error("--depth-range-mm MAX must exceed MIN")
    source = int(args.camera) if args.camera.isdecimal() else args.camera
    camera = LatestCamera(source)
    window = "DeepOptics | RGB / Depth"
    sequence = 0
    previous_display = time.perf_counter()
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1000, 540)
        print(f"Decoder ready on {device}. Press Q or Esc to exit.")
        while True:
            item = camera.latest(sequence)
            if item is not None:
                sequence, frame = item
                if args.roi:
                    x, y, width, height = args.roi
                    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
                        raise ValueError("--roi must be inside the camera frame")
                    frame = frame[y:y + height, x:x + width]
                if args.size:
                    frame = cv2.resize(frame, tuple(args.size), interpolation=cv2.INTER_AREA)
                depth = estimate_depth(model, frame, device)
                now = time.perf_counter()
                fps = 1.0 / (now - previous_display)
                previous_display = now
                # One display update contains both the inference input and its depth.
                cv2.imshow(window, render_pair(frame, depth, depth_range, sequence, fps))
            elif camera.stopped:
                print("Camera stream ended.")
                break
            if cv2.waitKey(1) & 0xFF in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
