import numpy as np


def depth_metrics(depth_m: np.ndarray, pred_m: np.ndarray, valid_mask: np.ndarray | None = None) -> dict[str, float]:
    if valid_mask is None:
        valid_mask = np.isfinite(depth_m) & np.isfinite(pred_m) & (depth_m > 0) & (pred_m > 0)

    depth = np.maximum(depth_m[valid_mask], 1e-8)
    pred = np.maximum(pred_m[valid_mask], 1e-8)
    ratio = np.maximum(depth / pred, pred / depth)

    return {
        "abs_rel": float(np.mean(np.abs(depth - pred) / depth)),
        "sq_rel": float(np.mean(np.square(depth - pred) / depth)),
        "rmse": float(np.sqrt(np.mean(np.square(depth - pred)))),
        "rmse_log": float(np.sqrt(np.mean(np.square(np.log(depth) - np.log(pred))))),
        "a1": float(np.mean(ratio < 1.25)),
        "a2": float(np.mean(ratio < 1.25**2)),
        "a3": float(np.mean(ratio < 1.25**3)),
    }
