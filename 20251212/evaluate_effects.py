import os
import numpy as np
import pandas as pd

def compute_depth_metrics(gt, pred, mask_valid=None, eps=1e-8):
    """
    计算常见的深度估计指标。
    输入：
        gt: [H, W] numpy array, ground truth 深度 (m)
        pred: [H, W] numpy array, 预测深度 (m)
        mask_valid: 可选布尔掩码，用于忽略无效像素（如0或NaN）
    返回：
        一个字典，包含常见指标
    """
    # 有效像素掩码
    if mask_valid is None:
        mask_valid = np.logical_and(gt > 0, pred < 1)
    gt = gt[mask_valid]
    pred = pred[mask_valid]

    # 防止除0
    pred = np.maximum(pred, eps)
    gt = np.maximum(gt, eps)

    # ----------- 指标计算 -----------
    # δ 精度
    ratio = np.maximum(gt / pred, pred / gt)
    a1 = np.mean(ratio < 1.25)
    a2 = np.mean(ratio < 1.25 ** 2)
    a3 = np.mean(ratio < 1.25 ** 3)

    # 相对误差
    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    # RMSE(linear)
    rmse = np.sqrt(np.mean((gt - pred) ** 2))

    # RMSE(log)
    rmse_log = np.sqrt(np.mean((np.log(gt) - np.log(pred)) ** 2))

    return {
        'abs_rel': abs_rel,
        'sq_rel': sq_rel,
        'rmse': rmse,
        'rmse_log': rmse_log,
        'a1': a1,
        'a2': a2,
        'a3': a3
    }


def evaluate_depth_folder(gt_dir, pred_dir, save_csv=None):
    """
    对比两个文件夹中的 .npy 文件（真实深度 vs 预测深度）
    """
    gt_files = sorted([f for f in os.listdir(gt_dir) if f.endswith('.npy')])

    results = []
    names = []

    num = 0

    for name in gt_files:
        gt_path = os.path.join(gt_dir, name)
        base_name = os.path.basename(gt_path)
        pred_name = base_name.replace('_depth.npy', '_predicted_depth.npy')
        pred_path = os.path.join(pred_dir, pred_name)

        if not os.path.exists(pred_path):
            print(f"[警告] 未找到预测文件: {pred_name}")
            continue
        else:
            num += 1

        gt = np.load(gt_path).astype(np.float32)
        pred = np.load(pred_path).astype(np.float32)

        metrics = compute_depth_metrics(gt, pred)
        results.append(metrics)
        names.append(name)

    # 汇总结果
    df = pd.DataFrame(results, index=names)
    mean_df = df.mean().to_frame().T
    mean_df.index = ['mean']

    print(f'一共找到{num}组配对的图像')

    print("各项指标平均值：")
    print(mean_df)

    if save_csv:
        all_df = pd.concat([df, mean_df])
        all_df.to_csv(save_csv, float_format="%.6f")
        print(f"结果已保存至: {save_csv}")

    return df, mean_df


if __name__ == "__main__":
    GT_DIR = r'/data/WangJH/dataset/final_dataset/train/realexp/DEPTH'
    PRED_DIR = r'/data/WangJH/dataset/pred'
    SAVE_PATH = r'/data/WangJH/dataset/evaluated_rst.csv'
    evaluate_depth_folder(GT_DIR, PRED_DIR, SAVE_PATH)
