import torch

def check_and_clean_gradients(model: torch.nn.Module, clip_value=None, verbose=True):
    """
    检查并清理模型中为 NaN 或 Inf 的梯度，同时可选 clip 梯度。

    Args:
        model (torch.nn.Module): 模型。
        clip_value (float, optional): 如果指定则执行 gradient clipping。
        verbose (bool): 是否打印包含 NaN 的参数名。
    """
    nan_or_inf_found = False

    for name, param in model.named_parameters():
        if param.grad is not None:
            grad = param.grad

            # 检查 NaN 或 Inf
            if torch.isnan(grad).any():
                nan_or_inf_found = True
                if verbose:
                    print(f"[NaN] 清除参数 '{name}' 的异常梯度")
                param.grad[:] = 0  # 强制清零
            if torch.isinf(grad).any():
                nan_or_inf_found = True
                if verbose:
                    print(f"[Inf] 清除参数 '{name}' 的异常梯度")
                param.grad[:] = 0  # 强制清零
    
    # 选用梯度裁剪
    if clip_value is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)

    return nan_or_inf_found