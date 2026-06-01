import torch


def sanitize_gradients(model: torch.nn.Module, clip_value: float | None) -> None:
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad = torch.nan_to_num(parameter.grad, nan=0.0, posinf=0.0, neginf=0.0)

    if clip_value is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
