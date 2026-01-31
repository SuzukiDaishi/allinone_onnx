from __future__ import annotations

import torch
import torch.nn.functional as F


def _window_1d(x: torch.Tensor, kernel_size: int, dilation: int) -> torch.Tensor:
    b, h, t, d = x.shape
    half = kernel_size // 2
    pad = dilation * half
    x = x.permute(0, 1, 3, 2).contiguous().view(b * h, d, 1, t)
    patches = F.unfold(
        x,
        kernel_size=(1, kernel_size),
        dilation=(1, dilation),
        padding=(0, pad),
        stride=(1, 1),
    )
    patches = patches.view(b, h, d, kernel_size, t).permute(0, 1, 4, 3, 2)
    return patches.contiguous()


def _window_2d(x: torch.Tensor, kernel_size: int, dilation: int) -> torch.Tensor:
    b, h, height, width, d = x.shape
    half = kernel_size // 2
    pad = dilation * half
    x = x.permute(0, 1, 4, 2, 3).contiguous().view(b * h, d, height, width)
    patches = F.unfold(
        x,
        kernel_size=(kernel_size, kernel_size),
        dilation=(dilation, dilation),
        padding=(pad, pad),
        stride=(1, 1),
    )
    patches = patches.view(b, h, d, kernel_size * kernel_size, height * width)
    patches = patches.permute(0, 1, 4, 3, 2).contiguous()
    return patches.view(b, h, height, width, kernel_size * kernel_size, d)


def _rpb_slice_1d(rpb: torch.Tensor, kernel_size: int) -> torch.Tensor:
    half = kernel_size // 2
    center = kernel_size - 1
    start = center - half
    end = center + half + 1
    return rpb[:, start:end]


def _rpb_slice_2d(rpb: torch.Tensor, kernel_size: int) -> torch.Tensor:
    half = kernel_size // 2
    center = kernel_size - 1
    start = center - half
    end = center + half + 1
    window = rpb[:, start:end, start:end]
    return window.reshape(window.shape[0], -1)


def natten1dqkrpb(
    query: torch.Tensor,
    key: torch.Tensor,
    rpb: torch.Tensor,
    kernel_size: int,
    dilation: int,
) -> torch.Tensor:
    key_windows = _window_1d(key, kernel_size, dilation)
    scores = (query.unsqueeze(-2) * key_windows).sum(dim=-1)
    scores = scores + _rpb_slice_1d(rpb, kernel_size)[None, :, None, :]
    return scores


def natten1dav(
    attention_probs: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int,
    dilation: int,
) -> torch.Tensor:
    value_windows = _window_1d(value, kernel_size, dilation)
    return (attention_probs.unsqueeze(-1) * value_windows).sum(dim=-2)


def natten2dqkrpb(
    query: torch.Tensor,
    key: torch.Tensor,
    rpb: torch.Tensor,
    kernel_size: int,
    dilation: int,
) -> torch.Tensor:
    key_windows = _window_2d(key, kernel_size, dilation)
    scores = (query.unsqueeze(-2) * key_windows).sum(dim=-1)
    scores = scores + _rpb_slice_2d(rpb, kernel_size)[None, :, None, None, :]
    return scores


def natten2dav(
    attention_probs: torch.Tensor,
    value: torch.Tensor,
    kernel_size: int,
    dilation: int,
) -> torch.Tensor:
    value_windows = _window_2d(value, kernel_size, dilation)
    return (attention_probs.unsqueeze(-1) * value_windows).sum(dim=-2)


__all__ = [
    "natten1dav",
    "natten1dqkrpb",
    "natten2dav",
    "natten2dqkrpb",
]
