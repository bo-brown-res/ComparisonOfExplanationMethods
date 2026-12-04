import numpy as np
import torch


def windowize(x, config, window_size, stride=1, y=None):
    """Create sliding windows from x, optionally subsample y to match.

    x: (B, T, C) -> (B, n_windows, window_size, C)
    y: (B, T, ...) -> (B, n_windows, ...) via stride subsampling

    When config['sliding_window_centered'] is True, the window is centered
    around the prediction point (includes past + future). Otherwise (default),
    the window is backward-looking only (current time point is last in window).

    Returns x_windowed if y is None, else (x_windowed, y_strided).
    """
    centered = config.get('sliding_window_centered', False) if config else False
    if centered:
        left_pad = (window_size - 1) // 2
        right_pad = window_size - 1 - left_pad
    else:
        left_pad = window_size - 1
        right_pad = 0

    if isinstance(x, np.ndarray):
        x_padded = np.pad(x, [(0, 0), (left_pad, right_pad), (0, 0)])
        b_size, t_size, c_size = x_padded.shape
        n_windows = (t_size - window_size) // stride + 1
        batch_stride, time_stride, channel_stride = x_padded.strides

        x_strided = np.lib.stride_tricks.as_strided(x_padded,
                            shape=(b_size, n_windows, window_size, c_size),
                            strides=(batch_stride, time_stride * stride, time_stride, channel_stride))
    else:
        x_padded = torch.nn.functional.pad(x, (0, 0, left_pad, right_pad, 0, 0), "constant", 0)
        B, T, C = x_padded.shape
        n_windows = (T - window_size) // stride + 1
        batch_stride, time_stride, channel_stride = x_padded.stride()

        x_strided = torch.as_strided(
            x_padded,
            size=(B, n_windows, window_size, C),
            stride=(batch_stride, time_stride * stride, time_stride, channel_stride)
        )

    if y is not None:
        if stride > 1:
            y = y[:, ::stride]
        return x_strided, y
    return x_strided