import numpy as np


def make_sine_path(length: float = 80.0, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(0.0, length + step, step)
    y = 4.0 * np.sin(x / 10.0)
    return x, y


def make_lane_change_path(length: float = 80.0, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(0.0, length + step, step)
    y = 3.5 / (1.0 + np.exp(-(x - length * 0.45) / 4.0))
    return x, y
