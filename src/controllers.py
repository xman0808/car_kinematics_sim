from dataclasses import dataclass
from math import atan2, sin

import numpy as np

from src.vehicle import VehicleState, clamp, normalize_angle


@dataclass
class PIDController:
    kp: float
    ki: float
    kd: float
    output_min: float = -6.0
    output_max: float = 3.0

    def __post_init__(self) -> None:
        self.integral = 0.0
        self.previous_error = 0.0
        self.first_update = True

    def update(self, target: float, current: float, dt: float) -> float:
        error = target - current
        self.integral += error * dt

        if self.first_update:
            derivative = 0.0
            self.first_update = False
        else:
            derivative = (error - self.previous_error) / dt

        self.previous_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return clamp(output, self.output_min, self.output_max)


class PurePursuitController:
    def __init__(
        self,
        path_x: np.ndarray,
        path_y: np.ndarray,
        wheel_base: float,
        lookahead_base: float = 3.0,
        lookahead_gain: float = 0.4,
        max_steer: float = 0.6,
    ) -> None:
        self.path_x = path_x
        self.path_y = path_y
        self.wheel_base = wheel_base
        self.lookahead_base = lookahead_base
        self.lookahead_gain = lookahead_gain
        self.max_steer = max_steer
        self.nearest_index = 0

    def _nearest_path_index(self, state: VehicleState) -> int:
        start = self.nearest_index
        dx = self.path_x[start:] - state.x
        dy = self.path_y[start:] - state.y
        nearest = int(np.argmin(dx * dx + dy * dy)) + start
        self.nearest_index = max(self.nearest_index, nearest)
        return self.nearest_index

    def update(self, state: VehicleState) -> tuple[float, int, float]:
        nearest = self._nearest_path_index(state)
        lookahead = self.lookahead_base + self.lookahead_gain * state.v

        target_index = nearest
        while target_index < len(self.path_x) - 1:
            dx = self.path_x[target_index] - state.x
            dy = self.path_y[target_index] - state.y
            if np.hypot(dx, dy) >= lookahead:
                break
            target_index += 1

        target_x = self.path_x[target_index]
        target_y = self.path_y[target_index]
        alpha = normalize_angle(atan2(target_y - state.y, target_x - state.x) - state.yaw)
        steer = atan2(2.0 * self.wheel_base * sin(alpha), lookahead)
        steer = clamp(steer, -self.max_steer, self.max_steer)

        dx = self.path_x[nearest] - state.x
        dy = self.path_y[nearest] - state.y
        lateral_error = float(np.hypot(dx, dy))
        return steer, target_index, lateral_error
