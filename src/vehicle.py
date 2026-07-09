from dataclasses import dataclass
from math import cos, pi, sin, tan


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_angle(angle: float) -> float:
    while angle > pi:
        angle -= 2.0 * pi
    while angle < -pi:
        angle += 2.0 * pi
    return angle


@dataclass
class VehicleState:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0


class BicycleModel:
    """A simple kinematic bicycle model for low-speed planning/control study."""

    def __init__(
        self,
        wheel_base: float = 2.8,
        max_steer: float = 0.6,
        max_accel: float = 3.0,
        max_decel: float = -6.0,
    ) -> None:
        self.wheel_base = wheel_base
        self.max_steer = max_steer
        self.max_accel = max_accel
        self.max_decel = max_decel

    def step(
        self,
        state: VehicleState,
        acceleration: float,
        steer: float,
        dt: float,
    ) -> VehicleState:
        steer = clamp(steer, -self.max_steer, self.max_steer)
        acceleration = clamp(acceleration, self.max_decel, self.max_accel)

        x = state.x + state.v * cos(state.yaw) * dt
        y = state.y + state.v * sin(state.yaw) * dt
        yaw = state.yaw + state.v / self.wheel_base * tan(steer) * dt
        v = max(0.0, state.v + acceleration * dt)

        return VehicleState(x=x, y=y, yaw=normalize_angle(yaw), v=v)
