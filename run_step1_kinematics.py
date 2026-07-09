from math import radians
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.vehicle import BicycleModel, VehicleState


def simulate_constant_steer(steer_deg: float) -> tuple[list[float], list[float]]:
    model = BicycleModel()
    state = VehicleState(v=6.0)
    dt = 0.1
    steps = 160
    xs: list[float] = []
    ys: list[float] = []

    for _ in range(steps):
        xs.append(state.x)
        ys.append(state.y)
        state = model.step(state, acceleration=0.0, steer=radians(steer_deg), dt=dt)

    return xs, ys


def main() -> None:
    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)

    plt.figure(figsize=(9, 6))
    for steer_deg in [-15, -8, 0, 8, 15]:
        xs, ys = simulate_constant_steer(steer_deg)
        plt.plot(xs, ys, label=f"steer={steer_deg} deg")

    plt.title("Step 1: Kinematic Bicycle Model")
    plt.xlabel("x position (m)")
    plt.ylabel("y position (m)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(result_dir / "step1_kinematics.png", dpi=160)
    print("Saved results/step1_kinematics.png")


if __name__ == "__main__":
    main()
