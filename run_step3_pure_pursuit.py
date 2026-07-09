from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.controllers import PIDController, PurePursuitController
from src.path_utils import make_sine_path
from src.vehicle import BicycleModel, VehicleState


def main() -> None:
    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)

    path_x, path_y = make_sine_path()
    model = BicycleModel()
    speed_pid = PIDController(kp=1.0, ki=0.04, kd=0.08)
    tracker = PurePursuitController(
        path_x=path_x,
        path_y=path_y,
        wheel_base=model.wheel_base,
    )

    state = VehicleState(x=0.0, y=-2.0, yaw=0.0, v=0.0)
    dt = 0.1
    target_speed = 8.0
    max_steps = 900

    xs: list[float] = []
    ys: list[float] = []
    speeds: list[float] = []
    errors: list[float] = []
    times: list[float] = []

    for i in range(max_steps):
        steer, target_index, lateral_error = tracker.update(state)
        acceleration = speed_pid.update(target=target_speed, current=state.v, dt=dt)
        state = model.step(state, acceleration=acceleration, steer=steer, dt=dt)

        xs.append(state.x)
        ys.append(state.y)
        speeds.append(state.v)
        errors.append(lateral_error)
        times.append(i * dt)

        if target_index >= len(path_x) - 2:
            break

    fig, (ax_path, ax_metric) = plt.subplots(2, 1, figsize=(10, 9))
    ax_path.plot(path_x, path_y, "k--", label="reference path")
    ax_path.plot(xs, ys, color="tab:blue", label="vehicle trajectory")
    ax_path.scatter(xs[0], ys[0], color="green", s=60, label="start")
    ax_path.scatter(xs[-1], ys[-1], color="red", s=60, label="finish")
    ax_path.set_title("Step 3: Pure Pursuit Path Tracking")
    ax_path.set_xlabel("x position (m)")
    ax_path.set_ylabel("y position (m)")
    ax_path.axis("equal")
    ax_path.grid(True)
    ax_path.legend()

    ax_metric.plot(times, errors, label="lateral error (m)")
    ax_metric.plot(times, speeds, label="speed (m/s)")
    ax_metric.set_xlabel("time (s)")
    ax_metric.grid(True)
    ax_metric.legend()

    fig.tight_layout()
    fig.savefig(result_dir / "step3_pure_pursuit.png", dpi=160)
    print("Saved results/step3_pure_pursuit.png")
    print(f"Final x={state.x:.2f} m, y={state.y:.2f} m, speed={state.v:.2f} m/s")
    print(f"Mean lateral error={sum(errors) / len(errors):.2f} m")


if __name__ == "__main__":
    main()
