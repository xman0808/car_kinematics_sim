from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.controllers import PIDController
from src.vehicle import BicycleModel, VehicleState


def target_speed_at(t: float) -> float:
    if t < 5.0:
        return 4.0
    if t < 15.0:
        return 10.0
    return 6.0


def main() -> None:
    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)

    model = BicycleModel()
    pid = PIDController(kp=1.0, ki=0.08, kd=0.12)
    state = VehicleState(v=0.0)
    dt = 0.1
    total_time = 25.0

    times: list[float] = []
    targets: list[float] = []
    speeds: list[float] = []
    accels: list[float] = []

    for i in range(int(total_time / dt)):
        t = i * dt
        target = target_speed_at(t)
        acceleration = pid.update(target=target, current=state.v, dt=dt)
        state = model.step(state, acceleration=acceleration, steer=0.0, dt=dt)

        times.append(t)
        targets.append(target)
        speeds.append(state.v)
        accels.append(acceleration)

    fig, (ax_speed, ax_accel) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax_speed.plot(times, targets, "--", label="target speed")
    ax_speed.plot(times, speeds, label="actual speed")
    ax_speed.set_ylabel("speed (m/s)")
    ax_speed.grid(True)
    ax_speed.legend()

    ax_accel.plot(times, accels, color="tab:orange")
    ax_accel.set_xlabel("time (s)")
    ax_accel.set_ylabel("acceleration (m/s^2)")
    ax_accel.grid(True)

    fig.suptitle("Step 2: PID Speed Control")
    fig.tight_layout()
    fig.savefig(result_dir / "step2_pid_speed.png", dpi=160)
    print("Saved results/step2_pid_speed.png")


if __name__ == "__main__":
    main()
