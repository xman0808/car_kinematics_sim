from math import atan2, hypot
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.controllers import PIDController, PurePursuitController
from src.planner import GridMap, RectangleObstacle, plan_astar_path
from src.vehicle import BicycleModel, VehicleState


def build_demo_map() -> tuple[GridMap, tuple[float, float], tuple[float, float]]:
    obstacles = [
        RectangleObstacle(x_min=14.0, x_max=24.0, y_min=-7.0, y_max=5.0),
        RectangleObstacle(x_min=33.0, x_max=45.0, y_min=0.0, y_max=13.0),
        RectangleObstacle(x_min=54.0, x_max=64.0, y_min=-9.0, y_max=4.0),
    ]
    grid = GridMap(
        x_min=0.0,
        x_max=82.0,
        y_min=-14.0,
        y_max=17.0,
        resolution=0.5,
        obstacles=obstacles,
        obstacle_margin=2.4,
    )
    start = (3.0, -9.0)
    goal = (78.0, 12.0)
    return grid, start, goal


def main() -> None:
    result_dir = Path("results")
    result_dir.mkdir(exist_ok=True)

    grid, start, goal = build_demo_map()
    path_x, path_y = plan_astar_path(grid, start, goal)

    model = BicycleModel(max_steer=0.7)
    speed_pid = PIDController(kp=1.0, ki=0.03, kd=0.10)
    tracker = PurePursuitController(
        path_x=path_x,
        path_y=path_y,
        wheel_base=model.wheel_base,
        lookahead_base=2.4,
        lookahead_gain=0.35,
        max_steer=model.max_steer,
    )

    initial_yaw = atan2(path_y[3] - path_y[0], path_x[3] - path_x[0])
    state = VehicleState(x=start[0], y=start[1], yaw=initial_yaw, v=0.0)
    dt = 0.1
    max_steps = 1700

    xs: list[float] = []
    ys: list[float] = []
    speeds: list[float] = []
    errors: list[float] = []
    times: list[float] = []
    reached_goal = False

    for i in range(max_steps):
        distance_to_goal = hypot(goal[0] - state.x, goal[1] - state.y)
        target_speed = min(6.0, max(1.2, distance_to_goal * 0.45))

        steer, target_index, lateral_error = tracker.update(state)
        acceleration = speed_pid.update(target=target_speed, current=state.v, dt=dt)
        state = model.step(state, acceleration=acceleration, steer=steer, dt=dt)

        xs.append(state.x)
        ys.append(state.y)
        speeds.append(state.v)
        errors.append(lateral_error)
        times.append(i * dt)

        reached_goal = distance_to_goal < 1.2 and target_index >= len(path_x) - 5
        if reached_goal:
            break

    fig, (ax_map, ax_metric) = plt.subplots(2, 1, figsize=(11, 10), height_ratios=[2.2, 1.0])

    for obstacle in grid.obstacles:
        ax_map.add_patch(
            Rectangle(
                (obstacle.x_min, obstacle.y_min),
                obstacle.x_max - obstacle.x_min,
                obstacle.y_max - obstacle.y_min,
                facecolor="tab:red",
                edgecolor="darkred",
                alpha=0.55,
                label="obstacle" if obstacle == grid.obstacles[0] else None,
            )
        )

    ax_map.plot(path_x, path_y, "k--", linewidth=1.8, label="planned path")
    ax_map.plot(xs, ys, color="tab:blue", linewidth=2.2, label="tracked trajectory")
    ax_map.scatter([start[0]], [start[1]], color="green", s=90, marker="o", label="start")
    ax_map.scatter([goal[0]], [goal[1]], color="purple", s=110, marker="*", label="goal")
    ax_map.scatter([xs[-1]], [ys[-1]], color="black", s=55, marker="x", label="final position")
    ax_map.set_title("Step 4: Obstacle Avoidance, A* Planning, and Pure Pursuit Tracking")
    ax_map.set_xlim(grid.x_min, grid.x_max)
    ax_map.set_ylim(grid.y_min, grid.y_max)
    ax_map.set_xlabel("x position (m)")
    ax_map.set_ylabel("y position (m)")
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.grid(True)
    ax_map.legend(loc="upper left")

    ax_metric.plot(times, speeds, label="speed (m/s)")
    ax_metric.plot(times, errors, label="lateral error (m)")
    ax_metric.set_xlabel("time (s)")
    ax_metric.grid(True)
    ax_metric.legend()

    fig.tight_layout()
    fig.savefig(result_dir / "step4_planning_tracking.png", dpi=160)

    final_distance = hypot(goal[0] - state.x, goal[1] - state.y)
    status = "reached" if reached_goal else "not reached"
    print("Saved results/step4_planning_tracking.png")
    print(f"Goal {status}: final distance={final_distance:.2f} m")
    print(f"Final x={state.x:.2f} m, y={state.y:.2f} m, speed={state.v:.2f} m/s")
    print(f"Mean lateral error={sum(errors) / len(errors):.2f} m")


if __name__ == "__main__":
    main()
