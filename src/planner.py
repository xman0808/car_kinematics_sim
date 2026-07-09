from __future__ import annotations

from dataclasses import dataclass
from heapq import heappop, heappush
from math import hypot

import numpy as np


@dataclass(frozen=True)
class RectangleObstacle:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def inflated(self, margin: float) -> "RectangleObstacle":
        return RectangleObstacle(
            x_min=self.x_min - margin,
            x_max=self.x_max + margin,
            y_min=self.y_min - margin,
            y_max=self.y_max + margin,
        )

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


class GridMap:
    def __init__(
        self,
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        resolution: float,
        obstacles: list[RectangleObstacle],
        obstacle_margin: float = 1.5,
    ) -> None:
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.resolution = resolution
        self.obstacles = obstacles
        self.planning_obstacles = [obstacle.inflated(obstacle_margin) for obstacle in obstacles]
        self.width = int(round((x_max - x_min) / resolution)) + 1
        self.height = int(round((y_max - y_min) / resolution)) + 1

    def world_to_index(self, x: float, y: float) -> tuple[int, int]:
        ix = int(round((x - self.x_min) / self.resolution))
        iy = int(round((y - self.y_min) / self.resolution))
        return ix, iy

    def index_to_world(self, index: tuple[int, int]) -> tuple[float, float]:
        ix, iy = index
        x = self.x_min + ix * self.resolution
        y = self.y_min + iy * self.resolution
        return x, y

    def in_bounds(self, index: tuple[int, int]) -> bool:
        ix, iy = index
        return 0 <= ix < self.width and 0 <= iy < self.height

    def is_free(self, index: tuple[int, int]) -> bool:
        if not self.in_bounds(index):
            return False

        x, y = self.index_to_world(index)
        return not any(obstacle.contains(x, y) for obstacle in self.planning_obstacles)


def plan_astar_path(
    grid: GridMap,
    start: tuple[float, float],
    goal: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    start_index = grid.world_to_index(*start)
    goal_index = grid.world_to_index(*goal)

    if not grid.is_free(start_index):
        raise ValueError("Start position is inside an obstacle or outside the map.")
    if not grid.is_free(goal_index):
        raise ValueError("Goal position is inside an obstacle or outside the map.")

    motions = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 2**0.5),
        (-1, 1, 2**0.5),
        (1, -1, 2**0.5),
        (1, 1, 2**0.5),
    ]

    open_heap: list[tuple[float, tuple[int, int]]] = []
    heappush(open_heap, (0.0, start_index))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    cost_so_far = {start_index: 0.0}

    while open_heap:
        _, current = heappop(open_heap)

        if current == goal_index:
            break

        for dx, dy, move_cost in motions:
            next_index = (current[0] + dx, current[1] + dy)
            if not grid.is_free(next_index):
                continue

            new_cost = cost_so_far[current] + move_cost * grid.resolution
            if next_index not in cost_so_far or new_cost < cost_so_far[next_index]:
                cost_so_far[next_index] = new_cost
                priority = new_cost + _heuristic(next_index, goal_index, grid.resolution)
                heappush(open_heap, (priority, next_index))
                came_from[next_index] = current

    if goal_index not in cost_so_far:
        raise RuntimeError("A* failed to find a path to the goal.")

    indexes = _reconstruct_path(came_from, start_index, goal_index)
    points = np.array([grid.index_to_world(index) for index in indexes])
    return densify_path(points[:, 0], points[:, 1], spacing=0.4)


def densify_path(path_x: np.ndarray, path_y: np.ndarray, spacing: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    dense_x: list[float] = []
    dense_y: list[float] = []

    for i in range(len(path_x) - 1):
        x0 = float(path_x[i])
        y0 = float(path_y[i])
        x1 = float(path_x[i + 1])
        y1 = float(path_y[i + 1])
        segment_length = hypot(x1 - x0, y1 - y0)
        count = max(1, int(segment_length / spacing))

        for j in range(count):
            ratio = j / count
            dense_x.append(x0 + (x1 - x0) * ratio)
            dense_y.append(y0 + (y1 - y0) * ratio)

    dense_x.append(float(path_x[-1]))
    dense_y.append(float(path_y[-1]))
    return np.array(dense_x), np.array(dense_y)


def _heuristic(
    index: tuple[int, int],
    goal_index: tuple[int, int],
    resolution: float,
) -> float:
    return hypot(index[0] - goal_index[0], index[1] - goal_index[1]) * resolution


def _reconstruct_path(
    came_from: dict[tuple[int, int], tuple[int, int]],
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    current = goal
    path = [current]

    while current != start:
        current = came_from[current]
        path.append(current)

    path.reverse()
    return path
