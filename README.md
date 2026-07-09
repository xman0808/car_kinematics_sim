# Python 小车运动学仿真器

这是你的第一个自动驾驶规划控制入门项目。它从最基础的自行车模型开始，逐步加入：

1. 车辆运动学仿真
2. PID 速度控制
3. Pure Pursuit 路径跟踪
4. A* 避障路径规划
5. Matplotlib 可视化

## 项目结构

```text
car_kinematics_sim/
  requirements.txt
  run_step1_kinematics.py
  run_step2_pid.py
  run_step3_pure_pursuit.py
  run_step4_planning_tracking.py
  run_all.py
  src/
    vehicle.py
    controllers.py
    path_utils.py
    planner.py
  results/
```

## 安装依赖

```powershell
pip install -r requirements.txt
```

## 运行

第 1 步：车辆运动学

```powershell
python run_step1_kinematics.py
```

第 2 步：PID 速度控制

```powershell
python run_step2_pid.py
```

第 3 步：Pure Pursuit 路径跟踪

```powershell
python run_step3_pure_pursuit.py
```

第 4 步：地图避障、自动规划路径、自动跟踪到终点

```powershell
python run_step4_planning_tracking.py
```

一次运行全部：

```powershell
python run_all.py
```

运行后，结果图会保存到 `results/` 文件夹。

## 你要重点理解的公式

车辆模型使用简化自行车模型：

```python
x += v * cos(yaw) * dt
y += v * sin(yaw) * dt
yaw += v / wheel_base * tan(steer) * dt
v += acceleration * dt
```

PID 用来控制速度：

```text
acceleration = kp * error + ki * integral + kd * derivative
```

Pure Pursuit 用来控制转向：

```text
steer = atan2(2 * wheel_base * sin(alpha), lookahead_distance)
```

A* 用来在带障碍物的栅格地图上搜索起点到终点的路径：

```text
priority = cost_so_far + heuristic_to_goal
```

把车辆模型、PID、Pure Pursuit 和 A* 这四块连起来，你就已经摸到自动驾驶规划控制的门了。
