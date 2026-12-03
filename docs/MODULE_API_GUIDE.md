# 模块化 API 与随插随用开发指南（Module API Guide）

本指南提供 **避障、抓取、放置、感知、硬件** 五大模块的独立调用代码模板与自由组合方式，方便直接集成到其他机械臂任务、遥操作或 RL/VLA 策略中。

统一导入路径支持两种方式：
- **顶层便捷导入**：`from dynamic_cbf import ObstacleAvoidanceModule, GraspingModule, PlacementModule, PerceptionModule, ManipulationPipeline`
- **按分层子包导入**（推荐大型工程）：`from dynamic_cbf.avoidance import ObstacleAvoidanceModule`、`from dynamic_cbf.grasping import GraspingModule`、`from dynamic_cbf.placement import PlacementModule` 等。

> 顶层旧路径（`dynamic_cbf.real_runner`、`dynamic_cbf.tracker_6d`、`dynamic_cbf.cbf_qp_controller` 等）已全部保留兼容代理，无需修改历史脚本。

---

## 1. 独立调用：避障护盾模块（`ObstacleAvoidanceModule`）

**适用场景**：你已有自己的末端轨迹生成器、遥操作指令、VLA/RL 策略输出关节速度 `dq_nom` 或目标位姿 `T_des`，只需在底层加一层 **100 Hz 多连杆实时深度避障 + 桌面防撞 + 关节限位保护**。

```python
import numpy as np
from dynamic_cbf.config import load_config
from dynamic_cbf.avoidance import ArmKinematics, ObstacleAvoidanceModule

cfg = load_config("configs/default.yaml")
kin = ArmKinematics(
    urdf_path=cfg.robot.urdf_path,
    ee_frame=cfg.robot.ee_frame,
    arm_dof=cfg.robot.arm_dof,
    control_points=cfg.cbf_qp.control_points,
    q_lower=cfg.robot.q_lower,
    q_upper=cfg.robot.q_upper,
)

# 1. 创建避障模块（可随时通过 shield.enabled = True / False 热开关）
shield = ObstacleAvoidanceModule.from_config(cfg, kin, enabled=True)

# 2. 每当收到一帧 30 Hz RGB-D 时更新 3D 障碍物场与近镜盲区检测
av_state = shield.update_from_depth(
    depth_mm=depth_mm,
    K=K,
    T_cam2base=T_cam2base,
    q_curr=q_curr,
    timestamp_s=t_now,
    color_bgr=color_bgr,
    T_ee=T_ee,
    # 可选：屏蔽正在抓取的目标圆柱体，避免把待抓物体当障碍躲开
    target_pos_base=None,
)
print(f"min_clr={av_state.min_clearance_m*1000:.1f}mm, corridor_clear={av_state.corridor_clear}")

# 3A. 方式 A：滤波任意外部关节速度 dq_nom（如遥操作 / RL / 自写 IK）
qp_res = shield.filter_velocity(
    q_curr=q_curr,
    dq_nom=my_dq_nom,
    dq_prev=dq_prev,
    dt_step=0.01,
    allow_evasion_boost=True,
)
dq_safe = qp_res.dq_safe

# 3B. 方式 B：直接给笛卡尔目标位姿 T_des，由模块内部完成 CLIK + CBF-QP 安全求解
qp_res = shield.compute_safe_velocity(
    q_curr=q_curr,
    T_des=T_des,
    v_ff=np.zeros(3),
    omega_ff=np.zeros(3),
    dq_prev=dq_prev,
    dt_step=0.01,
)
dq_safe = qp_res.dq_safe
```

完整可运行示例脚本：[scripts/run_avoidance_only.py](../scripts/run_avoidance_only.py)
```bash
# 离线干跑验证独立避障护盾
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_avoidance_only.py --mode dry-run --max-duration 4.0 --no-show

# 真机独立避障护盾（可选 --patrol 让机械臂左右缓摆同时实时躲避人手）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_avoidance_only.py --mode real --patrol --max-vel 0.40 --max-duration 0
```

---

## 2. 独立调用：动态 6D 抓取模块（`GraspingModule`）

**适用场景**：单独使用 **异步 AnyGrasp 6D 抗碰撞规划 + 3 帧干净深度融合 + 180° 对称双分支 Pinocchio 链式 IK + 桌面 `xy_yaw` / `xy_only` / `se3` 动态随动 + 早期合爪避手守卫**。

```python
from dynamic_cbf.config import load_config
from dynamic_cbf.avoidance import ArmKinematics
from dynamic_cbf.grasping import GraspingModule

cfg = load_config("configs/default.yaml")
kin = ArmKinematics(
    urdf_path=cfg.robot.urdf_path,
    ee_frame=cfg.robot.ee_frame,
    arm_dof=cfg.robot.arm_dof,
    control_points=cfg.cbf_qp.control_points,
    q_lower=cfg.robot.q_lower,
    q_upper=cfg.robot.q_upper,
)

# tracker_type 自动匹配最优随动策略：foundationpose->xy_yaw, yoloe_icp->xy_only, aruco->se3
grasper = GraspingModule.from_config(cfg, kin, tracker_type="foundationpose", enabled=True)
grasper.start()

try:
    # 每帧记录手部净空深度（遇手自动清空融合队列）
    grasper.record_corridor_frame(T_cam2base, depth_mm, corridor_clear=corridor_clear)

    # 非阻塞触发后台 AnyGrasp 规划并轮询最新方案（可传入带 +1.8cm 侧向余量的障碍点云）
    plan = grasper.maybe_plan(
        depth_mm=depth_mm,
        K=K,
        T_cam2base=T_cam2base,
        q_curr=q_curr,
        ekf=ekf,
        timestamp_s=t_now,
        mask_u8=target_mask_u8,
        dyn_target_top_z_m=top_z_m,
        obstacle_points_base=path_planner.get_grasp_obstacle_points(target_exclude=tgt_excl),
        corridor_clear=corridor_clear,
        detour_active=path_planner.is_detour_active,
        ee_z_m=float(T_ee[2, 3]),
    )
    if plan is not None:
        # 100 Hz 动态随动计算当前预抓取与抓取 6D 位姿
        T_grasp, T_pregrasp = plan.compute_dynamic_poses(
            T_obj_base=ekf.get_state().T,
            ws_min=cfg.intercept.target_workspace_min_m,
            ws_max=cfg.intercept.target_workspace_max_m,
            min_z_m=0.015,
            obj_vel_base=ekf.get_state().v,
        )
finally:
    grasper.stop()
```

---

## 3. 独立调用：视觉/定点放置模块（`PlacementModule`）

**适用场景**：需要把已抓起物体安全放到 **视觉识别容器（如 `box / tray / bowl`）** 或 **固定三维坐标**，并在抓取前预检链式 Pinocchio IK 与目标分离度。

```python
from dynamic_cbf.placement import PlacementModule

# 模式 A：视觉容器自动定位（传入开放词汇标签）
placer = PlacementModule.from_config(cfg, kin, container_classes=["box"], verbose=True)

# 模式 B：固定三维坐标（上电前自动做链式 IK 预检，不可达直接报错）
# placer = PlacementModule.from_config(cfg, kin, place_xyz=(0.32, 0.18, 0.11), verbose=True)
# placer.verify_fixed_plan()

# 模式 C：关闭放置功能（纯抓取）
# placer = PlacementModule.from_config(cfg, kin)  # placer.enabled == False

# 在高位观察帧上更新容器位置与链式 IK 验证（自动拦截低置信度高障碍误检，支持静置连帧确认）
place_plan = placer.update_from_detection(
    t_res=track_res,
    depth_mm=depth_mm,
    K=K,
    T_cam2base=T_cam2base,
    ee_z_m=float(T_ee[2, 3]),
    target_pos_base=target_pos_base,
    corridor_clear=corridor_clear,
    arm_dq_max=float(np.max(np.abs(dq_prev))),
)

# 与避障模块解耦协作：
corridor_exclude = placer.get_corridor_exclusion()   # 抓取期：排除旁侧容器框身误报人手
place_mask_cyl = placer.get_place_mask_cylinder()    # 放置期：仅屏蔽框沿以下，框上方手 100% 可见
```

---

## 4. 独立调用：6D 感知与 SE(3) 预测模块（`PerceptionModule`）

**适用场景**：只需对任意桌面目标做 6D 实时位姿估计与速度前瞻预测，支持在 `aruco` / `icp` / `yoloe_icp` / `foundationpose` 间一行切换。

```python
from dynamic_cbf.perception import PerceptionModule, load_calibration

calib = load_calibration(cfg.camera.intrinsics_path, cfg.camera.hand_eye_path)
perception = PerceptionModule.from_config(
    cfg,
    calib,
    tracker_type="foundationpose",        # 可切换: "aruco" | "icp" | "yoloe_icp" | "foundationpose"
    target_classes=["toy"],
    container_classes=["box"],
    use_async_worker=True,                # 重型网络/GPU 跟踪自动放后台线程，零阻塞
)
perception.start()
try:
    perception.predict_ekf(t_now)         # 100 Hz 流形 SE(3) EKF 预测（内置桌面物理下界）
    t_res = perception.update_frame(
        color_bgr,
        depth_mm,
        T_cam2base,
        ee_z_m=float(T_ee[2, 3]),
        timestamp_s=t_now,
        corridor_clear=True,
        arm_dq_max=float(np.max(np.abs(dq_prev))),
        detour_active=path_planner.is_detour_active,
    )
    if perception.ekf.initialized:
        T_future, v_pred, omega_pred, _ = perception.ekf.predict_pose(horizon_s=0.15)
finally:
    perception.stop()
```

---

## 5. 自由组合与依赖注入（`ManipulationPipeline`）

`ManipulationPipeline`（兼容别名 `DynamicGraspRunner`）把五大模块按标准契约装配，支持 **开关控制** 与 **自定义模块实例注入**：

```python
from dynamic_cbf import (
    load_config,
    ManipulationPipeline,
    ObstacleAvoidanceModule,
    PlacementModule,
)

cfg = load_config("configs/default.yaml")

# 组合 1：全功能（FoundationPose + 避障 + AnyGrasp抓取 + 视觉容器放置）
pipeline = ManipulationPipeline(
    cfg=cfg,
    mode="real",
    tracker_type="foundationpose",
    target_classes=["toy"],
    container_classes=["box"],
    enable_avoidance=True,
    use_anygrasp=True,
    max_duration_s=0.0,
)

# 组合 2：纯动态避障抓取（不插放置模块）
pick_only = ManipulationPipeline(
    cfg=cfg,
    mode="real",
    tracker_type="yoloe_icp",
    target_classes=["toy"],
    enable_avoidance=True,
    use_anygrasp=True,
)

# 组合 3：自定义替换避障、路径规划或放置模块（依赖注入）
custom_pipeline = ManipulationPipeline(
    cfg=cfg,
    mode="dry-run",
    tracker_type="aruco",
    enable_avoidance=True,       # 底层 100 Hz CBF-QP 避障护盾
    enable_path_planner=True,    # 上层 3D 体素 A* 无碰撞路径规划（也可传入 path_planner=...）
    placement_module=my_custom_placer,
)
report = custom_pipeline.run()
```

### 独立调用：上层 3D 体素 A* 无碰撞路径规划（`VoxelPathPlanner`）

```python
from dynamic_cbf import ArmKinematics, VoxelPathPlanner, load_config

cfg = load_config("configs/default.yaml")
kin = ArmKinematics(
    urdf_path=cfg.robot.urdf_path,
    ee_frame=cfg.robot.ee_frame,
    arm_dof=cfg.robot.arm_dof,
    control_points=cfg.cbf_qp.control_points,
    q_lower=cfg.robot.q_lower,
    q_upper=cfg.robot.q_upper,
)
path_planner = VoxelPathPlanner.from_config(cfg, kin, enabled=True)
path_planner.start_async()  # 启动独立后台 3D A* + 多连杆校验线程（100 Hz 控制零阻塞）

try:
    # 1. 每帧 30 Hz 更新障碍点云（3帧确认 + 射线雕刻 25s 静态记忆 + 3D ObstacleBox 尺寸识别）
    path_planner.update_obstacles(
        obs_points_base,
        obs_velocities_base,
        timestamp_s=t_now,
        p_ee=T_ee[:3, 3],
        cam_pos_base=T_cam2base[:3, 3],
        min_persist_hits=3,
    )

    # 2. 100 Hz 在转运阶段 O(1) 收获平滑无碰撞引导位姿，直接喂给 CBF-QP 护盾
    guided = path_planner.guide_command(
        state="TRACK_APPROACH",
        T_ee=T_ee,
        q_curr=q_curr,
        T_goal=T_pregrasp,
        v_ff=v_ff,
        omega_ff=omega_ff,
        t_now=t_now,
        dq_prev=dq_prev,
    )
    qp_res = shield.compute_safe_velocity(q_curr, guided.T_des, v_ff=guided.v_ff, omega_ff=guided.omega_ff)
finally:
    path_planner.stop_async()
```

### 命令行快捷模块开关

| 需求 | 命令行参数 |
| :--- | :--- |
| 仅运行避障安全护盾 | `scripts/run_avoidance_only.py --mode real [--patrol]` |
| 抓取 + 路径规划避障（不放置） | `scripts/run_real_intercept.py --mode real --tracker ...` |
| 抓取 + 路径规划避障 + 视觉容器放置 | `scripts/run_pick_and_place.py --mode real --tracker ... --container "box"` |
| 抓取 + 路径规划避障 + 固定坐标放置 | `scripts/run_pick_and_place.py --mode real --tracker ... --place-xyz 0.32,0.18,0.11` |
| 关闭上层 3D A* 路径规划（纯 CBF-QP） | 任意抓/放脚本追加 `--no-path-planner` |
| 关闭 AnyGrasp（用内置 6D 抓取） | 任意抓/放脚本追加 `--no-anygrasp` |
| 关闭动态障碍物避障（保留桌面/限位） | 任意抓/放脚本追加 `--no-avoidance` |
| 连续循环抓放 | `scripts/run_pick_and_place.py ... --loop` |
| 仅悬停体检不执行动作 | 任意抓/放脚本追加 `--hold-only` |
