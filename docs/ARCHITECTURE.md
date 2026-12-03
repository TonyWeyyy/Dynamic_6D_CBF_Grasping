# 系统模块化架构设计文档（Modular Plug-and-Play Architecture）

本文档说明项目 **04 — 动态 6D 位姿跟踪 + 多连杆 CBF-QP 避障抓取与放置系统** 的分层模块化框架、无环依赖图（DAG）、多频异步执行架构、以及各核心功能模块的插拔边界。

> 独立模块调用示例与二次开发代码模板请见 **[MODULE_API_GUIDE.md](./MODULE_API_GUIDE.md)**；数学推导请见 **[../TECHNICAL_DESIGN.md](../TECHNICAL_DESIGN.md)**；真机操作手册请见 **[../OPERATIONS_GUIDE.md](../OPERATIONS_GUIDE.md)**。

---

## 1. 设计目标与八层无环架构

为方便将 **避障、抓取、放置、感知预测、硬件驱动** 等能力随插随用、独立测试与跨任务复用，整个 `src/dynamic_cbf/` 按严格有向无环图（DAG）划分为 **8 个职责单一的子包**，同时在顶层保留薄代理模块以保证 100% 向后兼容：

```mermaid
flowchart TB
    CFG["config.py: 统一配置与硬限位校验"]

    subgraph L1["硬件与安全驱动层 hardware/"]
        HW_SAF["safety_motion.py: 7轴余弦斜坡 & safe_home"]
        HW_ROB["robot.py: RobotInterface / B601-RS / RS力控夹爪"]
        HW_CAM["camera.py: CameraGrabber / Gemini 2 / Mock"]
    end

    subgraph L2["感知与预测层 perception/"]
        PER_EKF["se3_ekf.py: 12-DoF 流形 SE(3) ESKF"]
        PER_TRK["trackers.py: ArUco / ICP / YOLOE-ICP / FoundationPose"]
        PER_MGR["manager.py: PerceptionModule + AsyncTrackerWorker"]
    end

    subgraph L3["实时避障护盾层 avoidance/ (随插随用)"]
        AV_OBS["obstacle_field.py: 深度反投影 / 自运动速度防抖 / AE免疫近镜检测 / 射线雕刻"]
        AV_CBF["cbf_qp.py: ArmKinematics + 12+1球动静分级多连杆 CBF-QP"]
        AV_SHD["shield.py: ObstacleAvoidanceModule (enabled 热开关)"]
    end

    subgraph L4["动态抓取层 grasping/ (随插随用)"]
        GR_AG["anygrasp.py: AnyGraspWorker / 径向+背离障碍选姿 / |J6|守卫 / xy_yaw"]
        GR_MOD["module.py: GraspingModule (3帧融合 + 连杆分级避手守卫)"]
    end

    subgraph L5["视觉/定点放置层 placement/ (随插随用)"]
        PL_PLN["planner.py: 容器3D定位 / 链式IK / 分离度校验"]
        PL_MOD["module.py: PlacementModule (分级确认防高障碍误锁 / 定点 / 关闭)"]
    end

    subgraph L6["路径规划、状态机与编排层 planning/"]
        PP["path_planner.py: VoxelPathPlanner (异步3D体素A* + 25s静态记忆 + ObstacleBox)"]
        SM["state_machine.py: InterceptPlanner (滞回超时 + PICK/PLACE 状态机)"]
        PIPE["pipeline.py: ManipulationPipeline / DynamicGraspRunner (分阶段提速)"]
    end

    subgraph L78["可视化与仿真层"]
        VIS["visualization/hud.py: 独立进程 Qt5 HUD"]
        SIM["simulation/benchmark.py: 离线闭环仿真与消融基准"]
    end

    CFG --> HW_ROB & PER_EKF & AV_CBF & AV_OBS & GR_AG & PL_PLN & SM & PP
    PER_EKF --> PER_TRK & AV_CBF & GR_AG & PL_PLN & SM & PP & HW_CAM
    AV_CBF --> AV_OBS & AV_SHD & GR_MOD & PL_MOD & PP
    AV_OBS --> AV_SHD & GR_MOD
    GR_AG --> PP
    PER_TRK --> PER_MGR & HW_CAM & PL_MOD
    HW_SAF --> HW_ROB
    HW_ROB & HW_CAM & PER_MGR & AV_SHD & GR_MOD & PL_MOD & PP & SM & VIS --> PIPE
    AV_CBF & AV_OBS & PER_EKF & SM --> SIM
```

### 关键架构约束（零循环依赖）
- **抓取层（`grasping/`）与放置层（`placement/`）完全不依赖编排层（`planning/`）**：可直接脱离状态机独立导入并调用。
- **避障层（`avoidance/`）完全不依赖感知/抓取/放置**：仅需深度图、相机位姿、关节角与任意标称速度 `dq_nom`（或目标位姿 `T_des`），即可作为独立安全滤波器接入任意遥控/IK/RL 控制器（见 `scripts/run_avoidance_only.py`）。
- **硬件层（`hardware/`）通过 `RobotInterface` 解耦**：真机 `RebotArmAdapter` 与仿真 `MockRebotArm` 共享完全一致的接口，所有离线单测和干跑可 100% 覆盖真机逻辑。

---

## 2. 四大核心功能模块的插拔矩阵

| 功能组合场景 | `PerceptionModule` | `ObstacleAvoidanceModule` | `GraspingModule` | `PlacementModule` | 对应入口脚本 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **纯避障安全护盾** | 关闭 | **ON** | 关闭 | 关闭 | `scripts/run_avoidance_only.py` |
| **动态避障 + 拦截抓取** | **ON** (4 种跟踪器任选) | **ON** | **ON** (`--anygrasp` / `--no-anygrasp`) | 关闭 | `scripts/run_real_intercept.py` |
| **全流程避障抓取 + 放置** | **ON** | **ON** | **ON** | **ON** (`--container` 或 `--place-xyz`) | `scripts/run_pick_and_place.py` |
| **无障碍物对照 / 纯抓取放置** | **ON** | **OFF** (`--no-avoidance`，仍保桌面/限位) | **ON** | **ON** / 关闭 | 任意脚本加 `--no-avoidance` |
| **自定义模块注入** | 支持外部传入 | 支持外部传入 | 支持外部传入 | 支持外部传入 | `ManipulationPipeline(...)` |

---

## 3. 多频异步实时执行模型

系统将高频力控安全环与重型深度学习推理完全解耦，保证任何视觉或网络延迟都绝不阻塞 500 Hz 电机心跳或 100 Hz CBF-QP 避障：

```mermaid
sequenceDiagram
    participant CAN as 500Hz CAN (RebotArm)
    participant CTRL as 100Hz 控制环 (Pipeline)
    participant CAM as 30Hz 采图 (Grabber)
    participant TRK as 16Hz 异步跟踪 (Tracker)
    participant AG as 8Hz 异步抓取 (AnyGrasp)
    participant PP as 异步3D绕障线程 (A*+IK)
    participant HUD as 独立 Qt5 进程 (HUD)

    CAM-->>CTRL: O(1) 锁读取最新对齐 RGB-D 帧
    CTRL->>TRK: 非阻塞 submit(rgb, depth, T_cam2base, arm_dq, detour)
    TRK-->>CTRL: poll_with_meta() 返回 6D 位姿 + 掩码 + OBB
    CTRL->>CTRL: 自适应协方差 SE(3) EKF + 自运动防抖障碍场 + 25s ObstacleBox 更新
    CTRL->>AG: 仅在手部净空、3帧融合且附带 +1.8cm 侧向余量障碍云时 submit_async()
    AG-->>CTRL: get_latest_plan() 返回 12 球避障 + |J6| 约束的 6D 抓取方案
    CTRL->>PP: 阻塞或重规划周期触发非阻塞 3D A* + 多连杆校验
    PP-->>CTRL: O(1) 收获最新绕障航点（前段 62% 提前腕部插值）
    CTRL->>CTRL: InterceptPlanner (滞回超时) → 分阶段限速 → CLIK → 12+1球 CBF-QP (~0.15–0.45 ms)
    CTRL->>CAN: 写入 (q_cmd, dq_safe, gripper_cmd)
    CAN->>CAN: Pinocchio 重力前馈 + cradle_zero_fade + RS 3段力控夹爪
    CTRL-->>HUD: 非阻塞队列推送叠加帧 + 接收 [G]/[R]/[D]/[Q] 热键
```

---

## 4. 状态机流转与跨模块协作契约

```mermaid
stateDiagram-v2
    [*] --> SEARCH
    SEARCH --> TRACK_APPROACH : EKF收敛 & 容器/AnyGrasp 均已就绪
    TRACK_APPROACH --> VELOCITY_MATCH : 对齐预抓取位 (近距FOV退出支持平滑滑行切入)
    VELOCITY_MATCH --> GRASP_CLOSE : 位姿/相对速度达标 或 宽开口平衡态 settled_commit
    GRASP_CLOSE --> TRACK_APPROACH : 早期闭合人手闯入 -> 立刻张爪退回
    GRASP_CLOSE --> RETREAT : 3段力控夹紧完成 (HOLD)
    RETREAT --> DONE : 未挂载 PlacementModule (纯抓取)
    RETREAT --> ABORTED : 空夹/滑落 (is_holding == False)
    RETREAT --> PLACE_APPROACH : 已挂载 PlacementModule & 夹稳物体 (挂第13球 held_payload)
    PLACE_APPROACH --> PLACE_DESCEND : 到达容器上方 pre_place & 走廊净空
    PLACE_DESCEND --> PLACE_RELEASE : 到达放置高度 或 居中平衡态 place_settled
    PLACE_RELEASE --> PLACE_RETRACT : 释放完成 (抑制近镜自遮 + 刚落物 +6cm 屏蔽)
    PLACE_RETRACT --> DONE : 抬离容器上方 (DONE期禁止写静态记忆)
    ABORTED --> SEARCH : 真机自动恢复 (低空抬离屏蔽 + 等待高位J1/J6/dq静置净空)
    DONE --> SEARCH : 按 [R] (等待 q_err<=0.12 & dq<=0.15 静置) 或 --loop 自动循环
```

### 跨模块安全协作要点
1. **抓取 + 避障协作**：
   - `GraspingModule` 通过 `effective_target_mask_radius()` 将目标屏蔽圆柱动态适配物体与 AnyGrasp 抓取中心，并在绕行中/低空禁止 `moved_far` 假重规划；
   - `GraspingModule.check_early_grasp_close_intrusion()` 区分移动人手与静态障碍：移动人手（`>= 0.10 m/s`）在全连杆 `< 45 mm` 或目标上方 12 cm 走廊内即刻张爪退回；静态障碍按连杆分级擦碰保护（末端 `gripper_end < 10 mm`，上臂 `link3..link6 < 5 mm`），并配合 `settled_commit` 冻结闭合位姿 `_grasp_hold_pose`，防止 MIT 重力柔顺下沉触发误松爪。
2. **放置 + 避障协作**：
   - 抓取阶段：`PlacementModule` 仅在 `SEARCH` 阶段锁定容器（拒绝 `rim_z > 12 cm & conf < 0.32` 的高障碍物误检，低置信度常规容器要求静置 2 帧一致），并通过 `get_corridor_exclusion()` 将容器框沿以下排除出走廊误报与静态记忆（防“盒顶封盖”），同时仍 100% 保留容器壁的 CBF-QP 碰撞约束；
   - 放置阶段：`PLACE_APPROACH` 动态挂载第 13 个 `held_payload` 持物球，绕障高度随实测物体尺寸自适应抬升；`PLACE_DESCEND` 屏蔽容器框沿以下（框上方人手 100% 可见）；`PLACE_RELEASE / PLACE_RETRACT` 抑制近镜黑屏并额外将容器屏蔽顶抬高 `+6 cm` 覆盖刚落入盒内的物体。
3. **FoundationPose + YOLOE 感知-运动解耦闭环**：
   - `xy_yaw` 使用无万向节奇异的 `_world_z_delta_yaw(R_snap, R_now)`（直接将 `R_now @ R_snap.T` 投影到世界 Z 轴 `SO(2)`），兼容任意 OBB 轴序；
   - `PerceptionModule` 随帧跟踪 `(arm_dq_max, detour_active)`，在高速运动（`dq > 0.18 rad/s`）或绕行期间自适应放大 EKF 观测噪声协方差，吸收眼在手相机-关节 40–60 ms 相位滞后，并全高度拦截钻地/斜视跳变、`SE3EKF.predict_to()` 强制物理桌面下界 `min_z_m`；
   - 相机距目标 `< 19.5 cm` 进入 Gemini 2 近距盲区时自动冻结 `/track_one` 更新；高位视野每 8 帧自动执行 YOLOE 语义核验（偏差 `> 9 cm` 当帧重注册纠偏）。

---

## 5. 二次开发与扩展指南

- **新增 6D 跟踪器**：继承 `dynamic_cbf.perception.PoseTracker6D`，实现 `track()` 与 `reset()`，注入 `PerceptionModule(tracker=MyTracker(), ...)` 即可。
- **新增机械臂硬件**：实现 `dynamic_cbf.hardware.RobotInterface`（`connect / get_arm_positions / set_targets / disable_and_disconnect`），传入 `ManipulationPipeline(..., robot=MyRobot())`。
- **仅复用避障能力**：直接实例化 `ObstacleAvoidanceModule.from_config(cfg, kin)`，在任意控制循环中调用 `update_from_depth()` + `filter_velocity(q, dq_nom)`。
- **新增上层技能模块**：仿照 `PlacementModule` 实现独立的规划与状态查询类，在 `ManipulationPipeline` 中按阶段接入即可，无需改动底层避障或硬件驱动。
