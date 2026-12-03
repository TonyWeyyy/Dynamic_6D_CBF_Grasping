# 04 — 动态 6D 位姿实时跟踪 + SE(3) EKF 预测 + 实时深度点云 CBF-QP 避障拦截抓取

面向 **Seeed reBot Arm B601-RS**（6-DoF 无抱闸 RobStride MIT 力控机械臂 + 1-DoF 电机夹爪）与 **Orbbec Gemini 2**（Eye-in-Hand RGB-D 深度相机）的动态目标预测拦截与实时点云安全滤波抓取系统。

> **文档导航**
> - **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**（模块化系统架构）：8 层无环架构图（DAG）、多频异步执行模型、避障/抓取/放置/感知插拔矩阵与二次开发指南。
> - **[docs/MODULE_API_GUIDE.md](./docs/MODULE_API_GUIDE.md)**（模块 API 与随插随用手册）：独立调用避障护盾、6D 抓取、视觉/定点放置、6D 感知及 `ManipulationPipeline` 依赖注入的完整代码模板。
> - **[TECHNICAL_DESIGN.md](./TECHNICAL_DESIGN.md)**（深度技术文档）：一阶稳态滞后分析、SO(3)/SE(3) ESKF 完整数学推导、实时点云处理流水线、多控制点刚体偏置雅可比与对角白化 CLF-CBF-QP、状态机与源码映射、面试高频 6 问。
> - **[OPERATIONS_GUIDE.md](./OPERATIONS_GUIDE.md)**（保姆级上手与真机手册）：ArUco / YOLOE-ICP / Open3D ICP / FoundationPose 实物准备与 HTTP 协议、开机自检与标定核验、Stage 0–4 分阶段测试、`configs/default.yaml` 调参表与故障排查手册。

---

## 核心特性

1. **流形上 SE(3) 误差状态卡尔曼滤波（ESKF）与感知-运动解耦抗漂移**：在切空间 `se(3)` 执行右扰动更新、精确 Rodrigues `exp/log`（含小角泰勒展开与近 `π` 轴提取）、Joseph 形式协方差更新、重置雅可比 `G` 与马氏距离野值门控；支持阻尼前瞻预测 `predict_pose(horizon_s)`、丢帧超 `0.25 s` 自动速度衰减与**物理桌面高度下界（`min_z_m` 防开环钻地）**；并在 `PerceptionModule` 中引入**眼在手自运动相位滞后协方差自适应放大**（机械臂高速绕行 `dq > 0.18 rad/s` 时平滑放大观测噪声，既保持刷新不断链又不注入假速度，慢速/静止时完整保留真实移动目标的高响应追踪）。
2. **四合一可插拔 6D 位姿跟踪器（`PoseTracker6D`）**：
   - `ArUcoDepthTracker`：OpenCV ArUco `IPPE_SQUARE` + Gemini 2 深度中值融合（默认 10 cm `DICT_4X4_50` `ID=0`，带 PnP 一致性门限防手部边缘遮挡污染深度），零额外模型依赖、真机贴码即用；
   - `YoloEICPTracker`（**无标记物推荐**）：开放词汇 `YOLOE-26l-seg`（本机 RTX 4090 D 实测 `~8.7 ms/帧`，支持**单次前向同时分割目标物体与放置容器**）像素级实例分割 + 加固版 Open3D Point-to-Plane ICP（含大幅位移自动重居中与视角切换 PCA 兜底），支持命令行 `--target "toy"` 与 `--container "box"` 等自然语言指定任意桌面物体/容器；
   - `Open3DPointCloudICPTracker`：支持 CAD 网格或首帧 DBSCAN 聚类模板的纯点云 ICP（内置桌面工作区裁剪与底部夹爪伪影屏蔽）；
   - `FoundationPoseClientTracker`：HTTP/1.1 Keep-Alive GPU 微服务客户端（`/register` 与 `/track_one`），与独立环境运行的 FoundationPose 解耦，内置 YOLOE 首帧自动掩码、周期语义自检纠偏、近距深度盲区冻结、全高度钻地/绕行跳变拦截与超时自动降级到 ICP。
3. **自运动感知的实时深度点云障碍场（`ObstacleFieldProcessor`）**：复用本机真实标定 `intrinsics.npz`、`hand_eye.npz` 及实测手眼补偿（`hand_eye_compensation_m = [-0.02, 0.0, +0.015]`），执行底部夹爪折返伪影屏蔽（`v >= 76%, z < 0.28 m`）、Pinocchio 连杆胶囊自遮挡剔除、平顶圆柱目标/容器掩蔽、纯 NumPy 哈希体素降采样与孤立噪点剔除（`min_points_per_voxel=3`）；速度估计结合**2 帧方向一致性防抖 + 相机线速度自适应死区 + 已确认静态表面（`<= 3.5 cm`）边缘视差归零**，彻底区分静态桌面障碍与移动人手；近镜头保护升级为**帧均值去偏结构差分**（完全免疫 Gemini 2 硬件自动曝光跳变）。
4. **障碍物几何感知的 AnyGrasp 6D 抓取与 RS 三段式力控夹紧（`AnyGraspWorker` + `RSForceGripperController`）**：
   - 后台守护线程异步运行 AnyGrasp（`collision_detection=True` + 3 帧净空深度中值融合 + 俯视障碍物 `+1.8 cm` 侧向不确定度预留），经 180° 对称双分支 Pinocchio 链式 IK（`pregrasp → grasp → retreat`）与全臂 12 球表面间隙打分择优；
   - 当近障 12 球余量 `< 48 mm` 时自动触发**径向微倾 + 背离障碍物侧倾 + 18.4 cm 导轨平行墙面 + 相机朝外**的 6D 姿态合成（单次 `~34 ms`），并对 `|J6| > 1.55 rad` 施加硬扭转惩罚，彻底杜绝极端腕部缠绕与下压顶偏；
   - 支持无奇异桌面 `xy_yaw` / `xy_only` / 全 `SE(3)` 动态绑定，配合 500 Hz **B601-RS 三段式力控夹爪**（按预测物宽动态预张开至最高 `4.90 rad` → `-1.5 Nm` 纯力矩闭合 → 触物过拧紧 `+0.20 rad` → `-0.8 Nm` 保压抬升）、分级早期合爪避手守卫（末端 `10 mm` / 上臂 `5 mm` / 移动人手全连杆 `45 mm`）与平衡态闭合位姿冻结。
5. **双层避障与分阶段提速：异步 3D 体素 A* 路径规划（`VoxelPathPlanner`）+ 100 Hz 12+1 球多连杆 CLF-CBF-QP（`CBFQPController`）**：
   - **上层异步无碰撞路径规划（`VoxelPathPlanner`）**：显式识别桌面障碍物 3D 包围盒（`ObstacleBox` 宽/深/高/位置 + 单目深度阴影背面补全），维护带自由空间射线雕刻与 3 帧确认（`min_persist_hits=3`）的 **`25.0 s` 2.5D 静态障碍柱体记忆**（`DONE`/持物期禁止写入防鬼影、按容器/目标柱体自动净化防盒顶封盖）；在**独立后台工作线程**以 `~2–15 ms` 完成各向异性 3D A*（完整包络 18.4 cm 导轨、16.0 cm 张开指尖与实测持物尺寸）+ 多连杆 IK 校验与绕障前段提前腕部姿态插值，100 Hz 主控零阻塞（支持 `--no-path-planner` 开关）；
   - **底层 100 Hz 多连杆 CBF-QP 护盾（`CBFQPController`）**：沿 `link3..link6`、末端指尖、**18.4 cm 夹爪导轨（左/中/右，中心精校 `r=0.035 m`）**及**突出安装的 Gemini 2 相机**共 **12 个 URDF 实测控制球**（搬运期动态挂载第 13 个 `held_payload` 持物球）建立**动/静分级余量 CBF**（移动人手 `42 mm` + 逼近速度前馈 / 静态桌面障碍 `16 mm`）+ 桌面 `z_min` CBF + 关节限位速度盒约束；通过**对角白化预条件化**（`κ = 1`）在 SciPy SLSQP 上以 **0.1–0.5 ms** 稳定求解（内置 Lawson-Hanson LDP-NNLS 兜底）。
6. **容器分级确认、滞回状态机与 B601-RS 无抱闸硬件安全**：
   - **分阶段速度与加速度配置**：转运/绕障段支持 `--max-vel 0.60..0.80 rad/s`（加速度 `3.5 rad/s²`、笛卡尔限速等比例放大），进入 `VELOCITY_MATCH / GRASP_CLOSE` 自动柔化至 `<= 0.42 rad/s`（`PLACE_DESCEND <= 0.48 rad/s`，加速度 `2.5 rad/s²`），硬天花板严格钳位 `<= 1.00 rad/s`；
   - **状态机滞回保护与容器防误锁**：引入 `_close_range_committed` 锁存消除单帧波动导致的 `4.0 s → 1.20 s` 超时悬崖；`PlacementModule` 直接拦截低置信度高障碍物误检（`rim_z > 12 cm & conf < 0.32`），低置信度常规容器需静置连帧确认；`[R]` 复位与异常恢复均要求回到高位并静置（`q_ready_err <= 0.12 & dq <= 0.15`）后才放行识别；
   - **500 Hz CAN MIT 底层与 7 轴安全回零**：集成 Pinocchio 广义重力前馈 + `0.5 s` 启动斜坡 + `30 Nm/s` 限速 + `cradle_zero_fade` 零点淡出；退出或 `Ctrl+C` 先平稳松爪再执行 **7 轴同步零端速余弦斜坡回机械零点 `park_q=[0..0]` + 闭环到位校验**后才失能断链。

---

## 目录结构（8 层模块化、随插随用架构）

```text
04_dynamic_6d_cbf_grasping/
├── README.md                              # 项目总览、快速命令与文档导航
├── TECHNICAL_DESIGN.md                    # 深度技术文档：数学推导、状态机与面试 Q&A
├── OPERATIONS_GUIDE.md                    # 保姆级真机操作手册：标定核验、Stage 0-4 实操、调参与排障
├── docs/
│   ├── ARCHITECTURE.md                    # 8 层模块化架构图、多频异步模型与扩展规范
│   └── MODULE_API_GUIDE.md                # 避障/抓取/放置/感知四大模块独立调用与组合代码模板
├── configs/
│   └── default.yaml                       # 统一 YAML 配置（URDF/标定/EKF/CBF/AnyGrasp/Place/FoundationPose）
├── src/dynamic_cbf/
│   ├── __init__.py                        # 统一公共 API 导出与 Pinocchio cmeel.prefix 路径隔离
│   ├── config.py                          # 分层 Dataclass 配置加载与安全速度硬校验
│   ├── hardware/                          # [层 1: 硬件与无抱闸安全层]
│   │   ├── safety_motion.py               #   cradle_zero_fade / 余弦斜坡 / 7 轴同步 safe_home_arm
│   │   ├── robot.py                       #   RobotInterface / RebotArmAdapter(500Hz MIT) / MockRebotArm / RS三段力控夹爪
│   │   └── camera.py                      #   CameraGrabber(30Hz异步采图) / MockGemini2Camera / open_camera
│   ├── perception/                        # [层 2: 6D 感知与预测层]
│   │   ├── se3_ekf.py                     #   SO(3)/SE(3) 李群原语与 12-DoF ESKF
│   │   ├── trackers.py                    #   ArUco+Depth / Open3D ICP / YOLOE-ICP / FoundationPose(含盲区冻结+YOLOE纠偏)
│   │   └── manager.py                     #   PerceptionModule + AsyncTrackerWorker（即插即用感知插件）
│   ├── avoidance/                         # [层 3: 实时避障护盾层 — 可随插随用!]
│   │   ├── obstacle_field.py              #   深度反投影 / 自遮挡剔除 / 近镜盲区检测 / 射线雕刻障碍场
│   │   ├── cbf_qp.py                      #   ArmKinematics + 0.15ms 多连杆预条件化 CBF-QP
│   │   └── shield.py                      #   ObstacleAvoidanceModule + is_target_corridor_clear（enabled热开关）
│   ├── grasping/                          # [层 4: 动态 6D 抓取层 — 可随插随用!]
│   │   ├── anygrasp.py                    #   AnyGraspWorker / 双分支180° IK / 无奇异 xy_yaw 随动 / 3帧深度融合
│   │   └── module.py                      #   GraspingModule（异步规划 + 融合环 + 早期合爪避手守卫）
│   ├── placement/                         # [层 5: 视觉/定点放置层 — 可随插随用!]
│   │   ├── planner.py                     #   视觉容器 3D 定位 / 固定坐标落点 / 链式 Pinocchio IK 验证
│   │   └── module.py                      #   PlacementModule（视觉容器 / 固定坐标 / 关闭 三模式插拔）
│   ├── planning/                          # [层 6: 路径规划、任务状态机与编排层]
│   │   ├── path_planner.py                #   VoxelPathPlanner（3D 体素 A* + 射线雕刻静态记忆 + 多连杆校验 + 纯追踪引导）
│   │   ├── state_machine.py               #   InterceptPlanner（PICK + PLACE 完整状态机）
│   │   └── pipeline.py                    #   ManipulationPipeline / DynamicGraspRunner（组装 6 大模块，支持依赖注入）
│   ├── visualization/hud.py               # [层 7: 独立进程 Qt5 实时 HUD（6D轴/3D OBB/3D绕障路径/夹爪叉/容器/障碍点云）]
│   ├── simulation/benchmark.py            # [层 8: 动态目标 + 人手入侵离线闭环仿真与消融基准]
│   └── (顶层向后兼容薄代理模块)            # se3_ekf.py / tracker_6d.py / real_runner.py 等 100% 保留旧 import 兼容
├── scripts/
│   ├── run_avoidance_only.py              # 独立避障护盾脚本（仅插 ObstacleAvoidanceModule，验证即插即用）
│   ├── run_real_intercept.py              # 动态避障 + 路径规划 + 拦截抓取脚本（支持 --no-path-planner / --no-avoidance）
│   ├── run_pick_and_place.py              # 全流程路径规划+避障抓取+放置脚本（视觉容器 / 固定坐标 / --loop / --no-path-planner）
│   ├── run_sim_benchmark.py               # 离线 Naive CLIK vs CBF-QP / 预测消融基准脚本
│   ├── foundationpose_server.py           # 独立 foundationpose 环境 HTTP/1.1 6D 实时跟踪 GPU 微服务
│   └── build_object_mesh.py               # 物体米制 .obj 网格生成（几何建模 / 机械臂免手拿多视角环绕扫描）
├── assets/meshes/                         # FoundationPose 物体米制 .obj 网格目录（target_box.obj / toy.obj）
├── third_party/FoundationPose/            # NVlabs 官方 FoundationPose 仓库、mycpp 扩展与预训练权重
└── tests/
    ├── test_se3_ekf.py                    # SO(3) 原语、ESKF 收敛、预测精度与野值门控测试
    ├── test_obstacle_and_cbf_qp.py        # 有限差分雅可比、自遮挡/目标掩码、QP 与避障不变性测试
    ├── test_intercept_and_safety.py       # 4 种跟踪器、AnyGrasp/Place/FoundationPose 防漂移、7轴 safe_home 测试
    ├── test_modular_architecture.py       # 避障/抓取/放置/感知四大模块独立调用与随插随用组合测试
    └── test_path_planner.py               # 异步 3D 体素 A*、25s 静态记忆、ObstacleBox 识别、背离障碍选姿与多障碍闭环抓放测试
```

---

## 快速运行命令

统一使用本机 `rebotarm` 环境 Python：`/home/tony/miniforge3/envs/rebotarm/bin/python`。

### 1. 运行全套离线单元测试（60 项测试）

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping
/home/tony/miniforge3/envs/rebotarm/bin/python -m unittest discover -s tests -v
```

### 2. 运行离线动态目标 + 人手入侵 CBF-QP 基准与消融

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_sim_benchmark.py
```

实测基准对比（B601-RS 真实 URDF，默认速度上限 `0.50 rad/s`，30 Hz 含噪观测 + 野值跳变）：

| 场景 | 控制器 | 拦截成功 | 最小障碍表面间隙 | 碰撞步数 | 平均 QP 耗时 | EKF 位置 / 速度 RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `intruding_hand_linear` | Naive CLIK (No-CBF) | False | `-80.6 mm` | `204` | `0.05 ms` | `2.10 mm` / `6.9 mm/s` |
| `intruding_hand_linear` | **CBF-QP + SE3-EKF** | **True** (`4.58 s`) | **`+59.4 mm`** | **`0`** | **`0.22 ms`** | `2.13 mm` / `6.9 mm/s` |
| `curved_target_fast_hand` | Naive CLIK (No-CBF) | False | `-52.4 mm` | `155` | `0.05 ms` | `2.08 mm` / `9.5 mm/s` |
| `curved_target_fast_hand` | **CBF-QP + SE3-EKF** | **True** (`5.38 s`) | **`+57.7 mm`** | **`0`** | **`0.20 ms`** | `2.09 mm` / `9.1 mm/s` |
| `fast_conveyor_ekf_ablation` | CBF-QP (No-Pred 滞后追击) | False | `inf` | `0` | `0.07 ms` | `2.29 mm` / `8.0 mm/s` |
| `fast_conveyor_ekf_ablation` | **CBF-QP + SE3-EKF** | **True** (`1.37 s`) | `inf` | **`0`** | **`0.07 ms`** | `2.35 mm` / `9.5 mm/s` |

### 3. 运行无硬件全链路 Dry-Run（独立避障 / 拦截抓取 / 抓取放置）

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping
# 独立避障护盾 Dry-Run（仅加载 ObstacleAvoidanceModule）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_avoidance_only.py --mode dry-run --max-duration 4.0 --no-show
# 拦截抓取 Dry-Run
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py --mode dry-run --tracker aruco --max-vel 0.40 --no-show
# 抓取放置 Dry-Run（ArUco + 固定落点 + 人手入侵 + Safe Home）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode dry-run --tracker aruco --place-xyz 0.32,0.16,0.11 --max-vel 0.40 --no-show
```

### 4. 真机启动（B601-RS CAN `can0` + Orbbec Gemini 2）

> 上电前请务必先按 [OPERATIONS_GUIDE.md](./OPERATIONS_GUIDE.md) 完成检查；确保无其他进程占用 `can0`、机械臂停在机械零点支架、桌面净空。真机模式默认同时开启 **AnyGrasp 6D 异步规划**（`--anygrasp` / `--no-anygrasp` 切换）与**实时相机预览窗口**（叠加 YOLOE 目标/容器掩码、6D 坐标轴、AnyGrasp 3D 夹爪叉、3D 放置点菱形标、CBF 障碍点云与右下角深度画中画；按键：`G` 重新规划 AnyGrasp、`R` 重置重新抓取、`D` 切换深度画中画、`Q`/`ESC`/关窗或 `Ctrl+C` 安全松爪并触发 **7 轴平滑归零后再失能**；无显示器可加 `--no-show`）。

#### 4.1 动态避障抓取放置（推荐：`scripts/run_pick_and_place.py`）

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping

# 1) 悬停体检：同时核验目标(toy)、视觉容器(box)识别、AnyGrasp 6D 与链式 IK（不移动，Q/Ctrl+C 回零）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker yoloe_icp --target "toy" --container "box" --hold-only --max-duration 0

# 2) 视觉容器单次抓取放置（全程 100 Hz CBF-QP 避障；放完回 ready_q，按 R 继续抓下一个）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker yoloe_icp --target "toy" --container "box" --max-vel 0.40 --max-duration 0

# 3) 固定坐标放置 + --loop 连续循环抓放（容器不在初始视野内也可放到侧边料框）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker yoloe_icp --target "toy" --place-xyz 0.32,0.18,0.11 --loop --max-vel 0.40 --max-duration 0
```

#### 4.2 纯动态拦截抓取（`scripts/run_real_intercept.py`）

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping

# 体检模式：抬升至 ready_q 悬停，实时打印 ArUco 跟踪与障碍物点云（不执行抓取，Ctrl+C 安全回零）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker aruco --hold-only --max-vel 0.25 --max-duration 0

# 方案 A：ArUco + 深度融合（默认 10 cm DICT_4X4_50 ID=0；--max-duration 0 表示持续运行直到抓取完成或 Ctrl+C）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker aruco --max-vel 0.40 --max-duration 0

# 方案 B（无标记物推荐）：YOLOE 语义分割 + Open3D ICP（用 --target 指定英文物体名，先 --hold-only 确认识别）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker yoloe_icp --target "green block" --hold-only --max-vel 0.25 --max-duration 0
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker yoloe_icp --target "green block" --max-vel 0.40 --max-duration 0

# 方案 C：纯 Open3D 点云 ICP 跟踪（无标记物 / 净空单物体桌面或配置 cad_mesh_path）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker icp --max-vel 0.35 --max-duration 0

# 方案 D：接入独立环境运行的 FoundationPose HTTP 微服务（默认 http://127.0.0.1:5055）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker foundationpose --max-vel 0.45 --max-duration 0
```

---

## FoundationPose 6D 实时跟踪方案（已在本机部署完毕）

本机已独立配置 **`foundationpose`** Conda 环境（Python 3.11 + PyTorch 2.4.1 `cu121` + `nvdiffrast` + `pytorch3d` + `mycpp` + 官方 Refiner/Scorer 权重），与 `rebotarm` 500 Hz 机械臂实时控制环境完全隔离；客户端内置 **YOLOE-26l-seg 自动首帧掩码 + HTTP/1.1 Keep-Alive + 异步非阻塞后台线程（100 Hz CBF-QP 零阻塞）+ 3D OBB 线框实时渲染**，实测 RTX 4090 D 精度 `1.0–1.3 mm`。

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping

# Step 1：为目标物体生成米制 3D 网格（二选一：参数建模 或 Gemini 2 + YOLOE 实景一键扫描）
#   方式 A（盒子/圆柱等规则物体，单位米）：
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/build_object_mesh.py primitive \
  --name target_box --shape box --size 0.06,0.06,0.08
#   方式 B（推荐，任意不规则桌面物体如 toy：机械臂自动抬到桌面正上方多视角环绕扫描，全程免手拿、扫完自动 7 轴安全回零再建网格）：
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/build_object_mesh.py scan \
  --name toy --target "toy" --auto-orbit
#   （或快速单视角 5 帧融合：将 --auto-orbit 换为 --single-shot）

# Step 2（终端 1）：在 foundationpose 环境中启动 6D 跟踪 GPU 微服务
/home/tony/miniforge3/envs/foundationpose/bin/python scripts/foundationpose_server.py \
  --mesh assets/meshes/toy.obj --port 5055

# Step 3（终端 2）：在 rebotarm 环境中运行真机动态抓取或抓取放置（全 6-DoF SE(3) 刚体绑定 + 异步 3D 绕障 + 分阶段提速，--max-vel 0.60 兼顾快转运与 0.42 rad/s 精准抓取）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker foundationpose --fp-mesh toy --target "toy" --container "box" --max-vel 0.60 --max-duration 0
```
