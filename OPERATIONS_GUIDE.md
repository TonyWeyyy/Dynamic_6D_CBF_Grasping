# 04 保姆级快速上手与真机操作手册（B601-RS + Orbbec Gemini 2）

> 本文档面向工程上线与真机调试，覆盖 **硬件与跟踪物准备 → 开机标定自检 → 零硬件仿真/干跑 → 独立避障护盾 → 低速空爪避障 → 动态拦截抓取与抓取放置 → 调参排障** 全流程。  
> 模块化架构与独立模块随插随用代码模板请见 **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)** 与 **[docs/MODULE_API_GUIDE.md](./docs/MODULE_API_GUIDE.md)**；理论推导请见 **[TECHNICAL_DESIGN.md](./TECHNICAL_DESIGN.md)**。

---

## 0. 硬件与跟踪目标准备

### 0.1 硬件接线与工作空间布置

* **机械臂**：Seeed reBot Arm **B601-RS**（6-DoF 无抱闸 RobStride MIT 力控机械臂 + 1-DoF 夹爪），USB-CAN 适配器接入主机并映射为 `can0`（1 Mbps，SDK 内部 500 Hz 控制循环）。
* **深度相机**：**Orbbec Gemini 2**（Eye-in-Hand 固定于腕部，默认配置序列号 `AY6B95F002P`），使用 USB 3.0 线直连主机 USB 3.0 端口（避免经过低速 USB 2.0 Hub 导致 1280×720@30fps 掉帧）。
* **桌面与可达工作区约定**（对应 [configs/default.yaml](./configs/default.yaml)）：
  * 基座系桌面高度：`obstacle_field.table_z_m: 0.00`（若你的实验桌垫高了木板/滑轨，请同步修改该值）。
  * 目标可达区：`intercept.target_workspace_min_m: [0.20, -0.25, 0.00]` 至 `target_workspace_max_m: [0.50, 0.25, 0.28]`（即机械臂正前方 `20–50 cm`、左右 `±25 cm` 范围内，`z_min=0.00` 兼容低矮物体的 FoundationPose 3D 包围盒体心，夹爪末端仍受 `min_base_z_m=0.015 m` 与桌面 CBF 严格保护；最佳抓取区间为 `x ∈ [0.30, 0.45] m, y ∈ [-0.18, 0.18] m`）。
  * 安全机械零点停放姿态：`robot.park_q: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` 与 `robot.gripper_park_rad: 0.0`（**由于 B601-RS 无抱闸，每次上电前机械臂应落稳在机械零点支架上；退出或 `Ctrl+C` 时自动经 7 轴同步余弦斜坡平滑回零、淡出重力前馈并闭环校验到位后才失能**）。

### 0.2 四种 6D 跟踪方案的实物准备

系统通过 `--tracker {aruco,icp,yoloe_icp,foundationpose}` 切换跟踪器（默认 `aruco`）：

#### 方案 A：ArUco 模式（推荐首日零成本当天跑通）

1. **生成并打印标签**：在 `rebotarm` 环境中运行下方命令生成一张高对比度 `DICT_4X4_50` `ID=0` 标签图片（含白边）：
   ```bash
   /home/tony/miniforge3/envs/rebotarm/bin/python -c "
   import cv2
   d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
   img = cv2.aruco.generateImageMarker(d, 0, 400)
   img = cv2.copyMakeBorder(img, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
   cv2.imwrite('/tmp/aruco_id0.png', img)
   print('Saved /tmp/aruco_id0.png')
   "
   ```
   打印时**务必取消“缩放到纸张大小”**（按 100% 原始尺寸或固定缩放打印），裁剪后保留四周至少 `5–8 mm` 白边，平整粘贴在待抓取硬质盒体顶部（推荐使用亚光纸张减少反光）。
2. **精确测量边长并对齐配置**：用直尺或游标卡尺测量**黑色外框边长**（仅量黑色正方形外沿，不含外部白边），填入 [configs/default.yaml](./configs/default.yaml#L60-L67)：
   ```yaml
   tracker:
     default_type: "aruco"
     aruco:
       dict_name: "DICT_4X4_50"
       marker_id: 0
       marker_length_m: 0.10       # 当前默认对齐标准 10 cm 标签；若换用 5 cm 标签务必改为 0.05！
       depth_refine_weight: 0.90   # 90% 融合 Gemini 2 合法中值深度（带 PnP 一致性防遮挡门限）
       min_depth_pixels: 25
   ```
3. **目标与标定板尺寸建议**：本系统对追踪到的目标中心按**平顶圆柱**（`obstacle_field.target_mask_radius_m: 0.120`、顶盖 `z <= t_z + 0.036 m`）做障碍剔除，可完整屏蔽 10 cm ArUco 板及白边四角，同时让贴在板面上方 `> 3.6 cm` 的人手保持 100% 可见；待抓取盒体宽度建议 `4–8.5 cm`（默认 `gripper_open_rad: 4.5`，AnyGrasp 模式按预测物宽动态扩至最高 `4.90 rad`）。

#### 方案 B（无标记物推荐）：YOLOE 语义分割 + Open3D ICP（`--tracker yoloe_icp`）

直接复用本机 RTX 4090 D、`rebot_grasp/models/yoloe-26l-seg.pt` 与本地 `mobileclip2_b.ts`（无需联网、无需额外环境、无需贴码或 CAD 模型）：
1. 用 `--target` 指定待抓物体的英文提示词（支持逗号分隔多个候选，如 `--target "green block"`、`--target "cup"`、`--target "bottle,box"`）；
2. **首跑先用 `--hold-only` 确认识别稳定性**：观察日志中 `cls=...(0.xx)`、`hits` 与 `p_tgt`，确认手伸过去时**不会把手误识别为目标**且 `obs` 正常增大；
3. 针对特别高/矮的物体，可直接通过 `--grasp-z-offset` 微调抓取高度（例如杯子/盒子微调为 `0.00` 或 `-0.015`，默认 `0.010`），通过 `--conf` 调节置信度阈值（默认 `0.22`）。

```bash
# 1) 悬停体检：确认 YOLOE 识别率、3D 坐标与人手避障点云
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker yoloe_icp --target "green block" --hold-only --max-vel 0.25 --max-duration 0

# 2) 真机无标记物动态避障 + 拦截抓取
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker yoloe_icp --target "green block" --max-vel 0.40 --max-duration 0
```

#### 方案 C：纯 Open3D ICP 模式（无需贴码与视觉大模型）

适用于不想在物体表面贴 ArUco 码的场景，支持两种工作模式（配置段 `tracker.icp`）：
1. **无 CAD 模板模式（`cad_mesh_path: null`）**：
   * 首帧自动对高于桌面 `table_z_m + table_z_margin_m`（默认 `0.00 + 0.015 m`）的前景深度点云采样作为刚体参考模板，后续每帧结合 EKF 先验 `T_prior_obj2base` 做 Point-to-Plane ICP 配准。
   * **实物摆放要求**：启动前第一帧视野内**桌面只能出现待抓取目标物体**（不要把手或其他杂物留在工作区内），否则首帧模板会把杂物一起编入模型。
2. **CAD 网格模式（提供 `.ply` / `.obj` / `.stl`）**：
   * 在 [configs/default.yaml](./configs/default.yaml#L73) 设置 `cad_mesh_path: "/abs/path/to/object.ply"`（模型单位必须为**米**，原点建议位于目标几何中心/抓取点）。
   * 关键参数：`voxel_size_m: 0.005`（5 mm 采样）、`max_correspondence_dist_m: 0.03`、`min_fitness: 0.35`（若物体部分被指尖遮挡可适当降至 `0.25`）。

#### 方案 D：FoundationPose HTTP 微服务模式（本机已完整部署并完成真机 3 循环验收）

FoundationPose 依赖特定版本 CUDA / `nvdiffrast` / `pytorch3d`，本机已将其独立部署在 `/home/tony/miniforge3/envs/foundationpose`，通过 HTTP/1.1 Keep-Alive 本地微服务（`scripts/foundationpose_server.py`）与 `rebotarm` 500 Hz 控制环境完全隔离：

* **服务端启动**（终端 1）：
  ```bash
  /home/tony/miniforge3/envs/foundationpose/bin/python scripts/foundationpose_server.py \
    --mesh assets/meshes/toy.obj --port 5055
  ```
* **免手拿自动多视角 3D 建网**（如需扫描新物体，机械臂自动抬到桌面正上方 5 视角环绕扫描并 7 轴安全回零后生成 `.obj`）：
  ```bash
  /home/tony/miniforge3/envs/rebotarm/bin/python scripts/build_object_mesh.py scan \
    --name toy --target "toy" --auto-orbit
  ```
* **客户端加固特性**（[src/dynamic_cbf/perception/trackers.py](./src/dynamic_cbf/perception/trackers.py)、[src/dynamic_cbf/perception/manager.py](./src/dynamic_cbf/perception/manager.py)）：
  - **YOLOE 自动首帧掩码 + 每 8 帧高位语义自检**：若被手带偏或锁空桌（偏差 `> 9 cm`），自动当帧重注册并刷新 AnyGrasp 分割掩码；
  - **感知-运动解耦防漂移**：高速绕行（`dq > 0.18 rad/s` 或 `detour_active=True`）自动放大 EKF 观测噪声协方差吸收 40–60 ms 相机-关节相位滞后，全高度拦截钻地与斜视跳变，`SE3EKF.predict_to()` 强制物理桌面下界 `min_z_m`；
  - **近距深度盲区冻结（`< 19.5 cm`）**：贴近物体进入 Gemini 2 盲区时暂停 `/track_one` 更新而不丢失注册状态，杜绝 `p_tgt_z` 跌破桌面；
  - **无奇异点 `xy_yaw` 桌面随动**：对任意 OBB 轴序（含高度轴竖直向下的扫描模型）均零万向节奇异，静止不抖、真旋转平滑跟随；
  - **异步非阻塞线程**（`AsyncTrackerWorker`）与超时自动降级（`fallback_to_icp: true`），保证 100 Hz CBF-QP 永不阻塞。
* **HTTP 协议路由**：`GET /health`、`POST /register`、`POST /track_one`、`POST /reset`（返回 OBB 中心化 `T_obj2cam` 与米制 `extents`）。

---

## 1. 开机自检与标定核验

所有命令统一在项目根目录执行，并使用 `rebotarm` 环境 Python：

```bash
cd /home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping
```

### 1.1 检查 CAN 总线（`can0` 1 Mbps）与进程占用

```bash
# 1. 查看 can0 状态（若未 UP 或波特率不是 1000000，则先关闭再重配）
ip -details link show can0

# 若显示 DOWN 或未配置：
sudo ip link set can0 down 2>/dev/null || true
sudo ip link set can0 up type can bitrate 1000000

# 2. 确认没有其他遗留 Python/机械臂脚本占用 can0
ps aux | grep -E "rebot|python|can" | grep -v grep
```

### 1.2 检查 Orbbec Gemini 2 与标定文件

```bash
# 1. 确认相机 USB 设备在线
lsusb | grep -i -E "orbbec|2bc5"

# 2. 核验配置、URDF、intrinsics.npz 与 hand_eye.npz
/home/tony/miniforge3/envs/rebotarm/bin/python -c "
import sys; sys.path.insert(0, 'src')
from dynamic_cbf.config import load_config
from dynamic_cbf.tracker_6d import load_calibration
cfg = load_config()
cal = load_calibration(cfg.camera.intrinsics_path, cfg.camera.hand_eye_path)
print('URDF:', cfg.robot.urdf_path)
print('Camera serial:', cfg.camera.serial, 'res:', cal.resolution)
print('K:\n', cal.K)
print('D (after guard):', cal.D)
print('T_cam2tcp:\n', cal.T_cam2tcp)
"
```

> **为什么标定中若 `|k1| > 5.0` 会被安全忽略置零？**  
> 在对齐后的 RGB-D 流或部分相机固件导出标定文件中，Brown-Conrady 畸变系数有时会出现 `|k1| > 5.0` 的异常高阶拟合值（本质上图像已在硬件/SDK 层完成对齐或畸变参数不适用于当前分辨率）。若直接把 `|k1| > 5.0` 传入 `cv2.solvePnP`，像素去畸变迭代会严重发散导致位姿飞出工作空间。因此 [src/dynamic_cbf/tracker_6d.py](./src/dynamic_cbf/tracker_6d.py#L43-L65) 的 `load_calibration()` 与 `rebot_grasp` 中的 `OrbbecGemini2._load_distortion()` 保持完全一致：检测到 `|D[0]| > 5.0` 时安全置为全零矩阵，按无畸变针孔模型求解。

---

## 2. Stage 0 & Stage 1：零硬件全套仿真与基准测试

在连接任何真实电机前，务必先跑通以下三项零硬件验证：

### Stage 0：运行 60 项离线单元测试与闭环仿真（必过）

```bash
/home/tony/miniforge3/envs/rebotarm/bin/python -m unittest discover -s tests -v
```

> 说明：`dynamic_cbf/__init__.py` 已内置 `cmeel.prefix` 路径隔离，避免用户目录 `~/.local` 中的 Pinocchio 4.x 与 `rebotarm` 环境中的 Pinocchio 3.9 发生动态库符号冲突（同时保留 `~/.local` 里的 `cv2.aruco`）。

**预期结果**：全部 **60 项**测试显示 `ok` 并输出 `Ran 60 tests in ~24.8s` / `OK`，覆盖 SO(3)/SE(3) ESKF、12+1 球多控制点雅可比与自运动防抖障碍场、抗自动曝光近镜检测、动静分级白化 CBF-QP、异步 3D 体素 A* 与 25 s 静态记忆、4 种 6D 跟踪器（含 FoundationPose 感知-运动解耦抗漂移）、径向+背离障碍 6D 选姿与 `|J6|` 惩罚、容器防误锁、四大模块独立/组合插拔、5.7 cm 紧贴 16 cm 障碍物 100 Hz 闭环抓放以及异常/`SIGINT` 7 轴 `safe_home`。

### Stage 1：运行离线消融基准（`run_sim_benchmark.py`）

```bash
# 运行全部 3 个场景（共 6 组对照）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_sim_benchmark.py

# 或单独运行某一个场景并保存指标 JSON
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_sim_benchmark.py \
  --scenario intruding_hand_linear \
  --save-json /tmp/sim_benchmark.json
```

**输出各列含义解读**：

| 列名 | 含义与验收参考 |
| :--- | :--- |
| `Scenario` | 测试场景名：`intruding_hand_linear`、`curved_target_fast_hand`、`fast_conveyor_ekf_ablation` |
| `Controller` | 控制器模式：`Naive CLIK (No-CBF)`、`CBF-QP (No-Pred)`、`CBF-QP + SE3-EKF` |
| `Success` | 是否同时满足 `State == DONE` 且全程 `Coll == 0` |
| `State` | 状态机终态（`DONE` / `RETREAT` / `VELOCITY_MATCH` / `ABORTED` 等） |
| `MinClr(mm)` | 机械臂全部控制球与人手真实几何表面的最小净间隙（负值表示穿透碰撞，`CBF-QP + SE3-EKF` 实测 `+59.4 mm` / `+57.7 mm`） |
| `Coll` | 穿透碰撞控制步数（`Naive CLIK` 碰撞 `155–204` 步；`CBF-QP` 必须为 **`0`**） |
| `QP(ms)` | 单步 CBF-QP 平均求解耗时（实测 **`0.07–0.22 ms`**，远低于 100 Hz 周期 10 ms） |
| `MaxDq` | 全程最大单关节速度（严格 `<= 0.500 rad/s`） |
| `GraspT` | 触发 `GRASP_CLOSE` 闭合瞬间的时间戳（`fast_conveyor_ekf_ablation` 中 `SE3-EKF` 仅 `1.37 s`） |
| `EKF_p(mm)` / `EKF_v(mm/s)` | EKF 收敛后的位置 RMSE（`~2.1–2.4 mm`）与速度 RMSE（`~6.9–9.5 mm/s`） |
| `OutRej` | 马氏距离门控成功拦截的 15 cm 视觉跳变野值帧数（`2–3` 帧） |

### Stage 1.5：无硬件全链路干跑（`--mode dry-run`）

```bash
# 快速干跑（不 sleep）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py --mode dry-run --tracker aruco --max-vel 0.40

# 按真实 100 Hz 节拍干跑（可同时测试 Ctrl+C 中断 safe_home）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py --mode dry-run --tracker aruco --max-vel 0.40 --realtime-dry-run
```

预期输出中 `Final State : DONE`、`Avg QP Solve Time` 约 `0.07–0.08 ms`、`Safe Home Executed : True (697 steps)`、`Exception : None`。

---

## 3. Stage 2：真机悬停体检（`--hold-only`，自动弹出实时相机窗口）

推荐直接使用内置的 `--hold-only` 模式：机械臂会以低速平滑抬到 `ready_q` 并借助重力前馈稳定悬停（不执行抓取移动），同时**自动弹出独立进程的实时相机画面窗口**（不阻塞 100 Hz 控制环），直观显示 YOLOE 分割掩码/候选框、ArUco 边框、6D 位姿坐标轴、障碍物点云与右下角深度画中画（按 `D` 切换深度图，按 `Q` / `ESC` / 关窗或终端 `Ctrl+C` 均触发 7 轴平滑归零；无桌面环境可追加 `--no-show`）：

```bash
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker aruco --hold-only --max-vel 0.25 --max-duration 0
```

**阶段验收标准**：
1. 悬停在 `ready_q` 时机械臂稳固不下垂，`q` 波动 `< 0.003 rad`；
2. 将 10 cm ArUco 标定板放在桌面 `x ∈ [0.30, 0.45] m` 处，`hits` 接近 100%，`p_tgt` 跳动 `< 3 mm`；
3. 桌面净空时 `obs=0 clr=inf`；将手掌伸入相机下方/标定板上方 `> 4 cm` 处时，`obs` 立刻上升到数十至数百点、`clr` 实时下降，手拿开后下一帧立刻恢复 `obs=0 clr=inf`；
4. 按 `Ctrl+C` 后，机械臂与夹爪同步缓慢落回机械零点 `q ≈ 0, gripper ≈ 0` 才失能，无突然砸落。

> 若需要完全不开电机的纯相机离线诊断，也可直接把 `OrbbecGemini2` + `ArUcoDepthTracker` + `ObstacleFieldProcessor` 放在静止视野前按需测试（注意处于 `park_q=0` 时相机朝前而非朝桌）。

---

## 4. Stage 3 & Stage 4：真机低速避障 → 动态拦截抓取

### 4.1 上电前无抱闸物理安全核查清单

每次执行 `--mode real` 前逐项确认：
- [ ] `can0` 已按 1 Mbps 启动，且无其他进程占用 CAN；
- [ ] B601-RS 处于折叠安全位姿附近（接近 `park_q`），连接线与 Gemini 2 USB 线有足够余量不拉扯；
- [ ] 桌面已清空非实验杂物，急停开关就在手边；
- [ ] **禁止直接 `--max-vel > 0.50` 起步**（代码虽有 `hard_max = 1.00 rad/s` 硬天花板，首次测试必须 `0.25 rad/s`）。

### 4.2 Stage 3：低速动态避障与恢复测试

以低速 `0.25 rad/s` + `--max-duration 0` 启动（持续运行直到抓取完成或你主动按 `Ctrl+C`）：

```bash
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker aruco --max-vel 0.25 --max-duration 0
```

1. 让贴码目标静止放在桌面 `x ∈ [0.32, 0.45] m`；
2. 当机械臂开始接近目标时，用手掌从侧面或目标正上方伸入末端与目标之间；
3. **预期现象**：`CBFQPController` 驱动机械臂沿安全法向抬升或侧向退让；若手持续遮挡 ArUco 超过 `1.2 s`，运行器自动打印 `returning to SEARCH` 并边避障边回到观察位（**不会直接退出回零**）；撤手后立即重新锁定并直落抓取；
4. 随时按 **`Ctrl+C`**，确认 7 轴（含夹爪）同步平滑回零并落稳后再失能。

### 4.3 Stage 4：正常速度静态/动态拦截抓取闭环

确认 Stage 3 避障与恢复完全顺畅后，推荐日常运行速度 `0.40 rad/s`（动态快速移动目标可逐步提至 `0.45–0.50 rad/s`）：

```bash
# ArUco 模式（推荐日常动态避障与拦截演示）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker aruco --max-vel 0.40 --max-duration 0

# Open3D ICP 模式（无贴码物体，需保持首帧桌面仅有目标物体）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker icp --max-vel 0.35 --max-duration 0

# FoundationPose 模式（需先在另一终端启动 5055 端口推理服务）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_real_intercept.py \
  --mode real --tracker foundationpose --max-vel 0.45 --max-duration 0
```

**操作要领**：
1. **AnyGrasp 许可证核验（如使用 `--anygrasp`，真机默认开启）**：若机器重启后 Docker 网桥 MAC 变更，AnyGrasp SDK 可能提示 `License passed: False (feature id mismatch)`。请先按 `/home/tony/wey/rebot_developer/rebot_grasp/AnyGrasp通行证问题解决.md` 核验/恢复许可证（`python /home/tony/wey/rebot_developer/rebot_grasp/scripts/anygrasp_env_check.py --check-license`）。即使暂未恢复许可证，本程序也会自动降级到内置 6D 抓取，且**手眼补偿 `[-2cm, 0, +1.5cm]` + 宽张开 + RS 三段式力控夹紧**均会立即生效！
2. 在 `ready_q` 视野中心（`x ∈ [0.32, 0.45] m, y ∈ [-0.15, 0.15] m`）放置目标物体；测动态抓取时，待锁定后以 **`0.03–0.08 m/s`** 在桌面平稳拉动或滑动目标；
3. 观察完整状态流转：`SEARCH -> TRACK_APPROACH`（AnyGrasp 后台规划 6D 抗碰撞姿态，按物宽动态预张开并逼近工具 `-X` 预抓取位）`-> VELOCITY_MATCH`（沿工具 `+X` 直线插入含 `+2 cm` 插入深度，遇手实时暂停避让）`-> GRASP_CLOSE`（`-1.5 Nm` 纯力矩闭合 → 触物过拧紧 `+0.20 rad` → `-0.8 Nm` 保压）`-> RETREAT`（沿 `-X`/向上稳定抬起）`-> DONE`（交互模式下悬停稳稳拿着物体，按 `R` 松爪继续抓下一个，按 `Q`/`ESC`/`Ctrl+C` 轻轻松开物体后执行 7 轴 `safe_home` 回机械零点）。

### 4.4 Stage 4.5：全流程动态避障抓取放置（`scripts/run_pick_and_place.py`）

`run_pick_and_place.py` 在上述抓起能力基础上串联完整放置闭环：`... -> RETREAT -> PLACE_APPROACH -> PLACE_DESCEND -> PLACE_RELEASE -> PLACE_RETRACT -> DONE`，并具备以下安全保障：
- **抓前容器分级确认与链式 IK 预检**：自动拦截高障碍物误检（`rim_z > 12 cm & conf < 0.32`），低置信度常规容器需静置连帧确认；未锁定可达容器或距目标 `< 6 cm` 时安全悬停等待；
- **异步 3D 绕障 + 18.4 cm 导轨/持物全包络保护**：静态障碍物（如水瓶、纸盒、挡板）位于抓取或搬运路径中时，后台线程 `~2–15 ms` 自动规划 3D 无碰撞绕障轨迹并动态挂载 `held_payload` 第 13 个控制球；
- **空夹/滑落检测与安全复位**：三段式力控夹爪若触及 `-0.65 rad` 空夹限位或搬运途中掉落，立刻中止转移并自动回 `SEARCH` 重试；按 `[R]` 复位或异常恢复时等待机械臂回到高位并静置（`q_err <= 0.12 & dq <= 0.15`）后才放行识别；
- **分阶段提速与全阶段 100 Hz CBF-QP 避障**：支持 `--max-vel 0.60` 快速转运绕障，进入 `VELOCITY_MATCH / GRASP_CLOSE` 自动柔化至 `<= 0.42 rad/s`（`PLACE_DESCEND <= 0.48 rad/s`）；搬运与下放期间实时屏蔽容器框沿以下（释放/抬离期额外 `+6 cm` 覆盖落物），而伸到容器上方的人手保持 100% 可见，触发 `PLACE_DESCEND` 立即上抬暂停等待；
- **摆放建议**：使用 `--container "box"` 视觉找框时，将容器放在 `ready_q` 相机完整视野内（建议 `x ∈ [0.38, 0.46] m, y ∈ [±0.10, ±0.16] m`），确保目标与容器同框可见；若料框在侧边视野外（如 `x ≈ 0.32 m, y ≈ ±0.18 m`），直接用 `--place-xyz 0.32,0.18,0.11`。

```bash
# 1) 悬停体检：核验目标 + 容器识别框 + ObstacleBox + 3D 蓝橙色 PLACE 菱形标记
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker yoloe_icp --target "toy" --container "box" --hold-only --max-duration 0

# 2) FoundationPose + 视觉容器单次抓取放置（推荐最终形态：异步 3D A* 绕障 + 分阶段提速 0.60/0.42 rad/s）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker foundationpose --fp-mesh toy --target "toy" --container "box" \
  --max-vel 0.60 --max-duration 0

# 3) YOLOE-ICP 无扫描视觉容器连续循环抓放（--loop 自动放完一个继续抓下一个）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker yoloe_icp --target "toy" --container "box" --loop --max-vel 0.50 --max-duration 0

# 4) 固定坐标放置（支持所有跟踪器，容器无需在初始相机视野内）
/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_pick_and_place.py \
  --mode real --tracker yoloe_icp --target "toy" --place-xyz 0.32,0.18,0.11 --max-vel 0.50 --max-duration 0
```

---

## 5. `configs/default.yaml` 调参表与常见故障排查

### 5.1 核心配置调参速查表

| 配置节.参数 | 默认值 | 物理含义 | 调大 / 调小的影响 |
| :--- | :--- | :--- | :--- |
| `robot.max_joint_vel_rad_s` | `0.50` | 转运/绕障段关节速度上限（rad/s，硬天花板 `1.00`） | 命令行 `--max-vel` 可覆盖；日常流畅推荐 `0.50–0.60`（精抓段自动柔化） |
| `robot.precision_joint_vel_rad_s` | `0.42` | 抓取/闭合精细段自动降速上限（rad/s；`PLACE_DESCEND <= 0.48`） | 兼顾高速转运与近距精准柔顺插入 |
| `robot.transit_rate_limit_rad_s2` / `precision_` | `3.5` / `2.5` | 转运段 / 精细段关节加速度限幅（rad/s²） | 高速绕障时响应更利落，近距抓放更平稳 |
| `robot.safe_home_vel_rad_s` | `0.35` | 启动抬臂与退出 `safe_home` 余弦斜坡峰值速度 | 调小更柔和但回零耗时更长 |
| `robot.park_q` / `gripper_park_rad` | `[0..0]` / `0.0` | 机械零点停放位姿与夹爪归零角（rad） | 配合 `cradle_zero_fade` 确保断电前平稳落座零位支架 |
| `robot.gripper_open_rad` / `close_rad` | `4.5` / `-0.45` | 夹爪默认预张开（约 8.1 cm，AnyGrasp 动态扩至 `4.90 rad`）/ 闭合目标角 | 抓取极宽物体可调至 `4.8`；真机闭合走 RS 三段式纯力矩闭环 |
| `camera.depth_min_m` | `0.16` | 最小有效深度截断（m） | 配合底部指尖带屏蔽消除近距夹爪自检 |
| `ekf.sigma_acc_linear` | `0.35` | 线加速度过程噪声（m/s²） | 物体急转弯/变速快时调大（`0.5–0.8`），静止/匀速时调小更稳 |
| `ekf.sigma_meas_pos` / `rot` | `0.008` / `0.060` | 6D 观测位置（m）/ 姿态（rad）噪声 | 机械臂高速绕行时由 `PerceptionModule` 自动放大以吸收相位滞后 |
| `ekf.mahalanobis_gate` | `36.0` | 6-DoF 卡方野值门控阈值 | 调小抗跳变更严但可能误拒急加速帧；调大更宽容 |
| `ekf.linear_vel_decay` | `0.30` | 前瞻预测速度衰减系数 `λ_v`（1/s） | 曲线运动或手推启停防外推过冲 |
| `obstacle_field.stride` | `4` | 深度图反投影像素步长 | 需检测极细障碍物（如单根手指/笔杆）可降至 `3` 或 `2` |
| `obstacle_field.table_z_m` / `margin` | `0.00` / `0.032` | 基座系桌面高度与桌面过滤余量（m） | 桌面垫板增厚时同步调高 `table_z_m`；过滤 `< 3.2 cm` 桌面双目波纹 |
| `obstacle_field.self_mask_links` | `0.032–0.080` | 各连杆自遮挡球半径（m） | **严禁大于 `cbf_qp.control_points` 对应半径**，否则近爪人手会被误删 |
| `obstacle_field.target_mask_radius_m` | `0.120` | 平顶圆柱目标掩蔽水平半径（m，顶高 `t_z+3.6cm`） | 适配 10 cm ArUco 板；YOLOE/FoundationPose 自动按实测 OBB 动态收缩 |
| `obstacle_field.top_k_per_control_point` | `5` | 每个控制球约束的最近障碍点数 | 覆盖手掌与多障碍表面包络，兼顾求解速度（`< 0.5 ms`） |
| `cbf_qp.gamma_obstacle` | `2.2` | 障碍物 CBF Class-K 增益（1/s） | **调小（如 `1.8`）更早温和绕行**；调大更贴近才退让 |
| `cbf_qp.obstacle_safety_margin_m` / `static_` | `0.042` / `0.016` | 动态移动人手 / 静态桌面障碍安全表面裕度（m） | 动静分离：人手保持 42 mm 大裕度急避，静态障碍允许 16 mm 精准贴近 |
| `cbf_qp.obstacle_vel_gain` | `1.00` | 仅逼近向的障碍速度前馈倍率 `β_v` | 配合自运动速度防抖，对快速迎面伸手极灵敏且无静态误报 |
| `path_planner.static_memory_horizon_s` | `25.0` | 射线雕刻静态障碍 2.5D 记忆时长（s，真机需 3 帧确认） | 覆盖完整跨视野 pick→place 循环；障碍移走后 `< 0.1 s` 射线雕刻清除 |
| `path_planner.inflation_radius_m` / `z_overtop_` | `0.100` / `0.095` | 3D A* 空手水平/越顶膨胀半径（m，持物随物体尺寸自动放大） | 完整覆盖 18.4 cm 夹爪导轨（`±9.2 cm`）与 16.0 cm 张开指尖 |
| `intercept.xy_align_tol_m` | `0.042` | `TRACK_APPROACH -> VELOCITY_MATCH` 水平阈值（m） | 下压期仍持续精对齐至 `grasp_pos_tol_m` |
| `intercept.grasp_pos_tol_m` | `0.018` | 触发闭合的位置误差阈值（m） | 近障宽开口静置平衡态（`<= 26 mm XY` 满 `0.45 s`）自动 `settled_commit` |
| `intercept.grasp_z_offset_m` | `0.010` | 闭合时末端高于目标中心的 Z 偏置（m） | 非 AnyGrasp 模式生效；AnyGrasp 模式使用 `insertion_depth_m: 0.020` |
| `intercept.yield_clearance_m` | `0.055` | 暂停下压的移动障碍净间隙阈值（m） | 小于此间隙时暂停下压并交给 CBF 退让（静态障碍 `>= 11 mm` 不阻死下压） |

### 5.2 常见故障排查手册

| 现象 | 根因定位 | 精确解决调法 |
| :--- | :--- | :--- |
| **1. 手靠近夹爪时避让偏晚，或细小障碍漏检** | (1) `gamma_obstacle` 偏大；(2) 障碍物过细在 `stride: 4` + `min_points_per_voxel: 3` 下点数不足 | (1) 调小 `gamma_obstacle`（如 `2.2 -> 1.8`）或略增 `obstacle_safety_margin_m`（`0.042 -> 0.048`）；(2) 把 `obstacle_field.stride` 从 `4` 改为 `3` |
| **2. 手离开后空桌仍有残留障碍点 / 偶尔乱躲** | (1) 桌面实际高度高于 `table_z_m + table_filter_margin_m`；(2) 标定板或物体大于 `target_mask_radius_m`（默认 `0.120` 适配 10 cm 板）；(3) 腕部 USB 线松垂入镜 | (1) 用 `--hold-only` 观察 `obs` 与 `near=...` 坐标：若 `z` 在 `0.02–0.03 m` 调高 `table_filter_margin_m`；(2) 若物体宽度超 20 cm 相应增大 `target_mask_radius_m`；(3) 扎牢腕部 USB 线勿入相机下方视野 |
| **3. 接近目标后反复回 `SEARCH` 不下压抓取** | (1) 目标放得太远（接近 `x > 0.48 m`）导致提前出视野；(2) `marker_length_m` 与实际打印尺寸不符导致 PnP 与深度偏差 | (1) 将目标放在推荐区间 `x ∈ [0.30, 0.45] m, y ∈ [-0.15, 0.15] m`；(2) 用尺子确认 ArUco 黑色外框边长与 `tracker.aruco.marker_length_m` 一致（10 cm 为 `0.10`） |
| **4. 换小目标/5 cm ArUco 板后感觉避障盲区偏大** | `target_mask_radius_m: 0.120` 是按 10 cm 标定板白边四角标定的 | 换回 5 cm 标签时同步改小 `marker_length_m: 0.05` 与 `target_mask_radius_m: 0.075` |
| **5. 导入 `pinocchio` 报 `undefined symbol`** | 用户目录 `~/.local/.../cmeel.prefix` 的 Pinocchio 4.x 与 `rebotarm` 环境 3.9 ABI 冲突 | 通过 `dynamic_cbf` 或 `scripts/*.py` 启动已自动隔离 `cmeel.prefix`；不要加 `python -s`（否则会隐藏 `~/.local` 中的 `cv2.aruco`） |
| **6. 抓取高度偏高或偏低 / 夹爪开口不够宽** | 物体高度、厚度或 ArUco 粘贴位置相对抓取中心有偏置 | (1) 调整 `intercept.grasp_z_offset_m`（默认 `0.010`，想抓更深可降至 `0.0` 或 `-0.01`，注意 `table_safety_margin_m: 0.015` 会保护不撞桌）；(2) 物体较宽时调大 `robot.gripper_open_rad`（默认 `4.5`） |
