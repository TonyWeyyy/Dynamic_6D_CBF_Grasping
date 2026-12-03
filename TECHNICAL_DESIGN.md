# 04 深度技术设计手册：动态 6D 跟踪 + SE(3) EKF 预测 + 实时点云 CBF-QP 拦截抓取

> **适用平台**：Seeed reBot Arm **B601-RS**（6-DoF 无抱闸 RobStride MIT 力控机械臂 + 1-DoF 电机夹爪，`can0` 1 Mbps，500 Hz CAN 环）+ **Orbbec Gemini 2**（Eye-in-Hand RGB-D 相机，1280×720 @ 30 Hz）  
> **复用资产**：`ReBot_Arm_RS_custom.urdf`（末端坐标系 `gripper_end`）、`rebotarm_rs.yaml`、`intrinsics.npz`、`hand_eye.npz`（约定 `T_cam2base = T_comp @ T_ee2base @ T_result`）  
> **架构与接口文档**：8 层模块化随插随用架构与独立模块调用模板见 **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)** 与 **[docs/MODULE_API_GUIDE.md](./docs/MODULE_API_GUIDE.md)**；  
> **实操入口**：装机检查、干跑验证、阶段化真机调试与调参排障请直接阅读 **[OPERATIONS_GUIDE.md](./OPERATIONS_GUIDE.md)**。

---

## 1. 问题背景与核心工程难点

传统桌面抓取采用 **"静态单帧 RGB-D 拍照 → 预测抓取位姿 → 离线轨迹规划 → 开环执行"** 范式，在目标持续运动且有人手随机入侵的动态人机协作场景下存在三个本质瓶颈：

### 1.1 静态抓放 vs 动态 6D 预测拦截（一阶稳态跟踪滞后）

若机械臂仅以标称比例笛卡尔闭环逆解（CLIK）追击目标**当前帧**观测位姿 `p_obj(t)`，即 `x_dot_cmd = K_p * (p_obj(t) - p_ee(t))`，当目标以恒定速度 `v_obj` 运动时，系统必然存在无法消除的**一阶稳态位置滞后**：

```text
e_ss = ||p_obj(t) - p_ee(t)||_ss = ||v_obj|| / K_p
```

代入本系统默认参数（[configs/default.yaml](./configs/default.yaml) 中 `clik_kp_pos: 4.5`、`grasp_pos_tol_m: 0.018`），当传送带速度达到 `0.095 m/s`（基准场景 `fast_conveyor_ekf_ablation`）时：

```text
e_ss = 0.095 / 4.5 = 21.1 mm > 18.0 mm (grasp_pos_tol_m)
```

末端会长期跟在目标后方追逐而无法触发闭合条件，直至目标滑出工作空间（实测无预测基线在 `fast_conveyor_ekf_ablation` 中以 `VELOCITY_MATCH` 超时失败）。引入 **SE(3) 误差状态卡尔曼滤波（ESKF）** 后，状态机依据当前接近距离动态计算前瞻时域 `τ`，通过 `predict_pose(tau)` 输出**前瞻引导位姿** `T_pred(t + τ)` 并叠加**速度前馈** `(v_ff, ω_ff)`，使理论稳态滞后 `e_ss → 0`，并在 `GRASP_CLOSE` 期间持续以同步速度闭合平行夹爪，避免目标与指尖发生相对滑移。

### 1.2 近距离手眼遮挡与盲区外推（Coast）

Orbbec Gemini 2 的有效最小深度截断设为 `depth_min_m = 0.16 m`（避开底部张开夹爪指尖）。由于相机安装在腕部（Eye-in-Hand），且张开的黑色夹爪位于图像底带（`v >= 76%`），当机械臂逼近目标至 `dist <= 16.5–19.5 cm` 时，物体会自然进入双目近距深度盲区或指尖遮挡区。若此时立即判为“目标丢失”，机械臂会在抓前最后一刻反复退回；若让 FoundationPose 在黑深度帧上强行迭代，则会把估计 Z 坐标拽入桌下。

本系统在 [planning/state_machine.py](./src/dynamic_cbf/planning/state_machine.py)、[perception/se3_ekf.py](./src/dynamic_cbf/perception/se3_ekf.py)、[perception/manager.py](./src/dynamic_cbf/perception/manager.py) 与 [perception/trackers.py](./src/dynamic_cbf/perception/trackers.py) 中设计了**五级近距平滑过渡与感知-运动解耦防漂移机制**：
1. **眼在手自运动相位滞后协方差放大**：`AsyncTrackerWorker` 随帧记录提交时的 `(arm_dq_max, detour_active)`；当机械臂高速绕行（`dq > 0.18 rad/s` 或 `detour_active=True`）时，USB RGB-D 与关节角存在 ~40–60 ms 相位滞后，系统自适应放大 EKF 观测噪声标准差（保持观测刷新不断链，同时阻断假速度注入），并全高度拦截钻地（`< table_z - 10 mm`）与斜视跳变；机械臂慢速/静止时自动恢复标称噪声以完整跟踪真实移动目标；
2. **近距深度盲区冻结**：`FoundationPoseClientTracker` 在相机距目标 `< 19.5 cm`（或 OBB 内有效深度 `< 18%`）时暂停 `/track_one` 更新而不丢失注册状态，杜绝黑深度帧把 `p_tgt_z` 拽入负值；
3. **近距视野退出识别与滞回锁存**：`InterceptPlanner` 记录最后实测距离 `_last_seen_dist_m` 并维护 `_close_range_committed` 滞回锁存——进入近距锁定（`<= 18.5 cm` / 静物 `<= 22 cm`）或 `VELOCITY_MATCH` 后，单帧间隙波动或短暂让行只触发 `yielding` 暂停而**绝不将超时从 `4.0 s` 突降回 `1.20 s`** 误报 `target_lost`；已进入 `GRASP_CLOSE` 后永不因视觉丢失中止；
4. **物理桌面下界与失跟速度衰减**：`SE3EKF.predict_to(..., stale_decay_after_s=0.25, stale_vel_decay_rate=3.0, min_z_m=table_z - 0.005)` 在连续丢帧超 `0.25 s` 后指数衰减内部速度，并硬钳位桌面物理高度下界防止开环滑行钻地；
5. **抗自动曝光近镜保护**：`detect_near_lens_intrusion` 采用帧均值去偏的结构差分（免疫 Gemini 2 硬件自动曝光跳变）与 `cam_z >= 0.205 m` 深度黑屏门槛（低空 `SEARCH` 回撤期抑制），虚拟障碍点置于镜头前 `0.145 m` 避免穿透相机碰撞球。

### 1.3 零 `osqp / cvxpy` 依赖实现 0.2 ms 级精确 CBF-QP，与自遮挡陷阱

1. **无外部 C++ QP 求解器依赖的挑战**：为保证 `rebotarm` 真机环境的轻量可控，系统仅依赖通用科学计算库 `scipy.optimize.minimize(..., method="SLSQP")` 与 `scipy.optimize.nnls`。然而直接把松弛变量惩罚（`slack_weight_obstacle = 12000.0`, `slack_weight_table = 25000.0`）与关节速度权重（`dq_weights = 1.0`）送入序列二次规划，Hessian 条件数会达到 `κ = 2.5 × 10⁴`，SLSQP 极易出现步长退化或伪不可行。本项目通过**对角白化预条件化**（Diagonal Whitening）与约束行单位归一化将问题等价转换为条件数 `κ = 1.0` 的标准最小距离问题（LDP），在 SciPy SLSQP 上实测平均耗时 **`0.07–0.22 ms`**，并内置 **Lawson-Hanson LDP-NNLS** 二级兜底与最小松弛抬升 `z_feas` 保底。
2. **自遮挡半径过膨胀陷阱**：Eye-in-Hand 深度流同时包含机械臂自身连杆、目标物体和入侵人手。剔除机械臂自身点云时，[configs/default.yaml](./configs/default.yaml) 中的 `self_mask_links` 半径必须紧贴真实连杆包络（如 `link3: 0.036`, `link4: 0.034`, `link5: 0.032`, `link6: 0.032`, `gripper_end: 0.034`），**严格小于** `cbf_qp.control_points` 碰撞球半径（`0.038–0.045 m`）。若误将 `gripper_end` 自遮挡半径设为 `9.5 cm` 等过大值，逼近夹爪 `8 cm` 的人手会被误删成“机械臂自身”，导致 CBF 在碰撞前夕失明。

---

## 2. 完整数学推导

### 2.1 SO(3) 李群原语、小角/近 π 稳定性与右雅可比

实现位置：[src/dynamic_cbf/perception/se3_ekf.py](./src/dynamic_cbf/perception/se3_ekf.py)。

对旋转向量 `φ ∈ R³`，记转角 `θ = ||φ||₂`，反对称 hat 映射 `[φ]_× ∈ so(3)` 与 vee 逆映射 `(·)^∨` 定义为：

```text
          [  0   -φ₃   φ₂ ]
[φ]_×  =  [  φ₃   0   -φ₁ ] ,       vee([φ]_×) = φ
          [ -φ₂   φ₁   0  ]
```

#### （1）指数映射 `exp: so(3) → SO(3)`（`so3_exp`）

```text
exp([φ]_×) = I₃ + (sin(θ) / θ) * [φ]_× + ((1 - cos(θ)) / θ²) * [φ]_×²
```

当 `θ² < 1e-12` 时，为避免 `sin(θ)/θ` 和 `(1 - cos(θ))/θ²` 的 `0/0` 数值下溢，采用 4 阶泰勒展开：

```text
exp([φ]_×) ≈ I₃ + (1 - θ² / 6) * [φ]_× + (1/2 - θ² / 24) * [φ]_×²
```

#### （2）对数映射 `log: SO(3) → R³`（`so3_log`）

先通过迹计算角度 `θ = arccos(clip((tr(R) - 1) / 2, -1, 1))`，按三个数值区间分支处理：

1. **小角区间（`θ < 1e-7`）**：`θ / sin(θ) ≈ 1 + θ² / 6`，直接取反对称分量：
   ```text
   log(R) = 0.5 * vee(R - Rᵀ) * (1 + θ² / 6)
   ```
2. **常规区间（`1e-7 ≤ θ ≤ π - 1e-5`）**：
   ```text
   log(R) = (θ / (2 * sin(θ))) * vee(R - Rᵀ)
   ```
3. **近 π 奇异邻域（`π - θ < 1e-5`）**：此时 `sin(θ) → 0` 且 `R - Rᵀ → 0`，常规公式严重丧失精度。利用 `θ = π` 时 Rodrigues 退化关系 `0.5 * (R + I₃) = u uᵀ`（`u` 为单位转轴），取对角线最大分量所在行确定主轴：
   ```text
   u_i = sqrt(max(0, (R_ii + 1) / 2))
   u_j = (R_ij + R_ji) / (4 * u_i)    (j ≠ i)
   ```
   归一化 `u ← u / ||u||₂` 后，若非零反对称向量 `w_skew = 0.5 * vee(R - Rᵀ)` 与 `u` 点积为负，则翻转 `u ← -u` 以定号，返回 `θ * u`。

#### （3）左右雅可比及其逆（`so3_left_jacobian`, `so3_right_jacobian`, `so3_left_jacobian_inv`）

左雅可比 `J_l(φ)` 与右雅可比 `J_r(φ) = J_l(-φ)` 分别为：

```text
J_l(φ) = I₃ + ((1 - cos(θ)) / θ²) * [φ]_× + ((θ - sin(θ)) / θ³) * [φ]_×²
J_r(φ) = I₃ - ((1 - cos(θ)) / θ²) * [φ]_× + ((θ - sin(θ)) / θ³) * [φ]_×²
```

当 `θ² < 1e-12` 时使用泰勒展开 `J_l(φ) ≈ I₃ + (1/2) [φ]_× + (1/6) [φ]_×²`。左雅可比逆矩阵为：

```text
J_l⁻¹(φ) = I₃ - (1/2) * [φ]_× + (1/θ² - cot(θ/2) / (2θ)) * [φ]_×²
```

小角 `θ² < 1e-12` 时展开为 `I₃ - (1/2) [φ]_× + (1/12) [φ]_×²`。它们满足一阶 Baker-Campbell-Hausdorff（BCH）恒等式：

```text
exp(φ + δφ) ≈ exp(φ) * exp(J_r(φ) * δφ) ≈ exp(J_l(φ) * δφ) * exp(φ)
```

---

### 2.2 12 维 SE(3) 误差状态卡尔曼滤波（ESKF）

实现位置：[src/dynamic_cbf/perception/se3_ekf.py](./src/dynamic_cbf/perception/se3_ekf.py)。

定义流形标称状态 `x = (p, R, v, ω) ∈ R³ × SO(3) × R³ × R³`，其中 `p, v` 表示物体在**基座系**下的位置与线速度，`ω` 表示物体在**自身本体系**下的角速度（世界系角速度为 `ω_world = R @ ω`）。真实状态与标称状态间采用**右扰动误差状态** `δx = [δpᵀ, δθᵀ, δvᵀ, δωᵀ]ᵀ ∈ R¹²`：

```text
p = p_hat + δp
R = R_hat @ exp(δθ)
v = v_hat + δv
ω = ω_hat + δω
```

#### （1）恒扭速离散预测与 12×12 线性化转移阵

标称状态传播方程（`predict(dt)`）：

```text
p_hat_{k+1} = p_hat_k + v_hat_k * Δt
R_hat_{k+1} = proj_SO3(R_hat_k @ exp(ω_hat_k * Δt))
v_hat_{k+1} = v_hat_k
ω_hat_{k+1} = ω_hat_k
```

对旋转部分进行右扰动一阶线性化：

```text
R_hat_{k+1} @ exp(δθ_{k+1}) = R_hat_k @ exp(δθ_k) @ exp((ω_hat_k + δω_k) * Δt)
```

左乘 `R_hat_{k+1}ᵀ = exp(-ω_hat_k * Δt) @ R_hat_kᵀ`，利用 SO(3) 伴随恒等式与 BCH 公式，得到：

```text
δθ_{k+1} ≈ exp(ω_hat_k * Δt)ᵀ * δθ_k + J_r(ω_hat_k * Δt) * Δt * δω_k
```

由此写出精确的 `12×12` 误差状态转移雅可比 `F_k`（`_build_F_and_Q`）：

```text
      [ I₃   0                  Δt * I₃   0                      ]
F_k = [ 0    exp(ω_hat_k*Δt)ᵀ   0         J_r(ω_hat_k*Δt) * Δt   ]
      [ 0    0                  I₃        0                      ]
      [ 0    0                  0         I₃                     ]
```

设连续白加速度与角加速度噪声功率谱密度分别为 `q_a = σ_acc_lin²` 与 `q_α = σ_acc_ang²`，在 `[0, Δt]` 上精确积分并附加微小数值正则项，得到块耦合过程噪声阵 `Q_k`：

```text
Q_(p,v) = [ (0.25*Δt⁴*q_a + 1e-10)*I₃    0.5*Δt³*q_a*I₃          ]
          [ 0.5*Δt³*q_a*I₃               (Δt²*q_a + 1e-9)*I₃     ]

Q_(θ,ω) = [ (0.25*Δt⁴*q_α + 1e-10)*I₃    0.5*Δt³*q_α*I₃          ]
          [ 0.5*Δt³*q_α*I₃               (Δt²*q_α + 1e-9)*I₃     ]
```

协方差传播：`P_{k+1|k} = 0.5 * (F_k P_k F_kᵀ + Q_k + (F_k P_k F_kᵀ + Q_k)ᵀ)`。

#### （2）切空间观测更新、马氏野值门控与重置雅可比 G

收到来自 6D 跟踪器的基座系位姿观测 `T_meas = (R_meas, p_meas)` 后（经 SVD 投影到 `SO(3)`），在切空间 `R⁶` 构造观测创新量 `y` 与观测雅可比 `H = [I₆, 0_{6×6}]`：

```text
y = [ p_meas - p_hat          ] ∈ R⁶
    [ log(R_hatᵀ @ R_meas)    ]

S = H P Hᵀ + R_cov = P[0:6, 0:6] + diag(σ_p² * I₃, σ_r² * I₃)
```

1. **马氏距离野值门控**：计算 `d_M² = yᵀ S⁻¹ y`。当已完成至少 3 次更新（`update_count >= 3`）且 `d_M² > chi2_gate`（默认 `mahalanobis_gate: 36.0`）时，拒绝当前跳变帧并累加 `consecutive_rejects`；若连续拒绝达到 `max_consecutive_rejects`（默认 `6`），则判定目标发生真实重定位，自动以当前帧重新 `initialize()` 恢复跟踪。
2. **卡尔曼增益与流形注入**：计算 `K = P Hᵀ S⁻¹ ∈ R^{12×6}` 与 `δx_hat = K y`，注入流形并做物理速度限幅（`max_linear_speed_m_s = 0.80`, `max_angular_speed_rad_s = 3.00`）：
   ```text
   p_hat ← p_hat + δp_hat
   R_hat ← proj_SO3(R_hat @ exp(δθ_hat))
   v_hat ← v_hat + δv_hat
   ω_hat ← ω_hat + δω_hat
   ```
3. **Joseph 协方差更新与 ESKF 重置雅可比 G**：先用数值稳定的 Joseph 形式保证对称半正定，再用重置雅可比 `G` 将切空间协方差精确迁移到更新后的标称姿态帧：
   ```text
   P_upd = (I₁₂ - K H) P (I₁₂ - K H)ᵀ + K R_cov Kᵀ
   G     = blkdiag(I₃, I₃ - 0.5 * [δθ_hat]_×, I₆)
   P     ← 0.5 * (G P_upd Gᵀ + (G P_upd Gᵀ)ᵀ)
   ```

#### （3）无副作用前瞻预测 `predict_pose(horizon_s)`

为避免对弯曲轨迹长时域外推产生过冲，`predict_pose(h, use_decay=True)` 在不改变内部滤波状态的前提下，使用指数阻尼速度积分（`λ_v = linear_vel_decay = 0.30 s⁻¹`，`λ_ω = angular_vel_decay = 0.30 s⁻¹`）：

```text
Δt_eff_v = (1 - exp(-λ_v * h)) / λ_v
v_pred   = v_hat * exp(-λ_v * h)
p_pred   = p_hat + v_hat * Δt_eff_v

Δt_eff_ω   = (1 - exp(-λ_ω * h)) / λ_ω
ω_body_prd = ω_hat * exp(-λ_ω * h)
R_pred     = proj_SO3(R_hat @ exp(ω_hat * Δt_eff_ω))
```

同时输出世界系角速度 `ω_world_pred = R_pred @ ω_body_prd` 与前推位置协方差 `(F(h) P F(h)ᵀ + Q(h))[0:3, 0:3]`。

---

### 2.3 实时深度点云处理（`ObstacleFieldProcessor`）

实现位置：[src/dynamic_cbf/avoidance/obstacle_field.py](./src/dynamic_cbf/avoidance/obstacle_field.py)。每帧 30 Hz RGB-D 深度图依次经过 6 步纯向量化流水线（实测总耗时通常 `< 2 ms`）：

1. **基座系反投影与底部夹爪折返带屏蔽（`backproject_depth_to_base`）**：以步长 `stride = 4` 对 `1280×720` 深度图降采样（约 `320×180`），上 76% 画面保留至 `9.5 cm` 近场人手、底部夹爪遮挡带（`v >= 0.76 H` 且 `z < 0.28 m`）屏蔽双目折返伪影，再由 `p_base = R_cam2base @ p_cam + t_cam2base` 变换至基座系。
2. **工作空间裁剪与桌面过滤**：保留 `workspace_min_m <= p <= workspace_max_m`（`[-0.25, -0.55, -0.02]` 至 `[0.65, 0.45, 0.65]`）的点，且默认过滤 `z < z_table + table_filter_margin_m`（`0.00 + 0.032 m`）的静态桌面点（桌面由解析 CBF 保护）。
3. **Pinocchio 连杆胶囊自遮挡剔除**：调用 `ArmKinematics.get_self_mask_spheres`，沿运动学链 `base_link → link1 → ... → link6 → gripper_end` 在相邻连杆间插值 `4` 个球体，用一次张量广播 `einsum` 剔除机械臂自身点云（夹持搬运期间附加 3 球持物屏蔽胶囊覆盖软/硬质垂挂物体，同时不隐藏 `> 12 cm` 外部人手）。
4. **平顶圆柱目标/容器掩蔽**：抓取阶段屏蔽目标中心水平半径内、`z ∈ [z_table - 0.01, top_z + 0.022] m` 的目标自身点云（让上方人手 100% 可见）；放置阶段自动切换为屏蔽容器框沿以下区域（`PLACE_RELEASE / PLACE_RETRACT` 额外抬高 `+6.0 cm` 覆盖刚落入盒内的物体；低空异常回撤提供 `1.5 s` 离物屏蔽防误碰）。
5. **纯 NumPy 哈希体素降采样与孤立噪点剔除（`fast_voxel_downsample`）**：以 `voxel_size_m = 0.020 m` 打包一维 `int64` 哈希键求体素质心；实测深度流启用 `min_points_per_voxel = 3` 过滤飞点噪点。
6. **自运动感知速度防抖、双层射线雕刻记忆与 Top-K 查询**：
   - 在 `cKDTree` 邻域内做帧间匹配，启用**2 帧方向一致性防抖（`cos_sim >= 0.25`）+ 相机线速度 `cam_speed_m_s` 自适应死区**（高速绕障时滤除静态障碍物侧壁的连续视差爬移），并将落在**已确认静态表面 `3.5 cm` 内且速度 `< 0.28 m/s`** 的边缘体素归零为静态，彻底杜绝绕行 `why=yielding` 误报，同时在 2 帧（`~33 ms`）内以满速确认真实移动人手；
   - 底层维护 `0.50 s` 滚动盲区记忆，并融合上层 `VoxelPathPlanner` 经 **3 帧确认（`min_persist_hits=3`）与自由空间射线雕刻的 `25.0 s` 静态障碍柱体 + `ObstacleBox` 六面体表面**（按目标/容器圆柱实时净化），保证移出 Eye-in-Hand 视野的障碍物仍受 100 Hz CBF-QP 持续保护；
   - 最后为全臂 **12 个控制球**（搬运阶段动态附加第 13 个 `held_payload` 持物球）查出 `max_consider_dist_m = 0.35 m` 内的前 `K = 5` 个最近障碍样本 `ControlPointObstacle`。

---

### 2.4 多控制点刚体偏置雅可比、动静分级 CBF-QP 与异步 3D A*

实现位置：[src/dynamic_cbf/avoidance/cbf_qp.py](./src/dynamic_cbf/avoidance/cbf_qp.py)、[src/dynamic_cbf/planning/path_planner.py](./src/dynamic_cbf/planning/path_planner.py)。

#### （1）12+1 球 URDF 实测包络与刚体偏置雅可比（`ArmKinematics.get_control_points`）

[configs/default.yaml](./configs/default.yaml) 按 `ReBot_Arm_RS_custom.urdf` STL 实测几何构建了覆盖机械臂连杆、**18.4 cm 宽夹爪导轨**、**16.0 cm 张开指尖**与**突出安装的 Gemini 2 相机**的 **12 个碰撞控制球**（外加搬运期动态挂载的第 13 个 `held_payload` 悬垂载荷球）：
- **臂体连杆（5 球）**：`link3` (`r=0.045`)、`link4` (`r=0.042`)、`link4` 中段偏置 `[0.045, 0, 0.02]` (`r=0.040`)、`link5` (`r=0.038`)、`link6` (`r=0.038`)；
- **指尖与张开爪刃（3 球）**：`gripper_end` 中心 (`r=0.036`) 及左右爪刃偏置 `[-0.028, ±0.052, 0]` (`r=0.026`)；
- **18.4 cm 线性导轨 `pla7_green.STL`（3 球）**：导轨中心 `[-0.088, 0, 0]`（精校 `r=0.035` 贴合 `±3.4 cm` 实测厚度）及左右翼端 `[-0.088, ±0.062, 0]` (`r=0.034`)；
- **Eye-in-Hand 相机（1 球）**：`gripper_end` 偏置 `[-0.065, 0.010, 0.055]` (`r=0.045`)；
- **动态持物球（搬运期第 13 球 `held_payload`）**：按跟踪到的物体 3D 尺寸动态确定悬垂偏置与球半径，随 `gripper_end` 平移雅可比参与 CBF-QP。

对挂载在帧 `f_i`、局部偏置为 `r_local_i` 的第 `i` 个控制球，由 Pinocchio 给出该帧的世界位姿 `(R_fi, p_fi)` 与 `LOCAL_WORLD_ALIGNED` 雅可比 `J_fi = [J_v_fi; J_w_fi] ∈ R^{6×6}`。记世界系偏置臂 `r_w_i = R_fi @ r_local_i`，由刚体速度传输关系 `p_dot_i = p_dot_fi + ω_fi × r_w_i = p_dot_fi - [r_w_i]_× @ ω_fi` 得：

```text
p_i(q)   = p_fi(q) + R_fi(q) @ r_local_i
J_v_i(q) = J_v_fi(q) - [R_fi(q) @ r_local_i]_× @ J_w_fi(q)
```

该解析雅可比已通过中心有限差分测试验证，误差严格 `< 1e-5`。

#### （2）标称 CLIK 与零空间正则化（`compute_nominal_dq`）

结合规划器输出的引导位姿 `T_des = (R_des, p_des)` 与前馈旋量 `(v_ff, ω_ff)`，构造阻尼最小二乘（DLS）任务速度与朝向 `ready_q` 的零空间正则项：

```text
x_dot_des = [ v_ff + K_p * (p_des - p_ee)       ]
            [ ω_ff + K_r * log(R_des @ R_eeᵀ)   ]

J_w_pinv  = J_wᵀ @ (J_w @ J_wᵀ + λ² * I₆)⁻¹
dq_nom    = J_w_pinv @ x_dot_des + (I₆ - J_w_pinv @ J_w) * K_N * (q_ready - q)
```

#### （3）三类 CBF 与 CLF-CBF-QP 标准型（`CBFQPController.solve`）

1. **动静分级时变障碍物 CBF**（针对控制点 `i` 及其 Top-K 障碍点 `o_k`）：
   取归一化欧氏有符号距离（梯度模长为 1，使增益 `γ_obs` 具有严格 `s⁻¹` 量纲），根据障碍点速度自动切换余量：**移动人手（`||v_obs|| >= 0.08 m/s`）使用 `d_margin = 42 mm`** + 仅逼近向速度前馈（`β_v = 1.00`）；**静态桌面障碍使用 `d_margin = 16 mm`**（持物球 `held_payload` 使用 `22 mm`），兼顾人手大裕度急避与紧贴静态障碍物时的无死锁精准抓放：
   ```text
   h_ik(q, t) = ||p_i(q) - o_k(t)||₂ - (r_i + r_obs + d_margin(v_obs))
   n_ik       = (p_i(q) - o_k(t)) / ||p_i(q) - o_k(t)||₂
   
   n_ikᵀ @ J_v_i(q) @ dq + δ_obs >= -γ_obs * h_ik(q, t) + β_v * clip(n_ikᵀ @ v_obs_k, 0, 0.65)
   ```
   由 Nagumo / Comparison 引理，当 `δ_obs = 0` 时安全集 `{h_ik >= 0}` 前向不变；上层配合异步 `VoxelPathPlanner`（`ObstacleBox` 3D 尺寸识别 + 背面阴影补全 + 各向异性 2.5D A* + 多连杆 IK 修复）彻底消除局部极小值死锁；标称追踪加速度限幅前置在 CBF-QP 之前，保证避障响应零滞后。

2. **桌面高度 `z_min` CBF**（保护全臂所有控制点不砸向桌面）：
   对末端 `gripper_end` 设 `z_safe_i = z_table + d_table`（`0.015 m`），对其余连杆设 `z_safe_i = z_table + d_table + 0.5 * r_i`：
   ```text
   h_table_i(q) = p_i_z(q) - z_safe_i
   J_v_i_z(q) @ dq + δ_table >= -γ_table * h_table_i(q)
   ```

3. **关节限位融合速度盒约束**（`_joint_limit_velocity_bounds`）：
   将关节上下限 CBF 直接融合进 `dq_j` 的硬箱约束（无需额外不等式行）：
   ```text
   max(-v_max, -γ_jl * (q_j - q_min_j - d_jl)) <= dq_j <= min(+v_max, +γ_jl * (q_max_j - d_jl - q_j))
   ```
   其中 `v_max = min(v_req, hard_max_joint_vel_rad_s, 1.00)`，且若 `q_j` 略微越过软边界导致上下界交叉，自动取中点保持盒子非空。

综合优化变量 `z = [dqᵀ, δ_obs, δ_table]ᵀ ∈ R⁸`，目标参考 `z_0 = [dq_nomᵀ, 0, 0]ᵀ`，权重对角阵 `D = diag(W₁..W₆, ρ_obs, ρ_table)`：

```text
minimize    0.5 * (z - z_0)ᵀ @ D @ (z - z_0)
subject to  A @ z >= b
            l <= z <= u
```

#### （4）对角白化 `κ = 1` 预处理与 Lawson-Hanson LDP-NNLS 兜底

令变量白化变换 `y = D^(1/2) * (z - z_0)`，并将每个有效不等式行按行范数归一化：

```text
G_row = (A_row @ D^(-1/2)) / ||A_row @ D^(-1/2)||₂
h_row = (b_row - A_row @ z_0) / ||A_row @ D^(-1/2)||₂
```

原问题严格等价于条件数 `κ = 1.0` 的各向同性最小距离问题（LDP）：

```text
minimize    0.5 * ||y||₂²
subject to  G @ y >= h
            (l - z_0) * D^(1/2) <= y <= (u - z_0) * D^(1/2)
```

求解器 `solve_preconditioned_qp` 按三级链路保证实时闭环永不崩溃：
1. **零开销快速路径**：若裁剪后的参考解 `z_clip` 已满足所有不等式（违约量 `< 1e-10`），直接返回（0 次迭代）；
2. **主求解器**：调用 SciPy `SLSQP`（目标梯度即 `y`，约束雅可比即常数矩阵 `G`），满足 `res.success` 且最大违约 `< 1e-5` 即返回；
3. **一级几何兜底（`_solve_qp_ldp_nnls`）**：将箱约束并入 `G y >= h`，按 Lawson-Hanson 算法构造 `E = [Gᵀ; h_tildeᵀ]` 与 `f = [0, ..., 0, 1]ᵀ`，调用 `scipy.optimize.nnls(E, f)` 求解最小残差 `r = E u - f` 并反解 `y = -s * r[:n] / r[-1]`；若仍不可行，则输出通过最小抬升 `δ_obs, δ_table` 构造的严格可行备份解 `z_feas`。

---

## 3. 系统架构、状态机与源码映射

### 3.1 总体感知—预测—安全滤波架构

完整 8 层模块化架构与异步时序图请见 **[docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)**；核心数据流如下：

```mermaid
flowchart TD
    CAM["Orbbec Gemini 2 (30 Hz RGB-D)"] --> PER["PerceptionModule (ArUco / ICP / YOLOE-ICP / FoundationPose + SE3EKF)"]
    CAM --> AV["ObstacleAvoidanceModule (深度障碍场 + 近镜盲区 + 100Hz 多连杆 CBF-QP)"]
    CAM --> GR["GraspingModule (异步 AnyGrasp 6D + 3帧融合 + 双分支IK + xy_yaw)"]
    PER -->|"T_obj2base + mask + container"| PL["PlacementModule (视觉容器 / 固定坐标 + 链式IK)"]
    PER -->|"T_pred(tau), v_ff, omega_ff"| PLAN["InterceptPlanner (PICK + PLACE 状态机)"]
    GR -->|"AnyGrasp6DPlan"| PLAN
    PL -->|"PlacePlan + 走廊排除"| PLAN
    AV -->|"min_clearance + corridor_clear"| PLAN
    PLAN -->|"T_des, v_ff, omega_ff, gripper"| AV
    AV -->|"dq_safe (硬限速 <= 0.50 / 1.00 rad/s)"| ARM["RebotArmAdapter (500Hz CAN MIT + 3段力控夹爪 + 7轴 safe_home)"]
    ARM -->|"真实关节角 q"| AV
```

### 3.2 动态拦截与抓取放置状态机（`InterceptPlanner`）

```mermaid
stateDiagram-v2
    [*] --> SEARCH
    SEARCH --> TRACK_APPROACH: EKF收敛 & 目标或AnyGrasp落点在可达区
    TRACK_APPROACH --> VELOCITY_MATCH: 对齐预抓取位 & 走廊净空
    VELOCITY_MATCH --> VELOCITY_MATCH: 障碍物闯入 -> 暂停下压悬停并随 CBF 退让
    VELOCITY_MATCH --> GRASP_CLOSE: 位姿与相对速度达标 & 无障碍
    GRASP_CLOSE --> TRACK_APPROACH: 早期闭合人手闯入 -> 立刻张爪退回
    GRASP_CLOSE --> RETREAT: RS三段式力控夹紧完成 (HOLD)
    RETREAT --> DONE: 未启用 PlacementModule (纯抓取)
    RETREAT --> ABORTED: 空夹或滑落 (is_holding == False)
    RETREAT --> PLACE_APPROACH: 已启用 PlacementModule & 稳固夹持
    PLACE_APPROACH --> PLACE_DESCEND: 到达容器上方 pre_place & 走廊净空
    PLACE_DESCEND --> PLACE_RELEASE: 到达放置高度 (遇手暂停上抬)
    PLACE_RELEASE --> PLACE_RETRACT: 张爪释放完成 (抑制近镜自遮误报)
    PLACE_RETRACT --> DONE: 安全抬离容器上方
    ABORTED --> SEARCH: 真机自动复位重搜 (CBF持续生效)
    DONE --> SEARCH: 按 [R] 或开启 --loop 循环
```

*注*：非 AnyGrasp 兜底模式下，`compute_grasp_orientation()` 采用径向方位角 + 纯腕部绕 `+X` 轴滚转构造 `R_des = Rz(atan2(p_y, p_x)) @ Ry(pitch) @ Rx(roll)`（带竖直轴防护、180° 连续分支选择与低通滤波），使 `J1` 正对目标、`J5 ≈ 0` 实现直线平滑逼近；启用 AnyGrasp 时，FoundationPose 模式通过无万向节奇异的 `_world_z_delta_yaw(R_snap, R_now)` 实现平滑桌面 `xy_yaw` 随动。

### 3.3 源码文件 / 类 / 函数精读映射表（8 层模块化）

| 模块路径 | 核心类 / 函数 | 关键职责与实现要点 |
| :--- | :--- | :--- |
| [configs/default.yaml](./configs/default.yaml) | — | 唯一配置源：定义 B601-RS URDF/SDK 路径、无抱闸限速、`park_q`/`ready_q`、Gemini 2 标定路径、EKF/CBF/AnyGrasp/Place/FoundationPose 参数 |
| [src/dynamic_cbf/config.py](./src/dynamic_cbf/config.py) | `ProjectConfig`, `load_config()`, `_enforce_velocity_safety()` | 加载 YAML 并强制截断所有运行/回零速度 `<= min(hard_max, 1.00) rad/s` |
| [src/dynamic_cbf/hardware/](./src/dynamic_cbf/hardware/__init__.py) | `RobotInterface`, `RebotArmAdapter`, `MockRebotArm`, `RSForceGripperController`, `CameraGrabber`, `safe_home_arm` | 500 Hz CAN MIT 环 + Pinocchio 重力前馈 + `cradle_zero_fade` + 三段式力控夹爪 + 7 轴同步安全回零 |
| [src/dynamic_cbf/perception/](./src/dynamic_cbf/perception/__init__.py) | `SE3EKF`, `ArUcoDepthTracker`, `Open3DPointCloudICPTracker`, `YoloEICPTracker`, `FoundationPoseClientTracker`, `PerceptionModule`, `AsyncTrackerWorker` | 12-DoF 李群 ESKF（含桌面物理下界 `min_z_m`）；4 合 1 6D 跟踪器（近距盲区冻结 `< 19.5 cm` + 每 8 帧 YOLOE 语义纠偏）与自运动协方差缩放异步线程 |
| [src/dynamic_cbf/avoidance/](./src/dynamic_cbf/avoidance/__init__.py) | `ArmKinematics`, `ObstacleFieldProcessor`, `CBFQPController`, `ObstacleAvoidanceModule`, `detect_near_lens_intrusion`, `is_target_corridor_clear` | 深度反投影、自遮挡剔除、自运动防抖速度估计、AE 免疫近镜检测、12+1 球动静分级白化 SLSQP + LDP-NNLS 避障护盾 |
| [src/dynamic_cbf/grasping/](./src/dynamic_cbf/grasping/__init__.py) | `AnyGraspWorker`, `AnyGrasp6DPlan`, `GraspingModule`, `fuse_depth_frames`, `_world_z_delta_yaw` | 异步 AnyGrasp 6D 抓取、径向+背离障碍选姿 + `|J6|` 惩罚、无奇异 `xy_yaw` 随动、3 帧净空深度融合、连杆分级早期避手守卫 |
| [src/dynamic_cbf/placement/](./src/dynamic_cbf/placement/__init__.py) | `PlacePlan`, `PlacementModule`, `build_place_plan_from_detection`, `build_place_plan_from_xyz` | 视觉容器 3D 定位（高障碍误检拦截 + 低置信度静置连帧确认）/ 固定坐标落点 / 链式 Pinocchio IK 预检 / 容器走廊排除 |
| [src/dynamic_cbf/planning/](./src/dynamic_cbf/planning/__init__.py) | `VoxelPathPlanner`, `ObstacleBox`, `InterceptState`, `InterceptPlanner`, `ManipulationPipeline`, `DynamicGraspRunner` | 异步 3D 体素 A* + 25s 射线雕刻静态记忆 + 多连杆校验、滞回超时 PICK+PLACE 状态机、分阶段提速编排器 |
| [src/dynamic_cbf/visualization/](./src/dynamic_cbf/visualization/__init__.py) | `LivePreviewWindow`, `render_preview_frame` | 独立进程 Qt5 实时 HUD（叠加掩码/6D 坐标轴/3D OBB/AnyGrasp 夹爪叉/容器/障碍点云） |
| [src/dynamic_cbf/simulation/](./src/dynamic_cbf/simulation/__init__.py) | `ScenarioSpec`, `build_default_scenarios()`, `DynamicGraspSimulator` | 30 Hz 含噪观测（含 15 cm 野值跳变）+ 人手点云 + 100 Hz 闭环消融评估 |
| [scripts/](./scripts/) | `run_avoidance_only.py`, `run_real_intercept.py`, `run_pick_and_place.py`, `run_sim_benchmark.py`, `foundationpose_server.py`, `build_object_mesh.py` | 独立避障、拦截抓取、全流程抓放、离线消融、FoundationPose GPU 服务与机械臂多视角 3D 建网入口 |

---

## 4. 仿真消融对比与面试高频 Q&A

### 4.1 离线闭环基准实测结果

在当前工作区以 `/home/tony/miniforge3/envs/rebotarm/bin/python scripts/run_sim_benchmark.py` 实测（使用 B601-RS 真实 URDF、默认 `0.50 rad/s` 限速、30 Hz 含噪观测 + 多处野值跳变）：

| 场景 | 控制器模式 | 拦截成功 | 终态 | 最小障碍间隙 | 碰撞步数 | 平均 QP 耗时 | 最大关节速 | 拦截时刻 | EKF 位置/速度 RMSE | 拒收野值 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `intruding_hand_linear` | Naive CLIK (No-CBF) | False | `DONE` | `-80.6 mm` | `204` | `0.05 ms` | `0.500 rad/s` | `4.90s` | `2.10 mm` / `6.9 mm/s` | `3` |
| `intruding_hand_linear` | **CBF-QP + SE3-EKF** | **True** | **`DONE`** | **`+59.4 mm`** | **`0`** | **`0.22 ms`** | `0.500 rad/s` | `4.58s` | `2.13 mm` / `6.9 mm/s` | `3` |
| `curved_target_fast_hand` | Naive CLIK (No-CBF) | False | `DONE` | `-52.4 mm` | `155` | `0.05 ms` | `0.500 rad/s` | `4.45s` | `2.08 mm` / `9.5 mm/s` | `2` |
| `curved_target_fast_hand` | **CBF-QP + SE3-EKF** | **True** | **`DONE`** | **`+57.7 mm`** | **`0`** | **`0.20 ms`** | `0.500 rad/s` | `5.38s` | `2.09 mm` / `9.1 mm/s` | `2` |
| `fast_conveyor_ekf_ablation` | CBF-QP (No-Pred) | False | `RETREAT` | `inf` | `0` | `0.07 ms` | `0.500 rad/s` | `4.60s` | `2.29 mm` / `8.0 mm/s` | `2` |
| `fast_conveyor_ekf_ablation` | **CBF-QP + SE3-EKF** | **True** | **`DONE`** | `inf` | **`0`** | **`0.07 ms`** | `0.500 rad/s` | **`1.37s`** | `2.35 mm` / `9.5 mm/s` | `2` |

全链路实测验证：
- **60 项离线单元测试 + 闭环 Pinocchio 仿真测试**：全部通过（含独立模块插拔、异步 3D A*、多障碍/高障碍绕行、5.7 cm 紧贴 16 cm 障碍物闭环抓取放置、自运动速度防抖、抗 AE 近镜检测、背离障碍 6D 选姿与容器防误锁回归）；
- **全链路真机验收（B601-RS + Gemini 2 + FoundationPose + AnyGrasp + 异步 3D A* + 视觉容器放置）**：高障碍物阻挡工况下实现连续多轮稳定绕障抓放（单轮顺畅完成约 `9.6–11.6 s`），平均 QP 耗时 `< 0.5 ms`，退出严格执行 7 轴同步安全归零。

### 4.2 面试高频深度问答（6 问）

1. **Q1：为什么做 6D 物体状态估计时要用 SE(3) 误差状态卡尔曼滤波（ESKF），而不用欧拉角 EKF 或四元数直接线性更新？**  
   **A**：欧拉角在俯仰 `±90°` 存在万向节锁和雅可比奇异，且角度跨越 `±π` 跳变会撕裂创新量 `y = z - x_hat`；直接对 4 维四元数做 `q + K y` 会破坏单位球面约束 `||q|| = 1`，导致 4×4 协方差矩阵秩亏并出现负特征值。在 ESKF 中，标称姿态 `R ∈ SO(3)` 严格保持正交群流形性质，只在三维切空间 `so(3) ≅ R³` 上维护小扰动误差 `δθ` 与 `3×3` 满秩协方差，更新时通过右乘指数映射 `R_hat ← R_hat @ exp(δθ)` 自动封闭在流形上，并且通过重置雅可比 `G = blkdiag(I₃, I₃ - 0.5 [δθ_hat]_×, I₆)` 精确迁移切空间协方差，全域无奇异且线性化精度极高。

2. **Q2：为什么选择底层 CLF-CBF-QP 作为避障架构，而不是传统人工势场（APF）或高频重规划 RRT？**  
   **A**：APF 的排斥力与目标吸引力直接线性叠加，在障碍位于目标正前方时极易产生局部极小值死锁或高频震荡，且无法显式满足关节速度上限 `|dq_j| <= 0.5 rad/s`；采样规划（如 RRT*）即使加速也常需数十毫秒，面对突发伸入的人手（100 Hz 级别反应需求）来不及反应。CLF-CBF-QP 则是对任意标称控制律的最小二乘微扰投影，在严格的硬速度盒约束下通过线性不等式保证安全集前向不变性，且加上障碍速度前馈 `β_v * nᵀ @ v_obs` 后能够预判退让，实测单步耗时仅 **`0.07–0.22 ms`**。

3. **Q3：在多控制点 CBF 与 Eye-in-Hand 深度点云结合时，遇到过什么容易被忽视的工程陷阱？**  
   **A**：主要有三点。第一是**自遮挡半径过膨胀陷阱**：如果把 `self_mask_links` 中的 `gripper_end` 半径设得大于 CBF 控制球半径，近爪人手会被当成机械臂自身删掉；因此严格控制 `self_mask_links`（`0.032–0.036 m`）小于等于 `control_points` 半径。第二是**夹爪宽导轨与外挂相机包络陷阱**：B601-RS 的线性夹爪导轨宽达 `18.4 cm`、张开指尖宽 `16.0 cm`，Gemini 2 相机又向外突出 `5.6 cm`——如果只保护末端中心点，侧向绕障或近障下压时导轨翼端和相机会直接刮碰障碍物；因此本项目按 URDF STL 实测尺寸布置了 **12 个控制球**（外加搬运期第 13 个 `held_payload` 球）并构建刚体传输雅可比 `J_v_i = J_v_fi - [R_fi @ r_local_i]_× @ J_w_fi`。第三是**眼在手自运动视差误判**：高速绕障时静态障碍物侧壁的遮挡边缘会沿同方向连续爬移，易被误判为移动人手触发反复让行；通过**相机线速度自适应死区 + 已确认静态表面（`<= 3.5 cm`）低速归零**，彻底分离了静态障碍与真实移动人手。

4. **Q4：在不依赖 `osqp/cvxpy` 的情况下，是如何让 SciPy SLSQP 在带有高罚项松弛变量时稳定跑在 0.2 ms 内的？**  
   **A**：松弛变量权重 `rho_table = 25000` 与关节速度权重 `1.0` 会带来 `2.5 × 10⁴` 的 Hessian 条件数，令普通 QP 迭代暴增或失败。我们在 `solve_preconditioned_qp()` 中执行**对角白化变量代换** `y = D^(1/2) * (z - z_0)` 与约束行单位归一化，使 SLSQP 看到的 Hessian 严格退化为单位阵（`κ = 1.0`）；同时对完全可行点直接短路返回，并在 SLSQP 偶发不收敛时自动降级到把盒约束与线性不等式统一成 `min ||E u - f||₂` 的 **Lawson-Hanson LDP-NNLS** 求解器，保证硬实时闭环绝不抛出求解失败异常。

5. **Q5：当目标物体在最后 10–19 cm 触碰夹爪遮挡带或进入 Gemini 2 近距盲区怎么办？**  
   **A**：四级协同策略。跟踪层：FoundationPose 在 `< 19.5 cm` 近距盲区自动冻结 `/track_one` 防止黑深度拽穿桌面，高位每 8 帧通过 YOLOE 语义自检纠偏；感知层：在 19.5 cm 之外目标未遮挡时，`SE3EKF` 持续收敛位置与速度；状态机层：记录最后实测距离 `_last_seen_dist_m`，仅在近距稳定锁紧且通道清空（`min_clearance >= 11.5 cm`）时允许无停顿切入 `VELOCITY_MATCH`，并在无障碍近距终段将超时放宽至 `4.0 s`；滤波层：丢帧超 `0.25 s` 后 `SE3EKF.predict_to()` 自动指数衰减速度，把目标坐标稳稳锁在真实位置完成闭合与 `RETREAT`。

6. **Q6：B601-RS 是无抱闸机械臂，如何在高频视觉波动或用户 `Ctrl+C` 时避免下垂或突然掉电砸桌？**  
   **A**：四层硬保险设计：第一，**多线程频率解耦**——`CameraGrabber` 后台 30 Hz 抓帧、`AsyncTrackerWorker` / `AnyGraspWorker` 异步推理、`100 Hz` 持续积分防下垂控制环（`±0.18 rad` 抗饱和）、`RebotArmAdapter` 独立 `500 Hz` CAN MIT 环缓存反馈，零 CAN 总线争抢；第二，**Pinocchio 广义重力前馈 + `cradle_zero_fade`**——`0.5 s` 启动斜坡与 `30 Nm/s` 限速消除悬停下垂，落回机械零点 `<= 0.03 rad` 时平滑把前馈淡出至 `0 Nm` 防止弹起砸落；第三，**双层限速天花板**——`config.py` 和 `CBFQPController.solve()` 双重硬钳位关节速度 `<= 1.00 rad/s`；第四，**7 轴同步 `safe_home`**——`SIGINT`/`SIGTERM` 与 `try/finally` 中先平稳松开夹持物，再读取真实 6 轴与夹爪角，经零端速余弦斜坡同步回到机械零点 `park_q = [0..0]` 与 `gripper_park_rad = 0.0` 并闭环校验到位后才失能电机。



## 附录

### 一、FoundationPose 一般是用来做什么的？

**FoundationPose** 是 NVIDIA Labs（CVPR 2024）开源的**通用零样本（Zero-Shot）物体 6D 位姿估计与跟踪基础模型**。

简单来说，它解决的是机器人视觉里非常核心的一个问题：**“这个物体在三维空间的哪里（3D 位置 `x, y, z`），以及它是怎么摆的（3D 朝向 `roll, pitch, yaw`）？”**，也就是实时输出物体到相机的刚体变换矩阵 `T_obj2cam`。

它的核心特点：
- **不需要贴二维码（无 ArUco）**：直接看物体本身的 RGB 外观和深度几何就能认出姿态。
- **不需要为新物体重新训练网络（Zero-Shot）**：只要给它物体的 3D 网格（CAD 模型，或用 RGB-D 扫描出来的 `.obj` 网格；也支持少量多视角参考图），就能直接用。
- **估计 + 跟踪一体化**：
  - **首帧估计（`/register`）**：通过 GPU 渲染大量候选姿态，用 `ScorePredictor` 打分筛选 + `PoseRefinePredictor` 迭代对齐（Render-and-Compare），找到物体的初始 6D 位姿。
  - **连续帧跟踪（`/track_one`）**：利用上一帧位姿作为初值，只做少量快速迭代精修，就能以高帧率持续追踪物体的平移和 3D 旋转。

**行业里的典型应用场景**：
1. **动态抓取与随动操作**：物体在传送带或桌面上滑动、旋转时，实时追踪 6D 位姿并引导机械臂抓准。
2. **精密装配 / 插拔（Assembly / Insertion）**：轴孔装配、插线、拧瓶盖、工具对准等对 3D 角度极其敏感的任务。
3. **无序料框分拣（Bin Picking）**：在堆叠、部分遮挡下恢复零件完整的 6D 姿态，方便规划无碰撞抓点。
4. **机器人示教与模仿学习数据采集**：自动从演示视频中提取物体/工具的 6D 轨迹，用来训练操作策略。
5. **AR / 数字孪生**：把虚拟 3D 模型严丝合缝地贴合到现实世界的真实物体上。

---

### 二、在本项目中，FoundationPose 主要起什么作用？

在 `04_dynamic_6d_cbf_grasping` 中，FoundationPose 是精度最高的 **6D 感知引擎**（`--tracker foundationpose`）。它的核心价值是把“只能估算个大概中心点”升级成了**毫米级的真实刚体 6D 位姿 + 精确 3D 包围盒（OBB）**，具体服务于 4 个环节：

1. **给 `SE(3) EKF` 提供低噪声的 6D 观测**（[trackers.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/src/dynamic_cbf/perception/trackers.py)、[se3_ekf.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/src/dynamic_cbf/perception/se3_ekf.py)）
   - 机械臂悬停搜索时，先由 `YOLOE` 自动识别目标文字（如 `"toy"`）并生成 2D 掩码，交给 FoundationPose 的 `/register` 锁定初始 6D 位姿；
   - 随后进入约 `16 Hz` 的 `/track_one` 连续 6D 跟踪（误差约 `1.0–1.3 mm`），再把基座系下的 `T_obj2base` 喂给 `SE(3) EKF` 估计线速度、角速度，并做超前预测。
2. **让 `AnyGrasp` 的抓点“绑定”在物体上，实现平移 + 旋转随动**（[anygrasp.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/src/dynamic_cbf/grasping/anygrasp.py)）
   - AnyGrasp 在接近前只需算一次最优抓点，后续即使你用手把玩具平移或旋转，系统也能直接用 FoundationPose 给出的实时位置和世界 Z 轴旋转变化量（`xy_yaw` 随动绑定），带着夹爪同步平移、转动，不需要每帧重跑 AnyGrasp。
3. **给 `CBF-QP` 避障提供精确的物体尺寸，区分“目标”和“人手”**（[obstacle_field.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/src/dynamic_cbf/avoidance/obstacle_field.py)）
   - 依靠 [build_object_mesh.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/scripts/build_object_mesh.py) 扫描出的真实 3D 网格尺寸（OBB 半径和高度），CBF 可以精准地只屏蔽目标物体本身，同时让伸到物体上方的人手 100% 作为动态障碍物被实时躲开。
4. **驱动 HUD 3D OBB 线框可视化**（[hud.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/src/dynamic_cbf/visualization/hud.py)）
   - 在实时画面中叠加绿色 3D 旋转包围盒和坐标轴，方便直观看出跟踪是否贴合、有没有漂移。

为了兼顾实时性和稳定性，本项目还对它做了几层工程封装：
- **隔离微服务 + 异步线程**：模型运行在独立的 `foundationpose` 环境和 HTTP 服务中（[foundationpose_server.py](file:///home/tony/wey/rebot_developer/rebot_more/04_dynamic_6d_cbf_grasping/scripts/foundationpose_server.py)），主控通过异步感知线程调用，完全不阻塞 `100 Hz` 的 CBF-QP 避障和 `500 Hz` 的 CAN 电机控制。
- **YOLOE 语义防漂移 + 近距盲区保护**：每 8 帧用 YOLOE 核对一次目标是否还在框内（防止物体被拿走后误锁手或桌面），并在相机距离物体小于 `19.5 cm` 的深度盲区自动冻结位姿，防止近距深度缺失导致抓偏。

---

### 三、和本项目其他 3 种跟踪器的对比

| 跟踪器           | 是否需要前置准备                | 输出能力                           | 优缺点                                                       | 适合场景                                                  |
| ---------------- | ------------------------------- | ---------------------------------- | ------------------------------------------------------------ | --------------------------------------------------------- |
| `aruco`          | 需要贴 ArUco 码                 | 6D 位姿                            | 极快（`~30 Hz`）、零 GPU 占用，但必须贴标签                  | 快速联调、无 GPU 或标定基准测试                           |
| `icp`            | 无需扫描                        | 3D 位置 + 粗略朝向                 | 仅靠桌面点云分割与配准，容易受颜色/杂物干扰                  | 极简桌面单物体测试                                        |
| `yoloe_icp`      | 无需扫描（输入英文词即可）      | 3D 质心 + 局部点云朝向             | **开箱即用**、换任意新物体都能抓；但只看到顶面点云，视角变化时质心会略漂、旋转方向易跳变 | 临时抓取未知日常物体、快速验证                            |
| `foundationpose` | 需提前扫 1 次 3D 网格（~15 秒） | **完整刚体 6D 位姿 + 精确 3D OBB** | 抗视角变化、能稳定跟踪物体 **3D 旋转与真实中心**、精度最高；缺点是每个新物体需先建网格 | 固定目标高精度动态抓取、物体会旋转/大角度移动的演示与作业 |

一句话总结：**如果你要随手抓一个没见过的物体，用 `yoloe_icp` 最省事；如果你要让机械臂真正“看懂”物体的三维姿态、稳定跟随平移和旋转、并做高精度的动态抓放，就需要用 `foundationpose`。**
