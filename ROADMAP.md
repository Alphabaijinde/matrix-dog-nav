# matrix-dog-nav 改进路线图

> 参考：[dimensionalOS/dimos](https://github.com/dimensionalOS/dimos) — Agentive OS for Generalist Robotics
>
> 更新日期：2026-03-06

---

## 当前系统状态

```
控制层      dog_sdk_server (UDP 8080/8081) → eCAL → MATRiX MC
导航层      nav_to_target.py  — 视觉目标追踪（P 控制）
感知层      vision_analyzer.py — Claude Haiku 视觉定位
记忆层      spatial_memory.py — 死推算 + 目标位置记忆（已实现）
传感器      depth_reader.py / lidar_reader.py（已实现）
工具        control_dog.py、capture_frame.py、stair_climb_local_vision.py
```

---

## 改进方向总览

### 方向 A — 自主探索（explore.py）

openclaw 目前的探索是临时代码，无法持久化，不可复现。

**目标**：构建一个可独立运行的探索脚本，系统性覆盖地图，探索结果写入 `spatial_memory` 供后续导航使用。

**参考 dimos**：`navigation/frontier_exploration/wavefront_frontier_goal_selector.py`

---

### 方向 B — 自然语言指令 Agent（nav_agent.py）

当前只能执行单一目标导航（`nav_to_target.py "<target>"`），无法处理复合任务。

**目标**：用 Claude API 解析复合自然语言指令，分解为原子动作序列自动执行。

**示例**：`"先去找楼梯，记下位置，然后回到起点"` → [explore, record, return]

**参考 dimos**：`agents/vlm_agent.py`、`skills/visual_navigation_skills.py`

---

### 方向 C — 楼梯检测升级（stair_climb_local_vision.py）

当前楼梯检测使用亮度阈值（195~255），脆弱，光照变化即失效。

**目标**：用深度图梯度检测台阶边缘，鲁棒性大幅提升。

**参考 dimos**：`perception/` 模块感知流水线思路

---

## 分项改进清单

### 🔴 P0 — 可立即改，收益高

#### P0-1：视觉伺服控制律加 turn_factor 耦合

**文件**：`scripts/nav_to_target.py`

**现状**：
```python
# 离散判断：只有 center_offset < 20% 才前进
if abs(center_offset) < (width * 0.2):
    vx = max_vx * (1.0 - ...)
```

**问题**：转向时机和前进时机完全分离，运动不连续，容易过冲。

**改进**（参考 dimos `visual_servoing_2d.py`）：
```python
# 连续耦合：转向角越大，前进速度自动降低
x_norm = center_offset / (width / 2)           # [-1, 1]
turn_factor = 1.0 - min(abs(x_norm) * 1.5, 0.7)
vx = distance_gain * (1.0 - area_ratio / target_area) * turn_factor
yaw_rate = -x_norm * angular_gain
```

**效果**：运动更平滑，高速转弯时自动减速，减少超调。

---

#### P0-2：用深度图替代 bbox_area 估算距离

**文件**：`scripts/nav_to_target.py`、`scripts/vision_analyzer.py`

**现状**：
```python
box_area_ratio = (x_max - x_min) * (y_max - y_min)
# 用面积大小判断远近，不同大小的目标面积不同
```

**问题**：目标本身大小不同（一把椅子 vs 一扇门），同样面积代表完全不同的距离。

**改进**：
```python
# 在 bbox 区域直接取深度中位数
from depth_reader import DepthClient
depth_frame = depth_client.get_frame()
roi_depth = depth_frame[y_min_px:y_max_px, x_min_px:x_max_px]
valid = roi_depth[(roi_depth > 0.1) & (roi_depth < 50)]
distance_m = float(np.median(valid)) if valid.size > 0 else None
```

**效果**：距离估算精确到厘米级，`target_reached` 判断从面积阈值改为距离阈值（如 `< 1.5m`）。

---

#### P0-3：`spatial_memory` 用深度距离替代面积估算

**文件**：`scripts/spatial_memory.py`

**现状**：
```python
distance_estimate = 1.0 / math.sqrt(max(bbox_area_ratio, 1e-4))
# 粗略反比关系，精度差
```

**改进**：`record_sighting()` 增加可选 `distance_m` 参数，有深度图时直接传入真实距离，无深度时降级用面积估算。

---

### 🟡 P1 — 中等工作量，核心功能

#### P1-1：自主探索脚本（方向 A）

**文件**：`scripts/explore.py`（新建）

**设计**：

```
输入：
  /front_lidar        → LidarClient（扇区最近距离）
  /front_depth/...    → DepthClient（前方近障补充）
  /odom/mujoco_odom   → 位置 (x, y, yaw)

状态机：
  FORWARD  → 前进，记录 visited cells
  TURN     → 检测到障碍，选空旷侧转向
  RECOVER  → 角落逃脱（后退 + 转向）
  DONE     → 超时 or 覆盖率达标

输出：
  spatial_memory.json → 记录探索中见到的物体
  coverage_map.json   → 已访问网格（0.5m 分辨率）

停止条件：
  - 25 分钟上限
  - 4 分钟无新 cell（stuck 检测）
```

**参考 dimos**：wavefront frontier 思路（找已知/未知边界），简化版：优先朝未访问相邻 cell 转向。

**改进点（vs openclaw 临时版）**：
- cell 分辨率从 1.0m → 0.5m
- 探索结果持久化到 `data/`
- 集成 `spatial_memory`，探索时记录 VLM 识别的目标位置
- 停止后输出覆盖率统计

---

#### P1-2：楼梯检测升级（方向 C）

**文件**：`scripts/stair_climb_local_vision.py`

**现状**：亮度阈值 195~255，效果依赖仿真光照。

**改进**：

```python
# 深度梯度法检测台阶
# 台阶：相邻行深度突变（垂直梯度大）
depth_frame = depth_client.get_frame()
roi = depth_frame[int(h*0.4):h, :]         # 下半部分
dy = np.diff(roi, axis=0)                   # 纵向梯度
step_mask = np.abs(dy) > 0.15              # 深度突变 > 15cm = 台阶边缘
step_area = np.mean(step_mask)             # 台阶信号强度
step_cx = np.where(step_mask)[1].mean() / roi.shape[1] if step_mask.any() else 0.5
```

**优势**：不依赖光照，仿真和真机均可用。

---

### 🟢 P2 — 中长期，系统性升级

#### P2-1：自然语言指令 Agent（方向 B）

**文件**：`scripts/nav_agent.py`（新建）

**设计**：

```python
# 用 Claude API 解析复合指令
# 工具集：go_to(target), explore(), record_location(label),
#         report_status(), wait(seconds)

system_prompt = """
你是一个四足机器人导航 Agent。
你有以下工具：[tool definitions]
根据用户指令，分解为工具调用序列完成任务。
空间记忆中已有：{memory_summary}
"""
```

**示例**：
```
用户："去找那把红椅子，在它面前拍张照"
Agent 分解：
  1. go_to("red chair")
  2. stop()
  3. capture_frame("/tmp/result.jpg")
```

**参考 dimos**：`agents/vlm_agent.py` 的工具调用模式。

---

#### P2-2：Skills 可组合层

**文件**：`scripts/skills.py`（新建）

将原子操作封装为带前置条件检查的技能：

```python
class Skill:
    name: str
    preconditions: list[Callable]   # 执行前检查
    execute: Callable               # 主体
    postconditions: list[Callable]  # 验证结果

# 示例
StandUpSkill    = Skill("stand_up", [], dog.connect_and_stand, [])
NavigateSkill   = Skill("navigate", [is_standing], nav_to_target, [is_near_target])
ExploreSkill    = Skill("explore",  [is_standing], run_explore,   [coverage_increased])
StairClimbSkill = Skill("climb",    [is_near_stair, is_aligned], climb_sequence, [])
```

**参考 dimos**：`skills/visual_navigation_skills.py`、`skills/skills.py`。

---

#### P2-3：语义记忆（Embedding 检索）

**文件**：`scripts/spatial_memory.py` 扩展

**现状**：按字符串 label 完全匹配查询。

**升级**：用 embedding 相似度检索，"找充电桩"能匹配到历史记录里的"电源插座"、"dock station"。

```python
# 用 anthropic embeddings 或本地模型
from anthropic import Anthropic
embedding = client.embeddings.create(input=label, model="voyage-3")
# 用余弦相似度匹配历史观测
```

**参考 dimos**：`memory/embedding.py`。

---

## 实施顺序建议

```
Week 1  P0-1  视觉伺服 turn_factor        ✅ 完成
        P0-2  深度图测距替代面积估算       ✅ 完成
        P0-3  spatial_memory 接入真实距离  ✅ 完成

Week 2  P1-1  explore.py 自主探索         ✅ 完成

Week 3  P1-2  楼梯检测深度梯度法          ✅ 完成

Week 4+ P2-1  nav_agent.py 自然语言       🔲 待实现
        P2-2  skills.py 可组合层          🔲 待实现
        P2-3  Embedding 语义记忆          🔲 待实现
```

---

## 文件结构（目标状态）

```
matrix-dog-nav/
├── config/
│   └── config.yaml
├── data/
│   ├── spatial_memory.json      # 目标位置记忆（跨会话持久化）
│   └── coverage_map.json        # 探索覆盖地图
├── scripts/
│   ├── dog_controller.py        # UDP 控制（稳定）
│   ├── ros2_camera.py           # RGB 相机（稳定）
│   ├── depth_reader.py          # 深度图读取 ✅ 已完成
│   ├── lidar_reader.py          # LiDAR 扇区读取 ✅ 已完成
│   ├── vision_analyzer.py       # Claude 视觉定位（待加深度）
│   ├── spatial_memory.py        # 空间记忆 ✅ 已完成
│   ├── capture_frame.py         # 单帧抓取工具
│   ├── control_dog.py           # CLI 控制工具
│   ├── nav_to_target.py         # 目标导航（待升级控制律）
│   ├── stair_climb_local_vision.py  # 楼梯攀爬（待升级感知）
│   ├── explore.py               # 自主探索 🔲 待实现
│   ├── nav_agent.py             # 自然语言 Agent 🔲 待实现
│   └── skills.py                # 技能组合层 🔲 待实现
├── ROADMAP.md                   # 本文档
├── SKILL.md                     # openclaw 使用指南
└── requirements.txt
```

---

## 与 dimos 的对应关系

| dimos 模块 | matrix-dog-nav 对应 | 状态 |
|-----------|-------------------|------|
| `navigation/bbox_navigation.py` | `nav_to_target.py` | 存在，待升级控制律 |
| `navigation/visual_servoing/visual_servoing_2d.py` | `nav_to_target.py` P 控制 | 待改进（P0-1）|
| `navigation/frontier_exploration/` | `explore.py` | 待实现（P1-1）|
| `agents/vlm_agent.py` | `nav_agent.py` | 待实现（P2-1）|
| `skills/visual_navigation_skills.py` | `skills.py` | 待实现（P2-2）|
| `memory/embedding.py` | `spatial_memory.py`（字符串版）| 升级路径（P2-3）|
| `perception/` | `vision_analyzer.py` + `depth_reader.py` | 部分完成 |
