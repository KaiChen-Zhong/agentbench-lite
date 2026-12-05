# AgentBench-Lite：面向多场景 AI Agent 的自动化评测 Harness 与统计质量门禁平台

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#)
[![Architecture](https://img.shields.io/badge/Sandbox-Local_CoW_%7C_Docker%2BgVisor_%7C_K8s-22c55e.svg)](#)
[![CI Gate](https://img.shields.io/badge/Quality_Gate-Paired_Bootstrap_CI-4f8cff.svg)](#)

**AgentBench-Lite** 是一套面向多场景 AI Agent 系统的可复现、高并发、可接入 CI/CD 的自动化评测基础设施（Evaluation Harness）。针对传统断言测试无法应对 Agent **输出非确定性、动态工具调用路径、多步环境副作用污染及高昂 LLM Judge 成本** 等核心痛点，提供从声明式 YAML 任务规格、毫秒级快照重置沙箱池、工具层故障注入、OpenTelemetry 轨迹追踪，到四层双向短路判分与配对 Bootstrap 统计门禁的全链路闭环。

---

## 一、系统架构

```mermaid
flowchart LR
    YAML["Task Spec DSL (YAML)<br/>Coding · API Tool · Web DOM"] --> Sched["Async Scheduler<br/>64+ Concurrent Workers / Redis Queue"]
    Sched --> Pool["Sandbox Pool<br/>Local CoW (<2ms) | Docker+gVisor (runsc) | K8s Job"]
    Pool --> Runner["Agent Runner + Tool Gateway<br/>OpenAI SDK · LangGraph ReAct · 5类异常注入"]
    Runner --> Trace["OTel Trace Collector<br/>Span Tree + Langfuse Exporter"]
    Trace --> L1["L1: RuleGrader"]
    L1 -->|Short-Circuit| L2["L2: StateGrader<br/>pytest / SQLite Diff / DOM"]
    L2 -->|Short-Circuit| L3["L3: TrajectoryGrader<br/>Action DAG + 编辑距离 + 首个错误步"]
    L3 -->|Short-Circuit| L4["L4: LLMJudgeGrader<br/>Checklist + 双序消偏"]
    L1 & L2 & L3 & L4 --> Gate["Report & Paired Bootstrap CI Gate<br/>pass@k · pass^k · Web Workbench"]
```

---

## 二、核心技术特性

1. **声明式多场景任务规格 DSL (`TaskSpec YAML v1`)**
   - 统一描述 `初始环境快照 / 用户指令 / 暴露工具契约 / 故障注入配置 / 四层判分规则 / 资源预算`。
   - 原生覆盖三类核心 Agent 场景：
     - **`coding`（SWE-bench 风格）**：挂载含缺陷代码库，执行代码检索/修改与真实 `pytest` 单测，内置测试文件 SHA-256 防篡改校验与 Held-out 隐藏单测挂载。
     - **`api_tool`（$\tau$-bench 风格）**：挂载隔离 SQLite 业务库（用户、订单、库存、退款、工单），校验多步政策合规编排与数据库终态精确 Diff。
     - **`web_browser`（WebArena-Lite 风格）**：多页面有状态 DOM 交互引擎，支持导航、选择器检索、表单填充与提交终态断言。
2. **双模隔离沙箱与毫秒级零漂移快照重置**
   - **本机模式 (`LocalSnapshotSandbox`)**：基于内存黄金字节快照与独立临时目录/环境变量清洗，单次重置均值 **`1.37ms`**，多次运行初始状态 SHA-256 指纹差异严格为 **`0`**。
   - **云原生生产模式 (`DockerGVisorSandbox` / `K8sJob`)**：集成 `docker` SDK 与 `runsc`（gVisor 用户态内核），强制 `cap_drop=["ALL"]`、`no-new-privileges`、`pids_limit=128`、CPU/内存 cgroups 配额与受限网桥。
   - **非确定性双指标量化**：同时计算无偏探索上界 $\text{pass}@k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$ 与生产可靠性下界 $\text{pass}^k = (c/n)^k$。
3. **四层双向短路判分流水线 (`Rule -> State -> Trajectory -> LLM Judge`)**
   - **负向短路**：L1 规则或 L2 终态失败时，仍运行零成本 L3 轨迹分析以输出 `first_error_step`，但直接跳过昂贵的 L4 LLM Judge。
   - **正向短路**：客观确定性任务在 L1+L2+L3 全通过后直接放行，500 条回归集实测减少 **`74.20%`** 的 Judge 调用且判分结论一致率 **`100%`**。
4. **动作依赖 DAG 多路径评估与「首个错误步」定位**
   - 用有向无环图（Action Dependency DAG）定义前置偏序约束，允许多条合法交换顺序路径，结合归一化编辑距离、死循环检测（连续重复与双步震荡），自动定位首个错误步（`FORBIDDEN_TOOL` / `HALLUCINATED_TOOL_OR_SCHEMA` / `DAG_PRECONDITION_VIOLATION` / `DEAD_LOOP_START` / `UNRECOVERED_PATH_DIVERGENCE`）。
5. **工具网关 5 类故障注入与鲁棒性评分**
   - 无侵入注入 `timeout`、`http_500/503`、`rate_limit_429`、`corrupted_payload`（截断脏 JSON）及 `tool_unavailable`（主通道熔断迫使切换备用工具），量化重试纪律与反思降级能力。
6. **配对 Bootstrap 显著性 CI 质量门禁**
   - 执行 10,000 次有放回配对重采样检验，消除题目难度异质性方差，将 50 条冒烟集上的随机波动误拦率从朴素固定阈值的 `39.30%` 降至 **`1.60%` (`< 5%`)**。

---

## 三、本机实测基准数据汇总

> 完整原始数据与分析见 [`benchmarks/EXPERIMENT_REPORT.md`](./benchmarks/EXPERIMENT_REPORT.md) 与 [`benchmarks/experiment_metrics.json`](./benchmarks/experiment_metrics.json)。

| 评估维度 | 基线对照 | AgentBench-Lite 实测表现 |
|---|---|---|
| **50 条三场景冒烟集耗时（含真实 pytest）** | 1 Worker 串行：`2.73s` | 64 并发沙箱池：**`0.68s`（`4.04x` 加速）** |
| **500 条全量回归集端到端耗时** | 串行外推：`~17.7s` | 64 并发沙箱池：**`5.54s`** |
| **沙箱快照重置耗时 & 状态一致性** | 人工清理易残留脏状态 | Avg **`1.37ms`** / P99 **`4.60ms`**，SHA-256 指纹差异 = **`0`** |
| **非确定性稳定性 (`baseline_v1`, $N=5$)** | 仅看单次通过率 `84.80%` | `pass@3` = **`99.40%`** vs 生产连续稳定率 `pass^3` = **`68.00%`** |
| **四层判分短路降本效果 (500 Tasks)** | 全量调用 Judge：`500 / 500` | 仅触发 **`129 / 500`** 次（**节省 `74.20%`**，结论一致率 **`100%`**） |
| **CI 门禁 A/A 随机波动误拦率 (1,000 次仿真)** | 固定 `2%` 阈值误拦率：`39.30%` | 配对 Bootstrap 95% CI 门禁误拦率：**`1.60%` (`< 5%`)** |

---

## 四、快速开始（一键复现）

### 1. 安装依赖与运行单元测试
```bash
cd agentbench-lite
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[cloud,dev]"

# 运行全套单元测试与端到端集成测试
pytest -v
```

### 2. 生成基准集、执行并发评测与 CI 门禁
```bash
# 生成 50 条冒烟集、30 条异常注入集、500 条全量回归集
agentbench generate-tasks

# 使用 64 并发沙箱运行冒烟集（每个任务跑 3 次计算 pass@3 与 pass^3）
agentbench run --suite smoke --agent baseline_v1 --concurrency 64 --trials 3 --run-id base_main
agentbench run --suite smoke --agent candidate_regressed --concurrency 64 --trials 1 --run-id pr_bad

# 执行配对 Bootstrap 统计门禁（显著退化自动返回 Exit Code 1 阻断 CI）
agentbench gate --baseline base_main --candidate pr_bad --max-drop 0.04 --markdown-out gate_comment.md
```

### 3. 接入真实大模型（OpenAI / DeepSeek / Qwen / vLLM）
```bash
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.deepseek.com/v1"
export AGENTBENCH_JUDGE_MODEL="deepseek-chat"

agentbench run --suite smoke --agent openai:deepseek-chat --concurrency 16 --trials 1
```

### 4. 启动交互式 Web 可视化评测平台
```bash
agentbench serve --host 127.0.0.1 --port 8080
# 浏览器访问 http://127.0.0.1:8080 查看场景大盘、ReAct 逐步轨迹与首个错误步定位、在线触发门禁对比
```

### 5. 一键复现全部简历实测数据
```bash
python benchmarks/run_resume_experiments.py
```

---

## 五、可直接使用的真实简历描述（已对齐本仓库实测指标）

- 设计并实现多场景 AI Agent 自动化评测 Harness（**AgentBench-Lite**），通过 YAML DSL 统一抽象 Coding（单测防篡改 + Held-out 验证）、API 事务编排（SQLite 终态 Diff）与 Web DOM 交互三类场景；基于 64 并发沙箱池将 50 条冒烟集压缩至 **0.68s（4.04x 提速）**，500 条全量集 **5.54s** 完成回归。
- 设计毫秒级快照重置沙箱与生产级 Docker + gVisor（`runsc`）隔离适配层，单次重置均值 **1.37ms**，经逻辑 SHA-256 指纹校验实现多次运行环境差异为 **0**；引入 `pass@k` 与 `pass^k` 双指标揭露 Agent 单次成功率 **84.8%** 下连续三次生产可靠率仅 **68.0%** 的长尾风险。
- 构建「规则 → 环境终态 → 动作依赖 DAG 轨迹 → 双序消偏 LLM Judge」四层双向短路判分流水线，结合编辑距离与死循环检测实现「首个错误步」自动定位，在保持判分一致率 **100%** 的前提下使 Judge 调用量下降 **74.2%**；内置 5 类工具故障注入量化 Agent 反思重试与降级鲁棒性。
- 接入 GitHub Actions PR 质量门禁，采用 10,000 次配对非参数 Bootstrap 置信区间检验抵消题目难度方差，经 1,000 次蒙特卡洛 A/A 校准将随机波动误拦率从朴素阈值的 **39.3% 降至 1.6%（< 5%）**。
