# AgentBench-Lite：需求规格与技术架构设计说明书

本文档固化了 AgentBench-Lite 平台的核心设计规范、数学口径与工程权衡，配合面试系统设计环节使用。

## 1. 核心设计目标

1. **解决非确定性评测难题**：同一任务在固定环境快照下独立运行 $n$ 次，同时输出无偏探索上界 $\text{pass}@k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$ 与生产可靠性下界 $\text{pass}^k = (c/n)^k$。
2. **保证环境零漂移（State Drift = 0）**：池化沙箱在每次 Trial 前基于内存黄金快照重建文件系统、SQLite 库与 DOM 状态，并对初始状态计算逻辑 SHA-256 指纹校验一致性。
3. **支持多合法轨迹与首个错误步定位**：结合动作依赖有向无环图（Action Dependency DAG）拓扑偏序验证、多黄金路径归一化编辑距离、死循环检测（连续重复与双步震荡），精确输出 `first_error_step` 及其根因分类。
4. **双向短路降本**：`L1 Rule -> L2 State -> L3 Trajectory -> L4 Calibrated LLM Judge` 四层判分流水线，失败侧跳过 Judge 但保留 L3 轨迹归因，成功侧对纯客观任务直接放行，节省 60%+ Judge 调用成本。
5. **统计显著性 CI 门禁**：采用 10,000 次配对非参数 Bootstrap 置信区间检验，消除任务难度异质性方差，区分随机波动（`WARN_PASS`）与显著退化（`BLOCK`），将误拦率控制在 `< 5%`。

## 2. 高频系统设计追问解答（面试备忘）

### Q1：为什么生产沙箱选 gVisor (`runsc`) 而不是普通 Docker 或 Firecracker？
- **普通 Docker (runc)**：容器与宿主机共享 Linux Kernel，AI Agent 生成的不可信代码一旦触发内核提权漏洞即可逃逸。
- **Firecracker MicroVM**：KVM 硬件虚拟化隔离最强，但需要独立 Guest Kernel 与块设备镜像构建，文件快照挂载与定制 Python 依赖链路较重。
- **gVisor (`runsc`)**：通过用户态内核 Sentry 拦截并实现应用系统调用，阻断绝大多数宿主机内核攻击面，同时完全兼容 OCI 容器镜像与 OverlayFS 分层快照，兼顾安全性、毫秒/秒级启动速度与工程落地效率。同时辅以 `cap_drop=["ALL"]`、`no-new-privileges`、`pids_limit=128`、cgroups CPU/Mem 限额及出网白名单网桥。

### Q2：Agent 执行路径不唯一（例如先查用户还是先查订单都对），怎么避免死板匹配误判？
- 在 YAML DSL 中引入 **`action_dag`（动作依赖有向无环图）**：只声明因果前置依赖边（如 `get_user_profile -> check_refund_policy`、`get_order_detail -> check_refund_policy`），不限制无依赖兄弟节点之间的先后顺序。
- 同时维护多条合法 `golden_paths`，轨迹相似度对所有合法黄金路径取 $\max$，并在注入瞬态故障时自动剥离受控重试步，避免因合理重试扣分。

### Q3：为什么 CI 门禁不能直接卡「通过率下降 2% 就拦截」？
- 在 50 条冒烟集上，仅 1 道题因 LLM 采样随机波动（Temperature > 0）翻转就会产生 `2.0%` 的表观退化，朴素固定阈值门禁的 A/A 误拦率高达 `20%+`，研发很快会因频繁误报而关闭门禁。
- 采用 **配对 Bootstrap 检验**（按 `task_id` 成对计算 $d_i = y_i^{\text{cand}} - y_i^{\text{base}}$ 再重采样 10,000 次）：一方面抵消了简单题与难题之间的固有方差，另一方面仅在观测退化超过容忍阈值且 95% 置信区间上界 `< 0` 时才 `BLOCK`，实测误拦率降至 `< 3%`。
