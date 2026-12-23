# 录像审计工具

这个独立工具只读解析 Source 2 `PBDEMS2` Dota 2 录像，导出用于离线校准的英雄位置、血量和生死状态。它不启动游戏，不修改录像，也不读取游戏进程内存。

## 运行

```powershell
# 单局解析（schema v4，含眼位/防御塔/兵线/肉山/精准时钟与英雄朝向）
cargo run --release -p rosh-replay-audit -- `
  "D:\Steam\steamapps\common\dota 2 beta\game\dota\replays\9161056740.dem" `
  "data\replay_audit_v4\9161056740.json"

# 批量解析本地全部 7.42a（game_build >= 7045）录像，严格过滤旧版本
cargo run --release -p rosh-replay-audit -- batch-export `
  "D:\Steam\steamapps\common\dota 2 beta\game\dota\replays" `
  "data\replay_audit_v4" 7045
```

## Replay-in-the-Loop 统一核心回测与 CI 门禁（`rosh-core`）

`rosh-replay-audit` 直接依赖纯函数核心 `crates/rosh-core`，与实时桌面端运行完全一致的决策与短视野规划代码：

```powershell
# 1. 导出与线上 bit-for-bit 一致的 44 维时空特征供 tools/fog_model 训练
cargo run --release -p rosh-replay-audit -- export-features `
  "data\replay_audit_v4" `
  "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json" `
  "data\replay_audit_v4\fog_features_7.42a.csv"

# 2. 在 7.42a 录像上跑 Hold / Legacy-54-HMM / rosh-core GBDT + 短视野规划器统一评测
cargo run --release -p rosh-replay-audit -- eval-core `
  "data\replay_audit_v4" `
  "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json" `
  heldout

# 3. 执行 CI 自动化门禁（任一指标不敌基线直接返回非零退出码）
cargo run --release --locked -p rosh-replay-audit -- ci-gate `
  "benchmarks\golden_7.42a.json.gz" `
  "benchmarks\baseline_7.42a.json"
```

## 路线轨迹指标

可以把已导出的录像 JSON 和 `map_geometry_7.42a.json` 传给轨迹分析：

```powershell
cargo run --manifest-path tools/replay_audit/Cargo.toml -- route `
  "data\replay_audit\9161056740.json" `
  "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json" `
  npc_dota_hero_huskar
```

该子命令统计位移总和、活跃段平均位移速度、营地邻近访问、重复营地访问、与敌方英雄的真值距离暴露以及死亡前 10 秒敌方距离。它将快速位移（Blink、Twin Gate、TP）包含在总位移里，故总位移不能直接解释成走路里程。

营地邻近停留不证明清营，敌方位置是真值而非玩家当时所见。当前 `.dem` 导出未包含每名玩家实际金币/经验变化、兵线击杀归属、营地击杀事件、队友分工和 player-perspective vision，因此该指标只能分析移动与风险暴露，不能宣称某路线经济更优或职业比赛最优。要比较实际 GPM/XPM 和规划路线收益，需要继续导出 replay 的玩家 net worth / gold / last-hit / creep kill events，并完善视野重建。

主运行时的路线规划还会对每一段移动路径采样 7.42a 区域风险。高危河道、敌方腹地和 Twin Gate 出入口会计入路线收益，并可能触发避险重算。目的地区域安全不能抵消一条危险的中途路径。

## 战争迷雾正证据基线

可以按天辉或夜魇视角，使用 Combat Log 的事件级可见性正证据计算一个 `last-seen hold` 基线：

```powershell
cargo run --manifest-path tools/replay_audit/Cargo.toml -- visibility `
  "data\replay_audit\9161056740.json" `
  "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json" `
  2
```

它会输出敌方英雄在最后一次正证据目击后的 10、20、30 秒区域精确命中率、相邻区域命中率和真实坐标误差。这个结果是校准下限，用来和后续 HMM 结果比较。没有 Combat Log 事件不能证明目标不可见，因此它不是完整的战争迷雾重建。

## 区域转移预测校准

`forecast` 子命令把 Combat Log 中确认看见的事件作为观测，把地图区域移动、Twin Gate 和超过四秒后的弱 TP 支援先验作为传播模型，并与 `last-seen hold` 基线同时输出。它不会使用 SourceTV 的全图位置作为玩家当时的观测。

```powershell
cargo run --manifest-path tools/replay_audit/Cargo.toml -- forecast `
  "data\replay_audit\9161056740.json" `
  "$env:LOCALAPPDATA\dota2rosh\dota2-rosh-assistant\data\cache\map_geometry_7.42a.json" `
  2
```

输出按十、二十和三十秒的失去视野时长分桶，分别给出区域 Top-1、Top-2 和最后目击停留的命中率。该工具是参数校准和回归测试，不是职业比赛准确率承诺。当前样本仍缺少完整逐秒战争迷雾、技能施法意图和所有装备状态，因此只有在批量结果超过基线后才应把参数接入运行时。

早期的 10 场小样本纯启发式转移原型在 20s/30s 桶表现偏弱；现已由 `crates/rosh-core` 内置的 124 场 `7.42a` 44 维时空 GBDT 校准模型 + Replay-in-the-Loop `ci-gate` 取代，在严格未见过的 held-out 录像上全面击败 `Hold (Last-Seen)` 与 `Legacy-54-HMM` 基线。

## 资源收益汇总

可以先查看一场录像里的金币事件和周期性玩家统计：

```powershell
cargo run --manifest-path tools/replay_audit/Cargo.toml -- resources `
  "data\replay_audit\9161056740.json"
```

输出按英雄汇总 Combat Log 金币事件、`gold_reason` 分布、最新净资产、最新补刀快照和死亡次数。不同 `gold_reason` 代表不同来源，严格比较打钱路线时必须把团队共享金币、赏金符、击杀、兵线和中立单位收益分开。

默认每秒采样一次。输出包含比赛 ID、内部 replay build、阵容和 10 名英雄的 SourceTV 真值位置。`schema_version: 3` 还包含 Combat Log 的事件级可见性证据和 `resource_events`，后者记录金币、玩家统计、死亡、补刀、GPM/XPM、净资产字段和中立营地字段。输出明确标记 `perspective_visibility_reconstructed: false`，因为 SourceTV 数据包含当时处于战争迷雾中的英雄。它可以用于验证位置预测、路线效率和生死状态，不能直接当成玩家可见信息来评估实战判断。

`visibility_events` 是“事件发生时确认目标可见”的正证据，不是完整逐秒的战争迷雾地图。没有事件不能证明目标不可见。要做公平的可见性评估，应把这些事件和同时间的 SourceTV 真值位置合并，并把守卫、塔楼、英雄视野和地形遮挡作为后续近似层。

项目要求的地图和局内静态数据基线仍然是 `7.42a`。输出记录目标基线 `target_patch: "7.42a"`，并单独记录录像补丁是否已核实。OpenDota 对本批四场比赛返回 major patch id `61`，其公开补丁表映射到 `7.42`，没有细分 `7.42a`。因此当前导出标记 `replay_major_patch: null`、`replay_minor_patch_verified: false`，不会根据 `dota_v7045` 或 `dota_v7046` 字样自行声称已完成小版本核验。

## 输出隐私

JSON 只保存英雄单位名、阵营、玩家槽位、位置、血量和生死状态。不会保存录像中的玩家姓名、SteamID 或聊天内容。`data/` 目录被 Git 忽略，适合保存本地样本。
