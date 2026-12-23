# R.O.S.H. 选人助手（Rust + WebView2）

这是一个面向 Windows 的开源 Dota 2 选人辅助工具。项目使用 Rust、Windows OCR、屏幕捕获和 WebView2，运行时不会注入 Dota 2 进程，也不读取游戏内存。

## 开源说明

项目采用 [MIT License](LICENSE)。提交问题或改进建议时，请附上 Windows 版本、Dota 2 分辨率、应用诊断日志中的相关时间段，以及能复现问题的步骤。诊断日志位于 `%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\diagnostics.log`，日志不会主动上传。

贡献前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。安全问题请按照 [SECURITY.md](SECURITY.md) 的说明私下报告，不要在公开 Issue 中上传 Cookie、令牌或未清理的运行数据。

## 运行要求

- Windows 10 或 Windows 11
- 已安装 Dota 2（当前项目数据基线：**`7.42a`**，地图与局内数据严格对齐当前版本，不采用旧版本地图和数据）和 Microsoft Edge WebView2 Runtime
- 无边框窗口模式（支持 **16:9 / 16:10 / 21:9** 画面比例自动适配，以及 **多显示器自动跟随 Dota 2 窗口或手动指定显示器**）
- 角色与英雄横幅 OCR 支持 **简体中文 + 英文双语回退**（同时兼容俄文定位词）

自动识别 Dota 2 选人界面（天梯定位匹配）的双方已选英雄与我方位置（优势路 / 中路 / 劣势路 / 辅助 / 纯辅助），对敌方英雄进行全局分路推断，并直接基于本地 `< 2MB` **`7.42a` 静态元数据快照**（贝叶斯平滑后的 Log-Odds 协同/克制矩阵与分段出装分位数），在置顶精简浮窗里以 `< 1ms` 延迟离线给出 **1–5 号位全位置** 选人推荐与出装时间轴——**0 爬虫 WebView 内存、0 登录验证、0 DOM 失效**。

## 主要功能

- **去爬虫化静态快照数据层**：彻底移除内嵌 STRATZ / D2PT 网页爬虫 WebView2 与 JS DOM 注入。通过 GitHub Actions 每日定时任务（`.github/workflows/update-meta-snapshot.yml`）调用官方 STRATZ GraphQL / OpenDota API + Valve 官方数据源，离线计算全英雄协同（`with`）/ 克制（`vs`）贝叶斯平滑 Log-Odds 矩阵及分段分位置出装 P25/P50/P75 分位数，打包为 `< 2MB` 静态快照 `meta_snapshot_7.42a.json` 下发；内置随包快照可 100% 离线秒算，后台静默检查 OTA 更新并严格校验 `patch == "7.42a"`。
- **双语我方位置自动 OCR**：调用 Windows 内置 `Windows.Media.Ocr`（`zh-Hans-CN` + `en-US` 双引擎自动回退）识别我方头像下方的中/英/俄天梯位置标签，支持“4 缺 1”唯一性推导、自动判断天辉/夜魇，以及选人阶段无遮挡识别与 GSI 阵容融合。
- **敌方分路全局推断与全位置选人推荐**：联合 **7.42a 静态快照分段位置占比与合格掩码** + **OpenDota 历史分路占比（本地缓存）** + **英雄定位标签**，枚举全部 $P(5, k) \le 120$ 排列求全局最优分配，支持 **1优 / 2中 / 3劣 / 4辅 / 5纯 / 全位** 一键切换推荐视角，以及**右键两个敌方格互换位置**、**左键锁定/手动修改**。
- **本局出装建议（P25 / P50 / P75 分位数）**：10 人选齐后可在浮窗切换 **「本局出装」** 标签页，直接从离线快照毫秒级合成 1→6 出装顺位（含 P25–P75 完成时机区间与胜率差）、0–10 分钟对线期建议、T1–T4 中立物品优选与对抗异动，并可选在后台补充 OpenDota 近期职业对局流水；敌方核心装备 P50 时机同步注入局内战术引擎。
- **自动禁选网格识别**：在选人阶段自动识别英雄网格中的红斜线禁用与灰显已选英雄（兼容默认布局与自定义布局，自适应宽屏比例），同步填入浮窗「已禁」栏。
- **GSI 状态联动与闲时休眠**：自动写入 Dota 2 官方本地 GSI 配置（`cfg/gamestate_integration/gamestate_integration_rosh.cfg`）；非选人阶段自动释放 WebView 并退到系统托盘待机，进入选人或局内阶段自动唤醒。
- **饰品 / 至宝 / 身心容错**：启动时以静态只读方式从本地 `pak01_dir.vpk` 提取官方英雄与至宝/身心/款式头像，结合多特征 ZNCC（RGB + 灰度 + 小范围位移微调）匹配；若遇特殊饰品头像漏识，在浮窗点击对应格手动修正后可一键 **“记住当前头像”**，永久加入自定义模板库。
- **可视化框选校准（F10）**：归一化比例 `[0, 1]` 适配 1080p / 2K / 4K 与 16:9 / 16:10 / 21:9（已开启 Per-Monitor DPI v2 感知），支持**多显示器选择**、**按当前比例一键适配**、加载历史截图离线测试、**均匀分布**、**天辉镜像到夜魇**、**选人与局内战术双向一键测试识别**（顶栏 10 人 + 小地图 ONNX/ZNCC + 查询栏装备格），以及叠加透明度滑块、ONNX/ZNCC 后端与小地图视觉模式切换。
- **官方中文英雄库**：自动从 OpenDota 拉取英雄元数据、从 Valve 官方公开源拉取简体中文译名、从 Steam/STRATZ CDN 并发缓存全部英雄横向头像。
- **7.42a 纯 Rust ONNX 小地图感知 + 44 维 GBDT 战术 HUD（Direct2D）**：
  - 使用内置纯 Rust `tract-onnx` 小地图检测器与零样本 Siamese 编码器（支持传统 ZNCC 兜底）实时识别英雄图标，支持 `tools/minimap_ml/benchmark_real.py` 实机基准评测与 `finetune_real.py` 混合微调。
  - 原生 Win32 Direct2D 1.1 + DirectComposition 双 HWND 硬件合成叠加层，在锁定与解锁（`Ctrl+F6`）模式下均确保小地图 100% 跨进程鼠标穿透且 `WDA_EXCLUDEFROMCAPTURE` 零视觉反馈闭环。
  - 覆盖全部 **128 位 `7.42a` 英雄** 战术先验与清野画像，结合 124 场训练的 **44 维阵营不变时空 GBDT 迷雾模型** 与 Short-Horizon 短视野规划器生成安全打钱路线与进攻目标；Replay-in-the-Loop CI 门禁在 **10 场严格未见过的 `7.42a` 职业录像** 上同步校验迷雾精度与真实兵野 GPM 经济收益。

## 快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `F6` | 切换局内战术叠加模式（发育路线 / 进攻模式 / 隐藏） |
| `Ctrl+F6` | 解锁 / 锁定局内战术叠加鼠标穿透（解锁后可点击切换模式或手动确认敌方关键装备） |
| `F7` | 显示 / 隐藏浮窗（含托盘休眠收起与随时呼出） |
| `F8` | 暂停 / 恢复自动识屏监控 |
| `F9` | 手动检查并更新每日 `7.42a` 静态元数据快照（后台静默更新，不弹窗、无需登录） |
| `F10` | 打开可视化框选校准窗口（支持选人框与局内战术 ROI 校准） |
| `F11` | 立即手动扫描屏幕一次 |

## 推荐启动与校准流程

1. 确保 Dota 2 设置为 **无边框窗口**（16:9，如 3840×2160 / 2560×1440 / 1920×1080），简体中文界面。
2. 从 [GitHub Releases](https://github.com/felialin/dota2-rosh-assistant/releases/latest) 下载最新的 Windows x64 压缩包并解压，运行 `dota2-rosh-assistant.exe`（可用同名 `.sha256` 文件通过 `Get-FileHash` 核对校验值）；若自行从源码构建，请运行编译好的 `target/release/dota2-rosh-assistant.exe`。
3. 首次进入选人界面后按 `F10` 打开框选校准：
   - 对齐天辉第 1 个与第 5 个头像框 → 点击 **“均匀分布天辉”** → 点击 **“天辉镜像到夜魇”**；
   - 微调下方虚线位置文字框覆盖 `优势路 / 中路 / 劣势路 / 辅助 / 纯辅助`；
   - 点击 **“测试识别”** 确认每个框下方的英雄名、置信度与位置文字均正确；
   - 点击 **“保存并生效”**。
4. 浮窗顶部可点击分段标签一键切换 **超凡 (`DIVINE`) / 万古 (`ANCIENT`) / 全段位 (`ALL`)** 离线矩阵，按 `F9` 或点「快照」可手动拉取每日最新快照。

## 开发与构建命令

```powershell
# 运行单元测试（离线）
cargo test

# 运行联网端到端冒烟测试（验证 OpenDota + Valve 中文源 + 头像下载 + 匹配 + WinRT OCR + 推断求解器）
cargo test -- --ignored --nocapture

# 构建发布版可执行文件
cargo build --release
```

### 离线录像审计

项目附带一个独立的只读 Source 2 录像审计工具。它从 `.dem` 中导出每秒一次的英雄位置、血量和生死状态，用于校准位置预测与路线效率。SourceTV 录像包含战争迷雾下的全图真值，导出的数据不能直接代表玩家当时可见的信息。

```powershell
cargo run --manifest-path tools/replay_audit/Cargo.toml -- `
  "D:\Steam\steamapps\common\dota 2 beta\game\dota\replays\<match>.dem" `
  "data\replay_audit\<match>.json"
```

详细字段和版本注意事项见 `tools/replay_audit/README.md`。

### 运行联网测试

联网测试会访问 OpenDota 公开 API、Valve 官方数据源以及 Steam CDN。它们依赖外部服务状态，适合手动验证，不建议放进 CI 的强制门禁。

```powershell
cargo test
cargo test -- --ignored --nocapture
```

需要本地截图的忽略测试不再包含开发者机器路径。运行前通过环境变量提供截图文件：

```powershell
$env:ROSH_TEST_SCREENSHOT_IMG1 = "C:\screenshots\img1.jpg"
$env:ROSH_TEST_SCREENSHOT_IMG2 = "C:\screenshots\img2.jpg"
$env:ROSH_TEST_SCREENSHOT_INGAME = "C:\screenshots\ingame.jpg"
$env:ROSH_TEST_SCREENSHOT_BOT = "C:\screenshots\bot.jpg"
```

## 数据与隐私

- 配置、静态快照缓存和诊断日志都保存在本机 `%LOCALAPPDATA%` 下。
- 运行时仅通过官方公开接口 / 静态 Release 产物拉取只读元数据（GitHub Release 静态快照、OpenDota 公开 API、Valve 官方数据源、Steam CDN）；客户端不再内嵌任何 STRATZ / D2PT 爬虫网页或需要账号登录。
- 诊断日志只记录错误、状态和扫描耗时。调试截图保存在本机 debug 目录，并被 Git 忽略。

## 故障排查

- HUD 显示 `GSI错误` 时，先确认 Dota 2 目录可写，再检查诊断日志中的端口或配置错误。应用会把官方 GSI 配置写入 `cfg/gamestate_integration/gamestate_integration_rosh.cfg`。
- 若远程快照拉取失败（如离线环境），客户端会自动无缝使用内置 `assets/meta_snapshot_7.42a.json`，按 `F9` 可随时重试更新。
- 英雄识别不稳定时，按 `F10` 重新校准头像和角色文字框。校准文件保存在本机配置目录，不会写回仓库。

## 数据与配置目录

- 配置文件：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\config.json`
- 英雄库/分路缓存：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\cache\`
- 官方头像模板：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\templates\`
- 自定义饰品模板：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\custom_templates\`
- WebView2 持久化目录：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\webview_profile\`
