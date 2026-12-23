# R.O.S.H. 选人助手（Rust + WebView2）

这是一个面向 Windows 的开源 Dota 2 选人辅助工具。项目使用 Rust、Windows OCR、屏幕捕获和 WebView2，运行时不会注入 Dota 2 进程，也不读取游戏内存。

## 开源说明

项目采用 [MIT License](LICENSE)。提交问题或改进建议时，请附上 Windows 版本、Dota 2 分辨率、应用诊断日志中的相关时间段，以及能复现问题的步骤。诊断日志位于 `%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\diagnostics.log`，日志不会主动上传。

贡献前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。安全问题请按照 [SECURITY.md](SECURITY.md) 的说明私下报告，不要在公开 Issue 中上传 Cookie、令牌或未清理的运行数据。

## 运行要求

- Windows 10 或 Windows 11
- 已安装 Dota 2（当前项目数据基线：**`7.42a`**，地图与局内数据严格对齐当前版本，不采用旧版本地图和数据）和 Microsoft Edge WebView2 Runtime
- 16:9 单屏无边框窗口模式
- 简体中文界面用于角色 OCR。英雄识别和推荐仍可在部分其他语言设置下运行，但角色 OCR 的准确率会下降。

应用只捕获主屏幕。多屏和跨屏选人识别需要后续增加显示器选择与坐标映射，目前不应把窗口拖到另一块屏幕后期待相同的识别结果。

自动识别 Dota 2 简体中文选人界面（天梯定位匹配）的双方已选英雄与我方位置（优势路 / 中路 / 劣势路 / 辅助 / 纯辅助），对敌方英雄进行全局分路推断，并自动同步填入 `https://stratz.com/rosh/analysis?bracketIds=DIVINE`（默认**超凡**段位），在单屏置顶精简浮窗里实时给出**中路为主 / 优势路为主**的 STRATZ 官方 TrueSynergy 推荐分值。

## 主要功能

- **STRATZ 推荐数据**：通过内嵌 WebView2 加载 STRATZ Rosh 页面，并通过页面交互同步阵容；浮窗展示该页面提供的推荐分值。
- **我方位置自动 OCR**：调用 Windows 内置 `Windows.Media.Ocr`（`zh-Hans-CN`）识别我方头像下方的 `优势路 / 中路 / 劣势路 / 辅助 / 纯辅助` 文字，并支持“4 缺 1”唯一性推导以及自动判断我方处于天辉还是夜魇。
- **敌方分路全局推断**：联合 **STRATZ 超凡实时位置门槛（非灰显）** + **OpenDota 历史分路占比（本地缓存）** + **英雄定位标签**，枚举全部 $P(5, k) \le 120$ 排列求全局最优分配，并显示置信度与备选分路。支持**右键两个敌方格互换位置**、**左键锁定/手动修改**。
- **本局出装建议**：10 人选齐后可在浮窗切换 **「本局出装」** 标签页，融合 D2PT、OpenDota 与 STRATZ 超凡+胜局统计，给出 1→6 出装顺位、0–10 分钟对线期建议及 T1–T4 中立物品优选，并支持展开查看对抗异动与六神参考。
- **自动禁选网格识别**：在选人阶段自动识别英雄网格中的红斜线禁用与灰显已选英雄（兼容默认布局与自定义布局），同步填入浮窗「已禁」栏。
- **GSI 状态联动与闲时休眠**：自动写入 Dota 2 官方本地 GSI 配置（`cfg/gamestate_integration/gamestate_integration_rosh.cfg`）；非选人阶段自动释放 WebView 并退到系统托盘待机，进入选人阶段自动唤醒。
- **饰品 / 至宝 / 身心容错**：启动时以静态只读方式从本地 `pak01_dir.vpk` 提取官方英雄与至宝/身心/款式头像，结合多特征 ZNCC（RGB + 灰度 + 小范围位移微调）匹配；若遇特殊饰品头像漏识，在浮窗点击对应格手动修正后可一键 **“记住当前头像”**，永久加入自定义模板库。
- **可视化框选校准（F10）**：归一化比例 `[0, 1]` 适配 1080p / 2K / 4K（已默认开启 Per-Monitor DPI v2 感知），支持加载历史选人截图离线测试、**均匀分布中间 3 框**、**天辉镜像到夜魇**、实时预览识别结果与置信差值 `Δ`。
- **官方中文英雄库**：自动从 OpenDota 拉取英雄元数据、从 Valve 官方公开源拉取简体中文译名、从 Steam/STRATZ CDN 并发缓存全部英雄横向头像。
- **7.42a 打钱路线与战术 HUD**：运行时从本地 `maps/dota.vpk` 与 `pak01_dir.vpk` 只读提取地图、营地、兵线路径和目标点，结合营地状态、兵线窗口、英雄清野能力、Twin Gate 以及区域风险生成一分钟滚动路线。每一段移动也会采样中途区域风险，高危河道、敌方腹地和传送入口会进入路线评分并触发避险重算。
- **敌方位置与进攻判断**：使用小地图观测、最近移动方向、区域转移、英雄定位、装备确认、视野覆盖和反蹲风险生成危险区与 Hunt 目标。录像审计工具支持用 Combat Log 的事件级可见正证据校准位置预测，但 SourceTV 全图真值不会被伪装成玩家视野。

## 快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `F6` | 切换局内战术叠加模式（发育路线 / 进攻模式 / 隐藏） |
| `Ctrl+F6` | 解锁 / 锁定局内战术叠加鼠标穿透（解锁后可点击切换模式或手动确认敌方关键装备） |
| `F7` | 显示 / 隐藏浮窗（含托盘休眠收起与随时呼出） |
| `F8` | 暂停 / 恢复自动识屏监控 |
| `F9` | 显示 / 隐藏内嵌 STRATZ 网页窗口（首次建议打开切一次 `文A → 汉语`，Cookie 持久化） |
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
4. 可按 `F9` 打开 STRATZ 窗口确认当前为 **超凡 (`DIVINE`)** 段位（默认自动打开 `?bracketIds=DIVINE`）；点击“重置”按钮会清空所有英雄并**保持超凡段位**。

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

联网测试会访问 OpenDota、Valve 数据源以及 D2PT 页面。它们依赖外部服务状态，适合手动验证，不建议放进 CI 的强制门禁。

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

- 配置、缓存、WebView2 Cookie 和诊断日志都保存在本机 `%LOCALAPPDATA%` 下。
- 运行时会向 OpenDota、Valve 数据源、Steam CDN、STRATZ 和 D2PT 请求公开数据。
- STRATZ 与 D2PT 页面通过 WebView2 加载。登录 Cookie 由 WebView2 资料目录保存，应用不会把 Cookie 写入项目目录或上传到第三方。
- 诊断日志只记录错误、状态和扫描耗时。调试截图保存在本机 debug 目录，并被 Git 忽略。

## 故障排查

- HUD 显示 `GSI错误` 时，先确认 Dota 2 目录可写，再检查诊断日志中的端口或配置错误。应用会把官方 GSI 配置写入 `cfg/gamestate_integration/gamestate_integration_rosh.cfg`。
- STRATZ 显示需要验证时，按 `F9` 打开网页窗口完成验证，再点击刷新。
- 英雄识别不稳定时，按 `F10` 重新校准头像和角色文字框。校准文件保存在本机配置目录，不会写回仓库。

## 数据与配置目录

- 配置文件：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\config.json`
- 英雄库/分路缓存：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\cache\`
- 官方头像模板：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\templates\`
- 自定义饰品模板：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\custom_templates\`
- WebView2 持久化目录：`%LOCALAPPDATA%\dota2rosh\dota2-rosh-assistant\data\webview_profile\`
