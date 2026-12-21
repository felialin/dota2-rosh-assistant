# 参与贡献

感谢你为 R.O.S.H. 选人助手提交问题或改进。

## 开发环境

- Windows 10 或 Windows 11
- Rust stable toolchain
- Microsoft Edge WebView2 Runtime
- Node.js 20 或更新版本，用于检查 WebView bridge 脚本
- Dota 2 本地安装，用于手动验证屏幕捕获、OCR 和 GSI

## 提交前检查

在项目根目录运行：

```powershell
cargo fmt --all -- --check
cargo check --locked
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked
node --check assets/stratz_bridge.js
node --check assets/d2pt_bridge.js
$html = Get-Content assets/hud.html -Raw
$match = [regex]::Match($html, '<script>([\s\S]*)</script>')
if (-not $match.Success) { throw 'HUD script block not found' }
$temp = Join-Path $env:TEMP 'rosh-hud-script.js'
Set-Content -Path $temp -Value $match.Groups[1].Value -Encoding utf8
node --check $temp
Remove-Item -LiteralPath $temp
```

联网测试和真实截图测试依赖本机 Dota 2、外部数据源或本地截图，不属于默认 CI 门禁。需要运行时，请先阅读 README 中的测试说明。

## 提交问题

请尽量提供以下信息：

- Windows 版本和 Dota 2 分辨率
- Dota 2 是否使用无边框窗口和简体中文界面
- 复现步骤和预期结果
- 诊断日志中对应时间段的内容
- 如涉及识别问题，可提供已清理个人信息的截图

请先删除 Cookie、访问令牌、账号名称和其他个人数据。日志与截图中可能包含本机路径，也请在提交前检查。

## 提交代码

请让每个提交聚焦于一个主题，保持现有 Rust 和 JavaScript 风格，并为行为变化补充测试或验证说明。Pull Request 描述中请写清楚改动内容、原因和已执行的检查。

不要提交以下本地文件：

- `target/`
- `%LOCALAPPDATA%` 下的运行数据、WebView2 Cookie 和缓存
- 调试截图与诊断日志
- `.env`、密钥或账号凭据
