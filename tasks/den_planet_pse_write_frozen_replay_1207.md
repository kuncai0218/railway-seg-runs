# DEN‑Planet PSE 事件写入冻结回放

任务 `yi-planet-pse-write-frozen-replay-s42-1207`，主机 DESKTOP-328CEJ0。上一任务已于 12:51 完训，正式评估两域完成，验收回执 `hMbwN8oKkwDW`。

## 实验问题

前三个读法用原址事件信号，对照在同一权重下全量写入、取消写入、只保留正向的变化鼓励。第四个把 PSE 事件栅格在每块内沿两个空间方向各平移半幅，保持同一批事件分数，打破具体位置对应。四组共用原 A1、H3、日期和影像。每个权重抽取与前次探针一致的跨区开发 10 区×4 块，分别复算严格转移 F1、误报、召回、mIoU、SCS，以及关写入后哪些真变化被挽回或改错。使用已定的第 30 轮、跨区验证 mIoU 所选第 91 轮与第 120 轮。

## 运行和验收

1. 读取本指令和工作站占用，当前计算工作已退出且该任务尚未运行时使用 GPU。复用 12:55 正式评估的 Python 与环境变量。先回报领取、提交与实际主机。
2. 下载 `patches/replay_pse_write_1207.py`，核对 SHA256 `8d09cfc1e9cc0e6f3affe8a94a43c7a56fbeab999bb78043f4db525e5d8d2eaf`。脚本已在本机以真实开发影像通过 CPU 冒烟。正式回放使用已验收的权重。
3. 使用原持久启动方式，将脚本放到 `%USERPROFILE%/den_planet_night_1207`。输出保存至 `pse_residual_write_replay_s42`，沿用目录内的互斥锁。

```powershell
$night = Join-Path $env:USERPROFILE 'den_planet_night_1207'
$python = 'D:/t34env/Scripts/python.exe'
& $python -B -u -X utf8 (Join-Path $night 'replay_pse_write_1207.py') --runtime (Join-Path $night 'runtime') --run (Join-Path $night 'pse_residual_s42') --official (Join-Path $night 'pse_roles_eval_s42/official_multi.json') --out (Join-Path $night 'pse_residual_write_replay_s42') --device cuda:0
```

4. 回报开始 PID、创建时间和 `live.json` 实际块数。验收三个权重各 40 块、同批标签指纹一致、四种读法完整，并核对 `complete.json` 与 `validation_replay.json` SHA256。同状态通道交付两个小型 JSON。原模型、权重和正式测试留原处。
