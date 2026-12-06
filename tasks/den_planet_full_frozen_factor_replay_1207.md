# DEN-Planet 完整有向转移冻结回放

任务 yi-planet-interval-full-frozen-factor-replay-1207。在 DESKTOP-328CEJ0 使用已完成训练的 full_s42 回放四种读法：原样全量、完全绕开、只更新变与不变、只重排组内类别。核查水陆转移在哪一步开始受到影响。

- 第 30、48、120 轮原权重。只用原 val_out 的 10 区×4 固定块，FP32，相同 CRF 边缘读法。沿用前次已通过的 Python、环境变量、原数据和运行时。
- 评测基础脚本为 patches/evaluate_planet_interval_timeline_1207.py，SHA256 8ca5fe455cedb824d21591b512fcb1fb47988f09d54aac9564cd29c35a1c0b13。
- 本次脚本 patches/replay_full_h3_1207.py 的 SHA256 为 6bd69e8243474d4a47a3b3f651b57a73f47a7e0648e7b799a8eb9c92cd1ff863，大小 6332 字节。若匿名 raw 不可用，从乙端已配置的协作仓库认证 fetch main 后读取。已有同任务就跟进。原训练和正式测试结果保持在各自目录。
- 按此前通过的后台启动方式运行。下方各变量用乙端已验证路径。

\`\`\`powershell
$root = Join-Path $env:USERPROFILE 'den_planet_interval_1206'
& $python -B -u -X utf8 $replay --runtime $runtime --evaluator $evaluator --run (Join-Path $root 'full_s42') --out (Join-Path $root 'frozen_factor_val_1207') --device cuda:0
\`\`\`

先报告收到和实际首批 tile，带任务编号、主机、版本、PID 创建时间和进度。验收为 3 权重×40 块。回传 replay.json 和 complete.json 的小包、字节数及 SHA256。完成后读取最新任务顺序，接已登记的新训练。
