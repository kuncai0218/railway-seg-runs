# DEN-Planet 完整有向转移组多轮次正式测试

任务 yi-planet-interval-full-s42-official-multi-1207-v1。用户 12-07 要求跑完多轮次正式测试并详细分析。乙端 DESKTOP-328CEJ0 的原训练已于 01:52:48 完成 120/120，回执 pWnEB5pip1G9。使用原权重和已验收的训练运行目录，计算测试集输出。

- 输入为原八期四波段 Planet，原作者划分，test_in 同区 110 块、test_out 跨区 640 块，均用原逐期边缘判决。batch 2、FP32、完整 128×128。
- 固定轮次第 30、60、90、120 轮。另测验证 mIoU 选出的同区第 113 轮、跨区第 48 轮。六个权重均测两个域，报告按原规则的对应域作主比较，同时保留所有轮次数据。训练计划与评价选择以 config、epochs 和 status 的一致性为准。
- 复用训练时已经可用的 Python、SNT_T34_DIR、SNT_HERE_DIR、ST3D_REPO、T34_DATA、T34_CACHE、原作者代码及标签。训练运行目录为 %USERPROFILE%/den_planet_interval_1206/full_s42。
- 评测脚本来自提交内的 patches/evaluate_planet_interval_timeline_1207.py，SHA256 8ca5fe455cedb824d21591b512fcb1fb47988f09d54aac9564cd29c35a1c0b13，大小 11042 B。若匿名 raw 固定 URL 404，先查已配置的协作 Git 仓库。以现有认证 fetch main 并从与任务匹配的提交读取文件，不变更本机全局代理。拿到脚本后按 SHA 核验。
- 核对任务主机、正在运行的进程及独立输出目录。已有同一评测则跟进，已有有效完成文件则回传结果，保持训练权重与原日志。输出目录固定为 %USERPROFILE%/den_planet_interval_1206/official_full_multi_1207。用此前可持久运行且有标准输出日志的后台启动方式。以已核对的实际路径替换下面三个变量。

```powershell
$root = Join-Path $env:USERPROFILE 'den_planet_interval_1206'
& $python -B -u -X utf8 $evaluator --runtime $runtime --run (Join-Path $root 'full_s42') --out (Join-Path $root 'official_full_multi_1207') --device cuda:0 --batch-size 2
```

通过原 status-yi 频道分次回报收到、实际首批 tile、完成（带任务编号，PID、创建时间、给出的 epoch 和覆盖量）。脚本每 40 块更新 live.json，按域原子写入 official_multi.json。完成后回传 **official_multi.json 与 complete.json** 的小包、字节数、SHA256、可读取链接。若出错回报完整首个 traceback，并优先恢复已验收的训练路径；显存不足且确认没有其他评测时可在新独立目录用 batch 1 跑相同协议。六个检查点仍按同一列表、同一划分，完整七邻期计数。权重留在乙机。
