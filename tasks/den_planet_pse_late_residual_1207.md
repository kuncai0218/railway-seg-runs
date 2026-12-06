# DEN‑Planet PSE 事件后接 H3

任务 `yi-planet-pse-late-residual-s42-1207`，主机 DESKTOP-328CEJ0。冻结回放结束后接续。本次检验 PSE 的粗尺度事件信号能否补充 H3 的位置判断。保留 PSE 事件面积监督，关闭两处上游时间门控。比较 PSE 与 H3 在同一粗格上的变化面积证据，再用差值修正变与不变，前后类别由原来的 H3 评分。

- DEN‑Planet 原四波段、八期、原划分与采样，种子 42，SCPC 关，FP32、batch 2，训练 120 轮，余弦周期 250。双臂已经用真实样本在本机通过两轮 CPU 冒烟。
- 训练包 `patches/den_planet_pse_h3_roles_1207.zip`，63,246 字节，SHA256 `645d2a13755cdb5a4ae246c4b0f235eda374624eb82f33b974d5664265a1b55e`。以乙端已有认证的协调仓库读取对应版本，解到独立的 `%USERPROFILE%/den_planet_night_1207`。验收 `runtime/runtime_manifest.json`。
- 复用此前实跑通过的 Python、原作者仓库、SNT_T34_DIR、SNT_HERE_DIR、T34_DATA、T34_CACHE 和持久后台启动器。先对同名任务去重，前置完成且 GPU 腾出后接续。保留原日志和原完整有向组的权重。

```powershell
$night = Join-Path $env:USERPROFILE 'den_planet_night_1207'
& $python -B -u -X utf8 (Join-Path $night 'runtime/run_arm.py') --mode pse_residual --out (Join-Path $night 'pse_residual_s42') --device cuda:0
```

按原通道分别报告领取、实际启动、推进，带 PID 创建时间和步数。持续核实日志、显卡和内存。支持同配方断点接续。完训保留固定 30/60/90/120 与各域验证 mIoU 所选权重，再按包内 `evaluate_roles.py` 做正式同区与跨区测试。回传小型结果和校验值，模型权重留在乙端。
