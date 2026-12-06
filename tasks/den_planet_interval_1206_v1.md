# 乙端 DEN-Planet 双期有向转移对照

本轮研究陌生地区的植被、裸土和其他地类转移。八期 A1＋H3 负责语义地图，新解码器从时间注意力之前的逐期特征和 Planet 四波段核查相邻两次观测。共有三组，本机训练「只更新变/不变」和等容量普通二分类。乙端独占「允许更新全部 36 种有向前后类别组合」一组。三组同种子 42，各从头训练 120 轮，FP32，批大小 2，余弦周期 250，SCPC 关闭。按验证 mIoU 和固定末轮比较。

## 收到后执行

1. 在豆包工作或 WorkBuddy 显示的计算机是 **DESKTOP-328CEJ0** 时执行。先回报收到 `yi-planet-interval-full-s42-1206-v1`、读取的 main 提交、实际主机名和当前训练进程。检查本机运行着的相同作业及下方唯一输出位置，如已启动就接管现有记录。其他实验按现有安排运行。
2. 小包在 `patches/den_planet_interval_v1_1206.zip`，60,241 字节，SHA256 `4339d6bafb8c71e8b095d96e15856c2631e7efbaa2511c285b58fbdd1d532ce5`。按提交拉取并验哈希，解压到乙机的独立目录。保留原来成功跑完 endpoint 实验的 Python、作者代码、数据和缓存路径，尤其是 `SNT_T34_DIR`、`SNT_HERE_DIR`、`ST3D_REPO`、`T34_DATA`、`T34_CACHE`。在乙机 `%USERPROFILE%\den_planet_interval_1206` 下统一放置此次的核验、冒烟和正式产物。
3. 在已校验的解压目录中执行以下 PowerShell 命令。`$python` 为乙机上次成功训练所用 python.exe 的绝对路径。原有后台持久启动器可使用这些相同参数；正式训练需要在 agent 退出后继续运行。

```powershell
$root = Join-Path $env:USERPROFILE 'den_planet_interval_1206'
& $python -B -u -X utf8 .\verify_interval.py --device cuda:0 --out (Join-Path $root 'preflight_cuda.json')
if ($LASTEXITCODE -ne 0) { throw 'CUDA 结构核验失败，请回报首个错误并诊断' }
& $python -B -u -X utf8 .\run_arm.py --mode full --device cuda:0 --smoke-steps 1 --out (Join-Path $root 'smoke_full_s42')
if ($LASTEXITCODE -ne 0) { throw '真实数据冒烟失败，请回报首个错误并诊断' }
& $python -B -u -X utf8 .\run_arm.py --mode full --device cuda:0 --out (Join-Path $root 'full_s42')
```

4. 正式目录单实例加锁。普通启动遇到同配置完整断点会自动恢复，已完成则识别已有结果。正式开始后回报主机、GPU、PyTorch、PID、创建时间和第 1、10 步实际输出，并在第一轮后回报真实 epoch、优化器累计更新数、同区和跨区验证。训练时进展在 `live_step.json`、`epochs.json` 和 `status.json`。收到、启动、完成分别通过原 `status-yi` 通道回报；遇到问题附首次报错、实际命令或日志尾部。
5. 完成后先回传小文件配置、轮次表、状态及开发验证结果，权重留在原处。对照使用跨区、同区验证 mIoU 分别选轮及固定第 120 轮。主表跨硬件的小差值须同卡复核。本轮训练的结果不触发官方测试集调参。

