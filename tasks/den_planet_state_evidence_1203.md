# 同学甲乙 · DEN-Planet 日期关系实验

用户已授权本轮训练，甲负责 relation_raw，乙负责 ordinary_reference，各跑种子 42 一次。沿用对应机器上已验收的 Planet 训练环境、数据、缓存和作者地理划分。

1. 核查已有进程、启动时间、任务号和最近两次训练步数。新任务若已在运行，回执并接续观测。其他健康实验及其收尾评估照常完成。现在空闲的机器可立即开始。
2. 用当前机器的已验证网络访问这个固定版本的小代码包。字节数 21625，SHA256 为 e19e61273c35f22feb64f201946301e4144068c156989daadcdbece8ce82d4f5。解压到新代码目录。

https://cdn.jsdelivr.net/gh/kuncai0218/railway-seg-runs@3d1338b10f7a6252c540e34ec1da491dfbeb1bc0/patches/den_planet_state_evidence_1203_py39.zip

3. 在独立目录做冒烟。甲把下文的 ARM 替换成 relation_raw，乙用 ordinary_reference。输入与模型路径沿用刚跑 clean Planet 时的 SNT_T34_DIR、SNT_HERE_DIR、ST3D_REPO、T34_DATA、T34_CACHE。默认的输出相对路径以上述独立代码目录为当前目录。

    python -B -u -X utf8 run_arm.py --arm ARM --out smoke_ARM_1203 --smoke

4. 看到两个真实更新，接入本机原有持久启动方式，运行正式任务。请将 ARM 在参数和目录名中均替换为分配的值。

    python -B -u -X utf8 run_arm.py --arm ARM --out planet_ARM_s42_1203

5. 训练 120 轮、余弦上限 250，仅开发验证。同一任务故障且原目录存在完整 last.pth 时，在同一命令末尾加 --resume，保留原有记录。正式启动后请向本机对应的状态话题给出任务号、正式 PID、创建时间与两次间隔至少一分钟的训练步数。每小时按原流程同步。

6. 回传 config_snt.json、epochs.json、status.json 和 dev_val_summary.json（如果实际文件名不同，回传程序生成的开发汇总）。保留权重及源码哈希，后续在相同像元上核验。Python 3.9 兼容包只延迟求值三个文件中的类型标注，模型运算和正式超参数一致。


## 同一批位置的跨机开发核对

这项评估接在已有正式实验旁，沿用原训练进程与配置。把 patches/planet_development_grid_1203.zip 解压到单独的 audit 目录，字节数 3538，SHA256 为 9ecaa10c83c4f77a4b37ec5a5875c3d6cd1da5e9faafc56fbffc69ebdf6749c6。包内只有开发区坐标和推理代码，包含 10 区各 1600 个位置。

第 10 轮存盘后，在原环境另开一个 CPU 进程，用 2 个线程；若机器训练吞吐受影响，可等空余时做。训练完再用相同命令核对第 120 轮、按跨区 mIoU 选的轮次、按同区 mIoU 选的轮次。相同轮次只做一次。

    python -B -u -X utf8 audit/peer_grid.py --code-dir 原训练代码目录 --run 正式输出目录 --epoch 10 --device cpu --threads 2 --out 回传目录/ARM_ep010.npz

实际运行时把 ARM 换成本机配置的 arm 值，轮次和文件名相应更新。每个 npz 约 1 MB，直接作为同名附件回传到现有状态通道，附任务号、实际轮次、字节数和“附件SHA256=完整64位”。内部含前后类别、变化概率、有向类别对置信度和标签校验和。整图验证与原权重仍照常保留。随下次进度请补短时连续的利用率、温度、时钟及实际每轮耗时。若持续热降频，先核对同机后台负载和现有散热，避免再叠加训练占用。
