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
