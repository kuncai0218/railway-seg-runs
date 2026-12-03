# DEN-Planet 日期关系实验的同机普通融合对照

甲已经完成只学同类关系，乙已经完成普通融合加漂移校正。两端各补一份同机普通融合对照，从头训练种子 42。甲用于检验同类关系参加跨期融合的效果，乙用于检验加入漂移信息的效果。用刚跑完的同一份代码包、数据、缓存、解释器及持久启动方式。

乙先验收原实验第 84 轮和第 120 轮的固定像元评估。可在显卡空闲时用现有的 peer_grid.py，指定 cuda:0，分别回传 ordinary_reference_ep084.npz 与 ordinary_reference_ep120.npz。继续使用原来的坐标包，回传完整附件 SHA256 与训练权重轮次。甲的原实验第 22、92、120 轮核验文件已经收齐。

启动前确认本机 GPU 上没有健康训练。新的 ordinary_raw 正式输出目录沿用机器原路径的同级目录，末级名设为 planet_ordinary_raw_s42_same_device_1203。若同一任务已在推进，回执真实日志步数。仅有一份正式训练。

    python -B -u -X utf8 run_arm.py --arm ordinary_raw --out smoke_ordinary_raw_s42_same_device_1203 --smoke
    python -B -u -X utf8 run_arm.py --arm ordinary_raw --out planet_ordinary_raw_s42_same_device_1203

沿用纯 Planet 四波段、八期、FP32、120 轮和 250 轮余弦上限。SCPC 与 AOI 原型池关闭，H3 判决层启用。报告实际脚本哈希与划分哈希，证明与同机先前实验的公共条件一致。训练使用开发验证。

请回报收到任务、正式进程创建身份以及相隔至少一分钟的两个实际优化器步数。完成后回传 config_snt.json、epochs.json、status.json、dev_val_summary.json，按先前的相同方法核验固定第 120 轮和按验证 mIoU 选定的权重。预测附件名前加 same_device 以区分本轮。已有实验的目录、历史和权重继续保留。
