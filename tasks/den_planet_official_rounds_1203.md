# DEN-Planet 固定轮次正式测试

应组长要求，评估已完成的种子 42 训练。甲评只学同类关系，乙评普通融合加漂移校正。作者的 test_in 共 110 块，test_out 共 640 块，单图块推理。固定第 30、60、90、120 轮均评两个测试划分。额外权重由各自验证 mIoU 选取。

从 patches/planet_test_rounds_1203.py 获取评测脚本。文件为 9054 字节，SHA256 为 b2bf02e11c8489f3d34d3014da2f5a28c8f9a3776e0a5954d80cf33c10817ab2。调用上一组的环境、训练源码目录与数据目录。

    python -B -u -X utf8 planet_test_rounds_1203.py --code-dir 原代码目录 --run 已完成的正式训练目录 --out official_rounds_1203 --epochs 30 60 90 120 --include-selected --device cuda:0

给每个里程碑回报实际轮次和同区、跨区 mIoU、SCS、严格F1。完成后把 official_rounds_1203 里本任务的结果 JSON 打成小包，在同一话题回传实际文件名、字节数和附件 SHA256。保持已有训练健康推进。GPU 空闲时可立即评测，再接已经安排的同机对照。已开始同机对照时由本机核对显存余量后顺序评测，记录实际进程和步数。乙同机对照开始前仍需补原实验第 84、120 轮的固定开发像元复核。
