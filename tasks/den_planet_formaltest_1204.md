# DEN-Planet 四组训练完成后的正式测试
本机测原M3和联合模型；甲测空间匹配，乙测单期语义增强。收到后回本任务号、实际运行时目录。沿用12月4日成功的训练代码、五个环境变量、原Python环境和已完成的训练目录。正式官方test_in 110块、test_out 640块。
1. 在原代码目录执行以下两条命令，RUN为实际训练目录、OUT为独立测试结果目录。先执行第一条，用训练时自带的评估程序。同区、跨区各按对应开发验证mIoU最大和固定120轮评测，使用完整图块。
    python -B -u -X utf8 eval_spatial_correspondence.py --runs RUN --splits test_in test_out --at best final --device cuda:0 --out OUT/native.json
2. 完成后立即在原status-jia/status-yi回传原始native.json、任务号、大小及SHA256。将本次patch内的formal_test_grid.py按原字节存入原评估脚本目录，执行
    python -B -u -X utf8 formal_test_grid.py --run RUN --device cuda:0 --out-dir OUT
3. 用相同的既有小文件结果通道，回传四份正式测试npz，可分卷或ZIP包，含文件名和SHA256。官方测试不接受验证缓存替代。若作者test数据确实缺失，发具体报错、实际数据路径和这三份权重的文件名/大小/SHA以便由有全量数据的一端测试。本次仅评估已完成的模型，已有本编号测试则接续原进程。

## 训练过程补测
用户此前要求同时看多个轮次。主表与网格先回传。请接着在原评估环境做固定的第30、60、90轮，同区、跨区全量。
    python -B -u -X utf8 eval_spatial_correspondence.py --runs RUN --splits test_in test_out --at 30 60 90 --device cuda:0 --out OUT/rounds.json
回传原始 rounds.json 加 SHA256。此三轮按训练四分位数选来描述轨迹，主结论仍按验证mIoU和固定120；无需增加固定网格。
