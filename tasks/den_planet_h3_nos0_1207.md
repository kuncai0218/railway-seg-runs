# DEN-Planet 去支路消融（h3_nos0）任务书 · 12-07

## 目的

完整版判决层（分类别留驻，head=h3）原来从一条单独的“3 米 + 12 米、未混时间”支路取局部特征。
本任务把它换成直接取主干解码器最后一层特征（head=h3_nos0），其余完全不变，和你机器上已有的 `clean_h3_planet_s<种子>` 配对比较。
同一种子必须放在跑过 h3 的同一台机器上：甲 = 种子 43，乙 = 种子 44。

## 代码包

沿用你机器上已解压的 `pkg_snt_clean_1127.zip`（SHA256 d31b1bdd645f8bdb23734b2e8f6a33181d1da273a37cfb6d0da933aa17c60d5a），**不需要新包**。h3_nos0 已在包内的 train_snt.py / snt_model.py / normalcy_crf.py 里。
如本机找不到原解压目录，按原地址重新下载、核 SHA256 后解压到新目录。

环境变量、Python 环境、数据与缓存全部沿用你跑 `clean_h3_planet_s<种子>` 时那一套（SNT_T34_DIR、SNT_HERE_DIR、T34_DATA、T34_CACHE），不升级任何包，FP32，不加混合精度。

## 命令（`<S>` 为种子：甲 43、乙 44；`<runs>` 为原 clean_h3 作业所在目录）

1. 冒烟（GPU 空闲时）：

```
python -B -u -X utf8 train_snt.py --dataset planet --seed <S> --head h3_nos0 --scpc 0 --rad_aug 0 --eval_aoi_bank 0 --backbone_opts "event=0,gate=0" --epochs 120 --lr_tmax 250 --lr 1e-4 --head_lr 1e-4 --crf_weighted 1 --crf_chg_boost 2.5 --select_metric miou --smoke_steps 20 --out <runs>/_smoke_clean_h3_nos0_s<S>
```

横幅必须以 `[SNT-clean-1127] head=h3_nos0` 开头，且 `total=1,734,897 … new_params=47,657`。不一致就停下，回报横幅原文。

2. 正式训练 120 轮（用你上次跑 clean_h3 成功的持久启动方式，保存 stdout/stderr）：

```
python -B -u -X utf8 train_snt.py --dataset planet --seed <S> --head h3_nos0 --scpc 0 --rad_aug 0 --eval_aoi_bank 0 --backbone_opts "event=0,gate=0" --epochs 120 --lr_tmax 250 --lr 1e-4 --head_lr 1e-4 --crf_weighted 1 --crf_chg_boost 2.5 --select_metric miou --out <runs>/clean_h3_nos0_planet_s<S>
```

中断后带原参数加 `--resume` 续跑，不要从头重开。

3. 训练完立即正式测试：

```
python -u -X utf8 official_planet_clean.py --run <runs>/clean_h3_nos0_planet_s<S>
```

## 回报与回传

- 收到即在原状态话题回执：任务号、读到的 main 提交号、当前 CUDA 进程与显存。
- 启动后回报：正式训练 PID、创建时间、第 1、10 个真实训练步。
- 完成后回传（完成一个交一个，不等别的任务）：`config_snt.json`、`epochs.json`、`status.json`、`official_clean.json`、4 个 `midtest_ep*_test_*.json`、日志最后 50 行，打成 zip 并给 SHA256。权重留在本机，不要删。
- GitHub 不通就走 ntfy 状态话题附件（HTTP/1.1），附任务号、文件名、SHA256。

## 不要做的事

- 不打断正在跑的健康训练；它跑完后 GPU 空闲再开始本任务。甲的 E002 不要重启（D043）。
- 不改任何参数，不换种子，不补第二个种子。
- 不在测试集上选轮、选参数。
