# MUDS 判决层去支路配对消融（E030）· 种子 42 / 43 · 12-10

## 要回答的问题

DEN-Planet 上已经做过“判决层去掉 3 米 + 12 米局部支路”（head=h3_nos0）。这次在 MUDS 上检验同一件事：

- 带支路与不带支路相比，同区、跨区的验证 mIoU 和严格转移 F1 有没有稳定差别；
- H3（只有判决头）和 M3（判决头 + SCPC）两种配置下结论是否一致。

组长本机做种子 44，甲做种子 43，乙做种子 42。同一种子的四个臂放在同一台机器上，这样臂之间的比较不受机器差异影响。

## 实验包

- 地址：https://raw.githubusercontent.com/kuncai0218/railway-seg-runs/main/patches/pkg_muds_nos0_1210.zip
- SHA256：e0912904c0ba6f1c3d3a41f627aa689426c48d54523e3a30dc5ff1d4215532bd（92,665 字节）
- 包内训练脚本 scripts/trajswitch_1130/train_muds_clean.py 的 SHA256：cca2ad7c0919c1daad4280c2a4ac8912ccd7faa722e6f51cf547f0526cd84269
- 解压到一个独立的新目录，不覆盖任何旧目录。包内自带 scripts/muds_m3_1126/runtime（含 upstream），脚本按相对路径找到它，不需要改代码。

## 数据与环境

- 用本机已有的 MUDS 数据（作者 40/10/10 划分）。脚本会自动核对 split.json 的 SHA256 = 008b2db51aabf66b23b9d9d644b394285a36687f3a0dcdbc6397c5f28abf7b7f，不一致会直接报错，报错时停下回报，不要改脚本。
- 缓存：有 st3d_cache/Muds 就用 `--cache <路径>`；没有就写 `--cache none`。不要用默认的 auto（默认指向组长机器的 D 盘）。
- 用以前跑 MUDS M3（muds_m3_matched_1126）的同一个 Python 环境，纯 FP32，不开 bf16 或 amp。

## 四个臂（S 是本机的种子：甲 43，乙 42）

公共参数：`--seed S --rad_aug 1 --epochs 250 --lr_tmax 250 --lr 1e-4 --head_lr 0.0 --data <MUDS 目录> --cache <缓存或 none> --resume`

| 臂 | 目录名 | 额外参数 | 横幅参数量 total |
|---|---|---|---|
| 带支路 H3 | muds_clean_h3_sS | `--head h3 --scpc 0` | 1,738,343 |
| 去支路 H3 | muds_nos0_h3_sS | `--head h3_nos0 --scpc 0` | 1,725,927 |
| 带支路 M3 | muds_clean_m3_sS | `--head h3 --scpc 1` | 约 1,744,161（推算值；只有这一项不一致时照常跑，回报实际数即可） |
| 去支路 M3 | muds_nos0_m3_sS | `--head h3_nos0 --scpc 1` | 1,731,745 |

完整命令示例（去支路 H3）：

```
python -B -u -X utf8 scripts/trajswitch_1130/train_muds_clean.py --seed S --head h3_nos0 --scpc 0 --rad_aug 1 --epochs 250 --lr_tmax 250 --lr 1e-4 --head_lr 0.0 --data <MUDS 目录> --cache <缓存或 none> --out <新目录>/muds_nos0_h3_sS --resume
```

**不要加 `--run_official_test`。** 这次只看验证集，测试集一律不碰。

## 执行顺序

1. 冒烟：四个臂各跑一次，在上面的命令后加 `--smoke`，`--out` 换成 `<新目录>/_smoke_<臂目录名>`。必须看到 `[OK] MUDS clean smoke test passed cleanly!`，并且 config_snt.json 里 params.total 和上表一致。任何一项不一致就停下，回报原文。
2. 第一批：带支路 H3 和去支路 H3 两个同时跑（最多 2 个并发）。
3. 第一批两个都写到第 250 轮后，第二批再同时跑带支路 M3 和去支路 M3。
4. 中断时用原参数（已带 `--resume`）续跑，不要从头重开，不要改参数、换种子或补别的种子。

## 回报

- 启动后在状态话题回报：每个臂的 PID、创建时间、第 1 轮的 `[MUDS EPOCH 001/250]` 整行、显存占用。
- 之后每小时回报每个臂最新一轮的 `[MUDS EPOCH ...]` 整行。

## 交付（完成一个交一个，不要等四个都完）

- 小结果包：把 config_snt.json、epochs.json、status.json 和日志最后 50 行打成 zip，附 SHA256。
- 权重：status.json 里 best.in 和 best.out 指向的两个 epochNNN.pth（每个约 7 MB），各附 SHA256。
- GitHub 不通就走 ntfy 状态话题发附件，并在消息正文里写 SHA256。附件约 3 小时过期，所以发出后的下一条状态消息再带一次同样的附件。
- 其余权重留在本机，不要删除。
