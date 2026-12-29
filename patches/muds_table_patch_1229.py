# -*- coding: utf-8 -*-
"""给 MuDS 训练代码的副本加一个对照选项 h0_nos0：时间链只用一张共用转移表，其余一字不动。
用法：python -I -X utf8 muds_table_patch_1229.py <新目录>
新目录里要先放好 runtime（scripts/muds_m3_1126/runtime 的完整副本）和 train_muds_table.py（scripts/trajswitch_1130/train_muds_clean.py 的副本）。
改动按行号写。改前、改后都核对 SHA256（换行统一成 LF 以后再算），对不上就停；停了请回报原文，不要手改。"""
import hashlib
import sys
from pathlib import Path

JOBS = [('runtime/normalcy_crf.py',
  '0affe1e2b869476a1d57d7ec78d38a75a58f7d403f6a0311e2b358635e39e7cb',
  '2afb6c151a449b41659704c7e9ead67b9d118d74a6f5598ef1234741f4be2fe8',
  [(107, 108, ['        assert mode in ("h0_nos0", "h1", "h2", "h3", "h3_nos0"), f"Unknown mode: {mode}"']),
   (119, 120, ['        if mode in ("h3_nos0", "h0_nos0"):']),
   (158, 159, ['        elif mode != "h0_nos0":']),
   (209, 210, ['        if self.mode in ("h3_nos0", "h0_nos0"):']),
   (291, 291, ['        elif self.mode == "h0_nos0":', '            psi = self.trans_W.view(1, 1, K, K, 1, 1).expand(B, T - 1, K, K, H, W)'])]),
 ('runtime/snt_model.py',
  '8d234bedee8dd39ba87270ba746e289db57367a1e5a970e6801d82c8fa8c84c4',
  'dad028b8fdb6c8bbf5b90ad9e2f160380683ac765e2e1e4b2f9c728b666e27c1',
  [(27, 28, ['        assert head_mode in ("none", "h0_nos0", "h1", "h2", "h3", "h3_nos0")'])]),
 ('train_muds_table.py',
  'cca2ad7c0919c1daad4280c2a4ac8912ccd7faa722e6f51cf547f0526cd84269',
  '20331b06a6cabd0a0a1d12ea3e006a92bce34457ddf1739e047b9a066a815318',
  [(26, 27, ['MUDS_RT_DIR = Path(__file__).resolve().parent / "runtime"']),
   (335, 336, ['    ap.add_argument("--head", default="h3", choices=("none", "h0_nos0", "h1", "h2", "h3", "h3_nos0"))'])])]


def main():
    root = Path(sys.argv[1])
    ready = []
    for name, before, after, edits in JOBS:
        text = (root / name).read_bytes().replace(b"\r\n", b"\n").decode("utf8")
        got = hashlib.sha256(text.encode("utf8")).hexdigest()
        assert got == before, (name, "和预期的原版不一样", got)
        rows = text.split("\n")
        for start, stop, new in sorted(edits, reverse=True):
            rows[start:stop] = new
        text = "\n".join(rows)
        got = hashlib.sha256(text.encode("utf8")).hexdigest()
        assert got == after, (name, "改完以后对不上", got)
        ready.append((root / name, text, got))
    for path, text, got in ready:
        path.write_bytes(text.encode("utf8"))
        print("OK", path.name, got)


if __name__ == "__main__":
    main()
