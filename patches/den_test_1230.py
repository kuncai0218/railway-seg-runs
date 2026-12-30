# -*- coding: utf-8 -*-
"""和 abl_decode_1229.py 只差两处：核对打过补丁的 normalcy_crf.py，多认三个模式名。只推理，不训练：把已训好的 DEN 八期消融作业，在官方测试集上用两种读法各测一遍。

用法（环境变量、Python 环境与跑 official_planet_clean.py 时完全相同）：
  python -B -u -X utf8 den_test_1230.py --code <den_module_1230 目录> --decode <den8_decoding_1216 解压目录>/decode.py --out <新目录> <作业目录> [<作业目录> ...]

每个作业：同区测试用 status.json 里 best.in 那一轮，跨区测试用 best.out 那一轮。
读法一 per_date：模型原来的逐期 argmax，必须和作业目录里已有的 midtest_epNNN_test_in/out.json 一致，否则停下。
读法二 decoded：decode.py 里的 decode()，常数由同一份 decode.py 里的 cal() 求出，不要自己改。
decode()/cal()/count() 直接从你机器上那份 decode.py 里取，本文件不重写。输出 <out>/<作业名>.json，已有就跳过。
"""
import argparse, ast, gc, hashlib, json, os, sys, time
from functools import lru_cache
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--code", type=Path, required=True)
ap.add_argument("--decode", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("runs", nargs="+", type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.code.resolve()))
import numpy as np
import torch
import train_snt as T  # noqa: E402

K, N = 6, 8
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
get = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
assert sha(a.decode) == "ea77ea9bf1dd1ad037d443c676c3c03895795eb8784ae30f08b7431c8e5ae645", "decode.py 不是 den8_decoding_1216 里的那一份"
assert sha(a.code / "normalcy_crf.py") == "9f36747f99610e7a3b4a56d27efbeab6eb0bf2d34e9d48e7c59289e1cadc0272", "要用打过 1230 补丁的 den_module_1230 里的 normalcy_crf.py"
keep = [n for n in ast.parse(a.decode.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name in ("decode", "count", "cal")]
assert len(keep) == 3
F = {"torch": torch, "K": K, "T": N, "dev": a.device}
exec(compile(ast.Module(body=keep, type_ignores=[]), str(a.decode), "exec"), F)
decode, count, cal = F["decode"], F["count"], F["cal"]
torch.set_num_threads(2)


def setup(A):
    t34, here, author, data, cache = T.resolve_paths("planet")
    os.environ.update(ST3D_REPO=str(author), ST3D_DATA=str(data.parent), ST3D_CACHE=str(cache))
    for p in map(str, (a.code.resolve(), t34, here, author)):
        if p not in sys.path:
            sys.path.insert(0, p)
    from utils.wrapper import load_yaml
    cfg = load_yaml(author / "configs" / "dynamicearthnet.yaml")
    cfg["dataset"].update(path=str(data), split_file=str(data / "split.json"))
    cfg["computer"]["accelerator"] = a.device
    cfg["run"]["seed"] = A["seed"]
    return cfg


def load(cfg, A, f):
    from pse_net import make_pse
    from snt_model import SNTNet
    m = SNTNet(backbone=make_pse(cfg, A["backbone_opts"]), in_channels=int(cfg["model"]["num_channels"]), num_classes=K, head_mode=A["head"],
               use_scpc=bool(A["scpc"]), use_rad_aug=bool(A["rad_aug"]), freeze_backbone=False, causal=bool(A["causal"]), ignore_index=K, drop=float(A["drop"]))
    m.load_state_dict(torch.load(f, map_location="cpu", weights_only=False)["model"], strict=True)
    return m.to(a.device).eval()


def batches(cfg, part, shift):
    import st3d_repro as R
    from data.datamodule import ImageDataModule
    if part == "val":
        ds = R.make_set(cfg, "val", domain_shift=shift)
    else:
        ds = R.make_set(cfg, "test", domain_shift=shift, cache=False)
        one = lru_cache(maxsize=1)(ds.load_data)
        ds.load_data = lambda i, tile, months, path, _f=one: _f(i, tile, tuple(months), path)
    dm = ImageDataModule(ds, ds, ds, int(cfg["dataset"]["global_batch_size"]), 0)
    dm.setup("test")
    for b in dm.get_test_loader():
        yield b, [str(ds.sits_ids[int(i)]) for i in b["idx"]]


@torch.inference_mode()
def scores(m, b):
    z = m(b["data"].to(a.device), b["positions"].to(a.device)).argmax(2).byte()
    h = m.last_aux["head"]
    u = h["unary"].permute(0, 3, 4, 1, 2).reshape(-1, N, K).contiguous()
    p = h["psi"].permute(0, 4, 5, 1, 2, 3).reshape(-1, N - 1, K, K).contiguous()
    return z, u, p


@torch.inference_mode()
def one(run):
    A = get(run / "config_snt.json")["args"]
    assert A["dataset"] == "planet" and A["head"] in ("h0", "h0_nos0", "hdir", "hdir_nos0", "hstay_nos0", "h2", "h3", "h3_nos0") and not A["scpc"] and A["backbone_norm"] == "gn", A
    o = a.out / (run.name + ".json")
    if o.exists():
        print("已有", o, flush=True)
        return
    cfg, best, res, known = setup(A), get(run / "status.json")["best"], {}, {}
    for dom in ("in", "out"):
        t, ep = time.time(), int(best[dom]["epoch"])
        f, ref = run / f"epoch{ep:03d}.pth", run / f"midtest_ep{ep:03d}_test_{dom}.json"
        if not f.exists():
            print("权重不在了，跳过", run.name, dom, f.name, flush=True)
            continue
        m = load(cfg, A, f)
        if ep not in known:
            buf, goal, tiles = [], 0, 0
            for b, _ in batches(cfg, "val", False):
                z, u, p = scores(m, b)
                goal += count(z)
                tiles += len(z)
                buf.append((u.cpu(), p.cpu()))
            assert tiles == 110, tiles
            c, real = cal(buf, goal)
            del buf
            assert abs(real - goal) < .005 * goal, (real, goal)
            known[ep] = dict(constant=float(c), goal=int(goal), real=int(real))
        c = known[ep]["constant"]
        acc = [T.RichSCDAccumulator(K) for _ in range(2)]
        tiles = 0
        for b, ids in batches(cfg, "test", dom == "out"):
            z, u, p = scores(m, b)
            v = decode(u, p, c).reshape(len(z), 128, 128, N).permute(0, 3, 1, 2)
            y = b["gt"].numpy()
            for q, w in zip(acc, (z, v)):
                q.update(w.cpu().numpy(), y, aoi_names=ids)
            tiles += len(z)
        r = {k: q.compute(include_per_aoi=True) for k, q in zip(("per_date", "decoded"), acc)}
        n, reg = {"in": (110, 55), "out": (640, 10)}[dom], {"in": 1211721, "out": 7917572}[dom]
        assert (tiles, len(r["decoded"]["per_aoi"])) == n and r["decoded"]["true_changes"] == reg, (tiles, r["decoded"]["true_changes"])
        diff = None
        if ref.exists():
            old = get(ref)["metrics"]
            diff = {k: round(r["per_date"][k] - old[k], 5) for k in ("miou", "scs", "change_f1", "strict_f1")}
            assert max(map(abs, diff.values())) < .02, diff
        for x in r.values():
            x["per_aoi"] = {i: {k: g[k] for k in ("alarms", "true_changes", "exact_hits", "recall", "aba_exact_rec")} for i, g in x["per_aoi"].items()}
        res[dom] = dict(epoch=ep, weight_sha256=sha(f), calibration=known[ep], minus_archived=diff, **r)
        show = lambda x: "/".join(f"{x[k]:.2f}" for k in ("miou", "precision", "recall", "change_f1", "bc", "sc", "scs", "strict_f1", "aba_exact_rec"))
        print(f"{run.name} test_{dom} 轮{ep} 与旧成绩差 {diff}\n  逐期 {show(r['per_date'])}\n  解码 {show(r['decoded'])}  {time.time() - t:.0f} 秒", flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    if res:
        a.out.mkdir(parents=True, exist_ok=True)
        tmp = o.with_suffix(".part")
        tmp.write_text(json.dumps(dict(run=run.name, seed=A["seed"], head=A["head"], script=sha(__file__), torch=str(torch.__version__), **res), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(o)
        print("写好", o.name, sha(o), flush=True)


for r in a.runs:
    one(r.resolve())
