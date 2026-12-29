# -*- coding: utf-8 -*-
"""只推理，不训练：MuDS 八期模型的正式测试和验证曲线。

用法（Python 环境与训练时相同）：
  python -B -u -X utf8 muds_decode_1230.py test  --code <muds_module_1230 目录> --decode <den8_decoding_1216 解压目录>/decode.py --out <新目录> --runs <作业目录> [<作业目录> ...]
  python -B -u -X utf8 muds_decode_1230.py curve --code <同上> --decode <同上> --out <新目录> --runs <作业目录> [--epochs 20 40 60]

test   正式测试。同区用同区验证 mIoU 最高的那一轮，跨区用跨区验证 mIoU 最高的那一轮，各测一次。三种读法：逐期 argmax、常数取 0 的解码、校准解码。
       校准常数由 decode.py 里的 cal() 在同区验证集上求出，不看标签，不要自己改。
curve  验证曲线。只用验证集，不读测试集；每个轮次算一条“报警数—命中数”的计数曲线，中断后重跑会接着算。
数据目录和缓存目录默认取作业自己的 config_snt.json 里的 data 和 resolved_cache。
decode()/count()/cal() 直接从你机器上那份 decode.py 里取，本文件不重写。
"""
import argparse, ast, gc, hashlib, json, sys, time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("test", "curve"))
ap.add_argument("--code", type=Path, required=True)
ap.add_argument("--decode", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--data", type=Path, default=None)
ap.add_argument("--cache", type=str, default=None)
ap.add_argument("--device", default="cuda")
ap.add_argument("--mem", type=float, default=0., help="显存上限占比，0 表示不限")
ap.add_argument("--epochs", type=int, nargs="+", default=list(range(20, 241, 20)))
ap.add_argument("--runs", type=Path, nargs="+", required=True)
a = ap.parse_args()
sys.path.insert(0, str(a.code.resolve()))
import torch
import train_muds_table as T  # noqa: E402

K, N, S = 2, 8, 128
GRID = [-3., -2.5, -2., -1.6, -1.3, -1.1, -1., -.9, -.8, -.7, -.6, -.5, -.4, -.3, -.2, -.1, 0., .1, .2, .3, .45, .6, .8, 1., 1.25, 1.5, 2., 2.5, 3.]
BLOCKS = {"in": 80, "out": 640}
TEST = {"in": (40, 15347), "out": (10, 150496)}  # 地区数、真实变化数
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
lf = lambda p: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
get = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
assert sha(a.decode) == "ea77ea9bf1dd1ad037d443c676c3c03895795eb8784ae30f08b7431c8e5ae645", "decode.py 不是 den8_decoding_1216 里的那一份"
for name, want in (("runtime/normalcy_crf.py", "6cf26cbf49fd5c62d972fd9c2cd9f15ad87c2abb8e8579c24e299e4ebf3d64fe"),
                   ("runtime/snt_model.py", "04a2a6f52c12b4c9808d560a8df6195d6047da0713ae596ce9caccbd79aaae7a"),
                   ("train_muds_table.py", "7c0711d61ad4e1f7c11eee6e630de530c708ae5f56793be7e1f8566e26a9f390")):
    assert lf(a.code / name) == want, (name, "和打完补丁的版本不一样")
keep = [n for n in ast.parse(a.decode.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name in ("decode", "count", "cal")]
assert len(keep) == 3
F = {"torch": torch, "K": K, "T": N, "dev": a.device}
exec(compile(ast.Module(body=keep, type_ignores=[]), str(a.decode), "exec"), F)
decode, count, cal = F["decode"], F["count"], F["cal"]
torch.set_num_threads(2)
if a.mem and a.device.startswith("cuda"):
    torch.cuda.set_per_process_memory_fraction(a.mem)


def setup(run):
    A = get(run / "config_snt.json")["args"]
    assert A["dataset"] == "muds" and A["head"] in ("h0_nos0", "hdir_nos0", "hstay_nos0", "h3_nos0") and not A["scpc"] and A["backbone_opts"] == "event=0,gate=0" and not A["causal"], A
    cache = a.cache if a.cache is not None else A.get("resolved_cache")
    adapter, cfg = T.setup(SimpleNamespace(data=(a.data or Path(A["data"])).resolve(), seed=A["seed"], device=a.device), T.resolve_muds_cache(cache or "none"))
    return A, adapter, cfg, {int(r["epoch"]): r for r in get(run / "epochs.json")}


def load(adapter, cfg, A, f):
    m = T.build(adapter, cfg, SimpleNamespace(head=A["head"], scpc=0, rad_aug=A["rad_aug"], drop=float(A["drop"])))
    ck = torch.load(f, map_location="cpu", weights_only=True)
    assert int(ck.get("epoch", f.stem[-3:])) == int(f.stem[-3:]), f
    m.load_state_dict(ck["model"], strict=True)
    return m.to(a.device).eval()


def dataset(adapter, cfg, part, dom, cached):
    ds = adapter.make_set(cfg, part, domain_shift=dom == "out", cache=cached)
    if not cached:
        one = lru_cache(maxsize=1)(ds.load_data)
        ds.load_data = lambda i, tile, months, path, _f=one: _f(i, tile, tuple(months), path)
    assert len(ds) == BLOCKS[dom], (part, dom, len(ds))
    return ds


def batches(ds):
    for b in T.make_loader(ds):
        yield b, [str(ds.sits_ids[int(i)]) for i in b["idx"]]


@torch.inference_mode()
def scores(m, b):
    z = m(b["data"].to(a.device), b["positions"].to(a.device))
    assert torch.isfinite(z).all()
    h = m.last_aux["head"]
    u = h["unary"].permute(0, 3, 4, 1, 2).reshape(-1, N, K).contiguous()
    p = h["psi"].permute(0, 4, 5, 1, 2, 3).reshape(-1, N - 1, K, K).contiguous()
    return z.argmax(2).byte(), u, p


def write(o, x):
    a.out.mkdir(parents=True, exist_ok=True)
    tmp = o.with_suffix(".part")
    tmp.write_text(json.dumps(x, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(o)


@torch.inference_mode()
def test(run):
    o = a.out / (run.name + "_test.json")
    if o.exists():
        print("已有", o.name, flush=True)
        return
    A, adapter, cfg, rows = setup(run)
    assert len(rows) == int(A["epochs"]) == max(rows), ("还没训完", len(rows), A["epochs"])
    cached = a.cache != "none" and (a.cache or A.get("resolved_cache")) is not None
    best, res, known = get(run / "status.json")["best"], {}, {}
    val = dataset(adapter, cfg, "val", "in", cached)
    for dom in ("in", "out"):
        ep = max(rows, key=lambda e: (rows[e]["val_" + dom]["miou"], -e))
        assert ep == int(best[dom]["epoch"]), ("选轮和 status.json 对不上", dom, ep, best[dom]["epoch"])
        t, f = time.time(), run / f"epoch{ep:03d}.pth"
        m = load(adapter, cfg, A, f)
        if ep not in known:
            buf, goal, acc = [], 0, T.RichSCDAccumulator(K)
            for b, _ in batches(val):
                z, u, p = scores(m, b)
                goal += count(z)
                acc.update(z.cpu().numpy(), b["gt"].numpy())
                buf.append((u.cpu(), p.cpu()))
            s = acc.compute()
            diff = {k: round(s[k] - rows[ep]["val_in"][k], 5) for k in ("miou", "scs", "strict_f1")}
            assert max(map(abs, diff.values())) < .02, ("同区验证成绩和训练时存的对不上", diff)
            c, real = cal(buf, goal)
            del buf
            assert abs(real - goal) < .005 * goal, (real, goal)
            known[ep] = dict(constant=float(c), goal=int(goal), real=int(real), val_in_minus_archived=diff)
        c = known[ep]["constant"]
        acc = {k: T.RichSCDAccumulator(K) for k in ("per_date", "map", "decoded")}
        ds, n = dataset(adapter, cfg, "test", dom, False), 0
        for b, ids in batches(ds):
            z, u, p = scores(m, b)
            y = b["gt"].numpy()
            for k, v in (("per_date", z), ("map", decode(u, p, 0.)), ("decoded", decode(u, p, c))):
                v = v if k == "per_date" else v.reshape(len(z), S, S, N).permute(0, 3, 1, 2)
                acc[k].update(v.cpu().numpy(), y, aoi_names=ids)
            n += len(z)
        r = {k: q.compute(include_per_aoi=True) for k, q in acc.items()}
        for x in r.values():
            assert (n, len(x["per_aoi"]), x["true_changes"]) == (BLOCKS[dom], *TEST[dom]), (n, len(x["per_aoi"]), x["true_changes"])
            x["per_aoi"] = {i: {k: g[k] for k in ("alarms", "true_changes", "exact_hits", "precision", "recall", "miou", "scs")} for i, g in x["per_aoi"].items()}
        res[dom] = dict(epoch=ep, weight_sha256=sha(f), calibration=known[ep], **r)
        show = lambda x: "/".join(f"{x[k]:.2f}" for k in ("miou", "precision", "recall", "change_f1", "bc", "sc", "scs", "strict_f1", "aba_exact_rec"))
        print(f"{run.name} test_{dom} 轮{ep} 常数 {c:.6f} 同区验证差 {known[ep]['val_in_minus_archived']}　列：mIoU/查准/查全/变化F1/BC/SC/SCS/严格F1/返回\n"
              f"  逐期     {show(r['per_date'])}\n  常数取0  {show(r['map'])}\n  校准解码 {show(r['decoded'])}　{time.time() - t:.0f} 秒", flush=True)
        del m, ds
        gc.collect()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    write(o, dict(run=run.name, seed=A["seed"], head=A["head"], script=sha(__file__), torch=str(torch.__version__), **res))
    print("写好", o.name, sha(o), flush=True)


def tally(v, y):
    """v、y：(块, 8, 128, 128)。每块的 [报警, 报对位置, 位置日期地类全对, 三期返回全对, 稳定处误报返回]、两个混淆矩阵、原始换类数、每块的固定数"""
    ok = (y >= 0) & (y < K)
    g = ok[:, 1:] & ok[:, :-1]
    tr = g & (y[:, 1:] != y[:, :-1])
    al = g & (v[:, 1:] != v[:, :-1])
    tp = tr & al
    ex = tp & (v[:, 1:] == y[:, 1:]) & (v[:, :-1] == y[:, :-1])
    k3 = ok[:, :-2] & ok[:, 1:-1] & ok[:, 2:]
    ret = k3 & (y[:, :-2] == y[:, 2:]) & (y[:, :-2] != y[:, 1:-1])
    good = v == y
    rx = ret & good[:, :-2] & good[:, 1:-1] & good[:, 2:]
    aaa = k3 & (y[:, :-2] == y[:, 1:-1]) & (y[:, 1:-1] == y[:, 2:])
    fr = aaa & (v[:, :-2] == v[:, 2:]) & (v[:, :-2] != v[:, 1:-1])
    s = lambda t: t.flatten(1).sum(1)
    cm = torch.bincount(y[ok] * K + v[ok], minlength=K * K)
    sc = torch.bincount(y[:, 1:][tr] * K + v[:, 1:][tr], minlength=K * K)
    return torch.stack([s(al), s(tp), s(ex), s(rx), s(fr)], 1), cm, sc, (v[:, 1:] != v[:, :-1]).sum(), torch.stack([s(tr), s(g & ~tr), s(ret), s(aaa)], 1)


@torch.inference_mode()
def curve_one(m, ds):
    names, n, new = sorted({str(x) for x in ds.sits_ids}), 1 + len(GRID), lambda *s: torch.zeros(*s, dtype=torch.long, device=a.device)
    cnt, fix, cm, sc, raw = new(n, len(names), 5), new(len(names), 4), new(n, K * K), new(n, K * K), new(n)
    for b, ids in batches(ds):
        y, r = b["gt"].to(a.device).long(), torch.tensor([names.index(i) for i in ids], device=a.device)
        z, u, p = scores(m, b)
        for j in range(n):
            v = (z if j == 0 else decode(u, p, GRID[j - 1]).reshape(len(z), S, S, N).permute(0, 3, 1, 2)).long()
            c, q, w, k, f = tally(v, y)
            cnt[j].index_add_(0, r, c)
            cm[j] += q
            sc[j] += w
            raw[j] += k
            if j == 0:
                fix.index_add_(0, r, f)
    return dict(regions=names, fixed=fix.tolist(), counts=cnt.tolist(), cm=cm.tolist(), sc=sc.tolist(), raw=raw.tolist())


def check(c, old):
    """逐期 argmax 的成绩必须和训练时当轮存下的一致"""
    s, f = torch.tensor(c["counts"][0]).sum(0).tolist(), torch.tensor(c["fixed"]).sum(0).tolist()
    cm = torch.tensor(c["cm"][0], dtype=torch.double).view(K, K)
    iou = 100 * cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp_min(1)
    new = dict(miou=float(iou.mean()), strict_f1=200 * s[2] / (s[0] + f[0]), change_f1=200 * s[1] / (s[0] + f[0]))
    d = {k: round(new[k] - old[k], 4) for k in new}
    assert max(map(abs, d.values())) < .05, d
    return d, new


def curve(run):
    A, adapter, cfg, rows = setup(run)
    o = a.out / (run.name + "_curve.json")
    R = get(o) if o.exists() else dict(run=run.name, seed=A["seed"], head=A["head"], script=sha(__file__), grid=GRID, columns=["alarms", "position_hits", "exact_hits", "return_hits", "false_returns"],
                                       fixed_columns=["true_changes", "stable", "returns", "stable_triples"], epochs={})
    assert R["grid"] == GRID and R["seed"] == A["seed"] and R["head"] == A["head"]
    cached = a.cache != "none" and (a.cache or A.get("resolved_cache")) is not None
    sets = {d: dataset(adapter, cfg, "val", d, cached) for d in ("in", "out")}
    for ep in a.epochs:
        f = run / f"epoch{ep:03d}.pth"
        if str(ep) in R["epochs"]:
            continue
        if not f.exists():
            print("权重不在，跳过", run.name, f.name, flush=True)
            continue
        t, m, e = time.time(), load(adapter, cfg, A, f), {}
        for d, ds in sets.items():
            e[d] = curve_one(m, ds)
            diff, new = check(e[d], rows[ep]["val_" + d])
            print(f"{run.name} 第{ep}轮 val_{d} 逐期 mIoU {new['miou']:.2f} 严格F1 {new['strict_f1']:.2f} 与训练时差 {diff}　{time.time() - t:.0f} 秒", flush=True)
        R["epochs"][str(ep)] = dict(weight_sha256=sha(f), **e)
        write(o, R)
        del m
        gc.collect()
        if a.device.startswith("cuda"):
            torch.cuda.empty_cache()
    if o.exists():
        print("写好", o.name, o.stat().st_size, "字节", sha(o), "轮次", sorted(map(int, R["epochs"])), flush=True)


for r in a.runs:
    (test if a.mode == "test" else curve)(r.resolve())
