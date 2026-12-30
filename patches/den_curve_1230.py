# -*- coding: utf-8 -*-
"""和 val_curve_1229.py 只差两处：核对打过补丁的 normalcy_crf.py，多认三个模式名。只推理，只用验证集：把已训好的 DEN 八期作业在若干轮次上各算一条“报警数—命中数”的计数曲线。不训练，不读测试集。

用法（环境变量、Python 环境与 abl_decode_1229.py 相同）：
  python -B -u -X utf8 den_curve_1230.py --code <den_module_1230 目录> --decode <den8_decoding_1216 解压目录>/decode.py --out <新目录> <作业目录> [<作业目录> ...]

每个作业默认取第 10、20、…、120 轮，权重不在的轮次跳过并打印。逐期 argmax 的成绩会和作业目录 epochs.json 里当轮的验证成绩对照，差超过 0.05 就停。
解码函数直接从你机器上那份 decode.py 里取，本文件不重写。每个作业写一个 <out>/<作业名>.json，每算完一轮就存一次，中断后重跑会接着算。
"""
import argparse, ast, gc, hashlib, json, os, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--code", type=Path, required=True)
ap.add_argument("--decode", type=Path, required=True)
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--device", default="cuda")
ap.add_argument("--epochs", type=int, nargs="+", default=list(range(10, 121, 10)))
ap.add_argument("--runs", type=Path, nargs="+", required=True)
a = ap.parse_args()
sys.path.insert(0, str(a.code.resolve()))
import torch
import train_snt as T  # noqa: E402

K, N, S = 6, 8, 128
GRID = [-2., -1.5, -1.25, -1., -.9, -.8, -.7, -.6, -.5, -.4, -.3, -.2, -.1, 0., .15, .3, .5, .75, 1.]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
get = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
assert sha(a.decode) == "ea77ea9bf1dd1ad037d443c676c3c03895795eb8784ae30f08b7431c8e5ae645", "decode.py 不是 den8_decoding_1216 里的那一份"
assert sha(a.code / "normalcy_crf.py") == "9f36747f99610e7a3b4a56d27efbeab6eb0bf2d34e9d48e7c59289e1cadc0272", "要用打过 1230 补丁的 den_module_1230 里的 normalcy_crf.py"
keep = [n for n in ast.parse(a.decode.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name == "decode"]
assert len(keep) == 1
F = {"torch": torch, "K": K, "T": N, "dev": a.device}
exec(compile(ast.Module(body=keep, type_ignores=[]), str(a.decode), "exec"), F)
decode = F["decode"]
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


def tiles(cfg, shift, memo={}):
    """验证集的加载器（同区 110 块，跨区 640 块），各轮次共用同一个"""
    if shift not in memo:
        import st3d_repro as R
        from data.datamodule import ImageDataModule
        ds = R.make_set(cfg, "val", domain_shift=shift)
        dm = ImageDataModule(ds, ds, ds, int(cfg["dataset"]["global_batch_size"]), 0)
        dm.setup("test")
        ids, L = [], dm.get_test_loader()
        names = sorted({str(x) for x in ds.sits_ids})
        n = len(ds)
        assert n == (640 if shift else 110), n
        memo[shift] = (L, names, ds)
    return memo[shift]


def tally(v, y):
    """v、y：(块, 8, 128, 128)。返回每块的 [报警, 报对位置, 位置日期地类全对, 三期返回全对, 稳定处误报返回]，以及混淆矩阵"""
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
    raw = (v[:, 1:] != v[:, :-1]).sum()
    return torch.stack([s(al), s(tp), s(ex), s(rx), s(fr)], 1), cm, sc, raw, torch.stack([s(tr), s(g & ~tr), s(ret), s(aaa)], 1)


@torch.inference_mode()
def curve(m, cfg, shift):
    L, names, ds = tiles(cfg, shift)
    n = 1 + len(GRID)
    cnt = torch.zeros(n, len(names), 5, dtype=torch.long, device=a.device)
    fix = torch.zeros(len(names), 4, dtype=torch.long, device=a.device)
    cm, sc = torch.zeros(n, K * K, dtype=torch.long, device=a.device), torch.zeros(n, K * K, dtype=torch.long, device=a.device)
    raw = torch.zeros(n, dtype=torch.long, device=a.device)
    for b in L:
        x, y = b["data"].to(a.device), b["gt"].to(a.device).long()
        r = torch.tensor([names.index(str(ds.sits_ids[int(i)])) for i in b["idx"]], device=a.device)
        z = m(x, b["positions"].to(a.device)).argmax(2)
        h = m.last_aux["head"]
        u = h["unary"].permute(0, 3, 4, 1, 2).reshape(-1, N, K).contiguous()
        p = h["psi"].permute(0, 4, 5, 1, 2, 3).reshape(-1, N - 1, K, K).contiguous()
        for j in range(n):
            v = z if j == 0 else decode(u, p, GRID[j - 1]).reshape(len(z), S, S, N).permute(0, 3, 1, 2).long()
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
    s = torch.tensor(c["counts"][0]).sum(0).tolist()
    f = torch.tensor(c["fixed"]).sum(0).tolist()
    cm = torch.tensor(c["cm"][0], dtype=torch.double).view(K, K)
    iou = 100 * cm.diag() / (cm.sum(0) + cm.sum(1) - cm.diag()).clamp_min(1)
    new = dict(miou=float(iou.mean()), strict_f1=200 * s[2] / (s[0] + f[0]), change_f1=200 * s[1] / (s[0] + f[0]))
    d = {k: round(new[k] - old[k], 4) for k in new}
    assert max(map(abs, d.values())) < .05, d
    return d, new


def one(run):
    A = get(run / "config_snt.json")["args"]
    assert A["dataset"] == "planet" and A["head"] in ("h0", "h0_nos0", "hdir", "hdir_nos0", "hstay_nos0", "h2", "h3", "h3_nos0") and not A["scpc"] and A["backbone_norm"] == "gn", A
    o = a.out / (run.name + ".json")
    R = get(o) if o.exists() else dict(run=run.name, seed=A["seed"], head=A["head"], script=sha(__file__), grid=GRID, columns=["alarms", "position_hits", "exact_hits", "return_hits", "false_returns"],
                                       fixed_columns=["true_changes", "stable", "returns", "stable_triples"], epochs={})
    assert R["grid"] == GRID and R["seed"] == A["seed"] and R["head"] == A["head"]
    old, cfg = {int(r["epoch"]): r for r in get(run / "epochs.json")}, setup(A)
    for ep in a.epochs:
        f = run / f"epoch{ep:03d}.pth"
        if str(ep) in R["epochs"]:
            continue
        if not f.exists():
            print("权重不在了，跳过", run.name, f.name, flush=True)
            continue
        t, m, e = time.time(), load(cfg, A, f), {}
        for dom in ("in", "out"):
            e[dom] = curve(m, cfg, dom == "out")
            d, new = check(e[dom], old[ep]["val_" + dom])
            print(f"{run.name} 第{ep}轮 val_{dom} 逐期 mIoU {new['miou']:.2f} 严格F1 {new['strict_f1']:.2f} 与训练时差 {d}  {time.time() - t:.0f} 秒", flush=True)
        R["epochs"][str(ep)] = dict(weight_sha256=sha(f), **e)
        a.out.mkdir(parents=True, exist_ok=True)
        tmp = o.with_suffix(".part")
        tmp.write_text(json.dumps(R, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(o)
        del m
        gc.collect()
        torch.cuda.empty_cache()
    if o.exists():
        print("写好", o.name, o.stat().st_size, "字节", sha(o), "轮次", sorted(map(int, R["epochs"])), flush=True)


for r in a.runs:
    one(r.resolve())
