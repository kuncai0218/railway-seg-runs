"""Evaluate the frozen eight-date DEN-Planet interval model at preselected weights."""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader


FIXED_EPOCHS = (30, 60, 90, 120)
EXPECTED_TILES = {"test_in": 110, "test_out": 640}
K = 6
T = 8
CHANGE = (np.arange(K * K) // K) != (np.arange(K * K) % K)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_histogram(y, pred):
    valid = (y >= 0) & (y < K)
    good = valid[:, :-1] & valid[:, 1:]
    gt = y[:, :-1].astype(np.int32) * K + y[:, 1:]
    pd = pred[:, :-1].astype(np.int32) * K + pred[:, 1:]
    period = np.arange(T - 1, dtype=np.int32)[None, :, None, None]
    width = K ** 2
    packed = ((period * width + gt) * width + pd)[good]
    return np.bincount(packed, minlength=(T - 1) * width ** 2).reshape(T - 1, width, width)


def pair_metrics(counts):
    changed = counts[CHANGE]
    true = int(changed.sum())
    stable = int(counts[~CHANGE].sum())
    alarm = int(counts[:, CHANGE].sum())
    found = int(changed[:, CHANGE].sum())
    exact = int(counts.diagonal()[CHANGE].sum())
    fp = alarm - found
    assert stable >= fp >= 0 and 0 <= exact <= found <= true
    return {
        "true_changes": true, "stable": stable, "alarms": alarm,
        "change_hits": found, "exact_hits": exact, "stable_false_alarms": fp,
        "missed": true - found, "wrong_class_pair_when_found": found - exact,
        "precision": 100 * found / max(1, alarm),
        "recall": 100 * found / max(1, true),
        "strict_recall": 100 * exact / max(1, true),
        "stable_fpr": 100 * fp / max(1, stable),
        "strict_f1": 200 * exact / max(1, true + alarm),
    }


def direction_metrics(counts):
    out = {}
    for k in np.flatnonzero(CHANGE):
        row = counts[k]
        out[f"{k // K}->{k % K}"] = {
            "truth": int(row.sum()),
            "detected": int(row[CHANGE].sum()),
            "exact": int(row[k]),
            "false_alarm_on_stable": int(counts[~CHANGE, k].sum()),
        }
    return out


def selected_epochs(run):
    status = read_json(run / "status.json")
    history = read_json(run / "epochs.json")
    if status["phase"] != "complete" or status["epoch"] != 120 or len(history) != 120:
        raise ValueError(f"Complete 120-epoch training record required: {run}")
    if [row["epoch"] for row in history] != list(range(1, 121)):
        raise ValueError("Training history has missing or duplicated epochs")
    plan = {epoch: ["fixed"] for epoch in FIXED_EPOCHS}
    for domain in ("in", "out"):
        epoch = max(history, key=lambda row: row[f"val_{domain}"]["miou"])["epoch"]
        recorded = status["best"][domain]
        if epoch != recorded["epoch"]:
            raise ValueError(f"Selection/history mismatch for {domain}: {epoch} vs {recorded}")
        plan.setdefault(epoch, []).append(f"val_{domain}_miou")
    return dict(sorted(plan.items()))


def make_model(cfg, args, prior, mean, std):
    from interval_backbone import make_pse
    from interval_base import SNTNet
    from interval_location import IntervalLocationNet

    base = SNTNet(make_pse(cfg, args["backbone_opts"]), 4, K, head_mode="h3",
                  use_scpc=False, use_rad_aug=bool(args["rad_aug"]),
                  causal=False, drop=args["drop"])
    return IntervalLocationNet(base, prior, mean, std, mode=args["interval_mode"])


@torch.inference_mode()
def evaluate_domain(models, dataset, device, batch_size, domain, out):
    from train_interval import RichSCDAccumulator, now_iso, save_json

    decode_tile = lru_cache(maxsize=1)(dataset.load_data)
    dataset.load_data = lambda i, tile, months, path: decode_tile(i, tile, tuple(months), path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    accounts = {epoch: RichSCDAccumulator(K) for epoch in models}
    hist = {epoch: np.zeros((T - 1, K * K, K * K), dtype=np.int64) for epoch in models}
    grid = {epoch: np.zeros_like(h) for epoch, h in hist.items()}
    seen = 0
    stamp = time.monotonic()
    grid_labels = hashlib.sha256()
    for batch in loader:
        x = batch["data"].to(device)
        dates = batch["positions"].to(device)
        target = batch["gt"].numpy()
        assert x.shape[1:] == (T, 4, 128, 128)
        aois = [str(dataset.sits_ids[i]) for i in batch["idx"].tolist()]
        sparse = target[..., 8::16, 8::16]
        grid_labels.update(sparse.transpose(0, 2, 3, 1).astype(np.uint8).tobytes())
        for epoch, model in models.items():
            pred = model(x, dates).argmax(2).cpu().numpy().astype(np.uint8)
            accounts[epoch].update(pred, target, aoi_names=aois)
            hist[epoch] += pair_histogram(target, pred)
            grid[epoch] += pair_histogram(sparse, pred[..., 8::16, 8::16])
            model.base.last_aux.clear()
            model.base._taps.clear()
            model.base.backbone.aux.clear()
            model.pair_logits = None
            model.valid_pairs = None
        seen += len(aois)
        if seen == len(aois) or seen % 40 == 0 or seen == len(dataset):
            live = {"time": now_iso(), "split": domain, "tiles_done": seen,
                    "tiles_total": len(dataset), "epochs": list(models), "pid": os.getpid()}
            save_json(out / "live.json", live)
            print(f"{domain} {seen}/{len(dataset)} tiles, {len(models)} checkpoints "
                  f"elapsed={time.monotonic() - stamp:.1f}s", flush=True)
    decode_tile.cache_clear()
    results = {}
    for epoch, account in accounts.items():
        total = hist[epoch].sum(axis=0)
        np.testing.assert_array_equal(total, account.joint.reshape(K * K, K * K))
        results[str(epoch)] = {
            "metrics": account.compute(include_per_aoi=True),
            "counts": pair_metrics(total),
            "intervals": [pair_metrics(row) for row in hist[epoch]],
            "directions": direction_metrics(total),
            "intervals_grid_8x8": [pair_metrics(row) for row in grid[epoch]],
        }
    return {"regions": list(dataset.sits_ids), "tiles": seen, "grid_label_sha256": grid_labels.hexdigest(),
            "epoch_results": results, "seconds": time.monotonic() - stamp}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", choices=("cuda:0", "cpu"))
    parser.add_argument("--batch-size", default=2, type=int, choices=(1, 2, 4))
    opt = parser.parse_args()
    opt.runtime, opt.run, opt.out = (x.resolve() for x in (opt.runtime, opt.run, opt.out))
    sys.path.insert(0, str(opt.runtime))

    from interval_training import load_prior, verify_runtime
    from run_arm import own_run
    from train_interval import now_iso, resolve_paths, save_json, seed_everything

    released = verify_runtime()
    cfg_file = opt.run / "config_snt.json"
    run_cfg = read_json(cfg_file)
    args = run_cfg["args"]
    expected = {"dataset": "planet", "seed": 42, "scpc": 0, "head": "h3", "causal": 0,
                "epochs": 120, "lr_tmax": 250, "backbone_opts": "event=0,gate=0",
                "backbone_norm": "gn", "select_metric": "miou", "eval_aoi_bank": 0}
    if any(args.get(k) != v for k, v in expected.items()):
        raise ValueError("Checkpoint configuration differs from the agreed Planet protocol")
    if run_cfg["signature"]["source_snapshot"] != released:
        raise ValueError("Runtime payload hashes differ from the training record")
    plan = selected_epochs(opt.run)
    paths = {epoch: opt.run / f"epoch{epoch:03d}.pth" for epoch in plan}
    if any(not p.is_file() for p in paths.values()):
        raise FileNotFoundError([str(p) for p in paths.values() if not p.is_file()])

    _, _, author, data, cache = resolve_paths("planet")
    os.environ.update(ST3D_REPO=str(author), ST3D_DATA=str(data.parent), ST3D_CACHE=str(cache))
    sys.path.insert(0, str(author))
    from interval_data_adapter import make_set
    from utils.wrapper import load_yaml

    cfg = load_yaml(author / "configs" / "dynamicearthnet.yaml")
    cfg["dataset"].update(path=str(data), split_file=str(data / "split.json"))
    assert cfg["dataset"]["seq_len"] == T and cfg["dataset"]["sampling_mode"] == "average"
    prior, mean, std = load_prior(data / "split.json")
    torch.set_num_threads(2)
    seed_everything(args["seed"])

    opt.out.mkdir(parents=True, exist_ok=True)
    with own_run(opt.out):
        protocol = {"epoch_roles": plan, "mode": args["interval_mode"], "config_sha256": sha256(cfg_file),
                    "script_sha256": sha256(Path(__file__)), "split_sha256": sha256(data / "split.json"),
                    "weight_sha256": {e: sha256(p) for e, p in paths.items()},
                    "batch_size": opt.batch_size, "torch": torch.__version__, "host": socket.gethostname(),
                    "device": opt.device, "started": now_iso()}
        result = {"protocol": protocol, "splits": {}}
        output = opt.out / "official_multi.json"
        if output.exists():
            saved = read_json(output)
            if {k: v for k, v in saved["protocol"].items() if k != "started"} != {
                k: v for k, v in json.loads(json.dumps(protocol)).items() if k != "started"
            }:
                raise ValueError("Existing assessment is bound to another run or protocol")
            result = saved
        save_json(output, result)

        models = {}
        for epoch, path in paths.items():
            cp = torch.load(path, map_location="cpu", weights_only=True)
            if cp["epoch"] != epoch:
                raise ValueError(f"Wrong epoch recorded inside {path}")
            model = make_model(cfg, args, prior, mean, std)
            model.load_state_dict(cp["model"], strict=True)
            models[epoch] = model.to(opt.device).eval()

        for domain, count in EXPECTED_TILES.items():
            if domain in result["splits"]:
                continue
            dataset = make_set(cfg, "test", domain_shift=domain == "test_out", cache=False)
            if len(dataset) != count:
                raise ValueError(f"{domain}: expected {count} official tiles, got {len(dataset)}")
            result["splits"][domain] = evaluate_domain(models, dataset, opt.device, opt.batch_size, domain, opt.out)
            save_json(output, result)
            del dataset
        save_json(opt.out / "complete.json",
                  {"status": "complete", "time": now_iso(), "result_sha256": sha256(output),
                   "epochs": list(models), "tiles": EXPECTED_TILES})
        print(f"[COMPLETE] {output}", flush=True)


if __name__ == "__main__":
    main()
