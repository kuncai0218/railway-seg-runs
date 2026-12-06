"""Replay four causal readouts on a frozen DEN-Planet interval checkpoint."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


ABLS = ("off", "location", "direction", "full")


def load_eval(path):
    spec = importlib.util.spec_from_file_location("interval_evaluator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def replay(model, x, dates, *, verify=False):
    from interval_terms import location_factor, posterior

    observed = model.interval.observations(x)
    model.base(x, dates, decode_chain=False)
    head, original = model.base.head, model.base.last_aux["head"]
    u, psi = original["unary"], original["psi"]
    pair = model.interval(x, model.base._taps["s0"], model.base._taps["s2"], dates, observed)
    b, t, _, h, w = pair.shape
    k = model.base.num_classes
    lp = pair.float().log_softmax(dim=2).permute(0, 3, 4, 1, 2).reshape(-1, t, k, k)
    delta = .25 * (lp - model.interval.log_prior).clamp(-3, 3)
    mask = observed[:, :-1] & observed[:, 1:]
    reference = posterior(*head._crf_flat(u, psi))
    group = location_factor(reference, delta, model.changed)
    decode = lambda edge: head.crf_marginals(u, edge)
    ans = {"off": decode(psi)}
    for name, component in (("location", group), ("direction", delta - group), ("full", delta)):
        edge = component.reshape(b, h, w, t, k, k).permute(0, 3, 4, 5, 1, 2)
        ans[name] = decode(psi + edge * mask[:, :, None, None])
    if verify:
        torch.testing.assert_close(ans["full"], model(x, dates, observed), atol=2e-6, rtol=2e-5)
    return {key: value.argmax(2).cpu().numpy() for key, value in ans.items()}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runtime", type=Path, required=True)
    ap.add_argument("--evaluator", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    ap.add_argument("--preflight-epoch", type=int)
    opt = ap.parse_args()
    ref = load_eval(opt.evaluator)
    sys.path.insert(0, str(opt.runtime.resolve()))
    from interval_training import load_prior, verify_runtime
    from run_arm import own_run
    from train_interval import RichSCDAccumulator, now_iso, resolve_paths, save_json

    torch.set_num_threads(2)
    release = verify_runtime()
    config = ref.read_json(opt.run / "config_snt.json")
    args = config["args"]
    assert config["signature"]["source_snapshot"] == release
    assert (args["dataset"], args["interval_mode"], args["seed"], args["scpc"]) == ("planet", "full", 42, 0)
    if opt.preflight_epoch is not None:
        assert opt.device == "cpu"
        plan = [opt.preflight_epoch]
    else:
        state = ref.read_json(opt.run / "status.json")
        assert state["phase"] == "complete" and state["epoch"] == 120
        plan = sorted({30, state["best"]["out"]["epoch"], 120})
    _, _, author, data, cache = resolve_paths("planet")
    os.environ.update(ST3D_REPO=str(author), ST3D_DATA=str(data.parent), ST3D_CACHE=str(cache))
    sys.path.insert(0, str(author))
    from interval_data_adapter import make_set
    from utils.wrapper import load_yaml

    cfg = load_yaml(author / "configs" / "dynamicearthnet.yaml")
    cfg["dataset"].update(path=str(data), split_file=str(data / "split.json"))
    prior, mean, std = load_prior(data / "split.json")
    ds = make_set(cfg, "val", domain_shift=True)
    assert len(ds) == 640 and len(ds.sits_ids) == 10
    offsets = (9, 14, 49, 54)
    indices = [a * 64 + i for a in range(10) for i in offsets]
    if opt.preflight_epoch is not None:
        indices = indices[:1]
    batches = DataLoader(Subset(ds, indices), batch_size=2, num_workers=0)
    opt.out.mkdir(parents=True, exist_ok=True)
    with own_run(opt.out):
        result = {"mode": "full", "epochs": plan, "split": "val_out", "device": opt.device,
                  "aoi_names": list(ds.sits_ids), "tile_indices": indices, "splits_sha256": ref.sha256(data / "split.json"),
                  "script_sha256": ref.sha256(Path(__file__)), "results": {}}
        for epoch in plan:
            path = opt.run / f"epoch{epoch:03d}.pth"
            sample = torch.load(path, map_location="cpu", weights_only=True)
            assert sample["epoch"] == epoch
            model = ref.make_model(cfg, args, prior, mean, std)
            model.load_state_dict(sample["model"], strict=True)
            model.to(opt.device).eval()
            records = {arm: RichSCDAccumulator(6) for arm in ABLS}
            hists = {arm: np.zeros((36, 36), dtype=np.int64) for arm in ABLS}
            done = 0
            for batch in batches:
                data_tensor, dates = (batch[key].to(opt.device) for key in ("data", "positions"))
                label = batch["gt"].numpy()
                aois = [str(ds.sits_ids[i]) for i in batch["idx"].tolist()]
                for key, pred in replay(model, data_tensor, dates, verify=done == 0).items():
                    records[key].update(pred, label, aoi_names=aois)
                    hists[key] += ref.pair_histogram(label, pred).sum(axis=0)
                done += len(aois)
                if done == len(indices) or done % 10 == 0:
                    save_json(opt.out / "live.json", {"time": now_iso(), "epoch": epoch, "tiles": done,
                                                     "total": len(indices), "pid": os.getpid()})
                    print(f"[replay] epoch={epoch} tiles={done}/{len(indices)} pid={os.getpid()}", flush=True)
            result["results"][str(epoch)] = {"weight_sha256": ref.sha256(path), "arms": {
                key: {"metrics": records[key].compute(include_per_aoi=True), "directions": ref.direction_metrics(hists[key])}
                for key in ABLS}}
            save_json(opt.out / "replay.json", result)
        save_json(opt.out / "complete.json", {"status": "complete", "at": now_iso(), "tiles": len(indices),
                                            "epochs": plan, "sha256": ref.sha256(opt.out / "replay.json")})


if __name__ == "__main__":
    main()
