"""Measure how the trained PSE correction changes H3 on the fixed development tiles."""

import argparse
import hashlib
import os
from pathlib import Path
import socket
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


READOUTS = ("as_trained", "no_write", "positive_only", "wrong_position")
DEV_TILES = (9, 14, 49, 54)
OFFICIAL_SHA256 = "09d014fdc04c89c280e16b75a022cbcb091f4b7afc1c3b9cfd9331aa1d256924"


def evidence_readouts(model, frames, dates):
    model.base(frames, dates, decode_chain=False)
    aux = model.base.last_aux["head"]
    unary, edges = aux["unary"], aux["psi"]
    event = model.base.backbone.aux["elog"]
    observed = (frames * model.std + model.mean).abs().amax(dim=2) > 1e-5
    offset = model.edge_residual(unary, edges, event, observed)
    height, width = event.shape[-2:]
    shifted_event = event.roll((height // 2, width // 2), dims=(-2, -1))
    shifted_offset = model.edge_residual(unary, edges, shifted_event, observed)
    changes = model.changed[None, None, :, :, None, None]

    def decode(delta):
        return model.base.head.crf_marginals(unary, edges + delta[:, :, None, None] * changes)

    logits = (decode(offset), model.base.head.crf_marginals(unary, edges),
              decode(offset.clamp_min(0)), decode(shifted_offset))
    return dict(zip(READOUTS, logits)), offset, shifted_offset


def exact_and_stable_alarms(prediction, truth):
    left, right = truth[:, :-1], truth[:, 1:]
    valid = (left >= 0) & (right >= 0) & (left < 6) & (right < 6)
    changes = valid & (left != right)
    matched = changes & (prediction[:, :-1] == left) & (prediction[:, 1:] == right)
    stable_alarm = valid & ~changes & (prediction[:, :-1] != prediction[:, 1:])
    return matched, stable_alarm


@torch.inference_mode()
def evaluate(model, loader, device, aoi_ids, full_set_size, accumulator, on_tick):
    accounts = {arm: accumulator(6) for arm in READOUTS}
    comparison = {arm: np.zeros(4, dtype=np.int64) for arm in READOUTS if arm != "no_write"}
    offsets = np.zeros(5, dtype=np.float64)
    label_digest = hashlib.sha256()
    seen = 0
    for batch in loader:
        frames = batch["data"].to(device)
        dates = batch["positions"].to(device)
        truth = batch["gt"].numpy()
        assert frames.shape[1:] == (8, 4, 128, 128)
        names = [str(aoi_ids[i]) for i in batch["idx"].tolist()]
        logits, offset, shifted = evidence_readouts(model, frames, dates)
        if seen == 0:
            native = model(frames, dates)
            torch.testing.assert_close(logits["as_trained"], native, rtol=0, atol=1e-6)
            assert torch.equal(logits["as_trained"].argmax(2), native.argmax(2))
        label_digest.update(truth.astype(np.uint8).tobytes())
        decoded = {arm: x.argmax(2).cpu().numpy() for arm, x in logits.items()}
        old_exact, old_false = exact_and_stable_alarms(decoded["no_write"], truth)
        for arm, pred in decoded.items():
            accounts[arm].update(pred, truth, aoi_names=names)
            if arm != "no_write":
                exact, false = exact_and_stable_alarms(pred, truth)
                comparison[arm] += [(exact & ~old_exact).sum(), (old_exact & ~exact).sum(),
                                    (false & ~old_false).sum(), (old_false & ~false).sum()]
        offsets += [offset.abs().sum().item(), (offset > 0).sum().item(),
                    (offset < 0).sum().item(), (offset - shifted).abs().sum().item(), offset.numel()]
        model.base.last_aux.clear()
        model.base._taps.clear()
        model.base.backbone.aux.clear()
        seen += len(names)
        if seen == len(names) or seen % 8 == 0 or seen == full_set_size:
            on_tick(seen)

    assert seen == full_set_size
    tables = {arm: a.compute(include_per_aoi=True) for arm, a in accounts.items()}
    assert len(set(row["true_changes"] for row in tables.values())) == 1
    fields = ("strict_recovered", "strict_lost", "stable_false_added", "stable_false_removed")
    pairs = {arm: dict(zip(fields, values.tolist())) for arm, values in comparison.items()}
    for arm, row in pairs.items():
        assert (tables[arm]["exact_hits"] - tables["no_write"]["exact_hits"]
                == row["strict_recovered"] - row["strict_lost"])
    return {
        "tiles": seen, "truth_sha256": label_digest.hexdigest(), "metrics": tables,
        "paired_against_no_write": pairs,
        "offset": dict(zip(("mean_abs", "positive_fraction", "negative_fraction", "mean_abs_shift_diff"),
                           (offsets[:4] / offsets[-1]).tolist())),
        "fuse_weights": model.fuse.weight.flatten().detach().cpu().tolist(),
    }


def prepare_runtime(runtime):
    sys.path.insert(0, str(runtime))
    import evaluate_roles as ref
    from interval_training import load_prior, verify_runtime
    from train_interval import resolve_paths, seed_everything

    release = verify_runtime()
    _, _, author, data, cache = resolve_paths("planet")
    os.environ.update(ST3D_REPO=str(author), ST3D_DATA=str(data.parent), ST3D_CACHE=str(cache))
    sys.path.insert(0, str(author))
    from interval_data_adapter import make_set
    from utils.wrapper import load_yaml

    cfg = load_yaml(author / "configs" / "dynamicearthnet.yaml")
    split = data / "split.json"
    cfg["dataset"].update(path=str(data), split_file=str(split))
    assert cfg["dataset"]["seq_len"] == 8
    assert cfg["dataset"]["sampling_mode"] == "average"
    torch.set_num_threads(2)
    seed_everything(42)
    return ref, release, split, cfg, load_prior(split), make_set


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "run", "official", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    opt = parser.parse_args()
    opt.runtime, opt.run, opt.official, opt.out = (
        x.resolve() for x in (opt.runtime, opt.run, opt.official, opt.out)
    )

    ref, release, split, cfg, prior_stats, make_set = prepare_runtime(opt.runtime)
    from run_arm import own_run
    from train_interval import RichSCDAccumulator, now_iso, save_json

    config_path = opt.run / "config_snt.json"
    run_config = ref.read_json(config_path)
    args = run_config["args"]
    assert args["interval_mode"] == "pse_residual" and args["seed"] == 42
    assert release == run_config["signature"]["source_snapshot"]
    assert ref.sha256(opt.official) == OFFICIAL_SHA256
    official = ref.read_json(opt.official)
    protocol = official["protocol"]
    assert protocol["mode"] == "pse_residual"
    assert protocol["config_sha256"] == ref.sha256(config_path)
    assert protocol["split_sha256"] == ref.sha256(split)
    plan = ref.selected_epochs(opt.run)
    assert plan == {int(epoch): roles for epoch, roles in protocol["epoch_roles"].items()}
    assert opt.out not in (opt.run, opt.official.parent)
    opt.out.mkdir(parents=True, exist_ok=True)
    completed = opt.out / "complete.json"
    output = opt.out / "validation_replay.json"
    dataset = make_set(cfg, "val", domain_shift=True, cache=False)
    assert len(dataset) == 640 and len(dataset.sits_ids) == 10
    indices = [64 * a + tile for a in range(10) for tile in DEV_TILES]
    loader = DataLoader(Subset(dataset, indices), batch_size=2, shuffle=False, num_workers=0)

    with own_run(opt.out):
        if completed.exists():
            assert ref.read_json(completed)["sha256"] == ref.sha256(output)
            return
        selected_out = next(e for e, tags in plan.items() if "val_out_miou" in tags)
        epochs = tuple(dict.fromkeys((30, selected_out, 120)))
        result = {"scope": "val_out", "indices": indices, "areas": list(map(str, dataset.sits_ids)),
                  "official_sha256": OFFICIAL_SHA256, "script_sha256": ref.sha256(Path(__file__)),
                  "split_sha256": ref.sha256(split), "host": socket.gethostname(),
                  "readouts": READOUTS, "epochs": {}}
        for epoch in epochs:
            file = opt.run / f"epoch{epoch:03d}.pth"
            digest = ref.sha256(file)
            assert digest == protocol["weight_sha256"][str(epoch)]
            cp = torch.load(file, map_location="cpu", weights_only=True)
            assert cp["epoch"] == epoch
            model = ref.make_model(cfg, args, *prior_stats)
            model.load_state_dict(cp["model"], strict=True)
            model = model.to(opt.device).eval()

            def tick(done):
                live = {"time": now_iso(), "epoch": epoch, "tiles": done, "total": len(indices),
                        "pid": os.getpid()}
                save_json(opt.out / "live.json", live)
                print(live, flush=True)

            stats = evaluate(model, loader, opt.device, dataset.sits_ids, len(indices),
                             RichSCDAccumulator, tick)
            stats["weight_sha256"] = digest
            result["epochs"][str(epoch)] = stats
            del model, cp
        assert len({x["truth_sha256"] for x in result["epochs"].values()}) == 1
        save_json(output, result)
        save_json(completed, {"status": "complete", "time": now_iso(), "sha256": ref.sha256(output)})
        print("complete", output, flush=True)


if __name__ == "__main__":
    main()
