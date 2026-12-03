"""Evaluate saved seed-42 DEN-Planet weights at fixed rounds on the author test splits."""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


MILESTONES = (30, 60, 90, 120)
COUNTS = {"test_in": 110, "test_out": 640}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choices(run, epochs, include_selected):
    history = [e for e in read(run / "epochs.json") if e["epoch"] <= 120]
    selected = {}
    points = {ep: set(COUNTS) for ep in epochs}
    if include_selected:
        if len(history) != 120:
            raise ValueError(f"Need 120 logged epochs to select final validation weights for {run.name}.")
        for split in COUNTS:
            val = split.replace("test", "val")
            selected[split] = max(history, key=lambda row: row[val]["miou"])["epoch"]
            points.setdefault(selected[split], set()).add(split)
    for epoch in points:
        if not (run / f"epoch{epoch:03d}.pth").is_file():
            raise FileNotFoundError(run / f"epoch{epoch:03d}.pth")
    return points, selected


def make_model(run, cfg):
    from train_evidence import gn_to_bn
    from evidence_model import EvidenceSNT
    from frozen_snt_base import SNTNet
    from pse_net import make_pse
    from utils.wrapper import load_model

    config = run / "config_snt.json"
    if not config.is_file():
        config = run / "protocol.json"
        protocol = read(config)
        original = protocol["configuration"]
        if original["run"]["seed"] != 42 or original["model"]["num_channels"] != 4:
            raise ValueError("Original control must use seed 42 and four Planet bands.")
        original["computer"]["accelerator"] = cfg["computer"]["accelerator"]
        return load_model(original), config, True
    args = read(config)["args"]
    if (args["dataset"] != "planet" or args["seed"] != 42 or args["scpc"] or args["causal"]
            or args["head"] != "h3" or args["lr_tmax"] != 250):
        raise ValueError("The checkpoint is outside the agreed Planet protocol: " + str(run))
    backbone = make_pse(cfg, args["backbone_opts"])
    if args["backbone_norm"] == "bn":
        gn_to_bn(backbone)
    options = dict(backbone=backbone, in_channels=int(cfg["model"]["num_channels"]),
                   num_classes=int(cfg["dataset"]["num_classes"]), head_mode=args["head"],
                   use_scpc=False, use_rad_aug=bool(args["rad_aug"]), freeze_backbone=False,
                   causal=False, ignore_index=int(cfg["dataset"]["ignore_index"]), drop=args["drop"])
    model = EvidenceSNT(arm=args["arm"], **options) if "arm" in args else SNTNet(**options)
    return model, config, False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--code-dir", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--epochs", type=int, nargs="+", default=MILESTONES)
    p.add_argument("--include-selected", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    sys.path.insert(0, str(args.code_dir.resolve()))
    from train_evidence import RichSCDAccumulator, resolve_paths, save_json, seed_everything

    t34, prior, author, data, cache = resolve_paths("planet")
    os.environ.update(ST3D_REPO=str(author), ST3D_DATA=str(data.parent), ST3D_CACHE=str(cache))
    for path in (t34, prior, author):
        sys.path.insert(0, str(path))
    from data.datamodule import ImageDataModule
    from st3d_repro import make_set
    from utils.wrapper import load_yaml

    torch.set_num_threads(2)
    seed_everything(42)
    yaml = author / "configs/dynamicearthnet.yaml"
    cfg = load_yaml(yaml)
    split = data / "split.json"
    split_ids = read(split)
    cfg["dataset"].update(path=str(data), split_file=str(split))
    cfg["computer"]["accelerator"] = args.device
    cfg["run"]["seed"] = 42
    provenance = {"script_sha256": sha(Path(__file__)), "split_sha256": sha(split),
                  "author_yaml_sha256": sha(yaml), "torch": str(torch.__version__),
                  "device": args.device, "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None,
                  "source": "Author raw-image test loader, batch size 1, single-tile inference, seed 42."}
    jobs = defaultdict(list)
    for run in args.run:
        run = run.resolve()
        points, selected = choices(run, args.epochs, args.include_selected)
        for ep, domains in points.items():
            jobs[ep].append((run, domains, selected))
    for epoch, reports in sorted(jobs.items()):
        tasks = []
        for run, domains, selected in reports:
            target = args.out / run.name / f"test_ep{epoch:03d}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = run / f"epoch{epoch:03d}.pth"
            checkpoint_hash = sha(checkpoint)
            doc = read(target) if target.is_file() else {
                "run": str(run), "epoch": epoch, "weight_sha256": checkpoint_hash,
                "selection_by_val_miou": selected, "protocol": provenance, "results": {}}
            if doc["weight_sha256"] != checkpoint_hash or doc["protocol"]["split_sha256"] != provenance["split_sha256"]:
                raise ValueError("Saved evaluation provenance differs from " + str(checkpoint))
            missing = domains - doc["results"].keys()
            if not missing:
                if selected != doc["selection_by_val_miou"] and selected:
                    doc["selection_by_val_miou"] = selected
                    save_json(target, doc)
                continue
            model, config, original = make_model(run, cfg)
            config_hash = sha(config)
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["epoch"] != epoch or (original and state["protocol_sha256"] != config_hash):
                raise ValueError("Wrong checkpoint epoch or original training protocol: " + str(checkpoint))
            model.load_state_dict(state["model"], strict=True)
            doc["config_sha256"] = config_hash
            if selected:
                doc["selection_by_val_miou"] = selected
            tasks.append((run, missing, model.to(args.device).eval(), doc, target))
        if not tasks:
            continue
        for name, count in COUNTS.items():
            active = [(task, RichSCDAccumulator(6)) for task in tasks if name in task[1]]
            if not active:
                continue
            print(f"[{epoch:03d}] {name} start ({len(active)} weights)", flush=True)
            ds = make_set(cfg, "test", domain_shift=name == "test_out", cache=False)
            expected_areas = sorted(split_ids["test" if name == "test_out" else "train"])
            if ds.split != "test" or sorted(ds.sits_ids) != expected_areas or len(ds) != count:
                raise ValueError("Incorrect official cohort: " + name)
            decode = lru_cache(maxsize=1)(ds.load_data)
            ds.load_data = lambda i, tile, months, path, _decode=decode: _decode(i, tile, tuple(months), path)
            dm = ImageDataModule(ds, ds, ds, 2, 0)
            dm.setup("test")
            with torch.inference_mode():
                for index, batch in enumerate(dm.get_test_loader(), start=1):
                    x, pos = batch["data"].to(args.device), batch["positions"].to(args.device)
                    gt = batch["gt"].numpy()
                    areas = [str(ds.sits_ids[int(i)]) for i in batch["idx"]] if name == "test_out" else None
                    for (_, _, model, _, _), acc in active:
                        prediction = model(x, pos).argmax(2).cpu().numpy().astype(np.uint8)
                        acc.update(prediction, gt, aoi_names=areas)
                    if index % 80 == 0:
                        print(f"[{epoch:03d}] {name} {index}/{count}", flush=True)
            decode.cache_clear()
            if index != count:
                raise ValueError("Test loader did not finish the declared number of blocks.")
            for (run, _, _, doc, target), acc in active:
                metrics = acc.compute(include_per_aoi=name == "test_out")
                doc["results"][name] = {"tiles": count, "metrics": metrics, "script_sha256": provenance["script_sha256"],
                                        "finished": datetime.now().astimezone().isoformat(timespec="seconds")}
                save_json(target, doc)
                print(f"[{epoch:03d}] {name} {run.name} " +
                      " ".join(f"{k}={metrics[k]:.4f}" for k in ("miou", "scs", "strict_f1")), flush=True)
        del tasks, active, model
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
