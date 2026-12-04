"""Export fixed test coordinates for comparisons of trained DEN-Planet models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from eval_spatial_correspondence import checkpoint, load_run
from train_spatial_correspondence import build_model, dataset_loader, digest, runtime
from validation_budget import pair_readout


def flat(tensor):
    return tensor.permute(0, 2, 3, 1).reshape(-1, tensor.shape[1]).cpu().numpy()


@torch.inference_mode()
def export(folder, split, selector, device_name, output):
    run = load_run(folder)
    if run["smoke"]:
        raise ValueError("Formal training required")
    epoch, path = checkpoint(run, selector, split.split("_")[1])
    cfg, device, sources = runtime(device_name, run["seed"])
    file = output / (run["arm"] + "_" + split + "_" + selector + ".npz")
    reader = Path(__file__).read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    meta = dict(arm=run["arm"], seed=run["seed"], split=split, epoch=epoch,
                selector=selector, checkpoint_sha256=digest(path),
                aois_sha256=sources["aois_sha256"],
                reader_sha256=hashlib.sha256(reader.encode()).hexdigest())
    quota = {"test_out": 640, "test_in": 110}[split]
    if file.exists():
        with np.load(file, allow_pickle=False) as archive:
            saved = json.loads(archive["meta"].item())
            if all(saved.get(k) == v for k, v in meta.items()) and archive["truth"].shape == (quota*64,8):
                print("Verified existing", file, flush=True)
                return
        raise ValueError("Unexpected archive " + str(file))
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["epoch"] != epoch or (run["signature"] and ck["protocol_sha256"] != run["signature"]):
        raise ValueError("Unexpected checkpoint")
    model = build_model(cfg, run["arm"]).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    ds, loader = dataset_loader(cfg, split)
    if len(ds) != quota:
        raise ValueError((split, len(ds), quota))
    fields = {k: [] for k in ("truth", "pred", "local", "context", "score", "pair")}
    areas, seen, grid = [], 0, hashlib.sha256()
    for batch in loader:
        x, pos = batch["data"].to(device), batch["positions"].to(device)
        result = model(x, pos)
        aux, head = model.last_aux, model.last_aux["head"]
        for key, logits in (("pred", result), ("local",head["u_loc"]), ("context",aux["u_ctx"])):
            fields[key].append(flat(logits[..., 8::16, 8::16].argmax(2)).astype(np.uint8))
        y = batch["gt"][..., 8::16, 8::16]
        fields["truth"].append(flat(y).astype(np.int8))
        t = x.shape[1]
        u = head["unary"][...,8::16,8::16].permute(0,3,4,1,2).reshape(-1,t,6)
        e = head["psi"][...,8::16,8::16].permute(0,4,5,1,2,3).reshape(-1,t-1,6,6)
        confidence, direction = pair_readout(u,e)
        fields["score"].append(confidence.cpu().numpy())
        fields["pair"].append(direction.cpu().numpy().astype(np.uint8))
        for i, index in enumerate(batch["idx"]):
            site = str(ds.sits_ids[int(index)])
            areas.extend([site] * (y.shape[-2]*y.shape[-1]))
            grid.update(site.encode())
            grid.update(batch["positions"][i].contiguous().numpy().tobytes())
            grid.update(batch["data"][i,:,:,8::16,8::16].contiguous().numpy().tobytes())
        seen += len(batch["idx"])
        model.last_aux.clear()
        model._taps.clear()
        model.backbone.aux.clear()
    if seen != quota or len(areas) != quota*64:
        raise ValueError((seen, len(areas)))
    meta.update(grid_sha256=grid.hexdigest(), tiles=seen)
    temporary = file.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, meta=json.dumps(meta), areas=np.array(areas),
                            **{k:np.concatenate(v) for k,v in fields.items()})
    temporary.replace(file)
    print("Wrote", file, file.stat().st_size, meta["grid_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--splits", nargs="+", choices=("test_out","test_in"), default=("test_out","test_in"))
    parser.add_argument("--at", nargs="+", choices=("best","final"), default=("best","final"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for part in args.splits:
        for choice in args.at:
            export(args.run, part, choice, args.device, args.out_dir)
