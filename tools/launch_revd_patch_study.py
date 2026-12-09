"""Fork a 100-epoch, four-GPU REVD experiment from the completed run's best weights."""

import argparse
import os
from datetime import datetime
from pathlib import Path
import sys

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/data1/jzy/experiments/LocalST2CA_Conv3d5_AllScales") / (
    "Seed42_LocalST2CA_EncoderRestormerChannelSA_REVD_6bin_Conv3d5_AllScales_"
    "4GPU_ResumeTo600ep_Server2_20261202_123602"
)
# Training crop and per-GPU batch size, respectively.
PLANS = {"large-patch": (320, 1), "large-batch": (192, 2), "control": (256, 1)}


def prepare(base, plan):
    cfg = yaml.safe_load((base / "train_config.yml").read_text(encoding="utf-8"))
    final_epoch = torch.load(base / "latest.pth", map_location="cpu", weights_only=False)["epoch"]
    if final_epoch != 600 or cfg["train"]["num_epochs"] != 600:
        raise ValueError(f"Expected a completed 600-epoch run; latest epoch is {final_epoch}")
    source = base / "best.pth"
    state = torch.load(source, map_location="cpu", weights_only=False)
    start = state["epoch"]
    if not 0 < start <= final_epoch or not state.get("optimizer_state_dict"):
        raise ValueError("Expected a training checkpoint with an epoch and AdamW state")

    patch, per_gpu = PLANS[plan]
    name = f"REVD_LocalST2CA_Conv3d5_FromBestEp{start}_Patch{patch}_Batch{4*per_gpu}_Plus100"
    dest = base.parent / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    dest.mkdir(exist_ok=False)
    latest = dest / "latest.pth"
    cfg["name"] = name
    cfg["datasets"]["train"].update(patch_size=patch, batch_size=per_gpu)
    cfg["datasets"]["val"]["patch_size"] = 256
    cfg["train"]["num_epochs"] = start + 100
    cfg["path"].update(experiments_root=str(base.parent), resume_state=str(latest), pretrain_model=None)
    # Each branch selects its best among its own new validations.
    state["best_psnr"] = 0.0
    torch.save(state, latest)
    config = dest / "train_config.yml"
    config.write_text(f"# Starting checkpoint: {source}\n" + yaml.safe_dump(cfg, sort_keys=False),
                      encoding="utf-8")
    print(f"Starting from {source} (epoch {start}); training through {start + 100}.\n{config}", flush=True)
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=PLANS)
    args = parser.parse_args()
    if torch.cuda.device_count() != 4:
        parser.error("Select four GPUs using CUDA_VISIBLE_DEVICES")
    cfg_path = prepare(BASE, args.plan)
    os.chdir(ROOT)
    os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", "--standalone",
                              "--nproc_per_node=4", "train_ddp.py", "--config", str(cfg_path)])
