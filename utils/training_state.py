"""Shared optimizer, resume and checkpoint policy for the two training entry points."""
import math
import os
from pathlib import Path
import re
import tempfile

import torch
import yaml


def build_schedule(optimizer, train, loader_length):
    steps = min(loader_length, int(train.get("max_train_steps") or loader_length))
    if steps < 1 or (train.get("max_train_steps") is not None and train["max_train_steps"] < 1):
        raise ValueError("Training requires at least one optimizer step per epoch")
    options = train.get("scheduler") or {}
    kind = options.get("type", "fixed")
    if kind == "fixed":
        return None, steps
    if kind != "cosine" or options.get("interval", "step") != "step":
        raise ValueError("Use a fixed learning rate or scheduler.type=cosine with interval=step")
    minimum = float(options.get("eta_min", 0.0))
    if not 0 <= minimum <= train["learning_rate"]:
        raise ValueError("scheduler.eta_min must be between 0 and the initial learning rate")
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps * train["num_epochs"], eta_min=minimum
    ), steps


def resume_schedule(scheduler, checkpoint, steps):
    """Call after loading optimizer state. Legacy checkpoints have a fixed LR."""
    saved = checkpoint.get("scheduler_state_dict")
    epoch = checkpoint["epoch"]
    step = int(checkpoint.get("global_step", epoch * steps))
    if scheduler is None:
        if saved is not None:
            raise ValueError("Cosine checkpoint needs its original schedule")
        return step
    if saved is None:
        raise ValueError("No cosine state to resume. Use pretrain_model for a new schedule.")
    if (saved["T_max"] != scheduler.T_max or saved["eta_min"] != scheduler.eta_min
            or saved["base_lrs"] != scheduler.base_lrs or saved["last_epoch"] != step
            or step != epoch * steps or checkpoint.get("steps_per_epoch", steps) != steps):
        raise ValueError("Schedule changed. Resume with the original LR, epochs and updates per epoch.")
    scheduler.load_state_dict(saved)
    if scheduler.get_last_lr() != [g["lr"] for g in scheduler.optimizer.param_groups]:
        raise ValueError("Optimizer and schedule learning rates disagree")
    return step


def resume_best(checkpoint, exp_dir, protocol):
    saved = checkpoint.get("validation_protocol")
    if saved is not None and saved != protocol:
        raise ValueError("Validation protocol changed. Use pretrain_model to start a separate experiment.")
    # A rounded log must never raise the exact checkpoint score, including an explicit reset to 0.
    if checkpoint.get("best_psnr") is not None:
        return float(checkpoint["best_psnr"]), checkpoint.get("best_epoch")
    path = Path(exp_dir) / "train_log.txt"
    best = 0.0
    if path.is_file():
        with path.open(encoding="utf-8", errors="ignore") as stream:
            for line in stream:
                match = re.search(r"Pred PSNR:\s*([0-9.]+)\s*dB", line)
                if match:
                    best = max(best, float(match.group(1)))
    return best, None


def save_config(config, exp_dir):
    # The launcher may already have saved a configuration with its own resume path.
    path = Path(exp_dir) / "train_config.yml"
    if not path.exists():
        with path.open("x", encoding="utf-8") as f:
            yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)


def atomic_save(state, path):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_epoch(state, exp_dir, scheduler, global_step, steps, protocol, best_epoch, score):
    improved = score is not None and score > state["best_psnr"]
    if score is not None and math.isnan(score):
        raise ValueError("Invalid validation PSNR")
    if improved:
        state["best_psnr"] = float(score)
        best_epoch = state["epoch"]
    state.update(best_epoch=best_epoch, global_step=global_step, steps_per_epoch=steps,
                 scheduler_state_dict=scheduler.state_dict() if scheduler else None,
                 validation_protocol=protocol)
    if improved:
        atomic_save(state, Path(exp_dir) / "best.pth")
        print(f"New best model, PSNR: {score:.4f}")
    atomic_save(state, Path(exp_dir) / "latest.pth")
    if state["best_psnr"] == float("-inf"):
        print(f"Best PSNR pending | global_step={global_step}")
    else:
        print(f"Best PSNR: {state['best_psnr']:.4f} dB | best_epoch={best_epoch} | global_step={global_step}")
    return state["best_psnr"], best_epoch
