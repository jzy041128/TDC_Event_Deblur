import argparse
import math
import os
import time

import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader, Sampler, Subset

from data.dataset import build_dataset
from utils.validation import (
    feather_weight, reduce_totals, score_frame, tensor_to_float_image, tile_starts,
    tiled_forward, validation_options,
)
from models.tdc_deblur_net import EventThenRGBFourCrossAttention2D, build_deblur_model
from utils.reproducibility import set_global_seed
from utils.model_checkpoint import fusion_description


class RankStrideSampler(Sampler):
    def __init__(self, dataset, rank, world_size):
        self.dataset = dataset
        self.rank = rank
        self.world_size = world_size

    def __iter__(self):
        return iter(range(self.rank, len(self.dataset), self.world_size))

    def __len__(self):
        remaining = len(self.dataset) - self.rank
        return max(0, (remaining + self.world_size - 1) // self.world_size)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint without training.")
    parser.add_argument("--config", required=True, help="Config containing the model and val dataset.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint containing model_state_dict.")
    parser.add_argument(
        "--event-exchange-scale",
        type=float,
        default=None,
        help="Scale both event-event residuals at every bidirectional 4CA stage. "
        "Use 1, 0.5, or 0 for diagnosis; omitted leaves checkpoint weights unchanged.",
    )
    parser.add_argument(
        "--full-resolution",
        action="store_true",
        help="Override datasets.val.patch_size and evaluate complete images.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Evaluate only the first N samples. Use 1 for a memory smoke test.",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=None,
        help="Run inference on overlapping square tiles of this size.",
    )
    parser.add_argument(
        "--tile-overlap",
        type=int,
        default=None,
        help="Overlap in pixels between adjacent inference tiles (default: 32).",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Print progress every N samples processed by rank 0; 0 disables it.",
    )
    return parser.parse_args()


def scale_event_exchange(model, scale):
    """Apply an inference-only intervention after loading the original checkpoint."""
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("--event-exchange-scale must be finite and nonnegative.")
    stages = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, EventThenRGBFourCrossAttention2D)
        and getattr(module, "cross_event", False)
    ]
    if not stages:
        raise ValueError("--event-exchange-scale requires bidirectional event-event 4CA stages.")

    changes = []
    with torch.no_grad():
        for name, module in stages:
            before_e2 = module.gamma_e2.item()
            before_e3 = module.gamma_e3.item()
            module.gamma_e2.mul_(scale)
            module.gamma_e3.mul_(scale)
            changes.append(
                (name, before_e2, module.gamma_e2.item(), before_e3, module.gamma_e3.item())
            )
    return changes


def setup_runtime():
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}"), dist.get_rank(), dist.get_world_size()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return device, 0, 1


def format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main():
    args = parse_args()
    if args.log_interval < 0:
        raise ValueError("--log-interval must be at least 0.")
    if args.event_exchange_scale is not None and (
        not math.isfinite(args.event_exchange_scale) or args.event_exchange_scale < 0
    ):
        raise ValueError("--event-exchange-scale must be finite and nonnegative.")
    if args.tile_size is not None:
        if args.tile_size < 1:
            raise ValueError("--tile-size must be at least 1.")
        if args.tile_overlap is not None and not 0 <= args.tile_overlap < args.tile_size:
            raise ValueError("--tile-overlap must satisfy 0 <= overlap < tile size.")
    with open(args.config, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    train_cfg = config.get("train", {})
    seed = int(train_cfg.get("seed", 42))
    deterministic = bool(train_cfg.get("deterministic", True))
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    device, rank, world_size = setup_runtime()
    set_global_seed(seed + rank, deterministic)

    val_opt, protocol = validation_options(config)
    if args.tile_size is None:
        args.tile_size = protocol["tile_size"]
    if args.tile_overlap is None:
        args.tile_overlap = protocol["tile_overlap"]
    args.full_resolution = args.full_resolution or protocol["mode"] == "full"
    val_opt["split"] = "evaluation"
    val_opt["random_crop"] = False
    if args.full_resolution:
        val_opt["patch_size"] = None

    if args.tile_size is not None and not 0 <= args.tile_overlap < args.tile_size:
        raise ValueError("Invalid tile overlap")
    dataset = build_dataset(val_opt)
    if args.max_samples is not None:
        if args.max_samples < 1:
            raise ValueError("--max-samples must be at least 1.")
        dataset = Subset(dataset, range(min(args.max_samples, len(dataset))))
    if len(dataset) == 0:
        raise RuntimeError("No evaluation samples were found.")

    sampler = RankStrideSampler(dataset, rank, world_size)
    loader = DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=val_opt.get("num_workers", 0),
        pin_memory=device.type == "cuda",
    )

    model = build_deblur_model(**dict(config.get("model", {}))).to(device)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"Checkpoint has no model_state_dict: {args.checkpoint}")
    model.validate_event3d_checkpoint(checkpoint)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    description = fusion_description(model)
    if rank == 0 and description:
        print(description)
    exchange_changes = (
        scale_event_exchange(model, args.event_exchange_scale)
        if args.event_exchange_scale is not None
        else []
    )
    model.eval()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if rank == 0:
        first = dataset[0]
        print(f"Config: {args.config}")
        print(f"Checkpoint: {args.checkpoint}")
        print(f"Event3D convolution: {model.event3d_conv_type}")
        print(
            "Encoder SA (RGB/Event2D/Event3D): "
            + "/".join(model.encoder_self_attn_types.values())
        )
        if exchange_changes:
            print(
                f"Event exchange scale: {args.event_exchange_scale:g} | "
                f"stages: {len(exchange_changes)} | in-memory only; checkpoint file unchanged"
            )
            for name, before_e2, after_e2, before_e3, after_e3 in exchange_changes:
                print(
                    f"  {name}: E3->E2 gamma {before_e2:.8g} -> {after_e2:.8g} | "
                    f"E2->E3 gamma {before_e3:.8g} -> {after_e3:.8g}"
                )
        print(f"Evaluation samples: {len(dataset)} | world_size: {world_size}")
        print(f"Full resolution: {args.full_resolution}")
        print(
            "Tiled inference: "
            + (
                f"{args.tile_size}x{args.tile_size}, overlap={args.tile_overlap}"
                if args.tile_size is not None
                else "disabled"
            )
        )
        print(
            "First sample shapes: "
            f"blur={tuple(first['blur'].shape)} | "
            f"event={tuple(first['event'].shape)} | "
            f"gt={tuple(first['gt'].shape)}"
        )

    blur_psnr_sum = 0.0
    pred_psnr_sum = 0.0
    ssim_sum = 0.0
    sample_count = 0
    evaluation_start = time.perf_counter()
    rank_sample_count = len(sampler)

    with torch.inference_mode():
        for batch in loader:
            blur_score, pred_score, ssim = score_frame(
                model, batch, device, args.tile_size, args.tile_overlap
            )
            blur_psnr_sum += blur_score
            pred_psnr_sum += pred_score
            ssim_sum += ssim
            sample_count += 1
            should_log = args.log_interval > 0 and (
                sample_count % args.log_interval == 0
                or sample_count == rank_sample_count
            )
            if rank == 0 and should_log:
                elapsed = time.perf_counter() - evaluation_start
                progress_cap = len(dataset) if world_size == 1 else len(dataset) - 1
                estimated_global = min(sample_count * world_size, progress_cap)
                rate = estimated_global / max(elapsed, 1e-6)
                remaining = (len(dataset) - estimated_global) / max(rate, 1e-6)
                percent = 100.0 * estimated_global / len(dataset)
                running_psnr = pred_psnr_sum / sample_count
                print(
                    f"Eval [{estimated_global}/{len(dataset)}] ({percent:.1f}%) | "
                    f"rank0: {sample_count}/{rank_sample_count} | "
                    f"rank0 PSNR: {running_psnr:.4f} dB | "
                    f"speed: {rate:.2f} images/s | ETA: {format_duration(remaining)}",
                    flush=True,
                )
                if world_size > 1 and sample_count == rank_sample_count:
                    print(
                        "Rank 0 complete; waiting for the remaining ranks...",
                        flush=True,
                    )

    totals = reduce_totals(
        [blur_psnr_sum, pred_psnr_sum, ssim_sum, sample_count], device
    )
    peak_mb = 0.0
    if device.type == "cuda":
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    peak = torch.tensor([peak_mb], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)

    if rank == 0:
        count = totals[3].item()
        if count != len(dataset):
            raise RuntimeError(f"Expected {len(dataset)} evaluation samples, got {count}")
        avg_blur_psnr = totals[0].item() / count
        avg_pred_psnr = totals[1].item() / count
        avg_ssim = totals[2].item() / count
        print(
            f"Eval [{int(count)}/{len(dataset)}] (100.0%) | all ranks complete",
            flush=True,
        )
        print(
            f"Result -> Blur PSNR: {avg_blur_psnr:.4f} dB | "
            f"Pred PSNR: {avg_pred_psnr:.4f} dB | "
            f"Gain: {avg_pred_psnr - avg_blur_psnr:+.4f} dB | "
            f"SSIM: {avg_ssim:.6f}"
        )
        print(f"Peak allocated GPU memory per process (max): {peak.item():.1f} MiB")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
