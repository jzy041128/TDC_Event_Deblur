"""Shared full-frame, tiled and center-crop validation."""
import numpy as np
import torch
import torch.distributed as dist
from skimage.metrics import peak_signal_noise_ratio as calculate_psnr
from skimage.metrics import structural_similarity as calculate_ssim


def tensor_to_float_image(tensor):
    array = tensor.detach().cpu().squeeze(0).numpy()
    return np.clip(np.transpose(array, (1, 2, 0)), 0.0, 1.0)


def reduce_totals(values, device):
    totals = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return totals


def tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]

    stride = tile_size - overlap
    distance = length - tile_size
    num_steps = (distance + stride - 1) // stride
    return [round(step * distance / num_steps) for step in range(num_steps + 1)]


def feather_weight(height, width, overlap, device, dtype):
    def axis_weight(length):
        weight = torch.ones(length, device=device, dtype=dtype)
        feather = min(overlap, length // 2)
        if feather > 0:
            ramp = torch.linspace(
                1.0 / (feather + 1), 1.0, feather, device=device, dtype=dtype
            )
            weight[:feather] = ramp
            weight[-feather:] = ramp.flip(0)
        return weight

    return axis_weight(height)[:, None] * axis_weight(width)[None, :]


def tiled_forward(model, blur, event, tile_size, overlap):
    if blur.ndim != 4 or event.ndim != 4:
        raise ValueError("Tiled inference expects BCHW blur and event tensors.")
    if blur.shape[0] != 1 or event.shape[0] != 1:
        raise ValueError("Tiled inference currently requires batch_size=1.")
    if blur.shape[-2:] != event.shape[-2:]:
        raise ValueError("Blur and event tensors must have the same spatial size.")
    if tile_size < 1:
        raise ValueError("--tile-size must be at least 1.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError("--tile-overlap must satisfy 0 <= overlap < tile_size.")

    height, width = blur.shape[-2:]
    tile_height = min(tile_size, height)
    tile_width = min(tile_size, width)
    if tile_height == height and tile_width == width:
        return model(blur, event)

    y_starts = tile_starts(height, tile_height, min(overlap, tile_height - 1))
    x_starts = tile_starts(width, tile_width, min(overlap, tile_width - 1))
    output_sum = None
    weight_sum = blur.new_zeros((1, 1, height, width))
    weight = None

    for y in y_starts:
        for x in x_starts:
            blur_tile = blur[:, :, y : y + tile_height, x : x + tile_width]
            event_tile = event[:, :, y : y + tile_height, x : x + tile_width]
            pred_tile = model(blur_tile, event_tile)
            if pred_tile.shape[-2:] != (tile_height, tile_width):
                raise ValueError(
                    "Model output size must match the input tile size, got "
                    f"{tuple(pred_tile.shape[-2:])} for {(tile_height, tile_width)}."
                )
            if output_sum is None:
                output_sum = pred_tile.new_zeros(
                    (pred_tile.shape[0], pred_tile.shape[1], height, width)
                )

            if weight is None:
                weight = feather_weight(
                    tile_height, tile_width, overlap, pred_tile.device, pred_tile.dtype
                )[None, None]
            output_sum[:, :, y : y + tile_height, x : x + tile_width] += (
                pred_tile * weight
            )
            weight_sum[:, :, y : y + tile_height, x : x + tile_width] += weight

    return output_sum / weight_sum.clamp_min(torch.finfo(output_sum.dtype).eps)


def validation_options(config):
    opt = dict(config["datasets"]["val"])
    opt.setdefault("patch_size", 256)  # Match all legacy dataset constructors.
    settings = config.get("validation", {})
    mode = settings.get("mode", "full" if opt.get("patch_size") is None else "crop")
    if mode not in ("full", "crop") or settings.get("best_metric", "psnr") != "psnr":
        raise ValueError("Expected validation mode full/crop and best_metric psnr")
    if mode == "full":
        opt["patch_size"] = None
    elif not opt.get("patch_size"):
        raise ValueError("Center crop requires datasets.val.patch_size")
    size = settings.get("tile_size")
    overlap = settings.get("tile_overlap", 32)
    if size is not None and (mode != "full" or type(size) is not int or
                             type(overlap) is not int or not 0 <= overlap < size):
        raise ValueError("Tiles require full validation and 0 <= tile_overlap < tile_size")
    opt.update(split="val", random_crop=False)
    protocol = dict(mode=mode, patch_size=opt["patch_size"], tile_size=size, tile_overlap=overlap,
                    best_metric="psnr", root=opt.get("dataroot", opt.get("blur_root")),
                    event_root=opt.get("event_root"), norm_event=opt.get("norm_event", False))
    return opt, protocol


def score_frame(model, batch, device, tile_size=None, tile_overlap=32):
    blur = batch["blur"].to(device, non_blocking=True)
    event = batch["event"].to(device, non_blocking=True)
    if blur.shape[0] != 1:
        raise ValueError("Validation requires one image per process")
    pred = (model(blur, event) if tile_size is None
            else tiled_forward(model, blur, event, tile_size, tile_overlap))
    pred_np = tensor_to_float_image(pred)
    gt_np = tensor_to_float_image(batch["gt"])
    blur_np = tensor_to_float_image(blur)
    return (calculate_psnr(gt_np, blur_np, data_range=1.0),
            calculate_psnr(gt_np, pred_np, data_range=1.0),
            calculate_ssim(gt_np, pred_np, channel_axis=2, data_range=1.0))


@torch.no_grad()
def validate(model, loader, device, protocol):
    model.eval()
    sums = np.zeros(4, dtype=np.float64)
    for batch in loader:
        sums[:3] += score_frame(model, batch, device, protocol["tile_size"], protocol["tile_overlap"])
        sums[3] += 1
    blur, pred, ssim, count = reduce_totals(sums, device).tolist()
    if count == 0 or count != len(loader.dataset):
        raise RuntimeError(f"Expected {len(loader.dataset)} validation samples, got {count}")
    return blur / count, pred / count, ssim / count


def log_validation(protocol, blur, pred, ssim):
    print(f"Val -> Blur PSNR: {blur:.4f} dB | Pred PSNR: {pred:.4f} dB | "
          f"Gain: {pred-blur:+.4f} dB | SSIM: {ssim:.6f} | mode={protocol['mode']}")
