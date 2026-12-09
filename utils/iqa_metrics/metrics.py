"""The existing IQA recipe, instantiated only for the requested metrics."""

import numpy as np
import torch
from torch.nn.functional import l1_loss
from torchmetrics.functional.image import (
    peak_signal_noise_ratio,
    structural_similarity_index_measure,
)

from utils.custom_metrics import ForegroundPSNR, ForegroundSSIM, ReusableDISTS, ReusableLPIPS
from utils.metric_spec import MetricSpec

METRICS = ("ssim", "psnr", "mae", "lpips", "dists", "foreground_ssim", "foreground_psnr")


def build_metric_specs(names=METRICS):
    """Preserve the absolute-response settings without loading unselected networks."""
    if not names or len(set(names)) != len(names) or set(names) - set(METRICS):
        raise ValueError(f"Select distinct metrics from {METRICS}")
    factories = {
        "ssim": lambda: MetricSpec(
            "ssim",
            structural_similarity_index_measure,
            {"data_range": 1.0, "reduction": "none"},
        ),
        "psnr": lambda: MetricSpec(
            "psnr",
            peak_signal_noise_ratio,
            {"data_range": 1.0, "reduction": "none", "dim": (1, 2, 3)},
        ),
        "mae": lambda: MetricSpec("mae", l1_loss, {"reduction": "none"}),
        "lpips": lambda: MetricSpec(
            "lpips",
            ReusableLPIPS(normalize=True),
            {"reduction": "none"},
            input_channels=3,
        ),
        "dists": lambda: MetricSpec(
            "dists",
            ReusableDISTS(),
            {"reduction": "none"},
            input_channels=3,
        ),
        "foreground_ssim": lambda: MetricSpec(
            "foreground_ssim",
            ForegroundSSIM(data_range=(0.0, 1.0)),
            {"reduction": "none"},
        ),
        "foreground_psnr": lambda: MetricSpec(
            "foreground_psnr",
            ForegroundPSNR(data_range=(0.0, 1.0)),
            {"reduction": "none"},
        ),
    }
    return {name: factories[name]() for name in names}


class BatchEvaluator:
    """FP32 inference; share each device batch across persistent, stateless metrics."""

    def __init__(self, names, *, device="cuda", batch_size=36):
        self.device = torch.device(device)
        if self.device.type == "cuda" and (
            not torch.cuda.is_available()
            or (self.device.index is not None and self.device.index >= torch.cuda.device_count())
        ):
            raise ValueError(f"{device} is unavailable; choose --device cpu or an available GPU")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.specs = build_metric_specs(names)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        for spec in self.specs.values():
            if isinstance(spec.metric, torch.nn.Module):
                spec.metric.to(device=self.device, dtype=torch.float32).eval()

    @torch.inference_mode()
    def __call__(self, degraded, reference):
        """Score matching (objects, channels, height, width) normalized crops."""
        if degraded.shape != reference.shape or reference.ndim != 4 or not reference.size:
            raise ValueError("Expected matching nonempty NCHW crops")
        for images in (degraded, reference):
            if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
                raise ValueError("IQA inputs must be finite and in [0, 1]")
        shape = reference.shape[:2]
        arrays = [x.reshape(-1, 1, *x.shape[-2:]) for x in (degraded, reference)]
        scores = {name: [] for name in self.specs}
        for start in range(0, len(arrays[0]), self.batch_size):
            pair = [
                torch.as_tensor(
                    x[start : start + self.batch_size], device=self.device, dtype=torch.float32
                )
                for x in arrays
            ]
            for name, spec in self.specs.items():
                inputs = [x.expand(-1, spec.input_channels, -1, -1) for x in pair]
                values = spec.aggregate_samples(spec.metric(*inputs, **dict(spec.kwargs)))
                if values.shape != (len(pair[0]),):
                    raise ValueError(f"{name}: expected one score per object/channel")
                scores[name].append(values.cpu().numpy())
        return {name: np.concatenate(parts).reshape(shape) for name, parts in scores.items()}
