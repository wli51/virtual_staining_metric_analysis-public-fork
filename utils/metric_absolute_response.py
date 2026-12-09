"""Utilities for iterative metric absolute response analysis.

This module provides a small, reproducible workflow for studying how image quality
metrics respond to repeated application of mild degradations. It includes:

1. A validated configuration object for iterative experiments.
2. A deterministic set of single-step degradations that can be applied cumulatively.
3. A metric evaluator that executes a configurable metric set on one image pair.
4. An end-to-end runner that writes configuration, snapshots, and tabular results.

All image intensities are expected to be normalized to the ``[0, 1]`` range.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import tifffile as tiff
import torch

from .iqa_metrics.metrics import build_metric_specs
from .metric_spec import MetricSpec


@dataclass(frozen=True)
class AbsoluteResponseConfig:
    """Parameters controlling the cumulative degradation experiment.

    :param iterations:
        Number of sequential degradation steps to apply per transform.
    :type iterations: int
    :param snapshot_interval:
        Save one degraded snapshot every ``snapshot_interval`` iterations.
    :type snapshot_interval: int
    :param noise_fraction:
        Fraction of the reference image contrast used as Gaussian noise standard
        deviation for the ``gauss_noise`` transform.
    :type noise_fraction: float
    """

    iterations: int = 500
    snapshot_interval: int = 10
    noise_fraction: float = 0.01

    def __post_init__(self) -> None:
        """Validate configuration values after dataclass initialization.

        :raises ValueError:
            If ``iterations`` is non-positive, ``snapshot_interval`` is
            non-positive, or ``noise_fraction`` is negative.
        """
        if self.iterations <= 0:
            raise ValueError("iterations must be positive.")
        if self.snapshot_interval <= 0:
            raise ValueError("snapshot_interval must be positive.")
        if self.noise_fraction < 0.0:
            raise ValueError("noise_fraction must be non-negative.")


def build_absolute_response_metric_specs() -> dict[str, MetricSpec]:
    """Build metric specifications for cumulative degradation analysis.

    The returned mapping is used by :class:`MetricEvaluator` and contains both
    pixel-level and perceptual metrics configured for single-image evaluation.

    :returns:
        Mapping from metric name to configured metric specification.
    :rtype: dict[str, MetricSpec]
    """
    return build_metric_specs()


def validate_reference_image(image: np.ndarray) -> np.ndarray:
    """Validate and normalize a reference image view used by degradations.

    The input is converted to ``float32``, squeezed, copied, and validated to be
    a finite 2D array with values in ``[0, 1]``.

    :param image:
        Reference image candidate. Extra singleton dimensions are allowed.
    :type image: numpy.ndarray
    :returns:
        A validated 2D ``float32`` copy of the input image.
    :rtype: numpy.ndarray
    :raises ValueError:
        If the image is not 2D after squeeze, contains non-finite values, or has
        intensities outside ``[0, 1]``.
    """
    reference = np.asarray(image, dtype=np.float32).squeeze().copy()
    if reference.ndim != 2:
        raise ValueError(f"Expected a 2D image, received shape {reference.shape}.")
    if not np.isfinite(reference).all():
        raise ValueError("The reference image contains non-finite values.")
    if reference.min() < 0.0 or reference.max() > 1.0:
        raise ValueError(
            "Metrics and degradations expect image intensities in [0, 1]; "
            f"received [{reference.min()}, {reference.max()}]."
        )
    return reference


def build_iterative_degradations(
    reference_image: np.ndarray,
    config: AbsoluteResponseConfig,
) -> tuple[dict[str, A.Compose], dict[str, float | int | str]]:
    """Build deterministic single-step degradations and experiment metadata.

    Each transform is designed to apply one mild degradation step so that running
    it repeatedly produces a cumulative trajectory. Randomized transforms use fixed
    seeds for reproducibility.

    :param reference_image:
        Reference image used for validation and deriving transform parameters such
        as Gaussian noise level.
    :type reference_image: numpy.ndarray
    :param config:
        Experiment configuration controlling iteration count, snapshot cadence,
        and relative noise magnitude.
    :type config: AbsoluteResponseConfig
    :returns:
        Two items:

        - Mapping from transform name to one-step Albumentations pipeline.
        - Serializable settings dictionary suitable for JSON export.
    :rtype: tuple[dict[str, albumentations.Compose], dict[str, float | int | str]]
    :raises ValueError:
        Propagated from :func:`validate_reference_image` when the reference image
        does not satisfy required constraints.
    """
    reference = validate_reference_image(reference_image)
    reference_contrast = float(reference.max() - reference.min())
    noise_std = config.noise_fraction * reference_contrast
    morphology_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def erode_once(image: np.ndarray, **_: object) -> np.ndarray:
        return cv2.erode(image, morphology_kernel, iterations=1)

    def dilate_once(image: np.ndarray, **_: object) -> np.ndarray:
        return cv2.dilate(image, morphology_kernel, iterations=1)

    transforms = {
        "gauss_noise": A.Compose(
            [
                A.GaussNoise(
                    std_range=(noise_std, noise_std),
                    mean_range=(0.0, 0.0),
                    per_channel=True,
                    p=1.0,
                )
            ],
            seed=42,
        ),
        "gaussian_blur": A.Compose(
            [A.GaussianBlur(blur_limit=0, sigma_limit=(0.8, 0.8), p=1.0)],
            seed=43,
        ),
        "grid_distortion": A.Compose(
            [
                A.GridDistortion(
                    num_steps=5,
                    distort_limit=(-0.01, 0.01),
                    normalized=True,
                    p=1.0,
                )
            ],
            seed=44,
        ),
        "random_gamma": A.Compose(
            [A.RandomGamma(gamma_limit=(102.5, 102.5), p=1.0)],
            seed=45,
        ),
        "erode": A.Compose([A.Lambda(image=erode_once, p=1.0)]),
        "dilate": A.Compose([A.Lambda(image=dilate_once, p=1.0)]),
    }
    settings: dict[str, float | int | str] = {
        **asdict(config),
        "reference_min": float(reference.min()),
        "reference_max": float(reference.max()),
        "reference_contrast": reference_contrast,
        "gaussian_noise_std": noise_std,
        "morphology_kernel": "3x3 ellipse",
        "morphology_iterations_per_step": 1,
    }
    return transforms, settings


class MetricEvaluator:
    """Evaluate metric specifications on a single degraded/reference image pair.

    Metric callables can be plain functions or ``torch.nn.Module`` instances.
    Module-based metrics are moved to the selected device and set to eval mode.
    """

    def __init__(
        self,
        metric_specs: Mapping[str, MetricSpec],
        device: torch.device | str | None = None,
    ) -> None:
        """Initialize the evaluator.

        :param metric_specs:
            Metric specification mapping keyed by metric name.
        :type metric_specs: collections.abc.Mapping[str, MetricSpec]
        :param device:
            Torch device identifier. If ``None``, CUDA is used when available,
            otherwise CPU.
        :type device: torch.device | str | None
        """
        self.metric_specs = dict(metric_specs)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        for spec in self.metric_specs.values():
            if isinstance(spec.metric, torch.nn.Module):
                spec.metric.to(device=self.device, dtype=torch.float32)
                spec.metric.eval()

    def _to_tensor(self, image: np.ndarray, input_channels: int) -> torch.Tensor:
        """Convert a 2D image to a ``(1, C, H, W)`` float tensor on target device.

        :param image:
            Input 2D image in ``float32``-compatible format.
        :type image: numpy.ndarray
        :param input_channels:
            Number of channels expected by the metric. For values greater than 1,
            the single channel is expanded across channels.
        :type input_channels: int
        :returns:
            Batched tensor ready for metric computation.
        :rtype: torch.Tensor
        """
        tensor = torch.from_numpy(np.ascontiguousarray(image))[None, None].to(
            device=self.device,
            dtype=torch.float32,
        )
        if input_channels > 1:
            tensor = tensor.expand(-1, input_channels, -1, -1)
        return tensor

    @torch.inference_mode()
    def __call__(
        self,
        degraded_image: np.ndarray,
        reference_image: np.ndarray,
    ) -> dict[str, float]:
        """Compute all configured metrics for one degraded/reference pair.

        :param degraded_image:
            Degraded image to score against the reference.
        :type degraded_image: numpy.ndarray
        :param reference_image:
            Reference image used as the target.
        :type reference_image: numpy.ndarray
        :returns:
            Mapping from metric name to scalar metric value.
        :rtype: dict[str, float]
        :raises ValueError:
            If any metric returns a non-scalar result after aggregation.
        """
        scores = {}
        for metric_name, spec in self.metric_specs.items():
            degraded_tensor = self._to_tensor(degraded_image, spec.input_channels)
            reference_tensor = self._to_tensor(reference_image, spec.input_channels)
            values = spec.metric(degraded_tensor, reference_tensor, **dict(spec.kwargs))
            values = spec.aggregate_samples(values)
            if values.numel() != 1:
                raise ValueError(
                    f"Metric {metric_name!r} returned {values.numel()} values for one image."
                )
            scores[metric_name] = float(values.item())
        return scores


def run_iterative_degradation_analysis(
    reference_image: np.ndarray,
    reference_channel: str,
    output_dir: str | Path,
    *,
    config: AbsoluteResponseConfig | None = None,
    metric_specs: Mapping[str, MetricSpec] | None = None,
    device: torch.device | str | None = None,
) -> pd.DataFrame:
    """Run cumulative degradations and persist experiment artifacts.

    For each configured transform, this function repeatedly applies a one-step
    degradation to the current image, computes all metric values against the
    original reference, periodically writes snapshots, and saves final results.

    Output artifacts:

    - ``configuration.json``: serializable run settings and derived parameters.
    - ``reference_iteration_000.tiff``: untouched normalized reference image.
    - ``<transform>/iteration_XXX.tiff``: periodic degraded snapshots.
    - ``metric_results.parquet``: long-form table of metric values.

    :param reference_image:
        Normalized 2D reference image with values in ``[0, 1]``.
    :type reference_image: numpy.ndarray
    :param reference_channel:
        Channel identifier recorded in outputs (for example ``"DNA"``).
    :type reference_channel: str
    :param output_dir:
        Directory where configuration, snapshots, and parquet outputs are written.
    :type output_dir: str | pathlib.Path
    :param config:
        Optional experiment configuration. Defaults to :class:`AbsoluteResponseConfig`.
    :type config: AbsoluteResponseConfig | None
    :param metric_specs:
        Optional metric specification mapping. If omitted, defaults from
        :func:`build_absolute_response_metric_specs` are used.
    :type metric_specs: collections.abc.Mapping[str, MetricSpec] | None
    :param device:
        Optional torch device for metric evaluation.
    :type device: torch.device | str | None
    :returns:
        Long-form metric table with columns:
        ``reference_channel``, ``transform_name``, ``iteration``,
        ``metric_name``, and ``metric_value``.
    :rtype: pandas.DataFrame
    :raises ValueError:
        Propagated from :func:`validate_reference_image` if the reference image
        is invalid.
    """
    config = config or AbsoluteResponseConfig()
    reference = validate_reference_image(reference_image)
    transforms, settings = build_iterative_degradations(reference, config)
    evaluator = MetricEvaluator(
        metric_specs or build_absolute_response_metric_specs(),
        device=device,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    settings["reference_channel"] = reference_channel
    with (output_dir / "configuration.json").open("w") as config_file:
        json.dump(settings, config_file, indent=2)
    tiff.imwrite(output_dir / "reference_iteration_000.tiff", reference)

    records = []
    for transform_name, transform in transforms.items():
        degraded_image = reference.copy()
        transform_output_dir = output_dir / transform_name
        transform_output_dir.mkdir(parents=True, exist_ok=True)

        for iteration in range(1, config.iterations + 1):
            degraded_image = np.asarray(
                transform(image=degraded_image)["image"],
                dtype=np.float32,
            )
            degraded_image = np.clip(degraded_image, 0.0, 1.0)
            scores = evaluator(degraded_image, reference)
            records.extend(
                {
                    "reference_channel": reference_channel,
                    "transform_name": transform_name,
                    "iteration": iteration,
                    "metric_name": metric_name,
                    "metric_value": metric_value,
                }
                for metric_name, metric_value in scores.items()
            )

            if iteration % config.snapshot_interval == 0:
                tiff.imwrite(
                    transform_output_dir / f"iteration_{iteration:03d}.tiff",
                    degraded_image,
                )

        print(f"Completed {transform_name}: {config.iterations} iterations")

    results = pd.DataFrame.from_records(records)
    results.to_parquet(output_dir / "metric_results.parquet", index=False, compression="zstd")
    return results
