'''
File:   segs_detailer.py
Brief:  Planning engine of the segment detailer: working sizes (resize
        target, cycle schedule, upscale-model pre-fit), mask feathering
        and the preview sheet of the refined segments.
Author: Mistress-Lukutar
Date:   2026-12-14
Version: v0.2.0

Torch-free on purpose (see the architecture boundaries in AGENTS.md):
everything here is plain math plus OpenCV and numpy, so the detailer's
size planning, blur behaviour and preview sheet are unit-testable on
any python.  The tensor side (crops, VAE, sampling, compositing) lives
in ``nodes/segs_detailer.py``.
'''

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np

#: Resampling methods of the resize steps — the list of the core
#: Upscale Image node.
UPSCALE_METHODS: tuple[str, ...] = (
    "nearest-exact",
    "bilinear",
    "area",
    "bicubic",
    "lanczos",
)

#: Default resampling method.
DEFAULT_UPSCALE_METHOD: str = "lanczos"

#: Side of the segment crop that `resize_size` refers to.
RESIZE_SIDES: tuple[str, ...] = ("min side", "max side")

#: Default `resize_size` side.
DEFAULT_RESIZE_SIDE: str = "max side"

#: Where the soft edge of the mask lies relative to the original mask
#: border: straddling it, entirely inside (the mask shrinks) or
#: entirely outside (the mask grows).
BLUR_DIRECTIONS: tuple[str, ...] = ("center", "inward", "outward")

#: Default blur direction.
DEFAULT_BLUR_DIRECTION: str = "center"

#: Default working size of a segment (`resize_size`).
DEFAULT_RESIZE_SIZE: int = 1024

#: Default mask blur, in pixels of the input image.
DEFAULT_BLUR: float = 8.0

#: Gaussian sigma, as a fraction of the blur width, that makes the
#: 5%..95% transition of a straight mask edge exactly ``blur`` pixels
#: wide when the band straddles the edge: two 5% standard-normal
#: quantiles (1.645 each) apart.
_EDGE_SIGMAS_CENTER: float = 3.29

#: The same for a band lying entirely on one side of the edge.  There
#: the blurred edge is remapped (``2g`` outward, ``2g - 1`` inward), so
#: its 5% and 95% levels fall on the 2.5%/97.5% and 52.5%/97.5%
#: quantiles of the blur — 1.90 and 0.06 standard deviations apart.
_EDGE_SIGMAS_SHIFTED: float = 1.897

#: Largest sigma blurred at full resolution.  Wider blurs run on a
#: proportionally downscaled mask — a heavily blurred mask is smooth
#: enough for the result to be indistinguishable, and the cost stays
#: flat.
_MAX_DIRECT_SIGMA: float = 16.0

#: Tolerance that keeps float noise (e.g. ``9.000000000000002``) from
#: rounding a size one multiple up.
_SIZE_EPSILON: float = 1e-6

#: Empty margin around and between the tiles of a preview sheet, in
#: pixels.
SHEET_GAP: int = 8


def crop_scale(
    crop_hw: tuple[int, int],
    resize_size: int,
    side: str,
) -> float:
    '''Uniform factor that brings a segment crop to `resize_size`.

    The factor makes the chosen side of the crop equal `resize_size`.
    It never drops below 1: a crop already at or past the target keeps
    its own resolution instead of being scaled down.

    Args:
        crop_hw: Crop (height, width) in pixels.
        resize_size: Target length of the chosen side.
        side: One of `RESIZE_SIDES`.

    Returns:
        The scale factor, ``>= 1.0``.

    Raises:
        ValueError: If `side` is unknown or `resize_size` is not
            positive.
    '''
    if side not in RESIZE_SIDES:
        raise ValueError(
            f"Unknown resize side {side!r}; expected one of: "
            f"{', '.join(RESIZE_SIDES)}"
        )
    if resize_size <= 0:
        raise ValueError(f"resize_size must be positive, got {resize_size}")
    length = min(crop_hw) if side == RESIZE_SIDES[0] else max(crop_hw)
    return max(1.0, resize_size / length)


def cycle_scales(scale: float, cycle: int) -> list[float]:
    '''Scales of the successive cycle steps, growing linearly.

    Step ``k`` of ``cycle`` runs at ``1 + (scale - 1) * k / cycle``:
    the sizes rise linearly from the crop's own (1.0 before the first
    step) to the final `scale`, which the last step hits exactly.  A
    single cycle is just ``[scale]``.

    Args:
        scale: Final scale factor (from `crop_scale`).
        cycle: Number of steps.

    Returns:
        One scale per step, in step order.

    Raises:
        ValueError: If `cycle` is below 1.
    '''
    if cycle < 1:
        raise ValueError(f"cycle must be at least 1, got {cycle}")
    return [
        scale if k == cycle else 1.0 + (scale - 1.0) * k / cycle
        for k in range(1, cycle + 1)
    ]


def scaled_size(
    size_hw: tuple[int, int],
    factor: float,
    multiple: int = 8,
) -> tuple[int, int]:
    '''Scale a (height, width) pair, rounded up to a multiple.

    Args:
        size_hw: Source (height, width).
        factor: Scale factor.
        multiple: Every edge is rounded UP to a multiple of this — the
            VAE compression, so encode and decode keep exact sizes and
            the sizes of successive cycle steps never shrink.

    Returns:
        (height, width), each at least `multiple`.
    '''
    step = max(1, int(multiple))
    return (
        max(step, math.ceil(size_hw[0] * factor / step - _SIZE_EPSILON) * step),
        max(step, math.ceil(size_hw[1] * factor / step - _SIZE_EPSILON) * step),
    )


def cycle_sizes(
    crop_hw: tuple[int, int],
    scale: float,
    cycle: int,
    multiple: int = 8,
) -> list[tuple[int, int]]:
    '''Working (height, width) of every cycle step of a segment crop.

    Args:
        crop_hw: Crop (height, width) in pixels of the input image.
        scale: Final scale factor (from `crop_scale`).
        cycle: Number of steps.
        multiple: VAE compression the sizes are rounded up to.

    Returns:
        One (height, width) per step, in step order.
    '''
    return [
        scaled_size(crop_hw, step_scale, multiple)
        for step_scale in cycle_scales(scale, cycle)
    ]


def model_prefactor(
    src_hw: tuple[int, int],
    dst_hw: tuple[int, int],
    model_scale: float,
) -> float:
    '''How far to resize an image before an upscale model reaches
    `dst_hw`.

    An upscale model multiplies both edges by `model_scale`, so its
    input has to be at least ``dst / model_scale`` for the output to
    cover the target.  The returned factor is the uniform resize that
    brings `src_hw` there; it never drops below 1 — a source already
    large enough goes to the model as is and only its (larger) output
    is fitted down to the target.

    Args:
        src_hw: Current (height, width).
        dst_hw: Target (height, width).
        model_scale: Fixed upscale factor of the model.

    Returns:
        The resize factor, ``>= 1.0``.

    Raises:
        ValueError: If `model_scale` is below 1.
    '''
    if model_scale < 1:
        raise ValueError(
            f"The upscale model's scale must be at least 1, got {model_scale}"
        )
    factor_h = dst_hw[0] / model_scale / src_hw[0]
    factor_w = dst_hw[1] / model_scale / src_hw[1]
    return max(1.0, factor_h, factor_w)


def _gaussian_blur(mask: np.ndarray, sigma: float) -> np.ndarray:
    '''Gaussian-blur a float32 (H, W) mask.

    Past `_MAX_DIRECT_SIGMA` the blur runs on a proportionally
    downscaled copy and the result is scaled back bilinearly.  Outside
    the mask counts as 0, so a segment touching the crop border does
    not wrap around.

    Args:
        mask: (H, W) float32 array.
        sigma: Gaussian sigma in pixels of `mask`.

    Returns:
        (H, W) float32 array.
    '''
    if sigma <= 0.0:
        return mask.copy()
    height, width = mask.shape
    factor = max(1, math.ceil(sigma / _MAX_DIRECT_SIGMA))
    small = mask
    if factor > 1:
        small = cv2.resize(
            mask,
            (max(1, width // factor), max(1, height // factor)),
            interpolation=cv2.INTER_AREA,
        )
    small_sigma = sigma / factor
    blurred = cv2.GaussianBlur(
        small,
        (0, 0),
        small_sigma,
        sigmaY=small_sigma,
        borderType=cv2.BORDER_CONSTANT,
    )
    if factor > 1:
        blurred = cv2.resize(
            blurred, (width, height), interpolation=cv2.INTER_LINEAR
        )
    return blurred


def feather_mask(
    mask: np.ndarray,
    blur: float,
    direction: str,
) -> np.ndarray:
    '''Soften a mask so that its edge fades out over `blur` pixels.

    The mask is blurred with a Gaussian sized so that the 5%..95%
    transition of a straight edge is exactly `blur` pixels wide;
    `direction` says where that band lies relative to the original
    edge:

    * ``center`` — straddling the edge: the mask grows as much as it
      shrinks (a plain blur, half value right on the edge);
    * ``outward`` — entirely outside: the mask keeps its whole area
      and fades out beyond it, filling more space;
    * ``inward`` — entirely inside: the mask fades out before its
      edge, shrinking.

    Args:
        mask: (H, W) float array in [0, 1].
        blur: Width of the transition band, in pixels; ``0`` returns
            the mask untouched (only clipped).
        direction: One of `BLUR_DIRECTIONS`.

    Returns:
        (H, W) float32 array in [0, 1].

    Raises:
        ValueError: If `direction` is unknown or `blur` is negative.
    '''
    if direction not in BLUR_DIRECTIONS:
        raise ValueError(
            f"Unknown blur direction {direction!r}; expected one of: "
            f"{', '.join(BLUR_DIRECTIONS)}"
        )
    if blur < 0:
        raise ValueError(f"blur must not be negative, got {blur}")
    soft = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    if blur > 0:
        sigmas = (
            _EDGE_SIGMAS_CENTER if direction == "center" else _EDGE_SIGMAS_SHIFTED
        )
        soft = _gaussian_blur(soft, blur / sigmas)
        if direction == "outward":
            soft = soft * 2.0
        elif direction == "inward":
            soft = soft * 2.0 - 1.0
    return np.clip(soft, 0.0, 1.0).astype(np.float32)


def contact_sheet(
    tiles: Sequence[np.ndarray],
    gap: int = SHEET_GAP,
) -> np.ndarray:
    '''Lay the refined segment crops out on one sheet for the preview.

    Tiles keep their pixel size — nothing is resampled — and go row by
    row in processing order.  Rows are as wide as it takes for the
    whole sheet to come out roughly square, judged by the tiles'
    average proportions; a tile is centred on its row's height and a
    row is centred in the sheet, on a black background.  One tile is
    the sheet as it is.

    Args:
        tiles: HWC crops, uint8 or float in [0, 255], all with the
            same number of channels.
        gap: Empty margin around and between the tiles, in pixels.

    Returns:
        An HWC uint8 sheet.

    Raises:
        ValueError: If `tiles` is empty, `gap` is negative, or a tile
            is not a positive-size HWC array of the shared channel
            count.
    '''
    if not tiles:
        raise ValueError("contact_sheet needs at least one tile")
    if gap < 0:
        raise ValueError(f"gap must not be negative, got {gap}")
    prepared = [
        np.clip(np.asarray(tile, dtype=np.float32), 0.0, 255.0)
        .round()
        .astype(np.uint8)
        for tile in tiles
    ]
    channels = prepared[0].shape[-1] if prepared[0].ndim == 3 else 0
    for tile in prepared:
        if tile.ndim != 3 or tile.shape[2] != channels:
            raise ValueError(
                "contact_sheet tiles must be HWC arrays with the same "
                f"channel count, got shapes {[t.shape for t in prepared]}"
            )
        if tile.shape[0] <= 0 or tile.shape[1] <= 0:
            raise ValueError(
                f"contact_sheet tiles must not be empty, got shapes "
                f"{[t.shape for t in prepared]}"
            )
    heights = [tile.shape[0] for tile in prepared]
    widths = [tile.shape[1] for tile in prepared]
    count = len(prepared)
    mean_h, mean_w = sum(heights) / count, sum(widths) / count
    # As many tiles of the average proportions per row as it takes to
    # fill a square, gaps included; never narrower than the widest tile.
    per_row = max(1, math.ceil(math.sqrt(count * mean_h / mean_w)))
    budget = max(
        math.ceil(mean_w * per_row) + gap * (per_row - 1), max(widths)
    )

    rows: list[list[int]] = [[]]
    row_width = 0
    for index, width in enumerate(widths):
        if rows[-1] and row_width + gap + width > budget:
            rows.append([])
            row_width = 0
        row_width += (gap if rows[-1] else 0) + width
        rows[-1].append(index)

    row_heights = [max(heights[i] for i in row) for row in rows]
    row_widths = [
        sum(widths[i] for i in row) + gap * (len(row) - 1) for row in rows
    ]
    inner_w = max(row_widths)
    inner_h = sum(row_heights) + gap * (len(rows) - 1)
    sheet = np.zeros(
        (2 * gap + inner_h, 2 * gap + inner_w, channels), dtype=np.uint8
    )
    top = gap
    for row, row_h, row_w in zip(
        rows, row_heights, row_widths, strict=True
    ):
        left = gap + (inner_w - row_w) // 2
        for index in row:
            tile = prepared[index]
            height, width = tile.shape[:2]
            # Centred on the row's height; an odd remainder goes down.
            offset = top + (row_h - height) // 2
            sheet[offset : offset + height, left : left + width] = tile
            left += width + gap
        top += row_h + gap
    return sheet
