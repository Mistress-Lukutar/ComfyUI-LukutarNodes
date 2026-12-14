'''
File:   test_segs_detailer.py
Brief:  Unit tests for the segment detailer: the torch-free planning
        engine (sizes, feathering, preview sheet), the node's
        runtime-independent parts and its tensor pipeline over a fake
        sampler.
Author: Mistress-Lukutar
Date:   2026-12-14
Version: v0.2.0

core/segs_detailer.py is plain math plus OpenCV, and nodes/segs_detailer.py
imports torch and ComfyUI only through guarded tries, so the engine and
contract tests run on any python.  The tensor-pipeline tests need torch
(skipped without it) and drive the node with fake ComfyUI pieces; the real
sampler is exercised only by hand, in ComfyUI itself.
'''

from __future__ import annotations

import collections
import logging
import types

import cv2
import numpy as np
import pytest
from comfyui_lukutar_nodes.core.prompt_annotator import parse_annotated_prompt
from comfyui_lukutar_nodes.core.segs_detailer import (
    BLUR_DIRECTIONS,
    DEFAULT_BLUR,
    DEFAULT_BLUR_DIRECTION,
    DEFAULT_RESIZE_SIDE,
    DEFAULT_RESIZE_SIZE,
    DEFAULT_UPSCALE_METHOD,
    RESIZE_SIDES,
    SHEET_GAP,
    UPSCALE_METHODS,
    _gaussian_blur,
    contact_sheet,
    crop_scale,
    cycle_scales,
    cycle_sizes,
    feather_mask,
    model_prefactor,
    scaled_size,
)
from comfyui_lukutar_nodes.nodes import segs_detailer as node_mod
from comfyui_lukutar_nodes.nodes.checkpoint_bundle import (
    BUNDLE_TOKEN_NORM_KEY,
    BUNDLE_WEIGHT_INTERP_KEY,
)
from comfyui_lukutar_nodes.nodes.segs_detailer import (
    BASE_PROMPT_LOG,
    PACKED_TOKEN_NORMALIZATION,
    PACKED_WEIGHT_INTERPRETATION,
    PREVIEW_BASE,
    BundleDetailerNode,
    _crop_bounds,
    _engine_options,
    _vae_multiple,
)

# ======================================================================
# Fixture helpers                                                        #
# ======================================================================

#: Image used by the pipeline tests: 64x96, a smooth ramp so that every
#: pixel can be told from its neighbours after blending.
HEIGHT, WIDTH = 64, 96


def _half_plane(width: int = 256, height: int = 64) -> np.ndarray:
    """Left half 1.0, right half 0.0 — one straight vertical edge."""
    mask = np.zeros((height, width), dtype=np.float32)
    mask[:, : width // 2] = 1.0
    return mask


def _band(row: np.ndarray, edge: int) -> tuple[int, int]:
    """Where a feathered half-plane edge fades.

    Returns the offset (relative to `edge`) of the last column that is
    still >= 0.95 inside the mask and of the first column beyond the
    edge that is <= 0.05.
    """
    inside = int(np.where(row[:edge] >= 0.95)[0].max()) - edge
    outside = int(np.where(row[edge:] <= 0.05)[0].min())
    return inside, outside


# ======================================================================
# crop_scale tests                                                       #
# ======================================================================


def test_crop_scale_by_max_side() -> None:
    assert crop_scale((200, 100), 1024, "max side") == pytest.approx(5.12)


def test_crop_scale_by_min_side() -> None:
    assert crop_scale((200, 100), 1024, "min side") == pytest.approx(10.24)


def test_crop_scale_never_downscales() -> None:
    """A crop already at or past the target keeps its own resolution."""
    assert crop_scale((1200, 1200), 1024, "max side") == 1.0
    assert crop_scale((1024, 512), 1024, "max side") == 1.0
    assert crop_scale((2000, 1200), 1024, "min side") == 1.0
    # The smaller side is still brought up to the target, though.
    assert crop_scale((1200, 900), 1024, "min side") == pytest.approx(1024 / 900)


def test_crop_scale_errors() -> None:
    with pytest.raises(ValueError, match="resize side"):
        crop_scale((10, 10), 1024, "diagonal")
    with pytest.raises(ValueError, match="positive"):
        crop_scale((10, 10), 0, "max side")


# ======================================================================
# cycle_scales / scaled_size / cycle_sizes tests                         #
# ======================================================================


def test_cycle_single_step_is_the_final_scale() -> None:
    assert cycle_scales(5.12, 1) == [5.12]


def test_cycle_scales_grow_linearly() -> None:
    assert cycle_scales(5.0, 4) == pytest.approx([2.0, 3.0, 4.0, 5.0])


def test_cycle_scales_last_step_is_exact() -> None:
    assert cycle_scales(1024 / 150, 3)[-1] == 1024 / 150


def test_cycle_scales_without_upscale_repeat_native_size() -> None:
    assert cycle_scales(1.0, 3) == [1.0, 1.0, 1.0]


def test_cycle_scales_rejects_zero() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        cycle_scales(2.0, 0)


def test_scaled_size_rounds_up_to_multiple() -> None:
    assert scaled_size((150, 120), 1.0) == (152, 120)
    assert scaled_size((1, 1), 1.0) == (8, 8)


def test_scaled_size_ignores_float_noise() -> None:
    """100 * 0.72 is 71.99999... — it must still land on 72, not 80."""
    assert scaled_size((100, 100), 0.72) == (72, 72)


def test_cycle_sizes_linear_growth() -> None:
    sizes = cycle_sizes((150, 120), 1024 / 150, 3)
    assert sizes == [(448, 360), (736, 592), (1024, 824)]


def test_cycle_sizes_never_shrink() -> None:
    sizes = cycle_sizes((37, 53), 4.0, 7)
    for before, after in zip(sizes, sizes[1:], strict=False):
        assert after[0] >= before[0] and after[1] >= before[1]
    assert sizes[-1] == scaled_size((37, 53), 4.0)


def test_cycle_sizes_native_when_no_upscale() -> None:
    assert cycle_sizes((1200, 900), 1.0, 2) == [(1200, 904), (1200, 904)]


# ======================================================================
# model_prefactor tests                                                  #
# ======================================================================


def test_model_prefactor_small_source() -> None:
    """150 -> 256 so the 4x model lands exactly on 1024."""
    factor = model_prefactor((150, 150), (1024, 1024), 4.0)
    assert factor == pytest.approx(256 / 150)


def test_model_prefactor_never_downscales() -> None:
    assert model_prefactor((400, 400), (1024, 1024), 4.0) == 1.0


def test_model_prefactor_non_square() -> None:
    """The shorter edge dictates: 256/100, not 256/300."""
    factor = model_prefactor((100, 300), (1024, 1024), 4.0)
    assert factor == pytest.approx(2.56)


def test_model_prefactor_rejects_bad_scale() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        model_prefactor((10, 10), (40, 40), 0)


# ======================================================================
# feather_mask tests                                                     #
# ======================================================================


def test_feather_center_straddles_the_edge() -> None:
    row = feather_mask(_half_plane(), 16, "center")[32]
    inside, outside = _band(row, 128)
    # Half value right on the edge, the band spread over both sides.
    assert row[127] + row[128] == pytest.approx(1.0, abs=0.1)
    assert -12 <= inside <= -8
    assert 8 <= outside <= 12


def test_feather_outward_grows_the_mask() -> None:
    row = feather_mask(_half_plane(), 16, "outward")[32]
    inside, outside = _band(row, 128)
    # The whole original area keeps full strength; the fade is outside.
    assert row[127] == 1.0
    assert inside == -1
    assert 16 <= outside <= 20


def test_feather_inward_shrinks_the_mask() -> None:
    row = feather_mask(_half_plane(), 16, "inward")[32]
    inside, outside = _band(row, 128)
    # Nothing beyond the original mask; full strength only inside.
    assert row[128] == 0.0
    assert outside == 0
    assert -20 <= inside <= -16


@pytest.mark.parametrize("blur", [8, 64])
def test_feather_band_is_blur_pixels_wide(blur: int) -> None:
    """Every direction fades over the same width — only its place
    differs."""
    for direction in BLUR_DIRECTIONS:
        row = feather_mask(_half_plane(1024, 256), blur, direction)[128]
        inside, outside = _band(row, 512)
        assert outside - inside == pytest.approx(blur, abs=4), direction


def test_feather_blur_zero_is_identity() -> None:
    mask = _half_plane()
    mask[10:20, 20:40] = 0.3
    out = feather_mask(mask, 0, "inward")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, mask)


def test_feather_output_stays_in_range() -> None:
    out = feather_mask(np.full((16, 16), 7.0, np.float32), 4, "center")
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out.dtype == np.float32


def test_feather_wide_blur_matches_direct_blur() -> None:
    """Past the direct-sigma limit the blur runs downscaled; the result
    must match a full-resolution reference."""
    mask = np.zeros((512, 512), dtype=np.float32)
    mask[200:312, 150:362] = 1.0
    reference = cv2.GaussianBlur(
        mask, (0, 0), 20.0, borderType=cv2.BORDER_CONSTANT
    )
    np.testing.assert_allclose(_gaussian_blur(mask, 20.0), reference, atol=1e-3)


def test_feather_does_not_wrap_at_borders() -> None:
    top = np.zeros((64, 64), dtype=np.float32)
    top[:16, :] = 1.0
    assert feather_mask(top, 8, "center")[63, 32] == 0.0


def test_feather_inward_can_erase_a_thin_mask() -> None:
    """A 4 px wide mask is gone after a 16 px inward blur."""
    thin = np.zeros((64, 64), dtype=np.float32)
    thin[28:32, 8:56] = 1.0
    assert feather_mask(thin, 16, "inward").max() == 0.0


def test_feather_errors() -> None:
    blank = np.zeros((4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="blur direction"):
        feather_mask(blank, 4, "sideways")
    with pytest.raises(ValueError, match="negative"):
        feather_mask(blank, -1, "center")


# ======================================================================
# Preview sheet (contact_sheet)                                           #
# ======================================================================


def _tile(height: int, width: int, value: int,
          channels: int = 3) -> np.ndarray:
    """A uniform HWC uint8 tile."""
    return np.full((height, width, channels), value, dtype=np.uint8)


def test_contact_sheet_single_tile_is_the_tile() -> None:
    tile = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    sheet = contact_sheet([tile])
    assert sheet.dtype == np.uint8
    assert sheet.shape == (2 + 2 * SHEET_GAP, 3 + 2 * SHEET_GAP, 3)
    np.testing.assert_array_equal(
        sheet[SHEET_GAP:-SHEET_GAP, SHEET_GAP:-SHEET_GAP], tile
    )
    # Nothing resampled: the tile keeps its exact pixels.
    assert (sheet[: SHEET_GAP].sum(), sheet[-SHEET_GAP:].sum()) == (0, 0)


def test_contact_sheet_takes_float_frames() -> None:
    """Float frames in [0, 255] — the pack's numpy convention — round."""
    tile = np.full((2, 2, 3), 127.6, dtype=np.float32)
    sheet = contact_sheet([tile])
    assert (sheet[SHEET_GAP:-SHEET_GAP, SHEET_GAP:-SHEET_GAP] == 128).all()
    # Values outside the range clip instead of wrapping.
    hot = np.full((2, 2, 3), 300.0, dtype=np.float32)
    assert (contact_sheet([hot])[SHEET_GAP:-SHEET_GAP, SHEET_GAP:-SHEET_GAP]
            == 255).all()


def test_contact_sheet_square_tiles_fill_a_near_square_grid() -> None:
    tiles = [_tile(4, 4, value) for value in (10, 20, 30, 40, 50)]
    sheet = contact_sheet(tiles, gap=0)
    # Five square tiles: three per row, two rows, row-major.
    assert sheet.shape == (8, 12, 3)
    for index, tile in enumerate(tiles):
        if index < 3:
            top, left = 0, index * 4
        else:
            # The two-tile row is 8 wide: centred, 2 in from the left.
            top, left = 4, 2 + (index - 3) * 4
        np.testing.assert_array_equal(
            sheet[top : top + 4, left : left + 4], tile
        )
    # What is left of the second row stays black.
    assert (sheet[4:, :2] == 0).all() and (sheet[4:, 10:] == 0).all()


def test_contact_sheet_shapes_the_grid_after_the_tile_aspect() -> None:
    """The sheet comes out roughly square: wide tiles stack, tall ones
    go side by side, and a few tiles never stretch it thin."""
    wide = contact_sheet([_tile(2, 8, value) for value in (10, 20, 30)], gap=0)
    assert wide.shape == (6, 8, 3)
    tall = contact_sheet([_tile(8, 2, value) for value in (10, 20, 30)], gap=0)
    assert tall.shape == (8, 6, 3)


def test_contact_sheet_centers_smaller_tiles_on_their_row() -> None:
    sheet = contact_sheet([_tile(4, 4, 9), _tile(2, 2, 7)], gap=0)
    assert sheet.shape == (4, 6, 3)
    np.testing.assert_array_equal(sheet[:, :4], _tile(4, 4, 9))
    rest = sheet[:, 4:]
    assert (rest[1:3, :2] == 7).all()
    assert rest.sum() == 7 * 12  # only the tile carries colour


def test_contact_sheet_centers_short_rows_in_the_sheet() -> None:
    """Three tiles per row here; the short last row sits in the middle."""
    tiles = [_tile(2, 2, value) for value in (10, 20, 30, 40, 50)]
    sheet = contact_sheet(tiles, gap=4)
    # Rows 14 wide (2 + 4 + 2 + 4 + 2), two of them.
    assert sheet.shape == (4 + 2 + 4 + 2 + 4, 4 + 14 + 4, 3)
    for index, tile in enumerate(tiles):
        if index < 3:
            top, left = 4, 4 + index * 6
        else:
            # The two-tile row is 8 wide: centred, 3 in from the left.
            top, left = 10, 4 + 3 + (index - 3) * 6
        np.testing.assert_array_equal(
            sheet[top : top + 2, left : left + 2], tile
        )
    # The margin around stays black.
    assert (sheet[:4].sum(), sheet[-4:].sum()) == (0, 0)
    assert (sheet[:, :4].sum(), sheet[:, 18:].sum()) == (0, 0)


def test_contact_sheet_keeps_a_margin_around_and_between_tiles() -> None:
    sheet = contact_sheet([_tile(2, 2, 200), _tile(2, 2, 200)], gap=3)
    assert sheet.shape == (8, 13, 3)
    lit = (sheet > 0).all(axis=-1)
    # Tiles in rows 3..5 and in columns 3..5 and 8..10; all the rest
    # of the margin and the gap between the tiles stay black.
    assert not lit[[0, 1, 2, 5, 6, 7]].any()
    assert not lit[:, [0, 1, 2, 5, 6, 7, 10, 11, 12]].any()
    assert lit[3:5, 3:5].all() and lit[3:5, 8:10].all()


@pytest.mark.parametrize(
    "tiles",
    [
        [],
        [_tile(0, 4, 1)],
        [_tile(4, 0, 1)],
        [_tile(4, 4, 1), _tile(4, 4, 1, channels=4)],
        [np.zeros((4, 4), dtype=np.uint8)],
    ],
)
def test_contact_sheet_rejects_unusable_tiles(tiles: list) -> None:
    with pytest.raises(ValueError, match="contact_sheet"):
        contact_sheet(tiles)


def test_contact_sheet_rejects_a_negative_gap() -> None:
    with pytest.raises(ValueError, match="gap"):
        contact_sheet([_tile(4, 4, 1)], gap=-1)


# ======================================================================
# Node contract and runtime-independent helpers                          #
# ======================================================================


def test_node_is_registered_as_an_output_node() -> None:
    assert BundleDetailerNode.OUTPUT_NODE is True
    assert BundleDetailerNode.RETURN_TYPES == ("IMAGE",)
    assert BundleDetailerNode.RETURN_NAMES == ("image",)
    assert BundleDetailerNode.CATEGORY == "Lukutar/Bundle"
    assert BundleDetailerNode.FUNCTION == "detail"


def test_node_inputs_follow_k_sampler_bundle_plus_inpaint() -> None:
    inputs = BundleDetailerNode.INPUT_TYPES()
    required = inputs["required"]
    # The KSampler (Bundle) generation parameters...
    for name in ("seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"):
        assert name in required, name
    assert required["seed"][1]["control_after_generate"] is True
    # ...plus the inpaint parameters, in order after them.
    inpaint = [
        "resize_size",
        "resize_side",
        "upscale_method",
        "blur",
        "blur_direction",
        "cycle",
    ]
    assert list(required)[-len(inpaint):] == inpaint
    assert required["resize_size"][1]["default"] == DEFAULT_RESIZE_SIZE == 1024
    assert required["resize_side"][0] == list(RESIZE_SIDES)
    assert required["resize_side"][1]["default"] == DEFAULT_RESIZE_SIDE
    assert required["upscale_method"][0] == list(UPSCALE_METHODS) == [
        "nearest-exact",
        "bilinear",
        "area",
        "bicubic",
        "lanczos",
    ]
    assert required["upscale_method"][1]["default"] == DEFAULT_UPSCALE_METHOD
    assert required["blur"][1]["default"] == DEFAULT_BLUR
    assert required["blur"][1]["min"] == 0.0
    assert required["blur_direction"][0] == list(BLUR_DIRECTIONS) == [
        "center",
        "inward",
        "outward",
    ]
    assert required["blur_direction"][1]["default"] == DEFAULT_BLUR_DIRECTION
    assert required["cycle"][1]["default"] == 1
    assert required["cycle"][1]["min"] == 1


def test_node_sockets() -> None:
    inputs = BundleDetailerNode.INPUT_TYPES()
    assert set(inputs["optional"]) == {"annotations", "upscale_model"}
    assert inputs["optional"]["annotations"][0] == "ANNOTATIONS"
    assert inputs["optional"]["upscale_model"][0] == "UPSCALE_MODEL"
    assert inputs["hidden"] == {
        "prompt": "PROMPT",
        "extra_pnginfo": "EXTRA_PNGINFO",
    }


def test_engine_options_read_from_loader_bundle() -> None:
    bundle = {BUNDLE_TOKEN_NORM_KEY: "mean", BUNDLE_WEIGHT_INTERP_KEY: "A1111"}
    assert _engine_options(bundle) == ("mean", "A1111")


def test_engine_options_of_packed_bundle_are_native() -> None:
    assert _engine_options({}) == (
        PACKED_TOKEN_NORMALIZATION,
        PACKED_WEIGHT_INTERPRETATION,
    )
    assert _engine_options({BUNDLE_TOKEN_NORM_KEY: "mean"}) == (
        PACKED_TOKEN_NORMALIZATION,
        PACKED_WEIGHT_INTERPRETATION,
    )


def test_engine_options_reject_unknown_option() -> None:
    bundle = {BUNDLE_TOKEN_NORM_KEY: "bogus", BUNDLE_WEIGHT_INTERP_KEY: "comfy"}
    with pytest.raises(ValueError, match="token normalization"):
        _engine_options(bundle)


def test_vae_multiple_reads_the_compression() -> None:
    class Squared:
        def spacial_compression_encode(self) -> int:
            return 16

    assert _vae_multiple(Squared()) == 16
    assert _vae_multiple(types.SimpleNamespace(downscale_ratio=8)) == 8


def test_vae_multiple_falls_back_to_eight() -> None:
    class Broken:
        def spacial_compression_encode(self) -> int:
            raise RuntimeError("not initialised")

    dynamic = types.SimpleNamespace(downscale_ratio=lambda a: a // 4)
    assert _vae_multiple(Broken()) == 8
    assert _vae_multiple(dynamic) == 8
    assert _vae_multiple(types.SimpleNamespace(downscale_ratio=(1, 8, 8))) == 8
    assert _vae_multiple(object()) == 8


def test_crop_bounds_scales_and_clamps() -> None:
    # SEGS canvas half the frame size: coordinates double.
    assert _crop_bounds([8, 8, 56, 56], 2.0, 2.0, WIDTH, HEIGHT) == (
        16, 16, 96, 64,
    )
    assert _crop_bounds([0, 0, 100, 70], 1.0, 1.0, WIDTH, HEIGHT) == (
        0, 0, WIDTH, HEIGHT,
    )


def test_crop_bounds_unreadable_region() -> None:
    assert _crop_bounds(None, 1.0, 1.0, WIDTH, HEIGHT) == (0, 0, 0, 0)
    assert _crop_bounds([1, 2], 1.0, 1.0, WIDTH, HEIGHT) == (0, 0, 0, 0)


# ======================================================================
# Tensor pipeline over a fake runtime (needs torch)                      #
# ======================================================================

_UNSET = object()


def _segment(
    label: str = "face",
    crop_region: list[int] | None = None,
    cropped_mask: object = _UNSET,
) -> collections.namedtuple:
    """One Impact-Pack-style SEG: a 48x48 crop at (8, 8) of the frame
    whose 32x32 mask square sits at (16, 16)..(48, 48) in frame pixels.

    Args:
        label: The SEG label.
        crop_region: Crop [x1, y1, x2, y2]; the default 48x48 region.
        cropped_mask: The crop-sized mask; the default square mask,
            ``None`` for a segment without a mask.
    """
    if crop_region is None:
        crop_region = [8, 8, 56, 56]
    if cropped_mask is _UNSET:
        cropped_mask = np.zeros((48, 48), dtype=np.float32)
        cropped_mask[8:40, 8:40] = 1.0
    seg_type = collections.namedtuple(
        "SEG",
        [
            "cropped_image",
            "cropped_mask",
            "confidence",
            "crop_region",
            "bbox",
            "label",
            "control_net_wrapper",
        ],
    )
    return seg_type(
        cropped_image=None,
        cropped_mask=cropped_mask,
        confidence=np.array([0.9], dtype=np.float32),
        crop_region=crop_region,
        bbox=[16.0, 16.0, 48.0, 48.0],
        label=label,
        control_net_wrapper=None,
    )


def _frame(torch: types.ModuleType) -> object:
    """A 1x64x96 IMAGE tensor: a diagonal ramp, so every pixel differs
    from its neighbours and nothing saturates."""
    ys = torch.linspace(0.0, 1.0, HEIGHT)
    xs = torch.linspace(0.0, 1.0, WIDTH)
    base = (ys[:, None] + xs[None, :]) * 0.25
    return torch.stack([base, base * 0.8, 1.0 - base], dim=-1)[None]


def _segs(*segments, canvas: tuple[int, int] = (HEIGHT, WIDTH)) -> tuple:
    """A SEGS payload carrying `segments` on a `canvas`."""
    return canvas, list(segments)


class _FakeComfyUtils:
    """The ``comfy.utils`` pieces the node uses."""

    PROGRESS_BAR_ENABLED = False

    class ProgressBar:
        def __init__(self, total: int) -> None:
            self.total = total
            self.last_step = 0

        def update_absolute(self, step: int, total: int = 0,
                            preview: object = None) -> None:
            self.last_step = step

    @staticmethod
    def common_upscale(samples: object, width: int, height: int,
                       method: str, crop: str) -> object:
        torch = pytest.importorskip("torch")
        # The real lanczos goes through numpy, which refuses tensors
        # that carry a grad history.
        assert not samples.requires_grad, "resampler got a grad tensor"
        mode = "bicubic" if method == "lanczos" else method
        return torch.nn.functional.interpolate(
            samples, size=(height, width), mode=mode, align_corners=False
        )


class _FakeSample:
    """``comfy.sample`` stand-in: records every call and repaints the
    whole crop (latent + 2 decodes past white), so that the mask shows
    up only through the node's own blending."""

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.bars: list[int] = []

    @staticmethod
    def prepare_noise(latent_image: object, seed: int,
                      noise_inds: object = None) -> object:
        torch = pytest.importorskip("torch")
        generator = torch.Generator().manual_seed(int(seed))
        return torch.randn(latent_image.shape, generator=generator)

    def sample(self, model, noise, steps, cfg, sampler_name, scheduler,
               positive, negative, latent_image, **kwargs) -> object:
        self.calls.append(
            {
                "steps": steps,
                "cfg": cfg,
                "sampler": sampler_name,
                "scheduler": scheduler,
                "positive": positive,
                "negative": negative,
                "latent_hw": tuple(latent_image.shape[-2:]),
                "noise_mask": kwargs["noise_mask"],
                "denoise": kwargs["denoise"],
                "seed": kwargs["seed"],
            }
        )
        for step in range(steps):
            kwargs["callback"](step, latent_image, None, steps)
        return latent_image + 2.0


class _FakeVAE:
    """Pixel <-> latent by 8x nearest resampling; the 4th latent
    channel is padding."""

    def __init__(self) -> None:
        self.encoded: list[tuple[int, int]] = []
        self.decoded = 0

    @staticmethod
    def spacial_compression_encode() -> int:
        return 8

    def encode(self, pixels) -> object:
        torch = pytest.importorskip("torch")
        self.encoded.append((pixels.shape[1], pixels.shape[2]))
        small = pixels[:, ::8, ::8, :].movedim(-1, 1)
        pad = small[:, :1] * 0.0
        return torch.cat([small, pad], dim=1)

    def decode(self, samples) -> object:
        self.decoded += 1
        big = samples[:, :3].repeat_interleave(8, -2).repeat_interleave(8, -1)
        # Like a real decoder outside torch.inference_mode(): the
        # output carries a grad history.
        return big.movedim(1, -1).requires_grad_()


class _FakeUpscaler:
    """A 2x "upscale model" behind the registry entry the node
    delegates to."""

    scale = 2
    inputs: list[tuple[int, int]] = []

    @classmethod
    def model(cls) -> object:
        return types.SimpleNamespace(scale=cls.scale)

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch) -> None:
        cls.inputs = []

        def upscale(model, image):
            torch = pytest.importorskip("torch")
            assert model.scale == cls.scale
            assert not image.requires_grad, "upscale model got a grad tensor"
            cls.inputs.append((image.shape[1], image.shape[2]))
            return (
                torch.nn.functional.interpolate(
                    image.movedim(-1, 1), scale_factor=cls.scale
                )
                .movedim(1, -1)
            )

        node = type(
            "ImageUpscaleWithModel", (), {"upscale": staticmethod(upscale)}
        )
        monkeypatch.setattr(
            node_mod,
            "comfy_nodes",
            types.SimpleNamespace(
                NODE_CLASS_MAPPINGS={"ImageUpscaleWithModel": node}
            ),
        )


class _Runtime:
    """Fake ComfyUI pieces installed into the node module."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.torch = pytest.importorskip("torch")
        self.bundle = _bundle()
        self.sample = _FakeSample()
        self.vae: _FakeVAE = self.bundle["vae"]
        self.encoded_prompts: list[tuple[str, str, str]] = []
        # Whole-image temp previews of the no-segment fallback.
        self.saved: list[object] = []
        # Per-segment previews: the crops handed to the saver, the base
        # name they were saved under and the ui refs returned.
        self.segment_crops: list[list[np.ndarray]] = []
        self.segment_bases: list[str] = []
        self.segment_refs: list[list[dict[str, str]]] = []
        # Final preview frames: whole-image tensors and segment sheets.
        self.pushed: list[object] = []
        self.sheets: list[tuple[object, str]] = []
        self.bar_total: list[int] = []
        monkeypatch.setattr(node_mod, "comfy_utils", _FakeComfyUtils)
        monkeypatch.setattr(node_mod, "comfy_sample", self.sample)
        monkeypatch.setattr(node_mod, "latent_preview", None)
        monkeypatch.setattr(
            node_mod, "encode_conditioning", self._encode_conditioning
        )
        monkeypatch.setattr(
            node_mod,
            "save_temp_previews",
            lambda images, png_info=None: self.saved.append(images)
            or [{"filename": "tmp.png", "subfolder": "", "type": "temp"}],
        )
        monkeypatch.setattr(
            node_mod, "_save_temp_previews", self._save_segment_previews
        )
        monkeypatch.setattr(
            node_mod,
            "_push_final_preview",
            lambda pbar, images: self.pushed.append(images),
        )
        monkeypatch.setattr(
            node_mod,
            "_push_preview",
            lambda pbar, pil_image, owner: self.sheets.append(
                (pil_image, owner)
            ),
        )
        # Pillow stand-in: the sheet reaches the preview channel as the
        # plain array it was built from.
        monkeypatch.setattr(
            node_mod,
            "Image",
            types.SimpleNamespace(fromarray=np.asarray),
        )

    def _save_segment_previews(
        self, frames: list[np.ndarray], base: str = None, png_info=None
    ) -> list[dict[str, str]]:
        self.segment_crops.append(frames)
        self.segment_bases.append(base)
        refs = [
            {"filename": f"{base}_{number}", "subfolder": "", "type": "temp"}
            for number in range(1, len(frames) + 1)
        ]
        self.segment_refs.append(refs)
        return refs

    def _encode_conditioning(self, clip, text, token_norm, weight_interp):
        self.encoded_prompts.append((text, token_norm, weight_interp))
        return f"COND({text})"


def _bundle(**overrides) -> dict:
    """A loader-shaped bundle over a fake VAE."""
    bundle = {
        "model": types.SimpleNamespace(
            load_device="cpu",
            model=types.SimpleNamespace(latent_format=None),
        ),
        "clip": object(),
        "vae": _FakeVAE(),
        "pos_cond": "BASE_POS",
        "neg_cond": "BASE_NEG",
        "latent": {},
        "img": None,
        BUNDLE_TOKEN_NORM_KEY: "mean",
        BUNDLE_WEIGHT_INTERP_KEY: "comfy",
    }
    bundle.update(overrides)
    return bundle


def _run(runtime: _Runtime, image, segs, **overrides):
    """Run the node over `segs` with the fake runtime; the runtime's
    bundle is used unless another one is passed."""
    kwargs: dict = {
        "image": image,
        "segs": segs,
        "bundle": runtime.bundle,
        "seed": 7,
        "steps": 3,
        "cfg": 6.0,
        "sampler_name": "euler",
        "scheduler": "normal",
        "denoise": 0.5,
        "resize_size": 64,
        "resize_side": "max side",
        "upscale_method": "lanczos",
        "blur": 4,
        "blur_direction": "center",
        "cycle": 1,
    }
    kwargs.update(overrides)
    return BundleDetailerNode().detail(**kwargs)


def test_pipeline_repaints_inside_the_mask_only(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    (out,) = _run(runtime, image, _segs(_segment()))["result"]

    assert out.shape == image.shape
    assert out.dtype == torch.float32
    # The decoder's grad history must not leak into the result.
    assert not out.requires_grad
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    # Mask centre: repainted.
    torch.testing.assert_close(out[0, 32, 32], torch.ones(3))
    # Outside the crop and far from the soft edge: untouched.
    torch.testing.assert_close(out[0, 32, 70], image[0, 32, 70])
    torch.testing.assert_close(out[0, 2, 2], image[0, 2, 2])
    torch.testing.assert_close(out[0, 9, 9], image[0, 9, 9])


@pytest.mark.parametrize("blur", [0.0, 8.0])
@pytest.mark.parametrize("direction", BLUR_DIRECTIONS)
def test_pipeline_blends_through_the_feathered_mask(
    monkeypatch, blur: float, direction: str
) -> None:
    """Outside the crop nothing changes; inside, the repainted crop
    takes over exactly where the feathered mask says so."""
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    (out,) = _run(
        runtime, image, _segs(_segment()), blur=blur, blur_direction=direction,
    )["result"]

    segment = _segment()
    soft = torch.from_numpy(
        feather_mask(np.asarray(segment.cropped_mask), blur, direction)
    )[..., None]
    expected = image.clone()
    expected[0, 8:56, 8:56] = (
        image[0, 8:56, 8:56] * (1.0 - soft) + soft
    )
    torch.testing.assert_close(out, expected)
    assert runtime.vae.decoded == 1


def test_pipeline_blur_directions_place_the_soft_edge(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    original = float(image[0, 28, 48, 0])  # first column right of the mask

    def value(direction: str, x: int) -> float:
        (out,) = _run(
            runtime, image, _segs(_segment()),
            blur=8, blur_direction=direction,
        )["result"]
        return float(out[0, 28, x, 0])

    # Just outside the mask (x = 48): inward leaves the original,
    # center takes a little, outward takes almost all.
    assert value("inward", 48) == pytest.approx(original, abs=1e-6)
    assert original < value("center", 48) < value("outward", 48)
    assert value("outward", 48) > 0.8
    # Just inside the mask (x = 47): the same order; outward is full.
    assert value("inward", 47) < value("center", 47) < 1.0
    assert value("outward", 47) == pytest.approx(1.0, abs=1e-5)


def test_pipeline_passes_sampler_settings_and_mask(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    _run(
        runtime, _frame(runtime.torch), _segs(_segment()),
        steps=4, cfg=6.5, sampler_name="dpmpp_2m", scheduler="karras",
        denoise=0.35,
    )
    (call,) = runtime.sample.calls
    assert call["steps"] == 4
    assert call["cfg"] == 6.5
    assert call["sampler"] == "dpmpp_2m"
    assert call["scheduler"] == "karras"
    assert call["denoise"] == 0.35
    assert call["negative"] == "BASE_NEG"
    assert call["positive"] == "BASE_POS"  # no annotations: bundle prompt
    assert call["seed"] == 7
    # 48 px crop brought to 64 (resize_size): the latent and the noise
    # mask follow the crop.
    assert call["latent_hw"] == (8, 8)
    assert tuple(call["noise_mask"].shape) == (1, 1, 64, 64)
    assert float(call["noise_mask"][0, 0, 32, 32]) == pytest.approx(1.0)
    assert float(call["noise_mask"][0, 0, 2, 2]) == 0.0
    assert runtime.vae.encoded == [(64, 64)]
    assert runtime.vae.decoded == 1


def test_pipeline_builds_per_label_prompts_in_prompt_order(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    annotations = parse_annotated_prompt(
        "masterpiece, |face:blue eyes|, |hand:gloves|, |hand,face:solo|"
    )
    segs = _segs(_segment("face"), _segment("hand,face"), _segment(label=""))
    _run(runtime, _frame(runtime.torch), segs, annotations=annotations)

    # One encoding per distinct label set; unlabelled uses the bundle.
    assert runtime.encoded_prompts == [
        ("masterpiece, blue eyes, solo", "mean", "comfy"),
        ("masterpiece, blue eyes, gloves, solo", "mean", "comfy"),
    ]
    assert [call["positive"] for call in runtime.sample.calls] == [
        "COND(masterpiece, blue eyes, solo)",
        "COND(masterpiece, blue eyes, gloves, solo)",
        "BASE_POS",
    ]


def test_pipeline_logs_labels_and_prompt(monkeypatch, caplog) -> None:
    runtime = _Runtime(monkeypatch)
    annotations = parse_annotated_prompt("quality, |face:eyes|")
    with caplog.at_level(logging.INFO, logger=node_mod.logger.name):
        _run(
            runtime, _frame(runtime.torch), _segs(_segment("face")),
            annotations=annotations,
        )
        assert "labels=[face] prompt='quality, eyes'" in caplog.text
        caplog.clear()
        _run(runtime, _frame(runtime.torch), _segs(_segment(label="")))
        assert f"labels=[-] prompt={BASE_PROMPT_LOG!r}" in caplog.text


def test_pipeline_warns_about_labels_missing_from_the_annotation(
    monkeypatch, caplog
) -> None:
    runtime = _Runtime(monkeypatch)
    annotations = parse_annotated_prompt("quality, |face:eyes|")
    with caplog.at_level(logging.WARNING, logger=node_mod.logger.name):
        _run(
            runtime, _frame(runtime.torch), _segs(_segment("nose")),
            annotations=annotations,
        )
    assert "'nose'" in caplog.text and "no content in the annotation" in caplog.text
    assert runtime.encoded_prompts == [("quality", "mean", "comfy")]


def test_pipeline_segment_labelled_all_takes_the_whole_prompt(
    monkeypatch, caplog
) -> None:
    """`all` on a segment — alone or next to other labels — is the
    whole annotated prompt, encoded once, and never 'missing'."""
    runtime = _Runtime(monkeypatch)
    annotations = parse_annotated_prompt("quality, |face:eyes| |hand:gloves|")
    segs = _segs(_segment("all"), _segment("all,face"), _segment("face"))
    with caplog.at_level(logging.INFO, logger=node_mod.logger.name):
        _run(runtime, _frame(runtime.torch), segs, annotations=annotations)

    assert [call["positive"] for call in runtime.sample.calls] == [
        "COND(quality, eyes, gloves)",
        "COND(quality, eyes, gloves)",
        "COND(quality, eyes)",
    ]
    # Encoded per label set, the same whole prompt for `all` and `all,face`.
    assert [text for text, _, _ in runtime.encoded_prompts] == [
        "quality, eyes, gloves",
        "quality, eyes, gloves",
        "quality, eyes",
    ]
    assert "labels=[all] prompt='quality, eyes, gloves'" in caplog.text
    assert "labels=[all, face] prompt='quality, eyes, gloves'" in caplog.text
    assert "no content in the annotation" not in caplog.text


def test_pipeline_all_needs_no_unmarked_text(monkeypatch, caplog) -> None:
    """Without unmarked text `all` is still every group, not an error."""
    runtime = _Runtime(monkeypatch)
    annotations = parse_annotated_prompt("|face:eyes| |hand:gloves|")
    with caplog.at_level(logging.WARNING, logger=node_mod.logger.name):
        _run(
            runtime, _frame(runtime.torch), _segs(_segment("all")),
            annotations=annotations,
        )
    assert runtime.encoded_prompts == [("eyes, gloves", "mean", "comfy")]
    assert "no content in the annotation" not in caplog.text


def test_pipeline_cycle_grows_the_working_size_linearly(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    _run(runtime, _frame(runtime.torch), _segs(_segment()), cycle=3)

    # 48 -> 64 over three steps: 1.11, 1.22, 1.33 of 48, rounded up to 8.
    assert runtime.vae.encoded == [(56, 56), (64, 64), (64, 64)]
    assert [call["seed"] for call in runtime.sample.calls] == [7, 8, 9]


def test_pipeline_seeds_are_distinct_per_segment_and_frame(
    monkeypatch,
) -> None:
    runtime = _Runtime(monkeypatch)
    image = _frame(runtime.torch).repeat(3, 1, 1, 1)
    (out,) = _run(runtime, image, _segs(_segment(), _segment()), cycle=2)["result"]
    assert out.shape[0] == 3
    seeds = [call["seed"] for call in runtime.sample.calls]
    assert len(seeds) == 12 and len(set(seeds)) == 12


def test_pipeline_every_frame_gets_the_same_segments(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch).repeat(2, 1, 1, 1)
    (out,) = _run(runtime, image, _segs(_segment()))["result"]
    assert out.shape[0] == 2
    assert len(runtime.sample.calls) == 2
    for frame in out:
        torch.testing.assert_close(frame[32, 32], torch.ones(3))


def test_pipeline_skips_segments_without_usable_mask(
    monkeypatch, caplog
) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    empty = np.zeros((48, 48), dtype=np.float32)
    with caplog.at_level(logging.INFO, logger=node_mod.logger.name):
        (out,) = _run(
            runtime, image,
            _segs(_segment(cropped_mask=None), _segment(cropped_mask=empty)),
        )["result"]
    assert runtime.sample.calls == []
    torch.testing.assert_close(out, image)
    assert "no usable crop or mask" in caplog.text
    assert "empty mask" in caplog.text


def test_pipeline_skips_a_mask_erased_by_the_inward_blur(
    monkeypatch, caplog
) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    thin = np.zeros((48, 48), dtype=np.float32)
    thin[20:24, 8:40] = 1.0
    with caplog.at_level(logging.WARNING, logger=node_mod.logger.name):
        (out,) = _run(
            runtime, image, _segs(_segment(cropped_mask=thin)),
            blur=64, blur_direction="inward",
        )["result"]
    assert runtime.sample.calls == []
    torch.testing.assert_close(out, image)
    assert "vanished" in caplog.text


def test_pipeline_without_segments_previews_the_whole_image(
    monkeypatch,
) -> None:
    """Nothing to refine: the image is the preview, as KSampler
    (Bundle) shows it — a temp file and the final preview frame."""
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    result = _run(runtime, image, _segs())
    assert runtime.sample.calls == []
    (out,) = result["result"]
    torch.testing.assert_close(out, image)
    assert len(result["ui"]["images"]) == 1
    assert runtime.segment_crops == []
    (saved,) = runtime.saved
    torch.testing.assert_close(saved, out)
    (pushed,) = runtime.pushed
    torch.testing.assert_close(pushed, out)
    assert runtime.sheets == []


def test_pipeline_previews_each_refined_segment(monkeypatch) -> None:
    """One temp file per refined segment — its crop region of the
    finished frame — and one sheet of them as the final preview frame,
    instead of the whole image."""
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    frames_of = pytest.importorskip(
        "comfyui_lukutar_nodes.utils.images"
    ).tensor_to_frames
    image = _frame(torch)
    # Two disjoint regions, 40x48 and 48x48: one per segment, in
    # processing order.
    regions = ([8, 8, 48, 56], [48, 8, 96, 56])
    result = _run(
        runtime,
        image,
        _segs(
            _segment("face", crop_region=regions[0]),
            _segment("hand", crop_region=regions[1]),
        ),
        blur=0,
    )
    (out,) = result["result"]

    assert result["ui"]["images"] == [
        {"filename": "segs_detailer_1", "subfolder": "", "type": "temp"},
        {"filename": "segs_detailer_2", "subfolder": "", "type": "temp"},
    ]
    assert runtime.segment_bases == [PREVIEW_BASE]
    (crops,) = runtime.segment_crops
    assert len(crops) == 2
    for crop, (x1, y1, x2, y2) in zip(crops, regions, strict=True):
        expected = frames_of(out[:, y1:y2, x1:x2, :3])[0]
        assert crop.shape == (y2 - y1, x2 - x1, 3)
        np.testing.assert_allclose(crop, expected)
    # The whole image is neither saved nor shown any more.
    assert runtime.saved == [] and runtime.pushed == []

    ((sheet, owner),) = runtime.sheets
    assert owner == "Detailer (Bundle)"
    assert sheet.dtype == np.uint8
    # Both crops side by side in one row at their own pixel size, a
    # margin around and between them.
    assert sheet.shape == (48 + 16, 40 + 48 + 8 + 16, 3)
    np.testing.assert_array_equal(
        sheet[SHEET_GAP : SHEET_GAP + 48, 8 : 8 + 40],
        crops[0].round().astype(np.uint8),
    )
    np.testing.assert_array_equal(
        sheet[SHEET_GAP : SHEET_GAP + 48, 8 + 48 : 8 + 48 + 48],
        crops[1].round().astype(np.uint8),
    )
    assert (sheet[:SHEET_GAP].sum(), sheet[-SHEET_GAP:].sum()) == (0, 0)
    assert (sheet[:, 48:56].sum(), sheet[:, -8:].sum()) == (0, 0)


def test_pipeline_previews_carry_the_prompt_metadata(monkeypatch) -> None:
    """The hidden prompt/workflow inputs reach the segment previews."""
    runtime = _Runtime(monkeypatch)
    captured: list[object] = []

    def saver(frames, base=None, png_info=None):
        captured.append(png_info)
        return [{"filename": "tmp.png", "subfolder": "", "type": "temp"}]

    monkeypatch.setattr(node_mod, "_save_temp_previews", saver)
    monkeypatch.setattr(
        node_mod,
        "_build_png_info",
        lambda prompt, extra_pnginfo: (prompt, extra_pnginfo),
    )
    result = _run(
        runtime,
        _frame(runtime.torch),
        _segs(_segment()),
        prompt={"graph": {}},
        extra_pnginfo={"workflow": {"nodes": []}},
    )
    assert len(result["ui"]["images"]) == 1
    assert captured == [({"graph": {}}, {"workflow": {"nodes": []}})]


def test_pipeline_previews_one_crop_per_segment_and_frame(monkeypatch) -> None:
    """Cycle passes do not multiply previews; a batch previews every
    frame's segments, frame by frame."""
    runtime = _Runtime(monkeypatch)
    image = _frame(runtime.torch).repeat(2, 1, 1, 1)
    (out,) = _run(runtime, image, _segs(_segment()), cycle=3)["result"]
    assert out.shape[0] == 2
    (crops,) = runtime.segment_crops
    assert len(crops) == 2
    assert crops[0].shape == crops[1].shape == (48, 48, 3)
    # The frames are identical, so are their previews.
    np.testing.assert_array_equal(crops[0], crops[1])


def test_pipeline_does_not_preview_skipped_segments(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    result = _run(
        runtime,
        _frame(runtime.torch),
        _segs(_segment(), _segment("hand", cropped_mask=None)),
    )
    assert len(result["ui"]["images"]) == 1
    (crops,) = runtime.segment_crops
    assert len(crops) == 1


def test_pipeline_survives_a_failing_segment_preview_saver(
    monkeypatch, caplog
) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)

    def broken(frames, base=None, png_info=None):
        raise OSError("disk full")

    monkeypatch.setattr(node_mod, "_save_temp_previews", broken)
    with caplog.at_level(logging.ERROR, logger=node_mod.logger.name):
        result = _run(runtime, image, _segs(_segment()))
    (out,) = result["result"]
    # The run itself is complete: the segment was repainted and the
    # sheet still replaced the last latent frame.
    torch.testing.assert_close(out[0, 32, 32], torch.ones(3))
    assert "ui" in result and result["ui"]["images"] == []
    assert "temp preview save failed" in caplog.text
    assert len(runtime.sheets) == 1


def test_pipeline_survives_a_failing_preview_sheet(monkeypatch, caplog) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch

    def broken(tiles, gap=0):
        raise ValueError("no sheet today")

    monkeypatch.setattr(node_mod, "contact_sheet", broken)
    with caplog.at_level(logging.ERROR, logger=node_mod.logger.name):
        result = _run(runtime, _frame(torch), _segs(_segment()))
    # The files are still there; only the final frame is missing.
    assert len(result["ui"]["images"]) == 1
    assert runtime.sheets == []
    assert "preview sheet failed" in caplog.text


def test_pipeline_keeps_the_alpha_channel(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = torch.cat(
        [_frame(torch), torch.full((1, HEIGHT, WIDTH, 1), 0.25)], dim=-1
    )
    (out,) = _run(runtime, image, _segs(_segment()))["result"]
    assert out.shape[-1] == 4
    torch.testing.assert_close(out[..., 3], image[..., 3])
    torch.testing.assert_close(out[..., :3][0, 32, 32], torch.ones(3))


def test_pipeline_rescales_segs_from_a_smaller_canvas(monkeypatch) -> None:
    """SEGS detected on a half-size copy of the image still land."""
    runtime = _Runtime(monkeypatch)
    torch = runtime.torch
    image = _frame(torch)
    mask = np.zeros((24, 24), dtype=np.float32)
    mask[4:20, 4:20] = 1.0
    # Crop [4, 4, 28, 28] on a 32x48 canvas = [8, 8, 56, 56] on the
    # 64x96 frame; the mask doubles with it (frame 16..40 again).
    (out,) = _run(
        runtime, image,
        _segs(
            _segment(crop_region=[4, 4, 28, 28], cropped_mask=mask),
            canvas=(HEIGHT // 2, WIDTH // 2),
        ),
    )["result"]
    assert runtime.vae.encoded == [(64, 64)]
    torch.testing.assert_close(out[0, 32, 32], torch.ones(3))
    torch.testing.assert_close(out[0, 40, 4], image[0, 40, 4])


def test_pipeline_crop_already_at_target_keeps_its_size(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    # 48 px crop, resize_size 32: no downscale, nothing to round up.
    _run(runtime, _frame(runtime.torch), _segs(_segment()), resize_size=32)
    assert runtime.vae.encoded == [(48, 48)]


def test_pipeline_upscale_model_replaces_the_resize(monkeypatch) -> None:
    _FakeUpscaler.install(monkeypatch)
    runtime = _Runtime(monkeypatch)
    # 48 -> 64 with a 2x model: too big to pre-fit (64 / 2 = 32 < 48),
    # so the model runs on the crop and its 96 px output is fitted.
    _run(
        runtime, _frame(runtime.torch), _segs(_segment()),
        upscale_model=_FakeUpscaler.model(),
    )
    assert _FakeUpscaler.inputs == [(48, 48)]
    assert runtime.vae.encoded == [(64, 64)]


def test_pipeline_upscale_model_with_a_prefit(monkeypatch) -> None:
    _FakeUpscaler.install(monkeypatch)
    runtime = _Runtime(monkeypatch)
    # A 16 px crop brought to 64: pre-fit to 32 (lanczos), model -> 64.
    small = _segment(
        crop_region=[24, 24, 40, 40],
        cropped_mask=np.ones((16, 16), dtype=np.float32),
    )
    _run(
        runtime, _frame(runtime.torch), _segs(small),
        upscale_model=_FakeUpscaler.model(),
    )
    assert _FakeUpscaler.inputs == [(32, 32)]
    assert runtime.vae.encoded == [(64, 64)]


def test_pipeline_upscale_model_runs_once_per_growing_step(monkeypatch) -> None:
    _FakeUpscaler.install(monkeypatch)
    runtime = _Runtime(monkeypatch)
    _run(
        runtime, _frame(runtime.torch), _segs(_segment()), cycle=3,
        upscale_model=_FakeUpscaler.model(),
    )
    # 48 -> 56 -> 64 -> 64: the last step is a no-op upscaling-wise.
    assert _FakeUpscaler.inputs == [(48, 48), (56, 56)]
    assert runtime.vae.encoded == [(56, 56), (64, 64), (64, 64)]


def test_pipeline_upscale_model_without_scale_fails(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    with pytest.raises(RuntimeError, match="no upscale factor"):
        _run(
            runtime, _frame(runtime.torch), _segs(_segment()),
            upscale_model=types.SimpleNamespace(scale=None),
        )


def test_pipeline_rejects_bad_values(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    image = _frame(runtime.torch)
    with pytest.raises(ValueError, match="upscale method"):
        _run(runtime, image, _segs(_segment()), upscale_method="magic")
    with pytest.raises(ValueError, match="blur direction"):
        _run(runtime, image, _segs(_segment()), blur_direction="up")
    with pytest.raises(ValueError, match="Expected an ANNOTATIONS output"):
        _run(runtime, image, _segs(_segment()), annotations="not annotations")
    with pytest.raises(ValueError, match="Expected a SEGS"):
        _run(runtime, image, "not-a-segs")
    with pytest.raises(RuntimeError, match="missing key"):
        _run(runtime, image, _segs(_segment()), bundle={"model": None})
    with pytest.raises(RuntimeError, match="not a LUKUTAR_BUNDLE"):
        _run(runtime, image, _segs(_segment()), bundle=None)
    assert runtime.sample.calls == []


def test_pipeline_bundle_without_clip_cannot_encode_prompts(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    annotations = parse_annotated_prompt("quality, |face:eyes|")
    with pytest.raises(RuntimeError, match="no CLIP"):
        _run(
            runtime, _frame(runtime.torch), _segs(_segment("face")),
            annotations=annotations, bundle=_bundle(clip=None),
        )


def test_pipeline_requires_the_runtime(monkeypatch) -> None:
    runtime = _Runtime(monkeypatch)
    monkeypatch.setattr(node_mod, "torch", None)
    with pytest.raises(RuntimeError, match="requires the ComfyUI runtime"):
        _run(runtime, _frame(runtime.torch), _segs(_segment()))
