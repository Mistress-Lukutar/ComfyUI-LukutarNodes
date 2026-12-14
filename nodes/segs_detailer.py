'''
File:   segs_detailer.py
Brief:  ComfyUI node that regenerates Impact Pack SEGS segments on an
        image with a checkpoint bundle — per-label prompts from an
        annotation, crop upscaling (resize method or upscale model), a
        feathered inpaint mask and optional size-growing cycles; the
        preview shows the refined segments, not the whole image.
Author: Mistress-Lukutar
Date:   2026-12-14
Version: v0.2.0

The planning (sizes, cycle schedule, mask feathering, the preview
sheet) is torch-free in ``core/segs_detailer.py``; this module holds
the tensor side: crops, VAE encode/decode, sampling with a noise mask,
compositing and the preview.
'''

from __future__ import annotations

import logging
import math
from typing import Any

try:
    import numpy as np  # ComfyUI runtime ships numpy
except ImportError:  # pragma: no cover - exercised only outside runtime
    np = None  # type: ignore[assignment]

try:
    import torch  # ComfyUI runtime only
except ImportError:  # pragma: no cover - exercised only outside runtime
    torch = None  # type: ignore[assignment]

try:
    from PIL import Image  # Pillow from the ComfyUI runtime
except ImportError:  # pragma: no cover - exercised only outside runtime
    Image = None  # type: ignore[assignment]

try:
    import comfy.sample as comfy_sample  # runtime only
    import comfy.samplers as comfy_samplers
    import comfy.utils as comfy_utils
    import latent_preview  # top-level module in the ComfyUI runtime

    import nodes as comfy_nodes  # ComfyUI's own node registry
except ImportError:  # pragma: no cover - exercised only outside runtime
    comfy_sample = None  # type: ignore[assignment]
    comfy_samplers = None  # type: ignore[assignment]
    comfy_utils = None  # type: ignore[assignment]
    latent_preview = None  # type: ignore[assignment]
    comfy_nodes = None  # type: ignore[assignment]

from ..core.prompt_annotator import (
    DEFAULT_LABEL,
    AnnotatedPrompt,
    prompt_for_labels,
)
from ..core.segs_detailer import (
    BLUR_DIRECTIONS,
    DEFAULT_BLUR,
    DEFAULT_BLUR_DIRECTION,
    DEFAULT_RESIZE_SIDE,
    DEFAULT_RESIZE_SIZE,
    DEFAULT_UPSCALE_METHOD,
    RESIZE_SIDES,
    UPSCALE_METHODS,
    contact_sheet,
    crop_scale,
    cycle_sizes,
    feather_mask,
    model_prefactor,
)
from ..core.segs_label_filter import SEG_LABEL_SEPARATOR, split_seg_labels
from ..core.weighted_prompt import validate_options
from .checkpoint_bundle import (
    BUNDLE_TOKEN_NORM_KEY,
    BUNDLE_TYPE,
    BUNDLE_WEIGHT_INTERP_KEY,
    MAX_RESOLUTION,
    _build_png_info,
    _push_final_preview,
    _push_preview,
    encode_conditioning,
    save_temp_previews,
    validate_bundle,
)

try:
    # Both need torch, which the runtime always has.
    from ..utils.images import tensor_to_frames
    from .segs_label_filter import _save_temp_previews
except ImportError:  # pragma: no cover - exercised only outside runtime
    tensor_to_frames = None  # type: ignore[assignment]
    _save_temp_previews = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

#: Prompt-engine options assumed for a bundle that carries none (one
#: packed from standard sockets): ComfyUI's own tokenization.
PACKED_TOKEN_NORMALIZATION = "none"
PACKED_WEIGHT_INTERPRETATION = "comfy"

#: Stands in for the prompt text in the console log of segments that
#: use the bundle's positive conditioning as is.
BASE_PROMPT_LOG = "(bundle positive prompt)"

#: Base name of the per-segment previews: every execution writes them
#: into a fresh ``Lukutar/segs_detailer_<NNNNN>/`` run folder under the
#: ComfyUI temp directory as ``tmp_segs_detailer_<NNNNN>.png``.
PREVIEW_BASE = "segs_detailer"

#: A mask whose largest value stays below this after feathering is
#: treated as empty and its segment skipped.
_MIN_MASK_VALUE = 0.001


def _as_annotations(value: Any) -> AnnotatedPrompt:
    '''Narrow an input to an AnnotatedPrompt with a helpful error.

    Args:
        value: Value received on the ANNOTATIONS input.

    Returns:
        The annotated prompt.

    Raises:
        ValueError: If the value did not come from Prompt Annotate.
    '''
    if not isinstance(value, AnnotatedPrompt):
        raise ValueError(
            "Expected an ANNOTATIONS output from Prompt Annotate "
            f"(Lukutar), got {type(value).__name__}"
        )
    return value


def _engine_options(bundle: Any) -> tuple[str, str]:
    '''Prompt-engine options a bundle encodes its prompts with.

    Args:
        bundle: LUKUTAR_BUNDLE entity.

    Returns:
        ``(token_normalization, weight_interpretation)``; a bundle
        packed from standard sockets carries none and encodes with
        ComfyUI's own tokenization.

    Raises:
        ValueError: If a stored option is not a known option.
    '''
    token_norm = bundle.get(BUNDLE_TOKEN_NORM_KEY)
    weight_interp = bundle.get(BUNDLE_WEIGHT_INTERP_KEY)
    if not token_norm or not weight_interp:
        return PACKED_TOKEN_NORMALIZATION, PACKED_WEIGHT_INTERPRETATION
    return validate_options(str(token_norm), str(weight_interp))


def _resize(image: Any, size_hw: tuple[int, int], method: str) -> Any:
    '''Resample an IMAGE tensor to (height, width), aspect untouched.

    Args:
        image: ``(B, H, W, C)`` tensor.
        size_hw: Target (height, width).
        method: One of `UPSCALE_METHODS` (ComfyUI's upscale methods).

    Returns:
        The resampled ``(B, height, width, C)`` tensor.
    '''
    height, width = size_hw
    return comfy_utils.common_upscale(
        image.movedim(-1, 1), width, height, method, "disabled"
    ).movedim(1, -1)


def _model_scale(upscale_model: Any) -> float:
    '''Fixed upscale factor of a loaded upscale model.

    Args:
        upscale_model: ``UPSCALE_MODEL`` value from Load Upscale Model.

    Returns:
        The factor (4 for a 4x model).

    Raises:
        RuntimeError: When the model reports no usable factor.
    '''
    try:
        scale = float(getattr(upscale_model, "scale", None))
    except (TypeError, ValueError):
        scale = 0.0
    if scale < 1.0:
        raise RuntimeError(
            "The connected upscale model reports no upscale factor "
            f"(got {scale!r}); Detailer (Bundle) cannot fit it to the "
            "resize size."
        )
    return scale


def _upscale_with_model(upscale_model: Any, image: Any) -> Any:
    '''Upscale an IMAGE tensor with a loaded upscale model.

    Delegates to ComfyUI's own Upscale Image (using Model) node, so
    device placement, tiling and the out-of-memory fallback stay the
    core's.  The node class is looked up in the registry (V3 nodes are
    only registered there), then as the classic module attribute of
    older ComfyUI versions, then in the module that defines it today.

    Args:
        upscale_model: ``UPSCALE_MODEL`` value.
        image: ``(B, H, W, 3)`` tensor.

    Returns:
        The upscaled ``(B, H * scale, W * scale, 3)`` tensor on CPU.

    Raises:
        RuntimeError: When ComfyUI's upscale node cannot be found.
    '''
    upscaler = None
    if comfy_nodes is not None:
        upscaler = comfy_nodes.NODE_CLASS_MAPPINGS.get(
            "ImageUpscaleWithModel"
        ) or getattr(comfy_nodes, "ImageUpscaleWithModel", None)
    if upscaler is None:
        try:
            from comfy_extras import nodes_upscale_model  # runtime only
        except ImportError:  # pragma: no cover - outside the runtime
            nodes_upscale_model = None  # type: ignore[assignment]
        upscaler = getattr(nodes_upscale_model, "ImageUpscaleWithModel", None)
    if upscaler is None:
        raise RuntimeError(
            "ComfyUI's Upscale Image (using Model) node was not found; "
            "the connected upscale model cannot be used."
        )
    out = upscaler().upscale(upscale_model, image)
    if not isinstance(out, torch.Tensor):
        # A node returns a tuple of outputs — V3 ones wrapped in a
        # NodeOutput whose ``result`` holds that tuple.
        out = tuple(getattr(out, "result", out))[0]
    return out.detach().to(device="cpu", dtype=torch.float32)


def _upscale_step(
    current: Any,
    size_hw: tuple[int, int],
    method: str,
    upscale_model: Any | None,
) -> Any:
    '''Bring the working crop to (height, width).

    Without a model the crop is simply resampled.  With one it is first
    enlarged, only as far as needed for the model's own factor to reach
    the target (`model_prefactor`), then upscaled by the model and
    finally fitted to the exact target size.

    Args:
        current: Working crop, ``(1, H, W, 3)``.
        size_hw: Target (height, width).
        method: Resampling method for the fitting resizes.
        upscale_model: Loaded upscale model, or ``None``.

    Returns:
        The crop at the target size.
    '''
    height, width = size_hw
    if tuple(current.shape[1:3]) == (height, width):
        return current
    if upscale_model is None:
        return _resize(current, size_hw, method)
    src_h, src_w = (int(v) for v in current.shape[1:3])
    factor = model_prefactor(
        (src_h, src_w), size_hw, _model_scale(upscale_model)
    )
    if factor > 1.0:
        current = _resize(
            current,
            (math.ceil(src_h * factor), math.ceil(src_w * factor)),
            method,
        )
    up = _upscale_with_model(upscale_model, current)
    if tuple(up.shape[1:3]) != (height, width):
        up = _resize(up, size_hw, method)
    return up


def _vae_multiple(vae: Any) -> int:
    '''Pixels per latent pixel of a VAE (8 for SD models).

    Working sizes are rounded up to this multiple so encode and decode
    keep exact sizes.

    Args:
        vae: The ComfyUI ``VAE`` object.

    Returns:
        The compression ratio; 8 when it cannot be read.
    '''
    ratio: Any = None
    getter = getattr(vae, "spacial_compression_encode", None)
    if callable(getter):
        try:
            ratio = getter()
        except Exception:  # noqa: BLE001 - fall back to the attribute
            ratio = None
    if ratio is None:
        ratio = getattr(vae, "downscale_ratio", None)
    try:
        ratio = int(ratio)
    except (TypeError, ValueError):
        return 8
    return ratio if ratio >= 1 else 8


def _seg_mask(value: Any, size_hw: tuple[int, int]) -> Any | None:
    '''Normalize a SEG ``cropped_mask`` for a crop of (height, width).

    Args:
        value: The SEG's ``cropped_mask``: tensor or array, ``(H, W)``,
            ``(1, H, W)``, ``(H, W, 1)`` or a ``(B, H, W)`` batch
            (combined into their union).
        size_hw: Crop (height, width) the mask is resized to when it
            differs.

    Returns:
        ``(1, H, W)`` float32 CPU tensor in [0, 1], or ``None`` when
        the mask is missing or unusable.
    '''
    if value is None or torch is None or np is None:
        return None
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().numpy()
    else:
        arr = np.asarray(value)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[-1] == 1:
            arr = arr[..., 0]
        elif arr.shape[0] == 1:
            arr = arr[0]
        else:
            arr = arr.max(axis=0)
    if arr.ndim != 2 or arr.size == 0:
        return None
    mask = torch.from_numpy(np.ascontiguousarray(np.clip(arr, 0.0, 1.0)))
    if mask.shape[-2:] != size_hw:
        mask = torch.nn.functional.interpolate(
            mask[None, None],
            size=size_hw,
            mode="bilinear",
            align_corners=False,
        )[0, 0]
    return mask[None]


def _crop_bounds(
    crop_region: Any,
    factor_x: float,
    factor_y: float,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    '''Clamped integer pixel bounds of a SEG crop region on the frame.

    Args:
        crop_region: The SEG's ``[x1, y1, x2, y2]`` region, in SEGS
            pixels.
        factor_x: Frame width / SEGS width.
        factor_y: Frame height / SEGS height.
        width: Frame width.
        height: Frame height.

    Returns:
        ``(x1, y1, x2, y2)``; ``(0, 0, 0, 0)`` for an unreadable
        region.
    '''
    try:
        x1, y1, x2, y2 = (float(v) for v in crop_region[:4])
    except (TypeError, ValueError):
        return (0, 0, 0, 0)
    return (
        max(int(round(x1 * factor_x)), 0),
        max(int(round(y1 * factor_y)), 0),
        min(int(round(x2 * factor_x)), width),
        min(int(round(y2 * factor_y)), height),
    )


def _soft_mask(
    mask: Any, size_hw: tuple[int, int], blur: float, direction: str
) -> Any:
    '''Feather a crop mask at a working size.

    Args:
        mask: ``(1, H, W)`` float tensor in [0, 1] at the crop's size.
        size_hw: Working (height, width) the mask is resized to.
        blur: Soft-edge width in pixels of the working size.
        direction: One of `BLUR_DIRECTIONS`.

    Returns:
        ``(1, 1, height, width)`` float32 tensor in [0, 1] — the shape
        a latent ``noise_mask`` takes.
    '''
    resized = _seg_mask(mask, size_hw)
    soft = torch.from_numpy(feather_mask(resized[0].numpy(), blur, direction))
    return soft[None, None]


def _show_previews(
    previews: list[np.ndarray],
    result_image: Any,
    pbar: Any,
    png_info: Any,
) -> list[dict[str, str]]:
    '''Save and show on the node what this run has refined.

    With refined segments, every segment crop — its crop region of
    the finished frame, after inpainting — becomes a temp PNG in a
    fresh run folder, and all of them, laid out on one sheet, replace
    the last latent preview frame.  Without any (nothing to
    regenerate) the whole image plays both parts, the way KSampler
    (Bundle) shows it.  Saving and showing are independent, and a
    problem with either is logged, never raised.

    Args:
        previews: Refined crops, HWC float32 [0, 255] RGB, in
            processing order.
        result_image: The output IMAGE tensor — the fallback picture.
        pbar: The node's progress bar; drives the preview channel.
        png_info: PNG metadata chunks for the temp files.

    Returns:
        The ui references of the saved files; empty when saving
        failed.
    '''
    try:
        if previews:
            images = _save_temp_previews(
                previews, PREVIEW_BASE, png_info=png_info
            )
        else:
            images = save_temp_previews(result_image, png_info=png_info)
    except Exception:  # noqa: BLE001 - preview must not kill the run
        logger.exception(
            "Detailer (Bundle): temp preview save failed; "
            "continuing without preview ui"
        )
        images = []
    if not previews:
        _push_final_preview(pbar, result_image)  # never raises
        return images
    try:
        sheet = Image.fromarray(contact_sheet(previews))
    except Exception:  # noqa: BLE001 - preview must not kill the run
        logger.exception("Detailer (Bundle): preview sheet failed")
    else:
        _push_preview(pbar, sheet, "Detailer (Bundle)")
    return images


class BundleDetailerNode:
    '''Regenerate SEGS segments on an image with a checkpoint bundle.

    Every segment is cropped out of the image, brought up to
    ``resize_size`` (by the ``upscale_method`` or, when an upscale
    model is connected, by that model), repainted by the bundle's
    model inside its feathered mask and blended back — the pack's own
    counterpart of Impact Pack's Detailer (SEGS), driven by the
    bundle instead of separate sockets.

    **Prompts.**  With `annotations` connected, a segment's positive
    prompt is built from its labels: every annotated part carrying one
    of the labels plus all the unlabelled text, in their original
    order; the result and the labels are logged for debugging.  A
    segment may carry several labels (SEGS Label Filter).  A segment
    carrying the label ``all`` gets the whole prompt, every annotated
    part included.  Without annotations — or for an unlabeled segment
    — the bundle's own positive conditioning is used.  The negative
    prompt always comes from the bundle.

    **Sizes.**  ``resize_size`` is the length the chosen side
    (``resize_side``) of the crop is brought up to; a crop already at
    or past it keeps its own resolution.  With ``cycle`` above 1 the
    crop is regenerated that many times while its size grows linearly
    from its own to the target, one step at a time.

    **Mask.**  ``blur`` is the width, in pixels of the input image, of
    the soft edge where the regenerated segment fades into the
    original; it softens both the sampling noise and the blend.
    ``blur_direction`` places that edge on, inside or outside the
    segment border.

    **Preview.**  Live latent previews while sampling, as in KSampler
    (Bundle); then the refined segments instead of the whole image:
    every segment's crop region after inpainting becomes a temp PNG
    (with the prompt/workflow metadata) in a fresh run folder under
    the ComfyUI temp directory, emitted as ``ui.images``, and all of
    them laid out on one sheet replace the last latent frame on the
    node.  When nothing was refined, the whole image plays both parts.

    Args:
        image: ComfyUI IMAGE batch; every frame is detailed with the
            same segments.
        segs: Impact Pack SEGS payload, usually from SEGS Label
            Filter.
        bundle: LUKUTAR_BUNDLE with model, clip, vae, pos_cond and
            neg_cond.
        seed: Base noise seed; every pass gets its own derived seed.
        steps: Denoising step count of one pass.
        cfg: Classifier-free guidance scale.
        sampler_name: ComfyUI sampler name.
        scheduler: ComfyUI scheduler name.
        denoise: Denoise strength of every pass.
        resize_size: Length the chosen crop side is brought up to.
        resize_side: Which crop side `resize_size` refers to.
        upscale_method: Resampling method of the resize steps.
        blur: Soft-edge width in pixels of the input image.
        blur_direction: Where the soft edge lies relative to the
            segment border.
        cycle: Number of regeneration passes per segment.
        annotations: Optional Prompt Annotate output.
        upscale_model: Optional Load Upscale Model output.
        prompt: ComfyUI's hidden PROMPT input (embedded in the temp
            preview PNGs).
        extra_pnginfo: ComfyUI's hidden EXTRA_PNGINFO input; its
            ``workflow`` entry is embedded in the temp previews.

    Returns:
        The OUTPUT_NODE result dict: ``ui.images`` (temp preview refs,
        one per refined segment) and ``result`` with the detailed
        IMAGE batch — same shape as `image`.

    Raises:
        ValueError: On a malformed SEGS payload, an unknown combo
            value, or an ANNOTATIONS input of the wrong type.
        RuntimeError: On a malformed bundle or outside the ComfyUI
            runtime.
    '''

    CATEGORY = "Lukutar/Bundle"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "detail"
    DESCRIPTION = (
        "Regenerates Impact Pack SEGS segments on an image with a "
        "checkpoint bundle: per-label prompts from an annotation, crop "
        "upscaling by resize method or upscale model, a feathered "
        "inpaint mask and optional size-growing cycles."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        sampler_choices = (
            tuple(comfy_samplers.KSampler.SAMPLERS) if comfy_samplers else ()
        )
        scheduler_choices = (
            tuple(comfy_samplers.KSampler.SCHEDULERS)
            if comfy_samplers
            else ()
        )
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Image the segments were detected on; every "
                            "frame of the batch is detailed with the "
                            "same segments"
                        )
                    },
                ),
                "segs": (
                    "SEGS",
                    {
                        "tooltip": (
                            "Segments from an Impact Pack detector, "
                            "usually via SEGS Label Filter - the labels "
                            "drive the per-segment prompts"
                        )
                    },
                ),
                "bundle": (
                    BUNDLE_TYPE,
                    {
                        "tooltip": (
                            "Bundle from Load Checkpoint (Bundle) or "
                            "KSampler (Bundle): model, VAE, CLIP and the "
                            "negative prompt"
                        )
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                        "tooltip": (
                            "Base seed of the sampling noise; every "
                            "pass derives its own seed from it"
                        ),
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 20,
                        "min": 1,
                        "max": 10000,
                        "tooltip": "Denoising steps of one pass.",
                    },
                ),
                "cfg": (
                    "FLOAT",
                    {
                        "default": 7.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "round": 0.01,
                        "tooltip": "Classifier-free guidance scale.",
                    },
                ),
                "sampler_name": (
                    sampler_choices,
                    {"tooltip": "Sampling algorithm."},
                ),
                "scheduler": (
                    scheduler_choices,
                    {"tooltip": "Noise schedule."},
                ),
                "denoise": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": (
                            "Denoise strength of every pass; lower "
                            "values keep more of the upscaled original"
                        ),
                    },
                ),
                "resize_size": (
                    "INT",
                    {
                        "default": DEFAULT_RESIZE_SIZE,
                        "min": 64,
                        "max": MAX_RESOLUTION,
                        "step": 8,
                        "tooltip": (
                            "Length the chosen side of each segment "
                            "crop is brought up to; a crop already "
                            "larger keeps its own size"
                        ),
                    },
                ),
                "resize_side": (
                    list(RESIZE_SIDES),
                    {
                        "default": DEFAULT_RESIZE_SIDE,
                        "tooltip": (
                            "Side of the crop resize_size refers to: "
                            "its shorter or its longer one"
                        ),
                    },
                ),
                "upscale_method": (
                    list(UPSCALE_METHODS),
                    {
                        "default": DEFAULT_UPSCALE_METHOD,
                        "tooltip": (
                            "Resampling of the resize steps (the list "
                            "of the Upscale Image node); with an "
                            "upscale model connected it only fits the "
                            "image around the model"
                        ),
                    },
                ),
                "blur": (
                    "FLOAT",
                    {
                        "default": DEFAULT_BLUR,
                        "min": 0.0,
                        "max": 1024.0,
                        "step": 0.5,
                        "tooltip": (
                            "Width, in pixels of the input image, of "
                            "the soft edge where the regenerated "
                            "segment fades into the original; softens "
                            "the sampling noise and the blend alike. "
                            "0 = hard edge"
                        ),
                    },
                ),
                "blur_direction": (
                    list(BLUR_DIRECTIONS),
                    {
                        "default": DEFAULT_BLUR_DIRECTION,
                        "tooltip": (
                            "center: the soft edge straddles the "
                            "segment border; outward: the mask grows "
                            "and fades out beyond it; inward: the mask "
                            "shrinks and fades out inside it"
                        ),
                    },
                ),
                "cycle": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 100,
                        "step": 1,
                        "tooltip": (
                            "How many times each segment is "
                            "regenerated; above 1 its working size "
                            "grows linearly from the crop's own to "
                            "the resize_size target"
                        ),
                    },
                ),
            },
            "optional": {
                "annotations": (
                    "ANNOTATIONS",
                    {
                        "tooltip": (
                            "Prompt Annotate output: a segment's "
                            "prompt is the parts of its labels plus "
                            "the unlabelled text. Without it every "
                            "segment uses the bundle's positive prompt"
                        )
                    },
                ),
                "upscale_model": (
                    "UPSCALE_MODEL",
                    {
                        "tooltip": (
                            "Load Upscale Model output; when "
                            "connected the crops are upscaled by this "
                            "model instead of the resize method"
                        )
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    def detail(
        self,
        image: Any,
        segs: Any,
        bundle: Any,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        resize_size: int,
        resize_side: str,
        upscale_method: str,
        blur: float,
        blur_direction: str,
        cycle: int,
        annotations: Any = None,
        upscale_model: Any = None,
        prompt: Any = None,
        extra_pnginfo: Any = None,
    ) -> dict[str, Any]:
        '''Regenerate every segment on every frame of the image.

        Args:
            image: ComfyUI IMAGE batch (B, H, W, 3) [0, 1] RGB.
            segs: Impact Pack SEGS payload ``((h, w), [SEG, ...])``.
            bundle: LUKUTAR_BUNDLE entity.
            seed: Base noise seed.
            steps: Denoising step count of one pass.
            cfg: CFG scale.
            sampler_name: ComfyUI sampler name.
            scheduler: ComfyUI scheduler name.
            denoise: Denoise strength of every pass.
            resize_size: Target length of the chosen crop side.
            resize_side: One of `RESIZE_SIDES`.
            upscale_method: One of `UPSCALE_METHODS`.
            blur: Soft-edge width in pixels of the input image.
            blur_direction: One of `BLUR_DIRECTIONS`.
            cycle: Regeneration passes per segment.
            annotations: Optional ANNOTATIONS value.
            upscale_model: Optional UPSCALE_MODEL value.
            prompt: Hidden PROMPT input.
            extra_pnginfo: Hidden EXTRA_PNGINFO input.

        Returns:
            Dict with ``ui.images`` (temp preview refs) and ``result``
            holding the detailed IMAGE batch.

        Raises:
            ValueError: On a malformed SEGS payload or an unknown
                combo value.
            RuntimeError: On a malformed bundle or outside the ComfyUI
                runtime.
        '''
        if (
            torch is None
            or np is None
            or comfy_sample is None
            or comfy_utils is None
        ):
            raise RuntimeError("Detailer (Bundle) requires the ComfyUI runtime.")

        # 1. Validate the inputs.
        validate_bundle(bundle)
        if upscale_method not in UPSCALE_METHODS:
            raise ValueError(
                f"Unknown upscale method {upscale_method!r}; expected one "
                f"of: {', '.join(UPSCALE_METHODS)}"
            )
        if blur_direction not in BLUR_DIRECTIONS:
            raise ValueError(
                f"Unknown blur direction {blur_direction!r}; expected one "
                f"of: {', '.join(BLUR_DIRECTIONS)}"
            )
        annotated = (
            None if annotations is None else _as_annotations(annotations)
        )
        try:
            (segs_h, segs_w), seg_list = segs
            segments = list(seg_list)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Expected a SEGS ((h, w), [SEG, ...]) payload, got {segs!r}"
            ) from err

        # 2. Frame geometry and the bundle members.
        batch, height, width = (int(v) for v in image.shape[:3])
        factor_x = width / int(segs_w) if segs_w else 1.0
        factor_y = height / int(segs_h) if segs_h else 1.0
        # An alpha channel, if any, travels through untouched.
        alpha = image[..., 3:4] if image.shape[-1] >= 4 else None
        model, vae = bundle["model"], bundle["vae"]
        negative = bundle["neg_cond"]
        vae_multiple = _vae_multiple(vae)
        cycle = int(cycle)

        # 3. One progress bar and one live-preview stream for the run.
        total_steps = max(1, batch * len(segments) * cycle * int(steps))
        pbar = comfy_utils.ProgressBar(total_steps)
        previewer = (
            latent_preview.get_previewer(
                model.load_device, model.model.latent_format
            )
            if latent_preview is not None
            else None
        )
        done_steps = 0

        def progress_callback(step: int, x0: Any, _x: Any, _total: int) -> None:
            '''Push one live latent preview and advance the bar.'''
            preview = None
            if previewer is not None:
                if x0.is_nested:
                    x0 = x0.tensors[0]
                preview = previewer.decode_latent_to_preview_image(
                    "JPEG", x0
                )
            pbar.update_absolute(done_steps + step + 1, total_steps, preview)

        def regenerate(crop: Any, noise_mask: Any, positive: Any,
                       pass_seed: int) -> Any:
            '''Repaint one working crop inside its mask.'''
            nonlocal done_steps
            latent = vae.encode(crop)
            noise = comfy_sample.prepare_noise(latent, pass_seed)
            samples = comfy_sample.sample(
                model,
                noise,
                steps,
                cfg,
                sampler_name,
                scheduler,
                positive,
                negative,
                latent,
                denoise=denoise,
                noise_mask=noise_mask,
                callback=progress_callback,
                disable_pbar=not comfy_utils.PROGRESS_BAR_ENABLED,
                seed=pass_seed,
            )
            done_steps += int(steps)
            # Detached: outside torch.inference_mode() the decoder's
            # output carries a grad history, which the numpy-backed
            # resampling and the blending must not inherit.
            return torch.clamp(vae.decode(samples), 0.0, 1.0).detach()

        # 4. Per-label prompts: built and encoded once, shared by every
        # frame.  `all` on a segment makes it the whole prompt.  The
        # labels and the resulting prompt go to the console for
        # debugging.
        cond_cache: dict[str, tuple[Any, str]] = {}

        def conditioning(labels: tuple[str, ...]) -> tuple[Any, str]:
            '''Positive conditioning of a label set and its prompt text.'''
            if annotated is None or not labels:
                return bundle["pos_cond"], BASE_PROMPT_LOG
            key = SEG_LABEL_SEPARATOR.join(labels)
            if key not in cond_cache:
                if bundle.get("clip") is None:
                    raise RuntimeError(
                        "The bundle carries no CLIP, so the prompts of "
                        "labelled segments cannot be encoded; use a "
                        "bundle from Load Checkpoint (Bundle) or detach "
                        "the annotations."
                    )
                text = prompt_for_labels(annotated, labels)
                cond_cache[key] = (
                    encode_conditioning(
                        bundle["clip"], text, *_engine_options(bundle)
                    ),
                    text,
                )
            return cond_cache[key]

        def log_segment(labels: tuple[str, ...], prompt_text: str,
                        number: int) -> None:
            '''Echo the labels and prompt of one segment (first frame).'''
            logger.info(
                "Detailer (Bundle): segment %d/%d labels=[%s] prompt=%r",
                number,
                len(segments),
                ", ".join(labels) or "-",
                prompt_text,
            )
            if annotated is not None and labels:
                available = annotated.segments_by_label()
                # `all` always has content: it is the whole prompt.
                missing = [
                    label
                    for label in labels
                    if label != DEFAULT_LABEL and label not in available
                ]
                if missing:
                    logger.warning(
                        "Detailer (Bundle): label(s) %s of segment %d "
                        "have no content in the annotation; it gets the "
                        "unlabelled text only",
                        ", ".join(repr(label) for label in missing),
                        number,
                    )

        # 5. Regenerate every segment on every frame.
        frames: list[Any] = []
        previews: list[np.ndarray] = []
        skipped = 0
        for frame_index in range(batch):
            canvas = image[frame_index : frame_index + 1, :, :, :3].clone()
            for seg_index, seg in enumerate(segments):
                number = seg_index + 1
                x1, y1, x2, y2 = _crop_bounds(
                    getattr(seg, "crop_region", None),
                    factor_x,
                    factor_y,
                    width,
                    height,
                )
                crop_h, crop_w = y2 - y1, x2 - x1
                source_mask = _seg_mask(
                    getattr(seg, "cropped_mask", None), (crop_h, crop_w)
                )
                if crop_h <= 0 or crop_w <= 0 or source_mask is None:
                    skipped += 1
                    logger.warning(
                        "Detailer (Bundle): segment %d has no usable "
                        "crop or mask, skipped",
                        number,
                    )
                    continue
                if float(source_mask.max()) <= 0.0:
                    skipped += 1
                    logger.info(
                        "Detailer (Bundle): segment %d has an empty "
                        "mask, skipped",
                        number,
                    )
                    continue

                labels = split_seg_labels(str(getattr(seg, "label", "") or ""))
                positive, prompt_text = conditioning(labels)
                scale = crop_scale((crop_h, crop_w), resize_size, resize_side)
                working_sizes = cycle_sizes(
                    (crop_h, crop_w), scale, cycle, vae_multiple
                )
                if frame_index == 0:
                    log_segment(labels, prompt_text, number)
                    logger.info(
                        "Detailer (Bundle): segment %d/%d: crop %dx%d,"
                        " cycle sizes %s",
                        number,
                        len(segments),
                        crop_w,
                        crop_h,
                        [f"{w}x{h}" for h, w in working_sizes],
                    )

                current = canvas[:, y1:y2, x1:x2, :]
                refined = False
                for cycle_index, (work_h, work_w) in enumerate(working_sizes):
                    current = _upscale_step(
                        current,
                        (work_h, work_w),
                        upscale_method,
                        upscale_model,
                    )
                    # `blur` pixels on the input image are `blur * grow`
                    # on the working crop.
                    grow = (work_h / crop_h + work_w / crop_w) / 2.0
                    noise_mask = _soft_mask(
                        source_mask, (work_h, work_w), blur * grow,
                        blur_direction,
                    )
                    if float(noise_mask.max()) < _MIN_MASK_VALUE:
                        if refined:
                            logger.warning(
                                "Detailer (Bundle): segment %d: the "
                                "mask vanished after the inward blur; "
                                "keeping the earlier cycle results",
                                number,
                            )
                        else:
                            skipped += 1
                            logger.warning(
                                "Detailer (Bundle): segment %d: the "
                                "mask vanished after the inward blur, "
                                "skipped",
                                number,
                            )
                        break
                    pass_seed = (
                        seed
                        + (frame_index * len(segments) + seg_index) * cycle
                        + cycle_index
                    ) % (1 << 64)
                    current = regenerate(
                        current, noise_mask, positive, pass_seed
                    )
                    refined = True
                if not refined:
                    continue

                # Blend back with the same soft edge, this time in
                # pixels of the input image.  The downscaled result is
                # clipped again: resampling may ring past [0, 1].
                result = current
                if tuple(result.shape[1:3]) != (crop_h, crop_w):
                    result = torch.clamp(
                        _resize(result, (crop_h, crop_w), upscale_method),
                        0.0,
                        1.0,
                    )
                blend = _soft_mask(
                    source_mask, (crop_h, crop_w), blur, blur_direction
                )[0, 0][..., None]
                region = canvas[:, y1:y2, x1:x2, :]
                canvas[:, y1:y2, x1:x2, :] = (
                    region * (1.0 - blend) + result * blend
                )
                # The finished segment, for the preview — taken right
                # after its own blend: a later overlapping segment may
                # repaint part of this region.
                (crop,) = tensor_to_frames(canvas[:, y1:y2, x1:x2, :3])
                previews.append(crop)
            frames.append(canvas)

        # 6. Assemble the output; preview what was refined.
        result_image = image if not frames else torch.cat(frames, dim=0)
        if alpha is not None and frames:
            result_image = torch.cat([result_image, alpha], dim=-1)

        ui: dict[str, Any] = {}
        if frames:
            ui["images"] = _show_previews(
                previews,
                result_image,
                pbar,
                _build_png_info(prompt, extra_pnginfo),
            )
        logger.info(
            "Detailer (Bundle): %d frame(s), %d segment(s) x %d cycle(s),"
            " %d skipped",
            batch,
            len(segments),
            cycle,
            skipped,
        )
        return {"ui": ui, "result": (result_image,)}


__all__ = [
    "BASE_PROMPT_LOG",
    "PACKED_TOKEN_NORMALIZATION",
    "PACKED_WEIGHT_INTERPRETATION",
    "PREVIEW_BASE",
    "BundleDetailerNode",
]
