'''
File:   segs_label_filter.py
Brief:  ComfyUI node that assigns labels to SEGS segments from inline
        markup and filters them by numeric index, previewing one image
        per segment (SEGSPreview-style, non-passing darkened).
Author: Mistress-Lukutar
Date:   2026-12-14
Version: v0.7.0
'''

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import torch

from ..core.segs_label_filter import (
    assign_seg_labels,
    build_segment_previews,
    next_run_folder,
    parse_index_filter,
    parse_label_markup,
    split_segs,
)
from ..utils.images import tensor_to_frames

logger = logging.getLogger(__name__)

try:
    import folder_paths  # ComfyUI runtime only
except ImportError:  # pragma: no cover - exercised only outside runtime
    folder_paths = None  # type: ignore[assignment]

try:
    from PIL import Image  # Pillow from the ComfyUI runtime
except ImportError:  # pragma: no cover - exercised only outside runtime
    Image = None  # type: ignore[assignment]


#: Base subfolder of the ComfyUI temp directory the previews live in;
#: every execution saves into a fresh numbered folder inside it.
PREVIEW_SUBFOLDER = "Lukutar"
#: Base name of this node's previews: each execution writes its frames
#: into a fresh ``<PREVIEW_BASE>_<NNNNN>/`` run folder as
#: ``tmp_<PREVIEW_BASE>_<NNNNN>.png``.
PREVIEW_BASE = "segs_labels"


def _to_numpy(value: Any) -> np.ndarray:
    '''Convert a torch tensor or array-like SEGS field to a numpy array.'''
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _as_crop_image(value: Any) -> np.ndarray | None:
    '''Normalize a SEG ``cropped_image`` (tensor or array) to an HWC RGB
    float32 [0, 255] crop; None when unusable.'''
    if value is None:
        return None
    arr = _to_numpy(value).astype(np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        return None
    if arr.shape[-1] not in (1, 3, 4) and arr.shape[0] in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))  # planar CHW
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.size and float(arr.max()) <= 1.5:
        arr = arr * 255.0  # IMAGE-style [0, 1] content
    return np.clip(arr, 0.0, 255.0)


def _as_mask(value: Any) -> np.ndarray | None:
    '''Normalize a SEG ``cropped_mask`` (tensor or array) to a float32
    (H, W) or (B, H, W) array in [0, 1]; None when unusable.'''
    if value is None:
        return None
    arr = _to_numpy(value).astype(np.float32)
    if arr.ndim not in (2, 3):
        return None
    return np.clip(arr, 0.0, 1.0)


def _save_temp_previews(
    frames: list[np.ndarray],
    base: str = PREVIEW_BASE,
    png_info: Any = None,
) -> list[dict[str, str]]:
    '''Save frames as temp PNGs for the frontend preview.

    Every call — one node execution — creates a fresh run folder
    ``Lukutar/<base>_<NNNNN>/`` under the ComfyUI temp directory
    (never the temp root) and writes its frames there as
    ``tmp_<base>_<NNNNN>.png``, so previews of different runs never
    mix.  The folder is numbered one past the highest already present
    among the folders of the same base.  An empty *frames* list
    creates nothing.

    Args:
        frames: List of HWC uint8 or float32 RGB(A) frames to save.
        base: Base name of the run folders and files; this node's
            previews by default (Detailer (Bundle) passes its own).
        png_info: Optional :class:`PIL.PngImagePlugin.PngInfo` chunks
            to embed (``prompt``/``workflow``).

    Returns:
        List of ``{"filename", "subfolder", "type"}`` ui references.

    Raises:
        RuntimeError: When called outside the ComfyUI runtime.
    '''
    if folder_paths is None or Image is None:
        raise RuntimeError("Previews require the ComfyUI runtime.")
    if not frames:
        return []

    base_dir = os.path.join(
        folder_paths.get_temp_directory(), *PREVIEW_SUBFOLDER.split("/")
    )
    os.makedirs(base_dir, exist_ok=True)
    # Fresh folder per run: its name is always new, so the creation
    # must not quietly reuse an existing folder.
    run_folder = next_run_folder(os.listdir(base_dir), base)
    os.makedirs(os.path.join(base_dir, run_folder))

    results: list[dict[str, str]] = []
    for number, frame in enumerate(frames, start=1):
        arr = np.clip(frame, 0.0, 255.0).astype(np.uint8)
        pil_image = Image.fromarray(arr)
        file = f"tmp_{base}_{number:05}.png"
        pil_image.save(
            os.path.join(base_dir, run_folder, file),
            pnginfo=png_info,
            compress_level=1,
        )
        results.append(
            {
                "filename": file,
                "subfolder": f"{PREVIEW_SUBFOLDER}/{run_folder}",
                "type": "temp",
            }
        )
    return results


class SegsLabelFilterNode:
    '''Assign labels to Impact Pack SEGS segments and filter by index.

    Labels come from ``|label: segments|`` markup — the Prompt Annotate
    tag syntax with a 1-based segment list in place of the prompt text,
    e.g. ``|scene:1-3|`` / ``|hand:4,5|``.  Every listed segment gets
    the tag's label written onto its SEG namedtuple, so it travels
    downstream (Detailer (SEGS) matches it against the ``[label]``
    lines of a ``[LAB]`` wildcard).  A segment may carry several
    labels — a comma list in one tag or several tags; they are stored
    comma-joined in tag order, which Detailer (SEGS) matches as a
    whole, so multi-label segments are read by Detailer (Bundle) only.
    Segments passing the filter (numbers, ranges or quoted labels) are
    placed in ``filtered_segs``; the rest go into ``remaining_segs``.
    An empty filter selects nothing — every segment goes to
    ``remaining_segs``.
    The preview shows one image per segment (SEGSPreview style): the
    SEG's ``cropped_image`` when the detector provided one, otherwise
    the input image cropped by the segment's crop region.  The
    non-masked part of every preview is transparent (alpha from the
    segment's cropped mask, floored at 0.25 — always on, like Impact
    Pack's SEGS Preview); previews of non-passing segments are darkened
    to 40% brightness (fixed factor 0.6), passing ones keep palette
    caption colors.  No bbox rectangle is drawn — each preview carries
    the segment label as a caption plate at its top-left corner and its
    1-based number as a plate at the bottom-right corner, with the
    caption font size set by ``font_size``.

    Numbering is 1-based from the full input list, matching what the
    user sees on the preview; the markup and the filter refer to these
    numbers.  Previews are saved as temp PNGs in a fresh run folder per
    execution — ``Lukutar/segs_labels_00001/``, ``segs_labels_00002/``,
    … — under the ComfyUI temp directory.

    OUTPUT_NODE = True: this node pushes its preview frames through the
    frontend context-menu channel without requiring downstream consumers.

    Args:
        image: The SEGS-detected image; the crop source for segments
            without ``cropped_image``.
        segs: Impact Pack SEGS payload from a detector (e.g. SEGM).
        labels: ``|label: segments|`` markup, e.g. ``|scene:1-3|`` and
            ``|hand:4,5|`` on separate lines; segment lists follow the
            filter grammar; a tag may assign several labels
            (``|scene,hand:4|``).
        filter: 1-based index filter like "1,2,3", "1-5, 8" or
            "1,3,'face', 10" (a quoted label selects every segment
            carrying it); an empty filter selects nothing.
        font_size: Caption font size (OpenCV font scale).

    Returns:
        A dict with ``ui.images`` (preview refs) and ``result``
        containing ``(filtered_segs, remaining_segs)``.

    Raises:
        ValueError: If the SEGS payload is malformed or the label
            markup is invalid (malformed tag, empty or invalid label,
            text outside tags — including the former positional
            comma-separated list).
    '''

    CATEGORY = "Lukutar/Image"
    OUTPUT_NODE = True
    RETURN_TYPES = ("SEGS", "SEGS")
    RETURN_NAMES = ("filtered_segs", "remaining_segs")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Image the SEGS were detected on, used as the"
                            " preview background"
                        )
                    },
                ),
                "segs": (
                    "SEGS",
                    {
                        "tooltip": (
                            "Segments from an Impact Pack detector,"
                            " e.g. SEGM Detector (SEGS)"
                        )
                    },
                ),
                "labels": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": (
                            "Labels as |label: segments| tags, e.g."
                            " '|scene:1-3| |hand:4,5|' - segments by the"
                            " numbers shown on the preview, numbers and"
                            " ranges like the filter; a segment takes one"
                            " label only"
                        ),
                    },
                ),
                "filter": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "1-based index filter like '1,2,3,4' or"
                            " '1-5, 8'; quoted tokens match labels, e.g."
                            " \"1,3,'face', 10\" (exact, case-sensitive);"
                            " an empty filter selects nothing; numbers"
                            " are the indices shown on the preview"
                        ),
                    },
                ),
                "font_size": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.1,
                        "max": 10.0,
                        "step": 0.05,
                        "tooltip": "Caption font size (OpenCV font scale)",
                    },
                ),
            },
        }

    @staticmethod
    def _save_previews(frames: list[np.ndarray]) -> list[dict[str, str]]:
        '''Save preview frames as temp files; a preview failure must
        never kill execution.'''
        try:
            return _save_temp_previews(frames)
        except Exception:  # noqa: BLE001 - preview must not kill execution
            logger.exception("SegsLabelFilter: preview failed")
            return []

    def run(
        self,
        image: torch.Tensor,
        segs: Any,
        labels: str = "",
        filter: str = "",  # noqa: A002 - intentional parameter name
        font_size: float = 0.5,
    ) -> dict[str, Any]:
        '''Run the SEGS label filter node.

        Args:
            image: ComfyUI IMAGE batch (B, H, W, 3) [0, 1] RGB.
            segs: Impact Pack SEGS payload shaped ((h, w), [SEG, ...]).
            labels: ``|label: segments|`` markup; a tag may assign
                several labels (``|scene,hand:4|``).
            filter: 1-based numeric index filter string; an empty
                filter selects nothing.
            font_size: Caption font size (OpenCV font scale).

        Returns:
            Dict with ``ui.images`` (one preview ref per segment) and
            ``result`` containing ``(filtered_segs, remaining_segs)``.

        Raises:
            ValueError: If the SEGS payload is malformed or the label
                markup is invalid.
        '''
        # 1. Convert image to frames; crops without a SEG
        # cropped_image are taken from the first frame.
        frames = tensor_to_frames(image)
        frame = frames[0]
        frame_size = (int(frame.shape[0]), int(frame.shape[1]))

        # 2. Unpack SEGS payload.
        try:
            (segs_h, segs_w), seg_list = segs
            segs_h_int = int(segs_h)
            segs_w_int = int(segs_w)
            segments = list(seg_list)
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"Expected a SEGS ((h, w), [SEG, ...]) payload, got {segs!r}"
            ) from err

        # 3. Parse labels and filter.
        labels_list = parse_label_markup(labels, len(segments))
        selected = parse_index_filter(filter, len(segments), labels_list)

        # 4. Assign labels to segments.
        labeled = assign_seg_labels(segments, labels_list)

        # 5. Split into filtered/remaining.
        filtered_segs, remaining_segs = split_segs(
            ((segs_h_int, segs_w_int), labeled), selected
        )

        # 6. Handle empty SEGS: plain-frame preview, pass-through.
        if not segments:
            logger.info("SegsLabelFilter: empty SEGS")
            return {
                "ui": {"images": self._save_previews(frames)},
                "result": (segs, segs),
            }

        # 7. Build one preview image per segment (SEGSPreview style).
        crops = [_as_crop_image(seg.cropped_image) for seg in labeled]
        masks = [_as_mask(seg.cropped_mask) for seg in labeled]
        previews = build_segment_previews(
            labeled,
            crops,
            frame,
            (segs_h_int, segs_w_int),
            frame_size,
            selected,
            masks=masks,
            font_size=font_size,
        )

        # 8. Save previews (never kill execution on failure).
        ui_images = self._save_previews(previews)

        # 9. Log summary.
        logger.info(
            "SegsLabelFilter: filter=%r, %d passing, %d remaining,"
            " %d preview(s)",
            filter,
            len(filtered_segs[1]),
            len(remaining_segs[1]),
            len(ui_images),
        )

        return {"ui": {"images": ui_images}, "result": (filtered_segs, remaining_segs)}
