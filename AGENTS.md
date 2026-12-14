# AGENTS.md — ComfyUI-LukutarNodes

ComfyUI custom node pack by Mistress-Lukutar. Nodes:
**Color Match (Frequency Split)** — restores a reference image's color
distribution onto a processed image (e.g. an SD upscale) via Gaussian
frequency separation; **SEGS BBox Overlay** — draws Impact Pack
SEGS detections on an image, YOLO-demo style; **SEGS Set Crop Size** —
refits each segment's crop region to an absolute target size (exact
W×H or aspect-scaled to the target's longer side, rounded up to a
multiple, bbox always contained, cropped mask re-cut/zero-padded);
**SEGS Label Filter** — assigns labels onto the SEG namedtuples from
`|label: segments|` tags (the Prompt Annotate tag syntax with a 1-based
segment list in place of the text, e.g. `|scene:1-3|` / `|hand:4,5|`;
a segment may carry several labels — a tag may list several and a
segment may sit under several tags — comma-joined in tag order on
`label`, read back with `split_seg_labels`; the segment list reuses
the filter grammar and its leniency; malformed tags and text outside
tags — including the former positional comma-separated list — raise
`ValueError`) and splits SEGS into filtered/remaining by a 1-based
numeric filter (`1-5, 8`, quoted labels `'face'` selecting every
segment carrying that label, empty = nothing selected; engine
`core/segs_label_filter.py`: parsers, split, per-segment preview
builder); the
`nodes/segs_label_filter.py` OUTPUT_NODE previews one image per
segment, SEGSPreview-style (SEG cropped_image or input-image crop from
the `[x1, y1, x2, y2]` crop region, always-on mask-driven alpha with a
fixed 0.25 floor, fixed 0.6 darkening for non-passing, the segment
label plate at the top-left and the 1-based number plate at the
bottom-right of each preview (one fixed font size, explicit
`font_size`, no bbox rectangles — via `draw_corner_caption` in
`core/detection_renderer.py`; temp PNGs under the ComfyUI temp
directory, never the temp root — one fresh numbered run folder per
execution, `Lukutar/segs_labels_00001/`, `segs_labels_00002/`, …,
named by `next_run_folder` in the engine, written by
`_save_temp_previews(frames, base, png_info)` in
`nodes/segs_label_filter.py`, which Detailer (Bundle) reuses under its
own base name); and
the prompt
annotation set — **Prompt Annotate** (inline `|label: text|` markup in
one prompt, outputs ANNOTATIONS + clean STRING; in the clean prompt two
tags that touch — nothing but whitespace between them — are
comma-separated), **Annotations to
Wildcard (LAB)** (converts ANNOTATIONS to Impact Pack `[LAB]`
wildcard text), **Annotation Segment** (extracts one label's text),
**Annotation Labels** (labels as one comma-separated string),
**Annotations to String** (prompt string from annotations, clean or raw markup) and
**Annotation Segment Edit** (pass-through ANNOTATIONS → ANNOTATIONS
editor: prepend/append/remove per label, new/delete segments;
comma-separated multi-label input); and the workflow-variable pair
**Set Variable** / **Get Variable** (publish any value under a name,
read it anywhere; `web/js/variables.js` maintains an invisible real
link between the pair — real so ordering/caching/API export are
ComfyUI's own; name resolution is mute-aware: several Sets may share a
name across alternative branches, one active); and the bundle pair
**Set Bundle** / **Get Bundle** (one named bundle of several typed
slots — model, vae, clip…; `nodes/bundle_variables.py` receives slot
links via `**kwargs` because ComfyUI validates only declared inputs,
and pads its `*`-typed returns to MAX_SLOTS=16; `web/js/bundle_variables.js`
grows SEGS-Concat-style slots — one free `+ add` input, connecting
fixes type/auto-name and spawns the next, auto-named slots collapse on
disconnect, renamed ones survive — mirrors slots to same-named
outputs, links invisible real per-slot wires to Gets, and syncs the
serialized but UI-hidden `slots` widget (`name:TYPE,...`) the backends
use for loud per-slot errors; in current frontends EVERY widget is an
entry in `node.inputs` (field `widget`) — slot logic must filter those
out and never remove them; the pair needs the web extension to be
wirable (hand-written API prompts may pass slot links, ordered by the
`slots` spec or natural slot_N order)); and **Group Switch** —
a panel node with one boolean row per canvas group that switches whole
groups on/off, bypass or mute (`web/js/group_switch.js` grows, reorders
and removes the rows as groups change, applies the same node modes as
the native group menu, optionally recolors the group frame, and mirrors
the states into the hidden `group_states` JSON widget that the backend
republishes as the single GROUP_STATES output); and **Seed History** —
a zero-input seed generator with the same ``seed`` +
	``control_after_generate`` parameters as the built-in Seed node, plus a
	``history_size`` parameter (default 5) that keeps a rolling log of past
	seeds rendered as copyable text below all other parameters via
		`web/js/seed_history.js`; and the metadata/save additions — a new
			``LUKUTAR_METADATA`` socket type (ordered ``dict[str, str]`` blocks)
			served by **Save Image (Metadata)** (`nodes/save_image.py` +
			`core/image_saver.py`, guarded PIL import — Pillow from ComfyUI runtime;
			relative paths resolve against ComfyUI root; collision suffix
			`_00001`, … per format; per-format metadata embedding: PNG tEXt chunks,
			JPG/WEBP EXIF UserComment `UNICODE\0`+UTF-16 JSON, TIFF ImageDescription
			JSON, BMP none; BMP hides the metadata input socket via
			`web/js/save_image.js`; both savers republish `(images, metadata)`
			pass-through outputs for mid-graph chaining) and the dedicated
			**Save Image JXL** node
			(`nodes/save_image_jxl.py`, backed by `pillow-jxl-plugin` from
			`requirements.txt`; full lossy/lossless encoder params — loss, quality,
			effort, decoding_speed, use_container, use_original_profile, num_threads,
			compress_metadata; metadata via EXIF box); the metadata trio in
	`nodes/metadata.py`/`core/metadata.py` (Blocks: static 16 name/value pairs
	+ `web/js/metadata_blocks.js` visibility control; Standard: hidden PROMPT +
	EXTRA_PNGINFO inputs for workflow/prompt/datetime entries; Merge: empty
	INPUT_TYPES with `meta_N` kwargs + `web/js/metadata_merge.js` growth
	mirroring the bundle pair); and the A1111 parameters set —
	`core/a1111_parameters.py` engine (`quote_a1111`/`build_parameters`/`compute_model_hash` +
	ModelHashCache with on-disk `a1111_hash_cache.json`; pack-root path, lazy-init singleton;
	streaming SHA-256 in 1 MiB chunks, cache keyed by (path, mtime, size), atomic writes);
	`nodes/a1111.py` five nodes (`A1111ParametersNode`, `A1111SamplingNode`,
	`A1111HiresFixNode`, `A1111ModelInfoNode`, `A1111LoraHashesNode`) in category
	`Lukutar/Metadata`; guarded `folder_paths` import (raises `RuntimeError` outside runtime
	for Model Info / Lora Hashes); `web/js/a1111_model_info.js` refills model_name combo on
	type change via `/models/<folder>`; `web/js/a1111_lora_hashes.js` hides unused
	`lora_N` combos and shows one free trailing slot. Cache file is runtime-created and
	gitignored (not tracked in the repo).
The checkpoint-bundle set — `nodes/checkpoint_bundle.py` in categories
	`Lukutar/Bundle` (Load Checkpoint, LoRA List, KSampler, Checkpoint
	Bundle Pack/Unpack) and `Lukutar/Info` (Info Pack/Unpack, Info to
	A1111), engines `core/weighted_prompt.py` (torch-free BNK-style token
	normalization) + `core/generation_info.py` (LUKUTAR_INFO primitives,
	A1111-compatible keys); thread the custom `LUKUTAR_BUNDLE`
	(model/clip/vae/pos_cond/neg_cond/latent/img, plus the loader's
	optional `token_normalization`/`weight_interpretation` —
	`BUNDLE_OPTIONAL_KEYS`) and `LUKUTAR_INFO`
	(ordered `dict[str, str]`) entities through the graph;
	`web/js/lora_list.js` and `web/js/info_pack.js` hide unclaimed
	`lora_N`/`key_N` slots (one free trailing pair); KSampler (Bundle) is
	an OUTPUT_NODE that pushes the decoded first frame through the preview
	channel (replaces the noise frame — fixes the v1 grey-preview and the
	v2 duplicate-image display) and deliberately drops `executed` ui.images.
**Detailer (Bundle)** — `nodes/segs_detailer.py` (`Lukutar/Bundle`,
	OUTPUT_NODE, one `image` output) regenerates Impact Pack SEGS segments
	on an IMAGE with a bundle: inputs `image`/`segs`/`bundle`, the KSampler
	(Bundle) sampler parameters and the inpaint parameters `resize_size`,
	`resize_side`, `upscale_method`, `blur`, `blur_direction`, `cycle`,
	plus optional `annotations` (ANNOTATIONS) and `upscale_model`
	(UPSCALE_MODEL); engine `core/segs_detailer.py` (torch-free:
	`crop_scale` — the chosen crop side to `resize_size`, never below 1;
	`cycle_scales` — linear growth to the target; `scaled_size` /
	`cycle_sizes` — rounded up to the VAE multiple; `model_prefactor` —
	enlarge only as far as an upscale model needs; `feather_mask` — OpenCV
	Gaussian whose 5..95% band is exactly `blur` pixels wide, placed by
	`center`/`inward`/`outward` on, inside or outside the mask border).
	A segment's positive prompt is `prompt_for_labels(annotated, labels)`
	(its labels' spans plus the unmarked text in prompt order,
	`core/prompt_annotator.py`; a label set carrying `all` takes the
	whole clean prompt) encoded with the bundle's CLIP and engine
	options, once per distinct label set; the negative is always the
	bundle's; unlabeled segments or no annotations → the bundle's
	`pos_cond`; labels and prompt are logged per segment at INFO. Crops
	come from the working canvas (overlaps see earlier results); the mask
	is `cropped_mask` resized to the crop; `blur` is measured in pixels of
	the INPUT image and scaled by the working growth for the latent
	`noise_mask`; the result is scaled back, clipped and blended with the
	same soft edge. An upscale model runs through ComfyUI's own
	ImageUpscaleWithModel (looked up in `NODE_CLASS_MAPPINGS`, then the
	legacy module attribute, then `comfy_extras.nodes_upscale_model`);
	decoder and model outputs are `.detach()`ed (outside
	`torch.inference_mode()` they carry a grad history that breaks the
	numpy-backed lanczos). Preview = the refined segments, not the whole
	image: live latent previews while sampling; then every refined
	segment's crop region of the finished frame is saved by the label
	filter's `_save_temp_previews` under the base `segs_detailer` (fresh
	run folder `Lukutar/segs_detailer_00001/`, prompt/workflow metadata)
	and emitted as `ui.images`, and all crops laid out by `contact_sheet`
	(torch-free, `core/segs_detailer.py`: native pixel size, row by
	row, roughly square) replace the last latent frame through `_push_preview`
	(the Vue frontend shows a live preview frame in preference to
	executed outputs); with nothing refined the whole image plays both
	parts like KSampler (Bundle); `web/js/ksampler_bundle.js` serves both
	nodes.
The nodes' behavioral contract (inputs, batch semantics, auto-tune,
progress reporting, markup grammar) is specified in `README.md`; keep
the README in sync with any behavior change.

## Layout & architecture boundaries

- `core/` — pure numpy/OpenCV processing engines. **No ComfyUI imports,
  no torch** — must stay importable and unit-testable on any plain
  python that has numpy + opencv.
- `nodes/` — ComfyUI node classes (`INPUT_TYPES`, tensor glue, progress
  bar). `comfy` imports must be lazy and guarded with
  `try: from comfy... except ImportError: return None` so the module
  imports outside the ComfyUI runtime (pattern: `_make_progress_bar` in
  `nodes/color_match.py`). The prompt-annotation nodes and the
  variable nodes (`nodes/variables.py`) need neither torch nor comfy
  and stay pure-python.
- `web/js/` — frontend extensions served via `WEB_DIRECTORY` in the root
  `__init__.py` (rich highlighted input + popup editor for Prompt
  Annotate; invisible Set/Get Variable auto-connection; Set/Get Bundle
  slot growth + invisible per-slot links; Group Switch
  dynamic group rows; "Paste (Clipspace, Keep Mask)" / "Paste Image
  (Keep Mask)" context-menu items that re-bake the current file's
  alpha-mask onto a pasted clipspace/clipboard image (work on both the
  legacy and the Nodes-2.0 Vue menu — via `getExtraMenuOptions`, which
  the v2 menu converts into its "Extensions" section), see README;
  `save_image.js` hides/shows the metadata socket on
  format change; `metadata_blocks.js` collapses name/value pairs beyond
  `num_blocks`; `metadata_merge.js` grows/collapses `meta_N` inputs).
  Vanilla ES modules, no build step; the pack must stay fully functional
  without them (for Set/Get that means wiring the value input manually;
  for Set/Get Bundle, hand-wiring the slot_1..slot_16 fallback bus; for
  Group Switch, setting the `group_states` JSON by hand).
- `utils/` — torch IMAGE-tensor ⇄ numpy frame conversion helpers
  (B,H,W,3 float [0,1] RGB ⇄ HWC float32 [0,255] RGB).
- `tests/unit/` — engine tests, torch-free. `tests/smoke_test_comfyui_load.py`
  — node loading + end-to-end run, ComfyUI's embedded python only.

Adding a node: engine in `core/`, node class in `nodes/`, then register
it in `nodes/__init__.py` (`NODE_CLASS_MAPPINGS` +
`NODE_DISPLAY_NAME_MAPPINGS`). ComfyUI menu categories: `Lukutar/Image`
for image nodes, `Lukutar/Prompt` for the prompt-annotation nodes,
`Lukutar/Variables` for the variable pair, `Lukutar/Metadata` for the
metadata trio, `Lukutar/Groups` for the Group Switch, `Lukutar/Seeds`
for seed-related nodes, `Lukutar/Bundle` for the checkpoint-bundle
pipeline nodes (Load Checkpoint, LoRA List, KSampler, Detailer, Bundle
Pack/Unpack) and `Lukutar/Info` for the info-utility nodes (Info
Pack/Unpack, Info to A1111).

## Commands

```bash
# Unit tests — any python with numpy, opencv-python, pytest (no torch)
pytest

# Lint (ruff: line-length 88, rules E,F,W,I,UP,B,SIM)
ruff check .

# Type check — plain `mypy core` FAILS (see gotchas); use:
mypy --explicit-package-bases core

# Node load + e2e smoke test — MUST use ComfyUI's embedded python
"C:/Ai/ComfyUI_windows_portable/python_embeded/python.exe" tests/smoke_test_comfyui_load.py
```

The pack is **not pip-installed**; it is cloned into `ComfyUI/custom_nodes`.
`requirements.txt` carries `opencv-python` and `pillow-jxl-plugin` —
torch and numpy come from the ComfyUI runtime. The `[project]`/`[tool.comfy]` tables in
`pyproject.toml` are registry + package metadata (no pip semantics);
pytest/ruff/mypy config lives in its tool sections.

## Releases (ComfyUI registry)

Published by CI, never by hand. Pushing a `v*` tag (or pressing "Run
workflow" in the Actions tab) makes `.github/workflows/publish_action.yml`
run Comfy-Org/publish-node-action with the `REGISTRY_ACCESS_TOKEN` repo
secret and publish the version written in `pyproject.toml` to the
registry — publisher `mistress-lukutar`, node id `lukutar-nodes`
(registry.comfy.org/publishers/mistress-lukutar).

```bash
# checks green first: pytest, ruff, mypy, smoke test (see Commands)
# bump the version in BOTH __init__.py.__version__ and pyproject.toml
git commit -m "chore(release): bump version to X.Y.Z"
git tag vX.Y.Z
git push origin main --tags
```

- Verify: `gh run list --workflow=publish_action.yml` (expect success),
  then `curl -s https://api.comfy.org/nodes/lukutar-nodes/versions`
  must list the new version.
- A published version can never be republished — the registry answers
  400 "The node version already exists". A forgotten bump = red run.
- The registry node name (`lukutar-nodes` in `pyproject.toml`) is
  immutable after the first publish; `DisplayName` is changeable.
- The workflow deliberately does NOT fire on `pyproject.toml` edits:
  the file changes for non-release reasons too. The tag is the release.
- The package is every git-tracked file minus `.comfyignore` — when
  adding dev-only files, extend `.comfyignore` so they don't ship.

## Import / pytest gotchas

- The repo folder name contains a hyphen and is **not a valid python
  package name**. Consequences:
  - mypy errors with "not a valid Python package name" unless run with
    `--explicit-package-bases`.
  - Unit tests import `core` through a stub parent package aliased
    `comfyui_lukutar_nodes` (`tests/conftest.py`), which deliberately
    does **not** execute the root `__init__.py` (it would pull in torch).
- pytest runs with `--import-mode=importlib` and root `conftest.py` sets
  `collect_ignore = ["__init__.py"]` — don't remove either; pytest 9
  would otherwise try to import the root `__init__` and fail.
- Root `__init__.py` is dual-mode: imported as a package it exports the
  real node mappings; imported as a bare module (no package context) it
  exposes empty mappings instead of failing. ComfyUI never takes the
  bare-module branch.

## Conventions

- Python >= 3.10. Every module starts with the header docstring
  (`File / Brief / Author / Date / Version`) followed by
  `from __future__ import annotations`.
- Google-style docstrings (`Args:` / `Returns:`); `#:` doc comments on
  module constants; combo choices exposed as module-level string tuples
  (e.g. `MATCH_METHODS` in `core/color_matcher.py`) and re-exported via
  the package `__init__` `__all__`.
- Use module loggers (`logging.getLogger(__name__)`), not print.
- Version is tracked in **both** `__init__.py.__version__` and
  `pyproject.toml` — bump them together (release flow: see Releases).
