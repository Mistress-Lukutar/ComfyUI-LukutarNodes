/**
 * File:   ksampler_bundle.js
 * Brief:  KSampler (Bundle) and Detailer (Bundle) — make the temp
 *         previews copyable without duplicating the preview picture.
 * Author: Mistress-Lukutar
 * Date:   2026-12-14
 * Version: v0.3.0
 *
 * Both nodes display their result through the binary preview channel:
 * a finished picture replaces the last latent noise frame on the node
 * (KSampler (Bundle): the decoded frame; Detailer (Bundle): a sheet of
 * the refined segments).  The backend additionally saves temp PNGs and
 * emits them as the "executed" output ui — every decoded frame for
 * KSampler (Bundle), one crop per refined segment for Detailer
 * (Bundle).  This extension makes that output useful without showing
 * the same picture twice:
 *
 * - `node.hideOutputImages = true` keeps the v2 output section hidden.
 *   The v2 output display prefers live preview frames over executed
 *   outputs, so rendering the section would show the same picture a
 *   second time below the preview (the v1 canvas renderer draws
 *   node.imgs once and is unaffected by the flag).
 * - `node.imgs` is fed with /view URLs of the temp files on
 *   `onExecuted`, which is what the right-click menu (Open Image /
 *   Copy Image / Save Image) is built from.  Open and Save then work
 *   against the real full-resolution temp file instead of the JPEG
 *   preview blob.
 *
 * Served at /extensions/<pack>/js/ksampler_bundle.js, hence the THREE
 * parent hops to reach /scripts/app.js.
 */

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.info("[LukutarNodes.KSamplerBundle] extension loaded");

/** Nodes that show their finished image through the preview channel. */
const NODE_NAMES = new Set(["BundleKSampler", "BundleDetailer"]);

/** Build the /view URL for an executed image reference. */
function viewUrl(image) {
  const params = new URLSearchParams();
  params.set("filename", image.filename ?? "");
  params.set("subfolder", image.subfolder ?? "");
  params.set("type", image.type ?? "temp");
  return api.apiURL(`/view?${params.toString()}`);
}

app.registerExtension({
  name: "Lukutar.BundleKSampler",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_NAMES.has(nodeData.name)) return;

    const originalNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = originalNodeCreated?.apply(this, arguments);
      this.hideOutputImages = true;
      return result;
    };

    const originalOnExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      originalOnExecuted?.apply(this, arguments);
      const images = output?.images;
      if (!Array.isArray(images) || images.length === 0) return;
      this.previewMediaType = "image";
      this.imgs = images
        .filter((image) => image && image.filename)
        .map((image) => {
          const img = new Image();
          img.src = viewUrl(image);
          return img;
        });
    };
  },
});
