import { app } from "../../../scripts/app.js";

const PREVIEW_NODES = new Set([
    "LoadVideoFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3StreamDecodeSave",
    "VideoCompareFilesFast",
]);

function isPreviewWidget(w) {
    if (!w) return false;
    const name = (w.name || "").toLowerCase();
    if (name === "$$canvas-image-preview" || name === "videopreview" || name.includes("preview")) {
        return true;
    }
    if (w.type === "preview" || w.type === "IMAGE_PREVIEW") {
        return true;
    }
    if (w.element && typeof w.element.querySelector === "function") {
        return Boolean(w.element.querySelector("video, img"));
    }
    return false;
}

function applyPreviewVisibility(node) {
    const hidden = Boolean(node.properties?.hidePreview);

    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!isPreviewWidget(w)) continue;
            if (hidden) {
                if (!w._minimaxOrigComputeSize) {
                    w._minimaxOrigComputeSize = w.computeSize;
                }
                w.computeSize = () => [0, -4];
                w.hidden = true;
                if (w.element) {
                    w.element.style.display = "none";
                    for (const v of w.element.querySelectorAll?.("video") || []) {
                        v.pause?.();
                    }
                }
            } else {
                if (w._minimaxOrigComputeSize) {
                    w.computeSize = w._minimaxOrigComputeSize;
                    delete w._minimaxOrigComputeSize;
                }
                delete w.hidden;
                if (w.element) {
                    w.element.style.display = "";
                }
            }
        }
    }

    if (hidden) {
        if (node.imgs && node.imgs.length > 0) {
            node._minimaxHiddenImgs = node.imgs;
            node.imgs = null;
        }
    } else if (node._minimaxHiddenImgs) {
        node.imgs = node._minimaxHiddenImgs;
        delete node._minimaxHiddenImgs;
    }

    const computed = node.computeSize?.();
    if (computed) {
        node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "minimax_h3_fast.preview_toggle",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!PREVIEW_NODES.has(nodeData?.name)) return;

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const res = origOnConfigure?.apply(this, args);
            if (this.properties?.hidePreview) {
                requestAnimationFrame(() => applyPreviewVisibility(this));
            }
            return res;
        };

        const origOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (...args) {
            const res = origOnExecuted?.apply(this, args);
            if (this.properties?.hidePreview) {
                requestAnimationFrame(() => applyPreviewVisibility(this));
            }
            return res;
        };

        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const res = origGetExtraMenuOptions?.apply(this, arguments);
            const hidden = Boolean(this.properties?.hidePreview);
            const item = {
                content: hidden ? "Show preview" : "Hide preview",
                callback: () => {
                    this.properties = this.properties || {};
                    this.properties.hidePreview = !hidden;
                    applyPreviewVisibility(this);
                },
            };
            if (Array.isArray(options)) {
                options.unshift(item, null);
            }
            return res;
        };
    },
});
