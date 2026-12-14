import { app } from "../../../scripts/app.js";

const PREVIEW_NODES = new Set([
    "LoadVideoFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3StreamDecodeSave",
    "VideoCompareFilesFast",
]);

const PLACEHOLDER_WIDGET = "minimax_layout_placeholder";

function isPreviewWidget(w) {
    if (!w || w.name === PLACEHOLDER_WIDGET) return false;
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

function removePlaceholder(node, resize = true) {
    if (!Array.isArray(node.widgets)) return false;
    const idx = node.widgets.findIndex((w) => w.name === PLACEHOLDER_WIDGET);
    if (idx === -1) return false;
    const [w] = node.widgets.splice(idx, 1);
    w.onRemove?.();
    w.element?.remove?.();
    if (resize) {
        const computed = node.computeSize?.();
        if (computed) {
            node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
        }
        node.setDirtyCanvas?.(true, true);
    }
    return true;
}

function addPlaceholder(node) {
    if (node.widgets?.some((w) => w.name === PLACEHOLDER_WIDGET)) return;
    const isCompare = node.comfyClass === "VideoCompareFilesFast" || node.type === "VideoCompareFilesFast";
    const pw = isCompare ? 1536 : 768;
    const ph = 1344;
    const aspect = ph / pw;

    const wrap = document.createElement("div");
    wrap.style.cssText =
        "width:100%;box-sizing:border-box;display:flex;align-items:center;justify-content:center;" +
        "background:repeating-linear-gradient(45deg,#1e1e24,#1e1e24 10px,#26262f 10px,#26262f 20px);" +
        "border:1px dashed #666;border-radius:6px;color:#bbb;font:12px/1.4 monospace;text-align:center;" +
        `aspect-ratio:${pw}/${ph};overflow:hidden;pointer-events:none;user-select:none;`;
    wrap.innerHTML = `<div><div>Layout Placeholder</div><div style="opacity:0.75">${pw}×${ph}</div></div>`;

    const widget = node.addDOMWidget(PLACEHOLDER_WIDGET, "preview", wrap, {
        serialize: false,
        hideOnZoom: false,
    });
    widget.serialize = false;
    widget.computeSize = (width) => {
        const w = Math.max(160, (width || node.size?.[0] || 280) - 20);
        return [w, Math.round(w * aspect) + 12];
    };

    const computed = node.computeSize?.();
    if (computed) {
        node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
    }
    node.setDirtyCanvas?.(true, true);
}

function applyPreviewVisibility(node) {
    const hidden = Boolean(node.properties?.hidePreview);

    if (hidden) {
        if (node._minimaxExpandedHeight == null && node.size?.[1]) {
            node._minimaxExpandedHeight = node.size[1];
        }
        removePlaceholder(node, false);
    }

    if (Array.isArray(node.widgets)) {
        for (const w of node.widgets) {
            if (!isPreviewWidget(w)) continue;
            if (hidden) {
                if (!w._minimaxSizePatched) {
                    w._minimaxHadOwnComputeSize = Object.prototype.hasOwnProperty.call(w, "computeSize");
                    w._minimaxOrigComputeSize = w.computeSize;
                    w._minimaxSizePatched = true;
                }
                w.computeSize = () => [0, -4];
                w.hidden = true;
                if (w.element) {
                    w.element.hidden = true;
                    w.element.style.display = "none";
                    for (const v of w.element.querySelectorAll?.("video") || []) {
                        v.pause?.();
                    }
                }
            } else {
                if (w._minimaxSizePatched) {
                    if (w._minimaxHadOwnComputeSize) {
                        w.computeSize = w._minimaxOrigComputeSize;
                    } else {
                        delete w.computeSize;
                    }
                    delete w._minimaxSizePatched;
                    delete w._minimaxHadOwnComputeSize;
                    delete w._minimaxOrigComputeSize;
                }
                w.hidden = false;
                delete w.hidden;
                if (w.element) {
                    w.element.hidden = false;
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
        const targetH = hidden
            ? computed[1]
            : Math.max(computed[1], node._minimaxExpandedHeight ?? 0);
        node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), targetH]);
    }
    if (!hidden) {
        delete node._minimaxExpandedHeight;
    }
    node.setDirtyCanvas?.(true, true);
}

function toggleAllPlaceholders(show) {
    const nodes = app.graph?._nodes || [];
    for (const n of nodes) {
        const cls = n.comfyClass || n.type;
        if (!PREVIEW_NODES.has(cls)) continue;
        if (show) {
            if (n.properties?.hidePreview) continue;
            addPlaceholder(n);
        } else {
            removePlaceholder(n, true);
        }
    }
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
            removePlaceholder(this, false);
            const res = origOnExecuted?.apply(this, args);
            if (this.properties?.hidePreview) {
                requestAnimationFrame(() => applyPreviewVisibility(this));
            }
            return res;
        };

        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const res = origGetExtraMenuOptions?.apply(this, arguments);
            if (!Array.isArray(options)) return res;

            const hidden = Boolean(this.properties?.hidePreview);
            const hasPlaceholder = Boolean(this.widgets?.some((w) => w.name === PLACEHOLDER_WIDGET));
            const anyPlaceholder = (app.graph?._nodes || []).some(
                (n) => PREVIEW_NODES.has(n.comfyClass || n.type) && n.widgets?.some((w) => w.name === PLACEHOLDER_WIDGET)
            );

            options.unshift(
                {
                    content: hidden ? "Show preview" : "Hide preview",
                    callback: () => {
                        this.properties = this.properties || {};
                        this.properties.hidePreview = !hidden;
                        applyPreviewVisibility(this);
                    },
                },
                {
                    content: hasPlaceholder ? "Hide layout placeholder" : "Show layout placeholder",
                    callback: () => {
                        if (hasPlaceholder) {
                            removePlaceholder(this, true);
                        } else {
                            if (this.properties?.hidePreview) {
                                this.properties.hidePreview = false;
                                applyPreviewVisibility(this);
                            }
                            addPlaceholder(this);
                        }
                    },
                },
                {
                    content: anyPlaceholder ? "Clear all layout placeholders" : "Show all layout placeholders",
                    callback: () => toggleAllPlaceholders(!anyPlaceholder),
                },
                null
            );
            return res;
        };
    },
});
