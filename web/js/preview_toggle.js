import { app } from "../../../scripts/app.js";

const PREVIEW_NODES = new Set([
    "LoadVideoFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3StreamDecodeSave",
    "VideoCompareFilesFast",
]);

const PLACEHOLDER_WIDGET = "minimax_layout_placeholder";
const MIN_PREVIEW_HEIGHT = 60;
const DEFAULT_VIDEO_VOLUME = 0.15;

function applyDefaultVideoVolume(root) {
    if (!root?.querySelectorAll) return;
    for (const video of root.querySelectorAll("video")) {
        if (video.dataset.minimaxVolumeInit) continue;
        video.volume = DEFAULT_VIDEO_VOLUME;
        video.dataset.minimaxVolumeInit = "1";
    }
}

function observePreviewVolume(element) {
    applyDefaultVideoVolume(element);
    if (!element || element.dataset?.minimaxVolObserved || typeof MutationObserver !== "function") return;
    element.dataset.minimaxVolObserved = "1";
    new MutationObserver(() => applyDefaultVideoVolume(element)).observe(element, {
        childList: true,
        subtree: true,
    });
}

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

function hasPlaceholder(node) {
    return Boolean(
        node._minimaxOverlayEl ||
        node.widgets?.some((w) => w.name === PLACEHOLDER_WIDGET)
    );
}

function applyWidgetSizing(w, hidden) {
    if (!w) return;
    if (hidden) {
        w.computeSize = () => [0, -4];
        w.hidden = true;
    } else {
        // Delete fixed computeSize so LiteGraph measureWidget treats it as growable via computeLayoutSize
        delete w.computeSize;
        w.computeLayoutSize = () => ({ minHeight: MIN_PREVIEW_HEIGHT, minWidth: 1 });
        delete w.hidden;
    }
    if (w.options && typeof w.options === "object") {
        w.options.getMinHeight = () => (hidden ? 0 : MIN_PREVIEW_HEIGHT);
    }
    if (w.element) {
        w.element.hidden = hidden;
        w.element.style.display = hidden ? "none" : "";
        w.element.style.overflow = "hidden";
        observePreviewVolume(w.element);
        for (const media of w.element.querySelectorAll?.("video, img") || []) {
            media.style.width = "100%";
            media.style.height = "100%";
            media.style.maxWidth = "100%";
            media.style.maxHeight = "100%";
            media.style.objectFit = "contain";
            if (hidden && media.tagName === "VIDEO") {
                media.pause?.();
            }
        }
    }
}

function buildPlaceholderElement(pw, ph, overlay) {
    const el = document.createElement("div");
    el.style.cssText =
        (overlay
            ? "position:absolute;inset:0;z-index:10;"
            : "width:100%;height:100%;") +
        "box-sizing:border-box;display:flex;align-items:center;justify-content:center;" +
        "background:repeating-linear-gradient(45deg,rgba(30,30,36,0.92),rgba(30,30,36,0.92) 10px,rgba(38,38,47,0.92) 10px,rgba(38,38,47,0.92) 20px);" +
        "border:1px dashed #666;border-radius:6px;color:#bbb;font:12px/1.4 monospace;text-align:center;" +
        "overflow:hidden;pointer-events:none;user-select:none;";
    el.innerHTML = `<div><div>Layout Placeholder</div><div style="opacity:0.75">${pw}×${ph}</div></div>`;
    return el;
}

function removePlaceholder(node, resize = true) {
    let removed = false;
    if (node._minimaxOverlayEl) {
        node._minimaxOverlayEl.remove();
        delete node._minimaxOverlayEl;
        removed = true;
    }
    if (Array.isArray(node.widgets)) {
        const idx = node.widgets.findIndex((w) => w.name === PLACEHOLDER_WIDGET);
        if (idx !== -1) {
            const [w] = node.widgets.splice(idx, 1);
            w.onRemove?.();
            w.element?.remove?.();
            removed = true;
            if (resize) {
                const computed = node.computeSize?.();
                if (computed) {
                    node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
                }
            }
        }
    }
    if (removed) {
        node.setDirtyCanvas?.(true, true);
    }
    return removed;
}

function addPlaceholder(node) {
    if (hasPlaceholder(node)) return;
    const isCompare = node.comfyClass === "VideoCompareFilesFast" || node.type === "VideoCompareFilesFast";
    const pw = isCompare ? 1536 : 768;
    const ph = 1344;

    const existing = node.widgets?.find((w) => isPreviewWidget(w) && w.element && !w.hidden);
    if (existing) {
        if (!existing.element.style.position) {
            existing.element.style.position = "relative";
        }
        const overlay = buildPlaceholderElement(pw, ph, true);
        existing.element.appendChild(overlay);
        node._minimaxOverlayEl = overlay;
        node.setDirtyCanvas?.(true, true);
        return;
    }

    const wrap = buildPlaceholderElement(pw, ph, false);
    const widget = node.addDOMWidget(PLACEHOLDER_WIDGET, "preview", wrap, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => MIN_PREVIEW_HEIGHT,
    });
    widget.serialize = false;
    delete widget.computeSize;
    widget.computeLayoutSize = () => ({ minHeight: MIN_PREVIEW_HEIGHT, minWidth: 1 });

    const computed = node.computeSize?.();
    if (computed) {
        const curW = Math.max(node.size?.[0] ?? 280, computed[0]);
        const targetPreviewH = Math.min(320, Math.round((curW - 20) * (ph / pw)));
        const targetH = Math.max(node.size?.[1] ?? 0, computed[1] - MIN_PREVIEW_HEIGHT + targetPreviewH);
        node.setSize([curW, targetH]);
    }
    node.setDirtyCanvas?.(true, true);
}

function applyPreviewVisibility(node, resize = true) {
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
            applyWidgetSizing(w, hidden);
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

    if (resize) {
        const computed = node.computeSize?.();
        if (computed) {
            const targetH = hidden
                ? computed[1]
                : Math.max(computed[1], node._minimaxExpandedHeight ?? node.size?.[1] ?? computed[1]);
            node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), targetH]);
        }
        if (!hidden) {
            delete node._minimaxExpandedHeight;
        }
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

        for (const fnName of ["addDOMWidget", "addCustomWidget"]) {
            const orig = nodeType.prototype[fnName];
            if (typeof orig !== "function") continue;
            nodeType.prototype[fnName] = function (...args) {
                const w = orig.apply(this, args);
                if (isPreviewWidget(w)) {
                    const hidden = Boolean(this.properties?.hidePreview);
                    // Defer one microtask/frame so ComfyUI finishes attaching its computeLayoutSize first
                    Promise.resolve().then(() => {
                        applyWidgetSizing(w, Boolean(this.properties?.hidePreview));
                        if (this.properties?.hidePreview) {
                            applyPreviewVisibility(this, true);
                        } else {
                            this.setDirtyCanvas?.(true, true);
                        }
                    });
                    if (hidden && w.element) {
                        w.element.hidden = true;
                        w.element.style.display = "none";
                    }
                }
                return w;
            };
        }

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const res = origOnNodeCreated?.apply(this, args);
            requestAnimationFrame(() => applyPreviewVisibility(this, false));
            return res;
        };

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const res = origOnConfigure?.apply(this, args);
            requestAnimationFrame(() => applyPreviewVisibility(this, Boolean(this.properties?.hidePreview)));
            return res;
        };

        const origOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (...args) {
            removePlaceholder(this, false);
            const res = origOnExecuted?.apply(this, args);
            requestAnimationFrame(() => applyPreviewVisibility(this, Boolean(this.properties?.hidePreview)));
            return res;
        };

        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const res = origGetExtraMenuOptions?.apply(this, arguments);
            if (!Array.isArray(options)) return res;

            const hidden = Boolean(this.properties?.hidePreview);
            const placeholderActive = hasPlaceholder(this);
            const anyPlaceholder = (app.graph?._nodes || []).some(
                (n) => PREVIEW_NODES.has(n.comfyClass || n.type) && hasPlaceholder(n)
            );

            options.unshift(
                {
                    content: hidden ? "Show preview" : "Hide preview",
                    callback: () => {
                        this.properties = this.properties || {};
                        this.properties.hidePreview = !hidden;
                        applyPreviewVisibility(this, true);
                    },
                },
                {
                    content: placeholderActive ? "Hide layout placeholder" : "Show layout placeholder",
                    callback: () => {
                        if (placeholderActive) {
                            removePlaceholder(this, true);
                        } else {
                            if (this.properties?.hidePreview) {
                                this.properties.hidePreview = false;
                                applyPreviewVisibility(this, true);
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
