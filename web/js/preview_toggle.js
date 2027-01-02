import { app } from "../../../scripts/app.js";

const PREVIEW_NODES = new Set([
    "LoadVideoFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3StreamDecodeSave",
    "VideoCompareFilesFast",
    "VideoSaveFast",
]);

const PLACEHOLDER_WIDGET = "minimax_layout_placeholder";
const MIN_PREVIEW_HEIGHT = 60;
const DEFAULT_VIDEO_VOLUME = 0.15;
const RESET_ZERO_WIDGETS = new Set(["frame_load_cap", "skip_first_frames"]);
const TRIM_BAR_TOOLTIP =
    "Visual trim bar (exact on CFR; approx ±1f on VFR). [In] writes skip_first_frames; [Out] writes frame_load_cap.";

const savedWidgetSizing = new WeakMap();
const previewObservers = new WeakMap();
const nodeObservedElements = new WeakMap();
const hookedRemoveWidgets = new WeakSet();
const hookedRemovedNodes = new WeakSet();
const trimBarCleanups = new WeakMap();

function parseStrictInt(val) {
    if (val == null) return null;
    if (typeof val === "string" && val.trim() === "") return null;
    const n = Math.round(Number(val));
    return Number.isFinite(n) ? n : null;
}

function clampIntWidget(widget, val) {
    let n = parseStrictInt(val);
    if (n === null) n = 0;
    const min = widget.options?.min;
    const max = widget.options?.max;
    if (min != null && n < min) n = min;
    if (max != null && n > max) n = max;
    return n;
}

function commitIntWidgetValue(widget, targetNode, nextVal, pos = [0, 0], event = null, canvas = null) {
    if (!widget || !targetNode) return false;
    const parsed = parseStrictInt(nextVal);
    if (parsed === null) return false;
    const clamped = clampIntWidget(widget, parsed);
    if (clamped !== widget.value) {
        const prevVal = widget.value;
        targetNode.graph?.beforeChange?.();
        widget.value = clamped;
        widget.callback?.(widget.value, canvas ?? app.canvas, targetNode, pos, event);
        targetNode.onWidgetChanged?.(widget.name, widget.value, prevVal, widget);
        targetNode.graph?.incrementVersion?.();
        targetNode.graph?.afterChange?.();
        targetNode.setDirtyCanvas?.(true, true);
        return true;
    }
    return false;
}

function isWidgetConvertedOrHidden(node, w) {
    return Boolean(
        !w ||
        w.type === "converted-widget" ||
        w.visibility?.suppression?.byConnection ||
        w.hidden ||
        node?.inputs?.some(
            (inp) => inp?.link != null && (inp.widget?.name === w.name || inp.name === w.name)
        )
    );
}

function decorateResetToZeroWidget(node, w) {
    if (w._minimaxResetAttached) return;
    if (globalThis.LiteGraph?.vueNodesMode || isWidgetConvertedOrHidden(node, w)) return;

    const origCallback = typeof w.callback === "function" ? w.callback : null;
    const origDraw = typeof w.draw === "function" ? w.draw : null;
    const origMouse = typeof w.mouse === "function" ? w.mouse : null;
    const origOnClick = typeof w.onClick === "function" ? w.onClick : null;
    const origOnDrag = typeof w.onDrag === "function" ? w.onDrag : null;
    const origOnPointerDown = typeof w.onPointerDown === "function" ? w.onPointerDown : null;

    w._minimaxResetAttached = true;
    w._minimaxDownZone = 0;
    w._minimaxDragged = false;

    const getZone = (x, widgetWidth) => {
        const margin = 15;
        if (x > margin + 2 && x < margin + 18) return -1; // dec
        if (x > widgetWidth - margin - 18 && x < widgetWidth - margin - 2) return 1; // inc
        if (x > widgetWidth - margin - 35 && x <= widgetWidth - margin - 18) return 2; // reset
        return 0;
    };

    const getStep = (widget) =>
        Math.max(1, Math.round((widget.options?.step2 ?? widget.options?.step ?? 10) / 10));

    const commitValue = (widget, targetNode, nextVal, pos, event, canvas) => {
        commitIntWidgetValue(widget, targetNode, nextVal, pos, event, canvas);
    };

    w.callback = function (v, canvas, targetNode, pos, event) {
        const parsed = parseStrictInt(v);
        const clamped = parsed === null ? clampIntWidget(this, this.value ?? 0) : clampIntWidget(this, parsed);
        this.value = clamped;
        if (origCallback) {
            return origCallback.call(this, clamped, canvas, targetNode, pos, event);
        }
    };

    w.draw = function (ctx, targetNode, widget_width, y, H) {
        const LG = globalThis.LiteGraph;
        const n = targetNode || node;
        if (LG?.vueNodesMode || isWidgetConvertedOrHidden(n, this)) {
            return origDraw ? origDraw.call(this, ctx, n, widget_width, y, H) : undefined;
        }
        const showText =
            (app.canvas?.ds?.scale ?? 1) >= (app.canvas?.low_quality_zoom_threshold ?? 0.5);
        const margin = 15;
        ctx.save();
        ctx.strokeStyle = LG?.WIDGET_OUTLINE_COLOR || "#666";
        ctx.fillStyle = LG?.WIDGET_BGCOLOR || "#222";
        ctx.beginPath();
        if (showText && ctx.roundRect) {
            ctx.roundRect(margin, y, widget_width - margin * 2, H, [H * 0.5]);
        } else {
            ctx.rect(margin, y, widget_width - margin * 2, H);
        }
        ctx.fill();

        if (showText) {
            if (!this.disabled) ctx.stroke();

            // Circular reset-to-0 icon just left of the right stepper arrow
            const active = Number(this.value) !== 0 && !this.disabled;
            const rcx = widget_width - margin - 26;
            const rcy = y + H * 0.5;
            ctx.save();
            ctx.strokeStyle = active
                ? (LG?.WIDGET_TEXT_COLOR || "#ddd")
                : (LG?.WIDGET_OUTLINE_COLOR || "#666");
            ctx.fillStyle = ctx.strokeStyle;
            ctx.lineWidth = 1.25;
            ctx.beginPath();
            ctx.arc(rcx, rcy, 4, Math.PI * 1.5, Math.PI);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(rcx, rcy - 1.5);
            ctx.lineTo(rcx, rcy - 6.5);
            ctx.lineTo(rcx - 4, rcy - 3.5);
            ctx.closePath();
            ctx.fill();
            ctx.restore();

            // Left / right stepper triangles
            if (!this.disabled) {
                ctx.fillStyle = LG?.WIDGET_TEXT_COLOR || "#ddd";
                ctx.beginPath();
                ctx.moveTo(margin + 16, y + 5);
                ctx.lineTo(margin + 6, y + H * 0.5);
                ctx.lineTo(margin + 16, y + H - 5);
                ctx.closePath();
                ctx.fill();

                ctx.beginPath();
                ctx.moveTo(widget_width - margin - 16, y + 5);
                ctx.lineTo(widget_width - margin - 6, y + H * 0.5);
                ctx.lineTo(widget_width - margin - 16, y + H - 5);
                ctx.closePath();
                ctx.fill();
            }

            // Label and value
            ctx.textAlign = "left";
            ctx.fillStyle = LG?.WIDGET_SECONDARY_TEXT_COLOR || "#999";
            ctx.fillText(this.label || this.name, margin * 2 + 5, y + H * 0.7);

            ctx.textAlign = "right";
            ctx.fillStyle = LG?.WIDGET_TEXT_COLOR || "#ddd";
            ctx.fillText(String(this.value ?? 0), widget_width - margin * 2 - 20, y + H * 0.7);
        }
        ctx.restore();
    };

    w.onPointerDown = function (pointer, targetNode, canvas) {
        const LG = globalThis.LiteGraph;
        const n = targetNode || node;
        if (LG?.vueNodesMode || isWidgetConvertedOrHidden(n, this)) {
            return origOnPointerDown ? origOnPointerDown.call(this, pointer, n, canvas) : false;
        }
        if (this.disabled) return false;
        const e = pointer?.eDown ?? pointer;
        const x = (e?.canvasX ?? 0) - (n.pos?.[0] ?? 0);
        const widgetWidth = this.width || n.size?.[0] || 200;
        const zone = getZone(x, widgetWidth);
        this._minimaxDownZone = zone;
        this._minimaxDragged = false;
        if (zone === 2) {
            commitValue(this, n, 0, [x, 0], e, canvas);
            return true;
        }
        return origOnPointerDown ? origOnPointerDown.call(this, pointer, n, canvas) : false;
    };

    w.onClick = function (args) {
        const LG = globalThis.LiteGraph;
        const n = args?.node || node;
        if (LG?.vueNodesMode || isWidgetConvertedOrHidden(n, this)) {
            return origOnClick ? origOnClick.call(this, args) : undefined;
        }
        if (this.disabled) return;
        const e = args?.e;
        const canvas = args?.canvas ?? app.canvas;
        const widgetWidth = this.width || n.size?.[0] || 200;
        const x = (e?.canvasX ?? 0) - (n.pos?.[0] ?? 0);
        const zone = getZone(x, widgetWidth);
        const step = getStep(this);
        if (zone === 2) {
            commitValue(this, n, 0, [x, 0], e, canvas);
            return;
        }
        if (zone === -1 || zone === 1) {
            commitValue(this, n, Number(this.value || 0) + zone * step, [x, 0], e, canvas);
            return;
        }
        canvas?.prompt?.("Value", String(this.value ?? 0), (v) => commitValue(this, n, v, [x, 0], e, canvas), e);
    };

    w.onDrag = function (args) {
        const LG = globalThis.LiteGraph;
        const n = args?.node || node;
        if (LG?.vueNodesMode || isWidgetConvertedOrHidden(n, this)) {
            return origOnDrag ? origOnDrag.call(this, args) : undefined;
        }
        if (this._minimaxDownZone === 2 || this.disabled) return;
        return origOnDrag ? origOnDrag.call(this, args) : undefined;
    };

    w.mouse = function (event, pos, targetNode) {
        const LG = globalThis.LiteGraph;
        const n = targetNode || node;
        if (LG?.vueNodesMode || isWidgetConvertedOrHidden(n, this)) {
            return origMouse ? origMouse.call(this, event, pos, n) : false;
        }
        if (this.disabled) return false;
        const widgetWidth = this.width || n.size?.[0] || 200;
        const x = pos[0];
        const step = getStep(this);
        const zone = getZone(x, widgetWidth);
        const commit = (nextVal) => commitValue(this, n, nextVal, pos, event, app.canvas);

        if (event.type === "pointerdown") {
            this._minimaxDownZone = zone;
            this._minimaxDragged = false;
            if (zone === 2) {
                commit(0);
                return true;
            }
            if (zone === -1 || zone === 1) {
                commit(Number(this.value || 0) + zone * step);
                return true;
            }
        } else if (event.type === "pointermove" && this._minimaxDownZone !== 2 && event.deltaX) {
            this._minimaxDragged = true;
            commit(Number(this.value || 0) + Math.sign(event.deltaX) * step);
            return true;
        } else if (event.type === "pointerup") {
            const wasButton = this._minimaxDownZone !== 0 || zone !== 0;
            const dragged = this._minimaxDragged;
            this._minimaxDownZone = 0;
            this._minimaxDragged = false;
            if (!wasButton && !dragged && event.click_time < 200) {
                app.canvas?.prompt?.(
                    "Value",
                    String(this.value ?? 0),
                    (v) => commit(v),
                    event
                );
            }
            return true;
        }
        return true;
    };
}

function attachLoadVideoResetButtons(node) {
    const cls = node?.comfyClass || node?.type;
    if (cls !== "LoadVideoFast" || !Array.isArray(node.widgets)) return;
    if (globalThis.LiteGraph?.vueNodesMode) return;
    for (let i = 0; i < node.widgets.length; i++) {
        const w = node.widgets[i];
        if (w && RESET_ZERO_WIDGETS.has(w.name) && !w._minimaxResetAttached) {
            decorateResetToZeroWidget(node, w);
        }
    }
}

function applyDefaultVideoVolume(root) {
    if (!root?.querySelectorAll) return;
    for (const video of root.querySelectorAll("video")) {
        if (video.dataset.minimaxVolumeInit) continue;
        video.volume = DEFAULT_VIDEO_VOLUME;
        video.dataset.minimaxVolumeInit = "1";
    }
}

function cleanupTrimBar(element) {
    if (!element) return;
    const cleanup = trimBarCleanups.get(element);
    if (cleanup) {
        cleanup();
        trimBarCleanups.delete(element);
    }
}

function ensureLoadVideoTrimBar(element, node) {
    const cls = node?.comfyClass || node?.type;
    if (cls !== "LoadVideoFast" || !element) return;
    const video = element.querySelector?.("video");
    if (!video) return;

    const existing = element.querySelector?.(".mm-trim-bar");
    if (existing && trimBarCleanups.has(element)) {
        if (existing._mmVideo === video) {
            existing._mmRefresh?.();
            return;
        }
        cleanupTrimBar(element);
    } else if (existing) {
        existing.remove?.();
    }

    const computedPos = typeof globalThis.getComputedStyle === "function"
        ? globalThis.getComputedStyle(element)?.position
        : element.style.position;
    if (!element.style.position && (!computedPos || computedPos === "static")) {
        element.style.position = "relative";
    }

    const bar = document.createElement("div");
    bar.className = "mm-trim-bar";
    bar.title = TRIM_BAR_TOOLTIP;
    bar.style.cssText =
        "position:absolute;left:6px;right:6px;top:6px;z-index:30;pointer-events:auto;" +
        "display:flex;align-items:center;gap:4px;padding:3px 6px;border-radius:4px;" +
        "background:rgba(24,26,31,0.88);border:1px solid #3a3f4b;" +
        "font-family:system-ui,-apple-system,'Segoe UI',sans-serif;color:#f4f5f7;" +
        "box-sizing:border-box;user-select:none;";

    const stopProp = (e) => {
        e?.stopPropagation?.();
    };
    for (const ev of ["pointerdown", "pointerup", "mousedown", "mouseup", "click", "dblclick", "touchstart"]) {
        bar.addEventListener?.(ev, stopProp);
    }

    const btnCss =
        "padding:1px 6px;border-radius:3px;border:1px solid #454b59;background:#262a33;" +
        "color:#e5e7eb;font:600 10px/1.4 monospace;cursor:pointer;pointer-events:auto;";

    const makeBtn = (text, title) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = text;
        b.title = title;
        b.style.cssText = btnCss;
        return b;
    };

    const prevBtn = makeBtn("←", `Step -1 frame (${TRIM_BAR_TOOLTIP})`);
    const nextBtn = makeBtn("→", `Step +1 frame (${TRIM_BAR_TOOLTIP})`);
    const readout = document.createElement("span");
    readout.className = "mm-trim-bar__readout";
    readout.textContent = "f0 / 0";
    readout.style.cssText =
        "flex:1 1 auto;text-align:center;font:600 10px/1.2 monospace;color:#dbeafe;" +
        "font-variant-numeric:tabular-nums;white-space:nowrap;";
    const inBtn = makeBtn("[In]", "Set skip_first_frames to current frame (exact on CFR; approx ±1f on VFR)");
    const outBtn = makeBtn("[Out]", "Set frame_load_cap to end at current frame (exact on CFR; approx ±1f on VFR)");

    bar.appendChild(prevBtn);
    bar.appendChild(nextBtn);
    bar.appendChild(readout);
    bar.appendChild(inBtn);
    bar.appendChild(outBtn);
    element.appendChild(bar);

    const resolveFps = () => {
        const rateW = node.widgets?.find((w) => w?.name === "force_rate");
        const wFps = Number(rateW?.value);
        if (Number.isFinite(wFps) && wFps > 0) return wFps;
        const metaFps = Number(node._minimaxVideoMeta?.fps);
        if (Number.isFinite(metaFps) && metaFps > 0) return metaFps;
        return 24;
    };

    const resolveTotalFrames = (fps) => {
        const metaTotal = Number(node._minimaxVideoMeta?.source_frames);
        if (Number.isFinite(metaTotal) && metaTotal > 0) return Math.round(metaTotal);
        const dur = Number(video.duration);
        if (Number.isFinite(dur) && dur > 0) return Math.max(1, Math.round(dur * fps));
        return 0;
    };

    const currentFrame = () => {
        const fps = resolveFps();
        return Math.max(0, Math.round((Number(video.currentTime) || 0) * fps));
    };

    const refresh = () => {
        const fps = resolveFps();
        const f = Math.max(0, Math.round((Number(video.currentTime) || 0) * fps));
        const tot = resolveTotalFrames(fps);
        const next = tot > 0 ? `f${f} / ${tot}` : `f${f}`;
        if (readout.textContent !== next) {
            readout.textContent = next;
        }
    };

    const step = (delta) => {
        video.pause?.();
        const fps = resolveFps();
        const tot = resolveTotalFrames(fps);
        const cur = Math.max(0, Math.round((Number(video.currentTime) || 0) * fps));
        const maxFrame = tot > 0 ? tot - 1 : Math.max(0, cur + delta);
        const nextF = Math.min(maxFrame, Math.max(0, cur + delta));
        const dur = Number(video.duration);
        const nextTime = nextF / fps;
        try {
            video.currentTime = Number.isFinite(dur) && dur > 0 ? Math.min(dur, nextTime) : nextTime;
        } catch {
            // ignore before metadata
        }
        refresh();
    };

    const setInPoint = () => {
        const skipW = node.widgets?.find((w) => w?.name === "skip_first_frames");
        if (!skipW) return;
        commitIntWidgetValue(skipW, node, currentFrame());
        refresh();
    };

    const setOutPoint = () => {
        const capW = node.widgets?.find((w) => w?.name === "frame_load_cap");
        if (!capW) return;
        const skipW = node.widgets?.find((w) => w?.name === "skip_first_frames");
        const skip = Math.max(0, parseStrictInt(skipW?.value) ?? 0);
        const cur = currentFrame();
        if (cur < skip) {
            if (skipW) {
                commitIntWidgetValue(skipW, node, cur);
            }
            commitIntWidgetValue(capW, node, 1);
        } else {
            const cap = Math.max(1, cur - skip + 1);
            commitIntWidgetValue(capW, node, cap);
        }
        refresh();
    };

    prevBtn.addEventListener?.("click", () => step(-1));
    nextBtn.addEventListener?.("click", () => step(1));
    inBtn.addEventListener?.("click", setInPoint);
    outBtn.addEventListener?.("click", setOutPoint);
    video.addEventListener?.("timeupdate", refresh);
    video.addEventListener?.("seeked", refresh);
    video.addEventListener?.("loadedmetadata", refresh);

    bar._mmVideo = video;
    bar._mmRefresh = refresh;
    bar._mmApi = { step, setInPoint, setOutPoint, refresh, readout, prevBtn, nextBtn, inBtn, outBtn };
    refresh();

    trimBarCleanups.set(element, () => {
        video.removeEventListener?.("timeupdate", refresh);
        video.removeEventListener?.("seeked", refresh);
        video.removeEventListener?.("loadedmetadata", refresh);
        bar.remove?.();
    });
}

function disconnectPreviewObserver(element) {
    if (!element) return;
    cleanupTrimBar(element);
    const obs = previewObservers.get(element);
    if (obs) {
        obs.disconnect();
        previewObservers.delete(element);
    }
    if (element.dataset) {
        delete element.dataset.minimaxVolObserved;
    }
}

function observePreviewVolume(element, widget, node) {
    applyDefaultVideoVolume(element);
    ensureLoadVideoTrimBar(element, node);
    if (!element || typeof MutationObserver !== "function") return;
    if (!previewObservers.has(element)) {
        if (element.dataset) {
            element.dataset.minimaxVolObserved = "1";
        }
        const isInsideTrimBar = (target) => {
            let cur = target;
            while (cur && cur !== element) {
                if (cur.className === "mm-trim-bar" || cur.classList?.contains?.("mm-trim-bar")) {
                    return true;
                }
                cur = cur.parentElement || cur.parentNode || null;
            }
            return false;
        };
        const obs = new MutationObserver((records) => {
            if (
                Array.isArray(records) &&
                records.length > 0 &&
                records.every((r) => isInsideTrimBar(r?.target))
            ) {
                return;
            }
            applyDefaultVideoVolume(element);
            ensureLoadVideoTrimBar(element, node);
        });
        obs.observe(element, {
            childList: true,
            subtree: true,
        });
        previewObservers.set(element, obs);
    }
    if (node) {
        let els = nodeObservedElements.get(node);
        if (!els) {
            els = new Set();
            nodeObservedElements.set(node, els);
        }
        els.add(element);
        if (!hookedRemovedNodes.has(node)) {
            hookedRemovedNodes.add(node);
            const origOnRemoved = node.onRemoved;
            node.onRemoved = function (...args) {
                const tracked = nodeObservedElements.get(this);
                if (tracked) {
                    for (const el of tracked) {
                        disconnectPreviewObserver(el);
                    }
                    tracked.clear();
                }
                return origOnRemoved?.apply(this, args);
            };
        }
    }
    if (widget && !hookedRemoveWidgets.has(widget)) {
        hookedRemoveWidgets.add(widget);
        const origOnRemove = widget.onRemove;
        widget.onRemove = function (...args) {
            const target = this.element || element;
            disconnectPreviewObserver(target);
            if (node) {
                nodeObservedElements.get(node)?.delete(target);
            }
            return origOnRemove?.apply(this, args);
        };
    }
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
    if (node._minimaxOverlayEl && !node._minimaxOverlayEl.isConnected) {
        delete node._minimaxOverlayEl;
    }
    return Boolean(
        node._minimaxOverlayEl ||
        node.widgets?.some((w) => w.name === PLACEHOLDER_WIDGET)
    );
}

function applyWidgetSizing(w, hidden, node) {
    if (!w) return;
    let restoreDisplay = null;
    if (hidden) {
        if (!savedWidgetSizing.has(w)) {
            savedWidgetSizing.set(w, {
                hasComputeSize: Object.prototype.hasOwnProperty.call(w, "computeSize"),
                computeSize: w.computeSize,
                hasGetMinHeight: Boolean(w.options && Object.prototype.hasOwnProperty.call(w.options, "getMinHeight")),
                getMinHeight: w.options?.getMinHeight,
                display: w.element?.style?.display ?? "",
            });
        }
        w.computeSize = () => [0, -4];
        w.hidden = true;
        if (w.options && typeof w.options === "object") {
            w.options.getMinHeight = () => 0;
        }
    } else {
        const saved = savedWidgetSizing.get(w);
        if (saved || w.hidden || w.visibility?.suppression?.byExtension) {
            w.hidden = false;
        }
        if (saved) {
            restoreDisplay = saved.display;
            if (saved.hasComputeSize) {
                w.computeSize = saved.computeSize;
            } else {
                delete w.computeSize;
            }
            if (w.options && typeof w.options === "object") {
                if (saved.hasGetMinHeight) {
                    w.options.getMinHeight = saved.getMinHeight;
                } else {
                    delete w.options.getMinHeight;
                }
            }
            savedWidgetSizing.delete(w);
        }
    }
    if (w.element) {
        if (hidden) {
            w.element.hidden = true;
            w.element.style.display = "none";
        } else {
            w.element.hidden = false;
            if (restoreDisplay !== null && restoreDisplay !== undefined) {
                w.element.style.display = restoreDisplay;
            } else if (w.element.style.display === "none") {
                w.element.style.display = "";
            }
        }
        w.element.style.overflow = "hidden";
        observePreviewVolume(w.element, w, node);
        const isCompareWidget = w.name === "minimax_ab_compare";
        for (const media of w.element.querySelectorAll?.("video, img") || []) {
            if (!isCompareWidget) {
                media.style.width = "100%";
                media.style.height = "100%";
                media.style.maxWidth = "100%";
                media.style.maxHeight = "100%";
                media.style.objectFit = "contain";
            }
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
        "container-type:size;background:rgba(14,14,18,0.68);" +
        "border:1px dotted rgba(255,255,255,0.14);border-radius:6px;" +
        "overflow:hidden;pointer-events:none;user-select:none;";
    const frameStyle =
        `box-sizing:border-box;display:flex;align-items:center;justify-content:center;` +
        `aspect-ratio:${pw}/${ph};` +
        `width:min(100cqw,calc(100cqh * ${pw} / ${ph}));` +
        `height:min(100cqh,calc(100cqw * ${ph} / ${pw}));` +
        `background:repeating-linear-gradient(45deg,rgba(36,36,44,0.94),rgba(36,36,44,0.94) 10px,rgba(48,48,60,0.94) 10px,rgba(48,48,60,0.94) 20px);` +
        `border:1px dashed #888;border-radius:4px;color:#ccc;font:12px/1.4 monospace;text-align:center;overflow:hidden;`;
    el.innerHTML = `<div style="${frameStyle}"><div><div>Layout Placeholder</div><div style="opacity:0.75">${pw}×${ph}</div></div></div>`;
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
    let pw = isCompare ? 1536 : 768;
    let ph = 1344;

    const existing = node.widgets?.find((w) => isPreviewWidget(w) && w.element && !w.hidden);
    if (existing) {
        const media = existing.element.querySelector?.("video, img");
        const mw = media?.videoWidth || media?.naturalWidth || 0;
        const mh = media?.videoHeight || media?.naturalHeight || 0;
        if (mw > 0 && mh > 0) {
            pw = mw;
            ph = mh;
        }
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
            applyWidgetSizing(w, hidden, node);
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

function collectGraphNodes(rootGraph, out = [], visited = new Set()) {
    if (!rootGraph || visited.has(rootGraph)) return out;
    visited.add(rootGraph);
    for (const n of rootGraph._nodes || []) {
        out.push(n);
        if (n?.subgraph) collectGraphNodes(n.subgraph, out, visited);
    }
    const subs = rootGraph.subgraphs;
    if (subs && typeof subs.values === "function") {
        for (const sg of subs.values()) {
            collectGraphNodes(sg, out, visited);
        }
    }
    return out;
}

function toggleAllPlaceholders(show) {
    const nodes = collectGraphNodes(app.graph);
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
    name: "shini_nodes.preview_toggle",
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
                        applyWidgetSizing(w, Boolean(this.properties?.hidePreview), this);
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
            attachLoadVideoResetButtons(this);
            requestAnimationFrame(() => applyPreviewVisibility(this, false));
            return res;
        };

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const res = origOnConfigure?.apply(this, args);
            attachLoadVideoResetButtons(this);
            requestAnimationFrame(() => applyPreviewVisibility(this, Boolean(this.properties?.hidePreview)));
            return res;
        };

        const origOnExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output, ...rest) {
            removePlaceholder(this, false);
            const meta = output?.minimax_video_meta?.[0];
            if (meta && typeof meta === "object") {
                this._minimaxVideoMeta = meta;
            }
            const res = origOnExecuted?.apply(this, [output, ...rest]);
            requestAnimationFrame(() => applyPreviewVisibility(this, Boolean(this.properties?.hidePreview)));
            return res;
        };

        const origGetExtraMenuOptions = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const res = origGetExtraMenuOptions?.apply(this, arguments);
            if (!Array.isArray(options)) return res;

            const hidden = Boolean(this.properties?.hidePreview);
            const placeholderActive = hasPlaceholder(this);
            const anyPlaceholder = collectGraphNodes(app.graph).some(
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
