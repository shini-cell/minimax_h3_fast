import { app } from "../../../scripts/app.js";

const PILL_STATUS_NODES = new Set([
    "MaskPrepFast",
    "MiniMaxH3ReferenceToVideoFast",
]);

const VIDEO_STATUS_NODES = new Set([
    "LoadVideoFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3StreamDecodeSave",
    "VideoCompareFilesFast",
    "VideoSaveFast",
]);

const STATUS_WIDGET_NAME = "minimax_status_bar";
const STATUS_BAR_HEIGHT = 18;

const TONE_STYLES = {
    ok: {
        bg: "rgba(22, 101, 52, 0.82)",
        border: "#4ade80",
        fg: "#dcfce7",
    },
    warn: {
        bg: "rgba(120, 74, 18, 0.88)",
        border: "#fbbf24",
        fg: "#fef3c7",
    },
    info: {
        bg: "rgba(30, 58, 95, 0.84)",
        border: "#60a5fa",
        fg: "#dbeafe",
    },
};

function styleForTone(tone) {
    return TONE_STYLES[tone] || TONE_STYLES.info;
}

function isPreviewWidget(w) {
    if (!w || w.name === STATUS_WIDGET_NAME) return false;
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

function placeBeforePreview(node) {
    if (!Array.isArray(node?.widgets)) return;
    const curIdx = node.widgets.findIndex((w) => w?.name === STATUS_WIDGET_NAME);
    if (curIdx === -1) return;
    const prevIdx = node.widgets.findIndex((w) => isPreviewWidget(w));
    const targetIdx = prevIdx === -1 ? node.widgets.length - 1 : prevIdx;
    if (curIdx !== targetIdx && curIdx !== targetIdx - 1) {
        const [w] = node.widgets.splice(curIdx, 1);
        const newPrevIdx = node.widgets.findIndex((x) => isPreviewWidget(x));
        const insIdx = newPrevIdx === -1 ? node.widgets.length : newPrevIdx;
        node.widgets.splice(insIdx, 0, w);
    }
}

function updateVideoStatusBar(node, entry) {
    if (!entry?.text) return;
    let w = node.widgets?.find((x) => x?.name === STATUS_WIDGET_NAME);
    const isNew = !w;
    if (isNew) {
        w = node.addCustomWidget({
            name: STATUS_WIDGET_NAME,
            type: "minimax.status_bar",
            value: entry.text,
            options: { serialize: false, canvasOnly: true, hideInPanel: true },
            serialize: false,
            _entry: entry,
            computeSize(width) {
                return [width, STATUS_BAR_HEIGHT];
            },
            draw(ctx, _node, widgetWidth, y, H) {
                const LG = globalThis.LiteGraph;
                const scale = app.canvas?.ds?.scale ?? 1;
                if (
                    LG?.vueNodesMode ||
                    scale < (app.canvas?.low_quality_zoom_threshold ?? 0.5)
                ) {
                    return;
                }
                const cur = this._entry;
                if (!cur?.text) return;
                const style = styleForTone(cur.tone);
                const margin = 10;
                const pillW = Math.max(40, widgetWidth - margin * 2);
                const pillH = Math.max(14, H - 2);
                const py = y + (H - pillH) * 0.5;

                ctx.save();
                ctx.fillStyle = style.bg;
                ctx.strokeStyle = style.border;
                ctx.lineWidth = 0.75;
                ctx.beginPath();
                if (ctx.roundRect) {
                    ctx.roundRect(margin, py, pillW, pillH, 4);
                } else {
                    ctx.rect(margin, py, pillW, pillH);
                }
                ctx.fill();
                ctx.stroke();

                ctx.font = "10px monospace";
                ctx.fillStyle = style.fg;
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(cur.text, margin + pillW * 0.5, py + pillH * 0.5 + 0.5, pillW - 10);
                ctx.restore();
            },
        });
        w.serialize = false;
    } else {
        w._entry = entry;
        w.value = entry.text;
    }

    placeBeforePreview(node);
    if (isNew) {
        if (node.properties?.hidePreview) {
            if (typeof node._minimaxExpandedHeight === "number") {
                node._minimaxExpandedHeight += STATUS_BAR_HEIGHT;
            }
        } else if (Array.isArray(node.size)) {
            const computed = node.computeSize?.();
            const targetW = Math.max(node.size[0] ?? 0, computed?.[0] ?? 0);
            const targetH = Math.max(computed?.[1] ?? 0, (node.size[1] ?? 0) + STATUS_BAR_HEIGHT);
            node.setSize?.([targetW, targetH]);
        }
    }
    node.arrange?.();
    node.setDirtyCanvas?.(true, true);
}

function isWidgetHidden(w) {
    return Boolean(w?.hidden || w?.visibility?.suppression?.byExtension);
}

function isWidgetLinked(node, w) {
    if (!w) return false;
    if (w.type === "converted-widget") return true;
    return Boolean(
        node.inputs?.some(
            (inp) => inp?.link != null && (inp.widget?.name === w.name || inp.name === w.name)
        )
    );
}

function canDrawInsideBottomRight(node, ctx, nw, nh, pillW, pillH) {
    let maxWidgetBottom = 0;
    for (const w of node.widgets || []) {
        if (!w || isWidgetHidden(w) || isWidgetLinked(node, w)) continue;
        if (typeof w.last_y === "number") {
            const wh = Number(w.computedHeight) || (typeof w.computeSize === "function" ? w.computeSize(nw)?.[1] : 20) || 20;
            maxWidgetBottom = Math.max(maxWidgetBottom, w.last_y + wh);
        }
    }
    const pillTop = nh - pillH - 4;
    if (maxWidgetBottom > pillTop - 2) return false;

    const slotH = globalThis.LiteGraph?.NODE_SLOT_HEIGHT ?? 20;
    const pillLeft = nw - pillW - 8;
    let maxInputW = 0;
    const inputs = node.inputs || [];
    for (let i = 0; i < inputs.length; i++) {
        const inp = inputs[i];
        if (!inp || inp.hidden) continue;
        const cy = Array.isArray(inp.pos) ? inp.pos[1] : (i + 0.5) * slotH;
        if (cy + slotH * 0.5 < pillTop || cy - slotH * 0.5 > nh) continue;
        const label = inp.label || inp.name || "";
        if (label) {
            maxInputW = Math.max(maxInputW, ctx.measureText(label).width + 32);
        }
    }
    if (maxInputW > pillLeft - 8) return false;

    const outputs = node.outputs || [];
    for (let i = 0; i < outputs.length; i++) {
        const out = outputs[i];
        if (!out || out.hidden) continue;
        const cy = Array.isArray(out.pos) ? out.pos[1] : (i + 0.5) * slotH;
        const rowTop = cy - slotH * 0.5;
        const rowBottom = cy + slotH * 0.5;
        if (rowBottom >= pillTop && rowTop <= nh) {
            return false;
        }
    }
    return true;
}

app.registerExtension({
    name: "minimax_h3_fast.status_ui",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const name = nodeData?.name;
        const isPill = PILL_STATUS_NODES.has(name);
        const isVideo = VIDEO_STATUS_NODES.has(name);
        if (!isPill && !isVideo) return;

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output, ...rest) {
            const res = origExecuted?.apply(this, [output, ...rest]);
            const entry = output?.minimax_status?.[0];
            if (entry && typeof entry === "object" && entry.text) {
                this._minimaxNodeStatus = entry;
                if (entry.detail) {
                    app.extensionManager?.toast?.add?.({
                        severity: entry.tone === "warn" ? "warn" : "info",
                        summary: `${name}: ${entry.text}`,
                        detail: String(entry.detail),
                        life: 6000,
                    });
                }
                if (isVideo) {
                    updateVideoStatusBar(this, entry);
                    requestAnimationFrame(() => {
                        placeBeforePreview(this);
                        this.arrange?.();
                        this.setDirtyCanvas?.(true, true);
                    });
                } else {
                    this.setDirtyCanvas?.(true, true);
                }
            }
            return res;
        };

        if (isVideo) {
            const origAddDOM = nodeType.prototype.addDOMWidget;
            if (typeof origAddDOM === "function") {
                nodeType.prototype.addDOMWidget = function (...args) {
                    const w = origAddDOM.apply(this, args);
                    if (isPreviewWidget(w)) {
                        placeBeforePreview(this);
                    }
                    return w;
                };
            }
            return;
        }

        const origDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function (ctx, ...rest) {
            const res = origDrawForeground?.apply(this, [ctx, ...rest]);
            if (
                this.flags?.collapsed ||
                globalThis.LiteGraph?.vueNodesMode ||
                !this._minimaxNodeStatus?.text
            ) {
                return res;
            }
            const scale = app.canvas?.ds?.scale ?? 1;
            if (scale < (app.canvas?.low_quality_zoom_threshold ?? 0.5)) {
                return res;
            }
            const nw = this.size?.[0] ?? 0;
            const nh = this.size?.[1] ?? 0;
            if (nw < 80 || nh < 28) return res;

            const style = styleForTone(this._minimaxNodeStatus.tone);
            const text = this._minimaxNodeStatus.text;

            ctx.save();
            ctx.font = "10px monospace";
            const padX = 6;
            const pillH = 15;
            const textW = ctx.measureText(text).width;
            const pillW = Math.min(nw - 16, Math.ceil(textW + padX * 2));
            const inside = canDrawInsideBottomRight(this, ctx, nw, nh, pillW, pillH);
            const x = inside ? Math.max(8, nw - pillW - 8) : Math.max(0, Math.round((nw - pillW) * 0.5));
            const y = inside ? nh - pillH - 4 : nh + 3;

            ctx.fillStyle = style.bg;
            ctx.strokeStyle = style.border;
            ctx.lineWidth = 0.75;
            ctx.beginPath();
            if (ctx.roundRect) {
                ctx.roundRect(x, y, pillW, pillH, 4);
            } else {
                ctx.rect(x, y, pillW, pillH);
            }
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = style.fg;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(text, x + pillW * 0.5, y + pillH * 0.5 + 0.5, pillW - padX);
            ctx.restore();
            return res;
        };
    },
});
