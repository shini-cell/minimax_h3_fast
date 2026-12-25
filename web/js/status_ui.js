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

const FOOTER_WIDGET_NAME = "minimax_status_footer";
const FOOTER_HEIGHT = 22;

const TONE_STYLES = {
    ok: {
        bg: "rgba(22, 101, 52, 0.78)",
        border: "#4ade80",
        fg: "#dcfce7",
    },
    warn: {
        bg: "rgba(120, 74, 18, 0.86)",
        border: "#fbbf24",
        fg: "#fef3c7",
    },
    info: {
        bg: "rgba(30, 58, 95, 0.80)",
        border: "#60a5fa",
        fg: "#dbeafe",
    },
};

function styleForTone(tone) {
    return TONE_STYLES[tone] || TONE_STYLES.info;
}

function moveFooterToEnd(node) {
    if (!Array.isArray(node?.widgets)) return;
    const idx = node.widgets.findIndex((w) => w?.name === FOOTER_WIDGET_NAME);
    if (idx !== -1 && idx !== node.widgets.length - 1) {
        const [w] = node.widgets.splice(idx, 1);
        node.widgets.push(w);
    }
}

function updateVideoFooter(node, entry) {
    if (!entry?.text) return;
    const style = styleForTone(entry.tone);
    let widget = node.widgets?.find((w) => w?.name === FOOTER_WIDGET_NAME);
    let created = false;

    if (!widget) {
        const el = document.createElement("div");
        el.style.cssText =
            "width:100%;height:100%;box-sizing:border-box;display:flex;align-items:center;" +
            "justify-content:center;padding:0 8px;border-radius:4px;font:11px/1 monospace;" +
            "white-space:nowrap;overflow:hidden;text-overflow:ellipsis;user-select:text;";
        widget = node.addDOMWidget(FOOTER_WIDGET_NAME, "status", el, {
            serialize: false,
            hideOnZoom: false,
            getMinHeight: () => FOOTER_HEIGHT,
            getMaxHeight: () => FOOTER_HEIGHT,
        });
        widget.serialize = false;
        widget.computeSize = (width) => [width, FOOTER_HEIGHT];
        widget.computeLayoutSize = () => ({
            minHeight: FOOTER_HEIGHT,
            maxHeight: FOOTER_HEIGHT,
            minWidth: 1,
        });
        created = true;
    }

    if (widget.element) {
        widget.element.textContent = entry.text;
        widget.element.title = entry.text;
        widget.element.style.background = style.bg;
        widget.element.style.border = `1px solid ${style.border}`;
        widget.element.style.color = style.fg;
    }

    moveFooterToEnd(node);

    if (created && node.size) {
        node.setSize([node.size[0], node.size[1] + FOOTER_HEIGHT]);
    }
    node.arrange?.();
    node.setDirtyCanvas?.(true, true);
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
                if (isVideo) {
                    updateVideoFooter(this, entry);
                    // Re-ensure footer stays below any async-attached video preview widget
                    requestAnimationFrame(() => {
                        moveFooterToEnd(this);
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
                    if (w?.name !== FOOTER_WIDGET_NAME) {
                        moveFooterToEnd(this);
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
            const x = Math.max(8, nw - pillW - 8);
            const y = nh - pillH - 4;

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
