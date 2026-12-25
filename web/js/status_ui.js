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
                this.setDirtyCanvas?.(true, true);
            }
            return res;
        };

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
            const pillH = isVideo ? 16 : 15;
            const textW = ctx.measureText(text).width;
            const maxW = isVideo ? nw : nw - 16;
            const pillW = Math.min(maxW, Math.ceil(textW + padX * 2));
            const x = isVideo ? Math.max(0, nw - pillW) : Math.max(8, nw - pillW - 8);
            const y = isVideo ? nh + 4 : nh - pillH - 4;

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
