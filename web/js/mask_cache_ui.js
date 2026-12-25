import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const CACHED_MASK_NODES = new Set([
    "SAM3_DetectFast",
    "ForegroundGateFast",
    "Sapiens2SegFast",
    "RFDetrAccessoryFast",
    "SegFormerClothesFast",
]);

function formatBytes(bytes) {
    const n = Number(bytes) || 0;
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    if (n < 1024 * 1024 * 1024) return `${(n / (1024 * 1024)).toFixed(1)} MB`;
    return `${(n / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

function formatDuration(ms) {
    const v = Number(ms) || 0;
    if (v < 1000) return `${Math.round(v)}ms`;
    return `${(v / 1000).toFixed(1)}s`;
}

function describePill(info) {
    if (!info || !info.status) return null;
    const dur = formatDuration(info.elapsed_ms);
    switch (info.status) {
        case "hit":
            return {
                text: `cache hit \u2022 ${dur}`,
                bg: "rgba(22, 101, 52, 0.78)",
                border: "#4ade80",
                fg: "#dcfce7",
            };
        case "ram_hit":
            return {
                text: `ram hit \u2022 ${dur}`,
                bg: "rgba(22, 101, 52, 0.78)",
                border: "#4ade80",
                fg: "#dcfce7",
            };
        case "miss":
            return {
                text: `ran ${dur} \u2022 cached`,
                bg: "rgba(30, 58, 95, 0.80)",
                border: "#60a5fa",
                fg: "#dbeafe",
            };
        case "off":
            return {
                text: `ran ${dur} \u2022 cache off`,
                bg: "rgba(55, 55, 62, 0.82)",
                border: "#777",
                fg: "#ccc",
            };
        case "cleared":
            return {
                text: "cache cleared",
                bg: "rgba(120, 74, 18, 0.82)",
                border: "#fbbf24",
                fg: "#fef3c7",
            };
        default:
            return null;
    }
}

function notify(summary, detail, severity = "info") {
    const toast = app.extensionManager?.toast;
    if (toast && typeof toast.add === "function") {
        toast.add({ severity, summary, detail, life: 4500 });
        return;
    }
    console.info(`[minimax_h3_fast] ${summary}: ${detail}`);
}

async function clearMaskCache(node, scopeNodeName) {
    try {
        const res = await api.fetchApi("/minimax_h3_fast/mask_cache/clear", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ node: scopeNodeName ?? null }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            notify("Mask Cache Error", data?.error || `HTTP ${res.status}`, "error");
            return;
        }
        const clearedState = { status: "cleared", elapsed_ms: 0, bytes: 0 };
        if (scopeNodeName) {
            for (const n of app.graph?._nodes || []) {
                if ((n.comfyClass || n.type) === scopeNodeName) {
                    n._minimaxCacheStatus = clearedState;
                    n.setDirtyCanvas?.(true, true);
                }
            }
        } else {
            for (const n of app.graph?._nodes || []) {
                if (CACHED_MASK_NODES.has(n.comfyClass || n.type)) {
                    n._minimaxCacheStatus = clearedState;
                    n.setDirtyCanvas?.(true, true);
                }
            }
        }
        const label = scopeNodeName || "all mask nodes";
        notify(
            "Mask Cache Cleared",
            `${label}: removed ${data.cleared_files ?? 0} file(s), freed ${formatBytes(data.freed_bytes)}`,
            "success"
        );
    } catch (err) {
        notify("Mask Cache Error", String(err?.message || err), "error");
    }
}

async function showMaskCacheInfo(nodeName) {
    try {
        const res = await api.fetchApi("/minimax_h3_fast/mask_cache/stats");
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            notify("Mask Cache Error", data?.error || `HTTP ${res.status}`, "error");
            return;
        }
        const mine = data.nodes?.[nodeName] || { files: 0, bytes: 0 };
        notify(
            "Mask Disk Cache",
            `${nodeName}: ${mine.files} file(s) (${formatBytes(mine.bytes)}) | All: ${data.total_files ?? 0} file(s) (${formatBytes(data.total_bytes)})`,
            "info"
        );
    } catch (err) {
        notify("Mask Cache Error", String(err?.message || err), "error");
    }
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

    const lastInp = node.inputs?.[node.inputs.length - 1];
    const labelW = lastInp ? ctx.measureText(lastInp.label || lastInp.name || "").width + 32 : 0;
    return nw - pillW - 16 > labelW;
}

app.registerExtension({
    name: "minimax_h3_fast.mask_cache_ui",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!CACHED_MASK_NODES.has(nodeData?.name)) return;

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output, ...rest) {
            const res = origExecuted?.apply(this, [output, ...rest]);
            const entry = output?.minimax_cache?.[0];
            if (entry && typeof entry === "object") {
                this._minimaxCacheStatus = entry;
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
                !this._minimaxCacheStatus
            ) {
                return res;
            }
            const scale = app.canvas?.ds?.scale ?? 1;
            if (scale < (app.canvas?.low_quality_zoom_threshold ?? 0.5)) {
                return res;
            }
            const pill = describePill(this._minimaxCacheStatus);
            if (!pill) return res;

            const nw = this.size?.[0] ?? 0;
            const nh = this.size?.[1] ?? 0;
            if (nw < 80 || nh < 28) return res;

            ctx.save();
            ctx.font = "10px monospace";
            const padX = 6;
            const pillH = 15;
            const textW = ctx.measureText(pill.text).width;
            const pillW = Math.min(nw - 16, Math.ceil(textW + padX * 2));
            const inside = canDrawInsideBottomRight(this, ctx, nw, nh, pillW, pillH);
            const x = inside ? Math.max(8, nw - pillW - 8) : Math.max(0, Math.round((nw - pillW) * 0.5));
            const y = inside ? nh - pillH - 4 : nh + 3;

            ctx.fillStyle = pill.bg;
            ctx.strokeStyle = pill.border;
            ctx.lineWidth = 0.75;
            ctx.beginPath();
            if (ctx.roundRect) {
                ctx.roundRect(x, y, pillW, pillH, 4);
            } else {
                ctx.rect(x, y, pillW, pillH);
            }
            ctx.fill();
            ctx.stroke();

            ctx.fillStyle = pill.fg;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(pill.text, x + pillW * 0.5, y + pillH * 0.5 + 0.5, pillW - padX);
            ctx.restore();
            return res;
        };

        const origMenu = nodeType.prototype.getExtraMenuOptions;
        nodeType.prototype.getExtraMenuOptions = function (canvas, options) {
            const res = origMenu?.apply(this, arguments);
            if (!Array.isArray(options)) return res;
            const cls = this.comfyClass || this.type;
            options.unshift(
                {
                    content: "Clear mask cache (this node)",
                    callback: () => clearMaskCache(this, cls),
                },
                {
                    content: "Clear all mask caches",
                    callback: () => clearMaskCache(this, null),
                },
                {
                    content: "Mask cache info...",
                    callback: () => showMaskCacheInfo(cls),
                },
                null
            );
            return res;
        };
    },
});
