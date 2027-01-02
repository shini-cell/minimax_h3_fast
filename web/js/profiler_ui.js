import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const SETTING_ID = "shini_nodes.show_node_timings";
const WRAPPED_PROTOS = new WeakSet();

function formatDuration(sec) {
    const s = Number(sec);
    if (!Number.isFinite(s) || s <= 0) return "";
    if (s < 1) return `${s.toFixed(3)}s`;
    if (s < 60) return `${s.toFixed(2)}s`;
    const mins = Math.floor(s / 60);
    const rem = s - mins * 60;
    return `${mins}m ${rem.toFixed(1)}s`;
}

function classifyStage(node) {
    const cls = String(node?.comfyClass || node?.type || "");
    if (!cls) return "Other";
    if (
        cls === "ForegroundGateFast" ||
        cls === "Sapiens2SegFast" ||
        cls === "SegFormerClothesFast" ||
        cls === "RFDetrAccessoryFast" ||
        cls === "SAM3_DetectFast" ||
        cls === "MaskPrepFast" ||
        cls === "MaskVideoPreviewFast" ||
        /mask|sam3|sapiens|segformer|rfdetr|foregroundgate/i.test(cls)
    ) {
        return "Mask";
    }
    if (
        cls === "SamplerCustomAdvanced" ||
        cls === "KSampler" ||
        cls === "KSamplerAdvanced" ||
        cls === "MiniMaxH3V2V" ||
        /sampler|ksample/i.test(cls)
    ) {
        return "Sample";
    }
    if (
        cls === "MiniMaxH3StreamDecodeSave" ||
        cls === "VAEDecode" ||
        cls === "VideoSaveFast" ||
        cls === "VideoCompareFilesFast" ||
        /decode|videosave|videocompare/i.test(cls)
    ) {
        return "Decode";
    }
    if (
        cls === "MiniMaxH3ReferenceToVideoFast" ||
        cls === "MiniMaxH3InpaintLatentFast" ||
        cls === "LoadVideoFast" ||
        cls === "RefSheetPrepFast" ||
        cls === "UNETLoader" ||
        cls === "CLIPLoader" ||
        cls === "VAELoader" ||
        cls === "CLIPTextEncode" ||
        cls === "VAEEncode" ||
        /reference|qwen|inpaintlatent|loadvideo|refsheet|clip|unetloader|vaeloader/i.test(cls)
    ) {
        return "Qwen+VAE";
    }
    return "Other";
}

function collectAllNodes(rootGraph, out = [], visited = new Set()) {
    if (!rootGraph || visited.has(rootGraph)) return out;
    visited.add(rootGraph);
    for (const n of rootGraph._nodes || []) {
        out.push(n);
        if (n?.subgraph) collectAllNodes(n.subgraph, out, visited);
    }
    const subs = rootGraph.subgraphs;
    if (subs && typeof subs.values === "function") {
        for (const sg of subs.values()) {
            collectAllNodes(sg, out, visited);
        }
    }
    return out;
}

function findNodeInGraph(graph, idStr) {
    if (!graph || idStr == null) return null;
    if (typeof graph.getNodeById === "function") {
        const direct = graph.getNodeById(idStr) ?? graph.getNodeById(Number(idStr));
        if (direct) return direct;
    }
    for (const n of graph._nodes || []) {
        if (String(n.id) === String(idStr)) return n;
    }
    return null;
}

function resolveExecutionNodes(rootGraph, rawId) {
    // Handles both top-level node IDs ("125") and subgraph paths ("166:9769").
    // Returns { leaf, ancestors } so duration accumulates on leaf AND parent subgraph nodes.
    if (!rootGraph || rawId == null) return { leaf: null, ancestors: [] };
    const idStr = String(rawId);
    const parts = idStr.split(":");
    if (parts.length === 1) {
        return { leaf: findNodeInGraph(rootGraph, parts[0]), ancestors: [] };
    }
    const ancestors = [];
    let curGraph = rootGraph;
    let leaf = null;
    for (let i = 0; i < parts.length; i++) {
        const found = findNodeInGraph(curGraph, parts[i]);
        if (!found) break;
        if (i === parts.length - 1) {
            leaf = found;
        } else {
            ancestors.push(found);
            const nextGraph =
                found.subgraph ||
                (rootGraph.subgraphs?.get ? rootGraph.subgraphs.get(found.type) : null);
            if (!nextGraph) break;
            curGraph = nextGraph;
        }
    }
    return { leaf, ancestors };
}

function drawRoundedRect(ctx, x, y, w, h, r) {
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
        ctx.roundRect(x, y, w, h, r);
    } else if (typeof ctx.arcTo === "function") {
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y);
        ctx.arcTo(x + w, y, x + w, y + r, r);
        ctx.lineTo(x + w, y + h - r);
        ctx.arcTo(x + w, y + h, x + w - r, y + h, r);
        ctx.lineTo(x + r, y + h);
        ctx.arcTo(x, y + h, x, y + h - r, r);
        ctx.lineTo(x, y + r);
        ctx.arcTo(x, y, x + r, y, r);
        ctx.closePath();
    } else {
        ctx.rect(x, y, w, h);
    }
}

function drawTimingBadge(ctx, durationSec, node) {
    const label = formatDuration(durationSec);
    if (!label) return;
    const LG = globalThis.LiteGraph || {};
    const titleH = Number(LG.NODE_TITLE_HEIGHT) || 30;
    const badgeH = Math.max(16, titleH - 10);
    const isTitleless = LG.NO_TITLE != null && node?.title_mode === LG.NO_TITLE;
    const x = 0;
    const y = isTitleless ? -badgeH - 4 : -titleH - 20;

    ctx.save();
    ctx.font = "12px Inter, system-ui, -apple-system, sans-serif";
    const textW = ctx.measureText(label).width;
    const padX = 8;
    const badgeW = Math.ceil(textW + padX * 2);

    ctx.fillStyle = LG.NODE_DEFAULT_BGCOLOR || "#353535";
    drawRoundedRect(ctx, x, y, badgeW, badgeH, 4);
    ctx.fill();

    ctx.fillStyle = LG.NODE_TITLE_COLOR || "#cccccc";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x + padX, y + badgeH * 0.5 + 0.5);
    ctx.restore();
}

function buildBreakdownSummary(stages, totalSec) {
    const order = ["Mask", "Qwen+VAE", "Sample", "Decode", "Other"];
    const parts = [];
    for (const name of order) {
        const val = stages[name] || 0;
        if (val <= 0) continue;
        if (name === "Other" && val < 0.1) continue;
        parts.push(`${name} ${formatDuration(val)}`);
    }
    if (!parts.length && totalSec <= 0) return "";
    if (totalSec > 0) parts.push(`Total ${formatDuration(totalSec)}`);
    return parts.join(" | ");
}

let timingsEnabled = true;

function attachTimingDraw(proto) {
    if (!proto || WRAPPED_PROTOS.has(proto)) return;
    WRAPPED_PROTOS.add(proto);
    const origDraw = proto.onDrawForeground;
    proto.onDrawForeground = function (ctx, ...rest) {
        if (this._shiniDrawingTiming) {
            return origDraw?.apply(this, [ctx, ...rest]);
        }
        this._shiniDrawingTiming = true;
        try {
            const res = origDraw?.apply(this, [ctx, ...rest]);
            if (
                !timingsEnabled ||
                !ctx ||
                !this._shiniExecDuration ||
                globalThis.LiteGraph?.vueNodesMode
            ) {
                return res;
            }
            const scale = app.canvas?.ds?.scale ?? 1;
            if (scale < (app.canvas?.low_quality_zoom_threshold ?? 0.5)) {
                return res;
            }
            drawTimingBadge(ctx, this._shiniExecDuration, this);
            return res;
        } finally {
            this._shiniDrawingTiming = false;
        }
    };
}

app.registerExtension({
    name: "shini_nodes.profiler_ui",
    settings: [
        {
            id: SETTING_ID,
            name: "Show per-node execution timings & run breakdown",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        timingsEnabled = app.extensionManager?.setting?.get?.(SETTING_ID) ?? true;
        if (globalThis.LiteGraph?.LGraphNode?.prototype) {
            attachTimingDraw(globalThis.LiteGraph.LGraphNode.prototype);
        }

        let activeNodeId = null;
        let activeStartMs = 0;
        let runActive = false;
        let runStartMs = 0;
        let nonCachedCount = 0;
        let stageTotals = { Mask: 0, "Qwen+VAE": 0, Sample: 0, Decode: 0, Other: 0 };

        const nowMs = () =>
            typeof performance !== "undefined" && typeof performance.now === "function"
                ? performance.now()
                : Date.now();

        const resetRun = () => {
            activeNodeId = null;
            activeStartMs = 0;
            runActive = true;
            runStartMs = nowMs();
            nonCachedCount = 0;
            stageTotals = { Mask: 0, "Qwen+VAE": 0, Sample: 0, Decode: 0, Other: 0 };
            for (const n of collectAllNodes(app.graph)) {
                if (n._shiniExecDuration !== undefined) delete n._shiniExecDuration;
            }
        };

        const finalizeActive = (endMs) => {
            if (!activeNodeId || activeStartMs <= 0) return;
            const elapsedSec = Math.max(0, (endMs - activeStartMs) / 1000);
            const { leaf, ancestors } = resolveExecutionNodes(app.graph, activeNodeId);
            if (leaf) {
                leaf._shiniExecDuration = (leaf._shiniExecDuration || 0) + elapsedSec;
                const stage = classifyStage(leaf);
                stageTotals[stage] = (stageTotals[stage] || 0) + elapsedSec;
            }
            for (const parent of ancestors) {
                parent._shiniExecDuration = (parent._shiniExecDuration || 0) + elapsedSec;
                if (!leaf) {
                    const stage = classifyStage(parent);
                    stageTotals[stage] = (stageTotals[stage] || 0) + elapsedSec;
                }
            }
            activeNodeId = null;
            activeStartMs = 0;
            app.canvas?.setDirty?.(true, false);
        };

        const finishRun = (endMs) => {
            finalizeActive(endMs);
            if (!runActive) return;
            runActive = false;
            if (!timingsEnabled || nonCachedCount <= 0) return;
            const totalSec = runStartMs > 0 ? Math.max(0, (endMs - runStartMs) / 1000) : 0;
            const summary = buildBreakdownSummary(stageTotals, totalSec);
            if (summary) {
                console.info?.(`[shini_nodes] Run timings: ${summary}`);
                app.extensionManager?.toast?.add?.({
                    severity: "info",
                    summary: "Run timings",
                    detail: summary,
                    life: 6000,
                });
            }
        };

        api.addEventListener?.("execution_start", () => {
            resetRun();
        });

        api.addEventListener?.("executing", (ev) => {
            const t = nowMs();
            const d = ev?.detail;
            const nextId =
                d && typeof d === "object"
                    ? (d.display_node ?? d.node ?? null)
                    : (d ?? null);
            if (nextId == null) {
                finishRun(t);
                return;
            }
            if (!runActive) {
                resetRun();
            }
            finalizeActive(t);
            nonCachedCount += 1;
            activeNodeId = String(nextId);
            activeStartMs = t;
        });

        api.addEventListener?.("executed", (ev) => {
            const id = ev?.detail?.display_node ?? ev?.detail?.node;
            if (id != null && activeNodeId != null && String(id) === String(activeNodeId)) {
                finalizeActive(nowMs());
            }
        });

        const abortActive = () => {
            finalizeActive(nowMs());
            runActive = false;
        };
        api.addEventListener?.("execution_error", abortActive);
        api.addEventListener?.("execution_interrupted", abortActive);

        app.ui?.settings?.addEventListener?.(`${SETTING_ID}.change`, (e) => {
            timingsEnabled = Boolean(e?.detail?.value);
            app.canvas?.setDirty?.(true, false);
        });
    },
    async beforeRegisterNodeDef(nodeType) {
        attachTimingDraw(nodeType?.prototype);
    },
});
