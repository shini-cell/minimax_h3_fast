import { app } from "../../../scripts/app.js";

const OUR_NODES = new Set([
    "ForegroundGateFast",
    "LoadVideoFast",
    "MaskPrepFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3ReferenceToVideoFast",
    "MiniMaxH3StreamDecodeSave",
    "RFDetrAccessoryFast",
    "SAM3_DetectFast",
    "Sapiens2SegFast",
    "SegFormerClothesFast",
    "VideoCompareFilesFast",
    "VideoSaveFast",
]);

const PREVIEW_NODES = new Set([
    "LoadVideoFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3StreamDecodeSave",
    "VideoCompareFilesFast",
    "VideoSaveFast",
]);

const TOGGLE_WIDGET_NAME = "minimax_advanced_toggle";

function collectAdvancedNames(nodeData) {
    const names = new Set();
    for (const section of [nodeData?.input?.required, nodeData?.input?.optional]) {
        if (!section || typeof section !== "object") continue;
        for (const [name, spec] of Object.entries(section)) {
            if (Array.isArray(spec) && spec[1]?.advanced === true) {
                names.add(name);
            }
        }
    }
    return names;
}

function buildAdvancedToggleWidget(node, count) {
    const w = {
        name: TOGGLE_WIDGET_NAME,
        type: "minimax.advanced_toggle",
        value: null,
        serialize: false,
        options: { serialize: false, canvasOnly: true, hideInPanel: true },
        computeSize(width) {
            return [width, 20];
        },
        draw(ctx, targetNode, widgetWidth, y, H) {
            const LG = globalThis.LiteGraph;
            if (LG?.vueNodesMode) return;
            const n = targetNode || node;
            const expanded = Boolean(n.showAdvanced);
            const showText =
                (app.canvas?.ds?.scale ?? 1) >= (app.canvas?.low_quality_zoom_threshold ?? 0.5);
            const margin = 15;
            ctx.save();
            ctx.fillStyle = expanded
                ? (LG?.WIDGET_BGCOLOR || "#2a2a32")
                : "rgba(128,128,128,0.12)";
            ctx.strokeStyle = expanded
                ? (LG?.WIDGET_ADVANCED_OUTLINE_COLOR || "#60a5fa")
                : (LG?.WIDGET_OUTLINE_COLOR || "#666");
            ctx.beginPath();
            if (showText && ctx.roundRect) {
                ctx.roundRect(margin, y + 1, widgetWidth - margin * 2, H - 2, [4]);
            } else {
                ctx.rect(margin, y + 1, widgetWidth - margin * 2, H - 2);
            }
            ctx.fill();
            if (showText) {
                ctx.stroke();
                ctx.fillStyle = LG?.WIDGET_SECONDARY_TEXT_COLOR || "#bbb";
                ctx.font = "11px Arial, sans-serif";
                ctx.textAlign = "center";
                const label = expanded
                    ? `▾ Hide Advanced (${count})`
                    : `▸ Show Advanced (${count})`;
                ctx.fillText(label, widgetWidth * 0.5, y + H * 0.68);
            }
            ctx.restore();
        },
        mouse(event, _pos, targetNode) {
            if (event.type === "pointerdown") {
                const n = targetNode || node;
                if (typeof n.toggleAdvanced === "function") {
                    n.graph?.beforeChange?.();
                    n.toggleAdvanced();
                    n.graph?.afterChange?.();
                    if (!n.showAdvanced && !PREVIEW_NODES.has(n.comfyClass || n.type)) {
                        const computed = n.computeSize?.();
                        if (computed) {
                            n.setSize([Math.max(n.size?.[0] ?? 0, computed[0]), computed[1]]);
                        }
                    }
                    n.setDirtyCanvas?.(true, true);
                }
                return true;
            }
            return false;
        },
    };
    return w;
}

function isPreviewWidget(w) {
    if (!w) return false;
    const name = (w.name || "").toLowerCase();
    return (
        name === "$$canvas-image-preview" ||
        name === "videopreview" ||
        name.includes("preview") ||
        w.type === "preview" ||
        w.type === "IMAGE_PREVIEW"
    );
}

function applyAdvancedCanvas(node, advancedNames) {
    if (!Array.isArray(node?.widgets)) return;
    let count = 0;
    let changed = false;
    for (const w of node.widgets) {
        if (!w || w.name === TOGGLE_WIDGET_NAME) continue;
        const isAdv = w.options?.advanced === true || advancedNames.has(w.name);
        if (isAdv) {
            count += 1;
            if (!w.advanced) {
                w.advanced = true;
                changed = true;
            }
        }
    }
    if (count === 0) return;

    const previewIdx = node.widgets.findIndex((w) => w?.name !== TOGGLE_WIDGET_NAME && isPreviewWidget(w));
    const targetIdx = previewIdx === -1 ? node.widgets.length : previewIdx;
    const existingIdx = node.widgets.findIndex((w) => w?.name === TOGGLE_WIDGET_NAME);
    if (existingIdx === -1) {
        node.widgets.splice(targetIdx, 0, buildAdvancedToggleWidget(node, count));
        changed = true;
    } else if (existingIdx !== targetIdx && existingIdx !== targetIdx - 1) {
        const [toggle] = node.widgets.splice(existingIdx, 1);
        const insertAt = previewIdx === -1 ? node.widgets.length : Math.max(0, node.widgets.findIndex((w) => isPreviewWidget(w)));
        node.widgets.splice(insertAt, 0, toggle);
        changed = true;
    }

    if (!changed) return;
    if (!node.showAdvanced && !PREVIEW_NODES.has(node.comfyClass || node.type)) {
        const computed = node.computeSize?.();
        if (computed) {
            node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
        }
    }
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "minimax_h3_fast.advanced_canvas",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!OUR_NODES.has(nodeData?.name)) return;
        const advancedNames = collectAdvancedNames(nodeData);

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const res = origCreated?.apply(this, args);
            applyAdvancedCanvas(this, advancedNames);
            // ComfyUI can attach widget options right after onNodeCreated
            Promise.resolve().then(() => applyAdvancedCanvas(this, advancedNames));
            return res;
        };

        const origConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (...args) {
            const res = origConfigure?.apply(this, args);
            applyAdvancedCanvas(this, advancedNames);
            Promise.resolve().then(() => applyAdvancedCanvas(this, advancedNames));
            return res;
        };
    },
});
