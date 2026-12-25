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

function isPreviewWidget(w) {
    if (!w || w.name === TOGGLE_WIDGET_NAME) return false;
    const name = (w.name || "").toLowerCase();
    return (
        name === "$$canvas-image-preview" ||
        name === "videopreview" ||
        name.includes("preview") ||
        w.type === "preview" ||
        w.type === "IMAGE_PREVIEW"
    );
}

function syncNodeSize(node) {
    if (node.showAdvanced) {
        node.expandToFitContent?.();
    } else if (!PREVIEW_NODES.has(node.comfyClass || node.type)) {
        const computed = node.computeSize?.();
        if (computed) {
            node.setSize([Math.max(node.size?.[0] ?? 0, computed[0]), computed[1]]);
        }
    }
    node.setDirtyCanvas?.(true, true);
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
            // Getter `w.advanced` is true when vueNode/panel is 'advanced' even if canvas is still 'shown'
            if (w.visibility?.surfaces?.canvas !== "advanced") {
                w.advanced = true;
                changed = true;
            }
        }
    }
    if (count === 0) return;

    let toggle = node.widgets.find((w) => w?.name === TOGGLE_WIDGET_NAME);
    if (!toggle) {
        toggle = node.addWidget(
            "toggle",
            TOGGLE_WIDGET_NAME,
            Boolean(node.showAdvanced),
            (val) => {
                const show = Boolean(val);
                if (Boolean(node.showAdvanced) === show) return;
                node.graph?.beforeChange?.();
                node.showAdvanced = show;
                node.graph?.incrementVersion?.();
                node.graph?.afterChange?.();
                syncNodeSize(node);
            },
            {
                serialize: false,
                canvasOnly: true,
                hideInPanel: true,
                on: "shown",
                off: "hidden",
            }
        );
        toggle.label = `Show Advanced (${count})`;
        toggle.serialize = false;
        changed = true;
    } else {
        toggle.value = Boolean(node.showAdvanced);
        toggle.label = `Show Advanced (${count})`;
    }

    // Place toggle right before the first preview widget (or at end if no preview)
    const curIdx = node.widgets.indexOf(toggle);
    const previewIdx = node.widgets.findIndex((w) => isPreviewWidget(w));
    const targetIdx = previewIdx === -1 ? node.widgets.length - 1 : previewIdx;
    if (curIdx !== -1 && previewIdx !== -1 && curIdx > previewIdx) {
        node.widgets.splice(curIdx, 1);
        const insIdx = node.widgets.findIndex((w) => isPreviewWidget(w));
        node.widgets.splice(insIdx, 0, toggle);
        changed = true;
    } else if (curIdx !== -1 && previewIdx === -1 && curIdx !== targetIdx) {
        node.widgets.splice(curIdx, 1);
        node.widgets.push(toggle);
        changed = true;
    }

    if (changed) {
        syncNodeSize(node);
    }
}

app.registerExtension({
    name: "minimax_h3_fast.advanced_canvas",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!OUR_NODES.has(nodeData?.name)) return;
        const advancedNames = collectAdvancedNames(nodeData);

        const origToggleAdvanced = nodeType.prototype.toggleAdvanced;
        if (typeof origToggleAdvanced === "function") {
            nodeType.prototype.toggleAdvanced = function (...args) {
                const res = origToggleAdvanced.apply(this, args);
                const toggle = this.widgets?.find((w) => w?.name === TOGGLE_WIDGET_NAME);
                if (toggle) {
                    toggle.value = Boolean(this.showAdvanced);
                }
                return res;
            };
        }

        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function (...args) {
            const res = origCreated?.apply(this, args);
            applyAdvancedCanvas(this, advancedNames);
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
