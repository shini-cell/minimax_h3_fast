import { app } from "../../../scripts/app.js";

const OUR_NODES = new Set([
    "ForegroundGateFast",
    "LoadVideoFast",
    "MaskPrepFast",
    "MaskVideoPreviewFast",
    "MiniMaxH3InpaintLatentFast",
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
const STATUS_BAR_WIDGET_NAME = "minimax_status_bar";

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

function isPreviewAnchorWidget(w) {
    return Boolean(w && (w.name === STATUS_BAR_WIDGET_NAME || isPreviewWidget(w)));
}

function isWidgetLinked(node, w) {
    return Boolean(
        node.inputs?.some(
            (inp) => inp?.link != null && (inp.widget?.name === w.name || inp.name === w.name)
        )
    );
}

function isAdvancedWidget(w, advancedNames) {
    return Boolean(w && w.name !== TOGGLE_WIDGET_NAME && (w.options?.advanced === true || advancedNames.has(w.name)));
}

function syncNodeSize(node) {
    node.arrange?.();
    const computed = node.computeSize?.();
    if (computed) {
        const w = Math.max(node.size?.[0] ?? 0, computed[0]);
        if (PREVIEW_NODES.has(node.comfyClass || node.type)) {
            const curH = node.size?.[1] ?? 0;
            if (node.showAdvanced) {
                if (computed[1] > curH) {
                    node._minimaxAdvAddedHeight = (node._minimaxAdvAddedHeight ?? 0) + (computed[1] - curH);
                    node.setSize([w, computed[1]]);
                }
            } else if (node._minimaxAdvAddedHeight > 0) {
                const targetH = Math.max(computed[1], curH - node._minimaxAdvAddedHeight);
                delete node._minimaxAdvAddedHeight;
                node.setSize([w, targetH]);
            }
        } else {
            node.setSize([w, computed[1]]);
        }
    }
    node.arrange?.();
    node.setDirtyCanvas?.(true, true);
}

function applyHiddenState(node, advancedNames) {
    if (!Array.isArray(node?.widgets)) return false;
    const vueMode = Boolean(globalThis.LiteGraph?.vueNodesMode);
    const show = Boolean(node.showAdvanced);
    let changed = false;

    for (const w of node.widgets) {
        if (!isAdvancedWidget(w, advancedNames)) continue;
        // Getter `w.advanced` is true when vueNode/panel is 'advanced' even if canvas is still 'shown'
        if (w.visibility?.surfaces?.canvas !== "advanced") {
            w.advanced = true;
            changed = true;
        }
        // Classic LiteGraph getLayoutWidgets() ignores surfaces.canvas==='advanced' and reserves empty rows.
        // Using w.hidden (suppression.byExtension, UI-only) collapses rows completely while keeping linked sockets visible.
        const shouldHide = !vueMode && !show && !isWidgetLinked(node, w);
        const isHidden = Boolean(w.visibility?.suppression?.byExtension);
        if (isHidden !== shouldHide) {
            w.hidden = shouldHide;
            changed = true;
        }
    }
    return changed;
}

function applyAdvancedCanvas(node, advancedNames) {
    if (!Array.isArray(node?.widgets)) return;
    let count = 0;
    for (const w of node.widgets) {
        if (isAdvancedWidget(w, advancedNames)) count += 1;
    }
    if (count === 0) return;

    let changed = applyHiddenState(node, advancedNames);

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
                applyHiddenState(node, advancedNames);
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

    // Place toggle right before the first advanced widget (or before status bar / preview if earlier) so advanced rows expand downward.
    const curIdx = node.widgets.indexOf(toggle);
    const firstAdvIdx = node.widgets.findIndex((w) => isAdvancedWidget(w, advancedNames));
    const previewIdx = node.widgets.findIndex((w) => isPreviewAnchorWidget(w));
    let targetIdx = firstAdvIdx === -1 ? node.widgets.length : firstAdvIdx;
    if (previewIdx !== -1 && previewIdx < targetIdx) targetIdx = previewIdx;
    if (curIdx !== -1 && curIdx !== targetIdx && curIdx !== targetIdx - 1) {
        node.widgets.splice(curIdx, 1);
        const newAdvIdx = node.widgets.findIndex((w) => isAdvancedWidget(w, advancedNames));
        const newPrevIdx = node.widgets.findIndex((w) => isPreviewAnchorWidget(w));
        let insIdx = newAdvIdx === -1 ? node.widgets.length : newAdvIdx;
        if (newPrevIdx !== -1 && newPrevIdx < insIdx) insIdx = newPrevIdx;
        node.widgets.splice(insIdx, 0, toggle);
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
                applyHiddenState(this, advancedNames);
                syncNodeSize(this);
                return res;
            };
        }

        const origConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function (...args) {
            const res = origConnectionsChange?.apply(this, args);
            if (applyHiddenState(this, advancedNames)) {
                syncNodeSize(this);
            }
            return res;
        };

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
