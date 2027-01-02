import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const JS_DIR = path.resolve(__dirname, "../web/js");

const registered = {};
const fetchCalls = [];
const state = {
    graph: { _nodes: [], subgraphs: new Map() },
    canvas: {
        ds: { scale: 1 },
        low_quality_zoom_threshold: 0.5,
        prompt: null,
    },
    toasts: [],
};

globalThis.__MINIMAX_TEST_APP__ = {
    get graph() { return state.graph; },
    get canvas() { return state.canvas; },
    extensionManager: { toast: { add: (t) => state.toasts.push(t) } },
    registerExtension(ext) { registered[ext.name] = ext; },
};
const apiEventListeners = {};
globalThis.__MINIMAX_TEST_API__ = {
    async fetchApi(url, opts) {
        fetchCalls.push({ url, opts });
        return {
            ok: true,
            status: 200,
            async json() { return { cleared_files: 1, freed_bytes: 1024, nodes: {}, total_files: 0, total_bytes: 0 }; },
        };
    },
    apiURL(p) { return p; },
    addEventListener(type, cb) {
        (apiEventListeners[type] ||= []).push(cb);
    },
    dispatchEvent(type, detail) {
        for (const cb of apiEventListeners[type] || []) {
            cb({ type, detail });
        }
    },
};

function makeFakeElement(tag = "div") {
    const attrs = {};
    const children = [];
    const listeners = {};
    let connected = true;
    const matchSel = (node, sel) => {
        if (!sel) return false;
        for (const part of sel.split(",").map((s) => s.trim())) {
            if (part.startsWith(".")) {
                const cls = part.slice(1);
                if (String(node.className || "").split(/\s+/).includes(cls)) return true;
            } else if (node.tagName === part.toUpperCase()) {
                return true;
            }
        }
        return false;
    };
    const walk = (node, out) => {
        for (const c of node.children || []) {
            out.push(c);
            walk(c, out);
        }
    };
    const el = {
        tagName: tag.toUpperCase(),
        className: "",
        style: {},
        dataset: {},
        attrs,
        hidden: false,
        innerHTML: "",
        textContent: "",
        children,
        paused: true,
        currentTime: 0,
        duration: 0,
        volume: 1,
        muted: false,
        src: "",
        get isConnected() { return connected; },
        setConnected(v) { connected = v; },
        appendChild(c) { children.push(c); c.parentNode = el; return c; },
        remove() {
            connected = false;
            if (el.parentNode?.children) {
                const i = el.parentNode.children.indexOf(el);
                if (i !== -1) el.parentNode.children.splice(i, 1);
            }
        },
        querySelector(sel) {
            const all = [];
            walk(el, all);
            return all.find((n) => matchSel(n, sel)) || null;
        },
        querySelectorAll(sel) {
            const all = [];
            walk(el, all);
            return all.filter((n) => matchSel(n, sel));
        },
        setAttribute(k, v) { attrs[k] = v; },
        getAttribute(k) { return k in attrs ? attrs[k] : (k === "src" ? el.src || null : null); },
        removeAttribute(k) {
            delete attrs[k];
            if (k === "src") {
                el.src = "";
                el._removedSrcCount = (el._removedSrcCount || 0) + 1;
            }
        },
        addEventListener(ev, cb) { (listeners[ev] ||= []).push(cb); },
        removeEventListener(ev, cb) {
            if (!listeners[ev]) return;
            const i = listeners[ev].indexOf(cb);
            if (i !== -1) listeners[ev].splice(i, 1);
        },
        dispatch(ev, payload = {}) {
            for (const cb of listeners[ev] || []) cb(payload);
        },
        pause() { el.paused = true; },
        play() { el.paused = false; return Promise.resolve(); },
        load() { el._loadCount = (el._loadCount || 0) + 1; },
        focus() {},
        getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 300 }; },
        getContext() {
            if (el.tagName !== "CANVAS") return null;
            el._ctx ||= {
                drawCalls: 0,
                createImageDataCalls: 0,
                putImageDataCalls: 0,
                drawImage() { this.drawCalls++; },
                getImageData(_x, _y, w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
                createImageData(w, h) {
                    this.createImageDataCalls++;
                    return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) };
                },
                putImageData() { this.putImageDataCalls++; },
            };
            return el._ctx;
        },
    };
    return el;
}

const observers = [];
class FakeMutationObserver {
    constructor(cb) {
        this.cb = cb;
        this.disconnected = false;
        this.target = null;
        observers.push(this);
    }
    observe(target) { this.target = target; }
    disconnect() { this.disconnected = true; }
}

globalThis.MutationObserver = FakeMutationObserver;
globalThis.document = { createElement: (tag) => makeFakeElement(tag), hidden: false };
let _rafDepth = 0;
globalThis.requestAnimationFrame = (fn) => {
    if (_rafDepth > 0) return 1;
    _rafDepth++;
    try {
        fn();
    } finally {
        _rafDepth--;
    }
    return 1;
};
globalThis.cancelAnimationFrame = () => {};
globalThis.LiteGraph = {
    vueNodesMode: false,
    NODE_SLOT_HEIGHT: 20,
    NODE_TITLE_HEIGHT: 30,
    NODE_DEFAULT_BGCOLOR: "#353535",
    NODE_TITLE_COLOR: "#cccccc",
};

async function loadExt(filename) {
    const raw = fs.readFileSync(path.join(JS_DIR, filename), "utf8");
    const rewritten = raw
        .replace(
            /import\s+\{\s*app\s*\}\s+from\s+"[^"]+app\.js";/,
            "const app = globalThis.__MINIMAX_TEST_APP__;"
        )
        .replace(
            /import\s+\{\s*api\s*\}\s+from\s+"[^"]+api\.js";/,
            "const api = globalThis.__MINIMAX_TEST_API__;"
        );
    const dataUrl = `data:text/javascript;base64,${Buffer.from(rewritten, "utf8").toString("base64")}`;
    await import(dataUrl);
}

function makeBaseWidget(name, type, value, options = {}) {
    const w = {
        name,
        label: name,
        type,
        value,
        options: { ...options },
        _visibility: { suppression: { byExtension: false, byConnection: false } },
        get visibility() { return this._visibility; },
        get hidden() { return this._visibility.suppression.byExtension; },
        set hidden(v) { this._visibility.suppression.byExtension = Boolean(v); },
        computeSize(width) { return [width, 20]; },
    };
    return w;
}

function makeMockCtx() {
    const ops = [];
    return {
        ops,
        font: "",
        fillStyle: "",
        strokeStyle: "",
        lineWidth: 1,
        textAlign: "",
        textBaseline: "",
        save() {},
        restore() {},
        beginPath() {},
        closePath() {},
        arc() {},
        moveTo() {},
        lineTo() {},
        fill() {},
        stroke() {},
        rect(x, y, w, h) { ops.push({ op: "rect", x, y, w, h }); },
        roundRect(x, y, w, h) { ops.push({ op: "roundRect", x, y, w, h }); },
        fillText(text, x, y) { ops.push({ op: "fillText", text, x, y }); },
        measureText(text) { return { width: String(text).length * 6 }; },
    };
}

function makeNodeType(name) {
    function Node() {
        this.comfyClass = name;
        this.type = name;
        this.properties = {};
        this.widgets = [];
        this.inputs = [];
        this.outputs = [];
        this.size = [260, 200];
        this.flags = {};
        this.graph = {
            beforeCalls: 0,
            afterCalls: 0,
            beforeChange() { this.beforeCalls++; },
            afterChange() { this.afterCalls++; },
            incrementVersion() {},
        };
    }
    Node.prototype.addDOMWidget = function (wName, wType, el, opts = {}) {
        const w = makeBaseWidget(wName, wType, undefined, opts);
        w.element = el;
        this.widgets.push(w);
        return w;
    };
    Node.prototype.addCustomWidget = function (obj) {
        this.widgets.push(obj);
        return obj;
    };
    Node.prototype.addWidget = function (wType, wName, val, cb, opts = {}) {
        const w = makeBaseWidget(wName, wType, val, opts);
        w.callback = cb;
        this.widgets.push(w);
        return w;
    };
    Node.prototype.computeSize = function () {
        let h = 30;
        for (const w of this.widgets) {
            if (w.hidden) continue;
            const sz = w.computeSize ? w.computeSize(this.size[0]) : [this.size[0], 20];
            h += (sz?.[1] ?? 20) + 4;
        }
        return [this.size[0], h];
    };
    Node.prototype.setSize = function (sz) { this.size = [sz[0], sz[1]]; };
    Node.prototype.arrange = function () {};
    Node.prototype.setDirtyCanvas = function () {};
    Node.prototype.getExtraMenuOptions = function () {};
    return Node;
}

await loadExt("preview_toggle.js");
await loadExt("advanced_canvas.js");
await loadExt("mask_cache_ui.js");
await loadExt("status_ui.js");

const previewExt = registered["shini_nodes.preview_toggle"];
const advExt = registered["shini_nodes.advanced_canvas"];
const cacheExt = registered["shini_nodes.mask_cache_ui"];
const statusExt = registered["shini_nodes.status_ui"];

// #1: hide/show clears byExtension and preserves ComfyUI computeLayoutSize / getMinHeight
{
    const NT = makeNodeType("LoadVideoFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "LoadVideoFast" });
    const node = new NT();
    const origLayout = () => ({ minHeight: 173, minWidth: 99 });
    const origGetMin = () => 173;
    const prevEl = makeFakeElement("div");
    const prev = node.addDOMWidget("video-preview", "preview", prevEl, { getMinHeight: origGetMin });
    prev.computeLayoutSize = origLayout;
    delete prev.computeSize;

    // Never-hidden widget keeps original computeLayoutSize
    node.onNodeCreated();
    await Promise.resolve();
    assert.equal(prev.computeLayoutSize, origLayout);
    assert.equal(prev.options.getMinHeight, origGetMin);

    // Hide -> Show twice restores visibility & exact callbacks
    for (let i = 0; i < 2; i++) {
        const opts = [];
        node.getExtraMenuOptions(null, opts);
        opts[0].callback(); // Hide preview
        assert.equal(prev.visibility.suppression.byExtension, true);
        assert.equal(prev.options.getMinHeight(), 0);

        const opts2 = [];
        node.getExtraMenuOptions(null, opts2);
        opts2[0].callback(); // Show preview
        assert.equal(prev.visibility.suppression.byExtension, false);
        assert.equal(prev.computeLayoutSize, origLayout);
        assert.equal(prev.options.getMinHeight, origGetMin);
        assert.equal(Object.prototype.hasOwnProperty.call(prev, "computeSize"), false);
    }

    // Async computeLayoutSize attached by ComfyUI while widget is hidden must NOT be deleted on unhide
    const nodeAsync = new NT();
    nodeAsync.properties.hidePreview = true;
    const prevAsync = nodeAsync.addDOMWidget("video-preview", "preview", makeFakeElement("div"));
    delete prevAsync.computeSize;
    delete prevAsync.computeLayoutSize;
    await Promise.resolve(); // hidden before ComfyUI's onLoaded runs
    const lateLayout = () => ({ minHeight: 222, minWidth: 88 });
    prevAsync.computeLayoutSize = lateLayout;
    const showOpts = [];
    nodeAsync.getExtraMenuOptions(null, showOpts);
    showOpts[0].callback(); // Show preview
    assert.equal(prevAsync.visibility.suppression.byExtension, false);
    assert.equal(prevAsync.computeLayoutSize, lateLayout);
}

// #2: decorate native BaseWidget in-place, ignore invalid prompt, skip in vueNodesMode
{
    const NT = makeNodeType("LoadVideoFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "LoadVideoFast" });
    const node = new NT();
    const cap = makeBaseWidget("frame_load_cap", "number", 42, { min: 0, max: 1000 });
    node.widgets.push(cap);
    node.onNodeCreated();
    assert.equal(node.widgets[0], cap); // Same object identity
    assert.equal(cap.type, "number");

    // Prompt invalid values keep 42
    state.canvas.prompt = (_t, _def, cb) => cb("abc");
    cap.mouse({ type: "pointerup", click_time: 50 }, [80, 10], node);
    assert.equal(cap.value, 42);
    state.canvas.prompt = (_t, _def, cb) => cb("   ");
    cap.mouse({ type: "pointerup", click_time: 50 }, [80, 10], node);
    assert.equal(cap.value, 42);

    // Valid prompt updates value and fires graph undo hooks
    state.canvas.prompt = (_t, _def, cb) => cb("99");
    cap.mouse({ type: "pointerup", click_time: 50 }, [80, 10], node);
    assert.equal(cap.value, 99);
    assert.equal(node.graph.beforeCalls, 1);
    assert.equal(node.graph.afterCalls, 1);

    // ComfyUI 1.62+ NumberWidget dispatches onPointerDown / onClick instead of mouse()
    node.pos = [100, 50];
    node.size = [260, 200];
    cap.width = 260;
    // Reset icon center = 260 - 15 - 26 = 219 -> canvasX = 319
    cap.onClick({ e: { canvasX: 319 }, node, canvas: state.canvas });
    assert.equal(cap.value, 0, "Expected onClick on reset icon to reset value to 0");
    cap.value = 10;
    cap.onPointerDown({ eDown: { canvasX: 319 } }, node, state.canvas);
    assert.equal(cap.value, 0, "Expected onPointerDown on reset icon to reset value to 0");
    // Right stepper > = 260 - 15 - 10 = 235 -> canvasX = 335
    cap.onClick({ e: { canvasX: 335 }, node, canvas: state.canvas });
    assert.equal(cap.value, 1, "Expected onClick on right stepper to increment");

    // Vue Nodes 2.0 skips decorating
    globalThis.LiteGraph.vueNodesMode = true;
    const node2 = new NT();
    const cap2 = makeBaseWidget("skip_first_frames", "number", 5, { min: 0 });
    node2.widgets.push(cap2);
    node2.onNodeCreated();
    assert.equal(cap2._minimaxResetAttached, undefined);
    globalThis.LiteGraph.vueNodesMode = false;
}

// #3: MutationObserver disconnected on widget.onRemove and node.onRemoved
{
    const beforeCount = observers.length;
    const NT = makeNodeType("VideoSaveFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "VideoSaveFast" });
    const node = new NT();
    const el1 = makeFakeElement("div");
    const w1 = node.addDOMWidget("video-preview", "preview", el1);
    node.onNodeCreated();
    await Promise.resolve();
    assert.equal(observers.length, beforeCount + 1);
    const obs1 = observers[observers.length - 1];
    assert.equal(obs1.disconnected, false);
    w1.onRemove();
    assert.equal(obs1.disconnected, true);
    assert.equal(el1.dataset.minimaxVolObserved, undefined);

    const el2 = makeFakeElement("div");
    node.addDOMWidget("video-preview", "preview", el2);
    node.onNodeCreated();
    await Promise.resolve();
    const obs2 = observers[observers.length - 1];
    assert.equal(obs2.disconnected, false);
    node.onRemoved();
    assert.equal(obs2.disconnected, true);
}

// #4: disconnected _minimaxOverlayEl clears and allows fresh placeholder
{
    const NT = makeNodeType("VideoSaveFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "VideoSaveFast" });
    const node = new NT();
    const el = makeFakeElement("div");
    node.addDOMWidget("video-preview", "preview", el);
    node.onNodeCreated();
    await Promise.resolve();

    let opts = [];
    node.getExtraMenuOptions(null, opts);
    assert.equal(opts[1].content, "Show layout placeholder");
    opts[1].callback();
    assert.ok(node._minimaxOverlayEl);

    // Simulate ComfyUI replacing/detaching preview DOM
    node._minimaxOverlayEl.setConnected(false);
    opts = [];
    node.getExtraMenuOptions(null, opts);
    assert.equal(opts[1].content, "Show layout placeholder");
    assert.equal(node._minimaxOverlayEl, undefined);
    opts[1].callback();
    assert.ok(node._minimaxOverlayEl?.isConnected);
    assert.ok(node._minimaxOverlayEl.style.cssText.includes("container-type:size"));
    assert.ok(node._minimaxOverlayEl.innerHTML.includes("aspect-ratio:768/1344"));
    assert.ok(node._minimaxOverlayEl.innerHTML.includes("width:min(100cqw,calc(100cqh * 768 / 1344))"));
}

// #5 & #8: advanced_canvas shrinks PREVIEW_NODES back & stays above minimax_status_bar
{
    const NT = makeNodeType("VideoSaveFast");
    await statusExt.beforeRegisterNodeDef(NT, { name: "VideoSaveFast" });
    await advExt.beforeRegisterNodeDef(NT, {
        name: "VideoSaveFast",
        input: { required: { adv1: ["INT", { advanced: true }], adv2: ["INT", { advanced: true }] } },
    });
    const node = new NT();
    node.widgets.push(makeBaseWidget("adv1", "number", 1, { advanced: true }));
    node.widgets.push(makeBaseWidget("adv2", "number", 2, { advanced: true }));
    const prevEl = makeFakeElement("div");
    const prev = node.addDOMWidget("video-preview", "preview", prevEl);
    prev.computeSize = () => [260, 120];
    node.size = [260, 190];
    node.onNodeCreated();
    await Promise.resolve();

    // First status bar insertion grows node height by 18 px
    node.onExecuted({ minimax_status: [{ text: "ok", tone: "ok" }] });
    assert.equal(node.size[1], 208);

    // Order must be toggle -> status_bar -> preview
    const tIdx = node.widgets.findIndex((w) => w.name === "minimax_advanced_toggle");
    const sIdx = node.widgets.findIndex((w) => w.name === "minimax_status_bar");
    const pIdx = node.widgets.findIndex((w) => w.name === "video-preview");
    assert.ok(tIdx < sIdx && sIdx < pIdx, `Expected t(${tIdx}) < s(${sIdx}) < p(${pIdx})`);

    // Re-running onConfigure must NOT move toggle below status_bar
    node.onConfigure();
    await Promise.resolve();
    const tIdx2 = node.widgets.findIndex((w) => w.name === "minimax_advanced_toggle");
    const sIdx2 = node.widgets.findIndex((w) => w.name === "minimax_status_bar");
    const pIdx2 = node.widgets.findIndex((w) => w.name === "video-preview");
    assert.ok(tIdx2 < sIdx2 && sIdx2 < pIdx2, `After configure: t(${tIdx2}) < s(${sIdx2}) < p(${pIdx2})`);

    // Toggling Show Advanced ON grows, OFF restores (respecting manual resize)
    const beforeH = node.size[1];
    node.widgets[tIdx2].callback(true);
    assert.ok(node.size[1] > beforeH, `Expected grow from ${beforeH}, got ${node.size[1]}`);
    node.size[1] += 30; // simulate user manually stretching preview
    node.widgets[tIdx2].callback(false);
    assert.equal(node.size[1], beforeH + 30);
    assert.equal(node._minimaxAdvAddedHeight, undefined);
}

// #8 extra: inserting status bar while hidePreview=true bumps _minimaxExpandedHeight instead
{
    const NT = makeNodeType("MaskVideoPreviewFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "MaskVideoPreviewFast" });
    await statusExt.beforeRegisterNodeDef(NT, { name: "MaskVideoPreviewFast" });
    const node = new NT();
    node.properties.hidePreview = true;
    node._minimaxExpandedHeight = 300;
    node.size = [260, 30];
    node.onExecuted({ minimax_status: [{ text: "ok", tone: "ok" }] });
    assert.equal(node.size[1], 30);
    assert.equal(node._minimaxExpandedHeight, 318);
}

// #6: subgraph nodes updated for cache clear and placeholder toggle + anyPlaceholder menu label
{
    const MaskNT = makeNodeType("SAM3_DetectFast");
    await cacheExt.beforeRegisterNodeDef(MaskNT, { name: "SAM3_DetectFast" });
    const PrevNT = makeNodeType("VideoSaveFast");
    await previewExt.beforeRegisterNodeDef(PrevNT, { name: "VideoSaveFast" });

    const topMask = new MaskNT();
    const subMask = new MaskNT();
    const topPrev = new PrevNT();
    topPrev.addDOMWidget("video-preview", "preview", makeFakeElement("div"));
    const subPrev = new PrevNT();
    subPrev.addDOMWidget("video-preview", "preview", makeFakeElement("div"));

    const sg = { _nodes: [subMask, subPrev], subgraphs: new Map() };
    state.graph = {
        _nodes: [topMask, topPrev],
        subgraphs: new Map([["sg1", sg]]),
    };

    const mOpts = [];
    topMask.getExtraMenuOptions(null, mOpts);
    await mOpts[1].callback(); // Clear all mask caches
    assert.equal(topMask._minimaxCacheStatus?.status, "cleared");
    assert.equal(subMask._minimaxCacheStatus?.status, "cleared");

    // Placeholder ONLY on subgraph node -> top-level menu must say "Clear all layout placeholders"
    const sOpts = [];
    subPrev.getExtraMenuOptions(null, sOpts);
    sOpts[1].callback();
    assert.ok(subPrev._minimaxOverlayEl?.isConnected);

    const tOpts = [];
    topPrev.getExtraMenuOptions(null, tOpts);
    assert.equal(tOpts[2].content, "Clear all layout placeholders");
    tOpts[2].callback();
    assert.equal(subPrev._minimaxOverlayEl, undefined);
}

// #7: canDrawInsideBottomRight checks ALL visible inputs + bottom-row outputs
{
    const NT = makeNodeType("MiniMaxH3ReferenceToVideoFast");
    await statusExt.beforeRegisterNodeDef(NT, { name: "MiniMaxH3ReferenceToVideoFast" });
    const node = new NT();
    node.size = [200, 120];
    node._minimaxNodeStatus = { text: "ok • 1s", tone: "ok" };

    // Wide FIRST input at top row (y=10, NOT overlapping pillTop 101..120) -> draws inside (y=101)
    node.inputs = [{ name: "very_long_first_input_label" }, { name: "x" }];
    node.outputs = [{ name: "out" }];
    const ctxTop = makeMockCtx();
    node.onDrawForeground(ctxTop);
    const boxTop = ctxTop.ops.find((o) => o.op === "roundRect" || o.op === "rect");
    assert.equal(boxTop.y, 101, `Expected inside bottom-right when wide input is on top row, got y=${boxTop.y}`);

    // Wide input overlapping bottom row (y=101..120) -> must fall back below border (y = 123)
    node.inputs = [{ name: "very_long_bottom_input_label", pos: [0, 110] }];
    node.outputs = [{ name: "out" }];
    const ctx1 = makeMockCtx();
    node.onDrawForeground(ctx1);
    const box1 = ctx1.ops.find((o) => o.op === "roundRect" || o.op === "rect");
    assert.equal(box1.y, 123, `Expected below border on wide bottom input, got y=${box1.y}`);

    // Short inputs, output sitting in bottom row overlapping pillTop (101..120) -> below border
    node.inputs = [{ name: "a" }];
    node.outputs = Array.from({ length: 6 }, (_, i) => ({ name: `o${i}` }));
    const ctx2 = makeMockCtx();
    node.onDrawForeground(ctx2);
    const box2 = ctx2.ops.find((o) => o.op === "roundRect" || o.op === "rect");
    assert.equal(box2.y, 123, `Expected below border on bottom output row, got y=${box2.y}`);

    // Short inputs, single top output -> draws inside bottom-right (y = 120 - 15 - 4 = 101)
    node.outputs = [{ name: "o0" }];
    const ctx3 = makeMockCtx();
    node.onDrawForeground(ctx3);
    const box3 = ctx3.ops.find((o) => o.op === "roundRect" || o.op === "rect");
    assert.equal(box3.y, 101, `Expected inside bottom-right when clear, got y=${box3.y}`);

    // Same #7 checks for mask_cache_ui.js
    const MaskNT = makeNodeType("SAM3_DetectFast");
    await cacheExt.beforeRegisterNodeDef(MaskNT, { name: "SAM3_DetectFast" });
    const mnode = new MaskNT();
    mnode.size = [200, 120];
    mnode._minimaxCacheStatus = { status: "hit", elapsed_ms: 12 };
    mnode.inputs = [{ name: "very_long_first_input_label" }, { name: "x" }];
    mnode.outputs = [{ name: "out" }];
    const mctxTop = makeMockCtx();
    mnode.onDrawForeground(mctxTop);
    assert.equal(mctxTop.ops.find((o) => o.op === "roundRect" || o.op === "rect").y, 101);
    mnode.inputs = [{ name: "very_long_bottom_input_label", pos: [0, 110] }];
    const mctx1 = makeMockCtx();
    mnode.onDrawForeground(mctx1);
    assert.equal(mctx1.ops.find((o) => o.op === "roundRect" || o.op === "rect").y, 123);
    mnode.inputs = [{ name: "a" }];
    mnode.outputs = Array.from({ length: 6 }, (_, i) => ({ name: `o${i}` }));
    const mctx2 = makeMockCtx();
    mnode.onDrawForeground(mctx2);
    assert.equal(mctx2.ops.find((o) => o.op === "roundRect" || o.op === "rect").y, 123);
    mnode.outputs = [{ name: "o0" }];
    const mctx3 = makeMockCtx();
    mnode.onDrawForeground(mctx3);
    assert.equal(mctx3.ops.find((o) => o.op === "roundRect" || o.op === "rect").y, 101);
}

// #9: status_ui toast fires ONLY when entry.detail is present
{
    state.toasts.length = 0;
    const NT = makeNodeType("MaskPrepFast");
    await statusExt.beforeRegisterNodeDef(NT, { name: "MaskPrepFast" });
    const node = new NT();
    node.onExecuted({ minimax_status: [{ text: "28% masked • 12ms • rmk", tone: "info" }] });
    assert.equal(state.toasts.length, 0);

    node.onExecuted({
        minimax_status: [{ text: "28% • empty f3-5", tone: "warn", detail: "empty: f3-5 (3f)" }],
    });
    assert.equal(state.toasts.length, 1);
    assert.equal(state.toasts[0].severity, "warn");
    assert.match(state.toasts[0].summary, /MaskPrepFast/);
    assert.equal(state.toasts[0].detail, "empty: f3-5 (3f)");
}

// #10: ram_monitor_ui mounts before settingsGroup, renders RAM + GPU telemetry, skips ?gpu=1 when GPU disabled
{
    const inserted = [];
    const settingListeners = {};
    const ramUrls = [];
    globalThis.__MINIMAX_TEST_APP__.menu = {
        settingsGroup: { element: { before: (el) => inserted.push(el) } },
    };
    globalThis.__MINIMAX_TEST_APP__.ui = {
        settings: {
            addEventListener: (ev, cb) => { settingListeners[ev] = cb; },
        },
    };
    const origFetch = globalThis.__MINIMAX_TEST_API__.fetchApi;
    const GIB = 1024 ** 3;
    const sampleGpu = {
        name: "NVIDIA GeForce RTX 5090",
        util_pct: 87,
        vram_used_bytes: 18.2 * GIB,
        vram_total_bytes: 32 * GIB,
        vram_peak_bytes: 22.5 * GIB,
        temp_c: 64,
        power_w: 385.2,
        power_limit_w: 575.0,
    };
    globalThis.__MINIMAX_TEST_API__.fetchApi = async (url, opts) => {
        if (url.startsWith("/shini_nodes/ram_stats")) {
            ramUrls.push(url);
            return {
                ok: true,
                status: 200,
                async json() {
                    const base = {
                        source: "cgroup_v2",
                        real_bytes: 18.4 * GIB,
                        cache_bytes: 42.0 * GIB,
                        limit_bytes: 128 * GIB,
                        breakdown: { anon_bytes: 16 * GIB, shmem_bytes: 0.4 * GIB, kernel_bytes: 2 * GIB },
                        process: { rss_anon_bytes: 15.5 * GIB, vm_rss_bytes: 34 * GIB, vm_hwm_bytes: 38 * GIB },
                    };
                    if (url.includes("gpu=1")) base.gpu = sampleGpu;
                    return base;
                },
            };
        }
        return origFetch(url, opts);
    };
    const origSetInterval = globalThis.setInterval;
    const origClearInterval = globalThis.clearInterval;
    let cleared = 0;
    globalThis.setInterval = () => 12345;
    globalThis.clearInterval = () => { cleared++; };
    try {
        await loadExt("ram_monitor_ui.js");
        const ramExt = registered["shini_nodes.ram_monitor_ui"];
        assert.ok(ramExt, "ram_monitor_ui registered");
        ramExt.setup();
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(inserted.length, 1);
        assert.equal(ramUrls[0], "/shini_nodes/ram_stats?gpu=1");
        const pill = inserted[0];
        assert.equal(pill.id, "minimax-true-ram-monitor");
        assert.equal(pill.className, "mm-ram");
        assert.equal(pill.attrs.role, "group");
        const ramSec = pill.children[0];
        const divider = pill.children[1];
        const gpuSec = pill.children[2];
        assert.equal(ramSec.children[0].textContent, "Real RAM");
        assert.equal(ramSec.children[2].textContent, "18.4/128G");
        assert.equal(ramSec.children[3].textContent, "Cache");
        assert.equal(ramSec.children[5].textContent, "42.0G");
        assert.equal(divider.hidden, false);
        assert.equal(gpuSec.hidden, false);
        assert.equal(gpuSec.querySelector(".mm-ram__val--gpu").textContent, "87%");
        assert.equal(gpuSec.querySelector(".mm-ram__val--vram").textContent, "18.2/32.0G");
        assert.equal(gpuSec.querySelector(".mm-ram__pill--temp").textContent, "64°C");
        assert.equal(gpuSec.querySelector(".mm-ram__pill--power").textContent, "385W");
        assert.match(pill.title, /Page cache \(reclaimable\): 42\.0 GiB/);
        assert.match(pill.title, /RssAnon 15\.5/);
        assert.match(pill.title, /RTX 5090/);
        assert.match(pill.title, /Torch Peak 22\.5 GiB/);

        // Disabling GPU stats omits ?gpu=1 (0 NVML queries) and hides GPU section + divider
        settingListeners["shini_nodes.show_gpu_stats.change"]({ detail: { value: false } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(ramUrls[ramUrls.length - 1], "/shini_nodes/ram_stats");
        assert.equal(gpuSec.hidden, true);
        assert.equal(divider.hidden, true);
        assert.equal(ramSec.hidden, false);

        // Disabling RAM too stops polling & hides whole pill
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: false } });
        assert.equal(pill.hidden, true);
        assert.ok(cleared >= 1);

        // #10b: disabling aborts an in-flight ram_stats poll, prevents stale updates, and re-enabling resumes cleanly
        let aborted = false;
        let resolvePending = null;
        globalThis.__MINIMAX_TEST_API__.fetchApi = (_url, opts) =>
            new Promise((resolve) => {
                opts?.signal?.addEventListener?.("abort", () => {
                    aborted = true;
                });
                resolvePending = resolve;
            });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: true } });
        assert.equal(pill.hidden, false);
        assert.ok(resolvePending, "expected in-flight fetch on re-enable");
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: false } });
        assert.equal(aborted, true, "expected stop() to abort in-flight request");
        resolvePending({
            ok: true,
            status: 200,
            async json() {
                return { source: "cgroup_v2", real_bytes: 99 * GIB, cache_bytes: 1 * GIB, limit_bytes: 128 * GIB };
            },
        });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(ramSec.children[2].textContent, "18.4/128G", "stale response after disable must not update DOM");

        // Next poll after re-enable works (inflight was reset in finally)
        globalThis.__MINIMAX_TEST_API__.fetchApi = async () => ({
            ok: true,
            status: 200,
            async json() {
                return { source: "cgroup_v2", real_bytes: 32 * GIB, cache_bytes: 10 * GIB, limit_bytes: 128 * GIB };
            },
        });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: true } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(ramSec.children[2].textContent, "32.0/128G");

        // #10c: rapid disable -> immediate re-enable before aborted response settles must not drop refresh or apply stale json
        let resolveStaleRes = null;
        let resolveStaleJson = null;
        let callIdx = 0;
        globalThis.__MINIMAX_TEST_API__.fetchApi = () => {
            callIdx++;
            if (callIdx === 1) {
                return new Promise((resolve) => {
                    resolveStaleRes = resolve;
                });
            }
            return Promise.resolve({
                ok: true,
                status: 200,
                async json() {
                    return { source: "cgroup_v2", real_bytes: 40 * GIB, cache_bytes: 5 * GIB, limit_bytes: 128 * GIB };
                },
            });
        };
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: false } });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: true } });
        resolveStaleRes({
            ok: true,
            status: 200,
            json: () => new Promise((resolve) => { resolveStaleJson = resolve; }),
        });
        await new Promise((r) => setTimeout(r, 0));
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: false } });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: true } });
        assert.equal(callIdx, 2, "immediate re-enable must trigger a fresh poll rather than being dropped");
        await new Promise((r) => setTimeout(r, 0));
        resolveStaleJson({ source: "cgroup_v2", real_bytes: 99 * GIB, cache_bytes: 1 * GIB, limit_bytes: 128 * GIB });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(ramSec.children[2].textContent, "40.0/128G", "stale aborted response must not overwrite DOM after re-enable");

        // #10d: network/server error flags data-stale="true" + tooltip, and subsequent success clears stale
        globalThis.__MINIMAX_TEST_API__.fetchApi = async () => {
            throw new Error("connection refused");
        };
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: false } });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: true } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pill.dataset.stale, "true", "expected stale flag on network error");
        assert.match(pill.title, /stale \(reconnecting\.\.\.\)/);

        globalThis.__MINIMAX_TEST_API__.fetchApi = async () => ({
            ok: true,
            status: 200,
            async json() {
                return { source: "cgroup_v2", real_bytes: 20 * GIB, cache_bytes: 8 * GIB, limit_bytes: 128 * GIB, gpu: null };
            },
        });
        settingListeners["shini_nodes.show_gpu_stats.change"]({ detail: { value: true } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pill.dataset.stale, undefined, "expected stale flag cleared on recovery");
        assert.equal(pill.dataset.noCache, undefined, "expected cache row visible on Linux cgroup_v2");
        assert.equal(gpuSec.hidden, true, "expected GPU section hidden gracefully when gpu is null");
        assert.equal(ramSec.children[2].textContent, "20.0/128G");
        assert.doesNotMatch(pill.title, /stale/);

        // Windows psutil (cache_bytes=0) hides Cache row and omits Page cache tooltip line
        globalThis.__MINIMAX_TEST_API__.fetchApi = async () => ({
            ok: true,
            status: 200,
            async json() {
                return { source: "psutil", real_bytes: 12 * GIB, cache_bytes: 0, limit_bytes: 32 * GIB };
            },
        });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: false } });
        settingListeners["shini_nodes.show_true_ram.change"]({ detail: { value: true } });
        await new Promise((r) => setTimeout(r, 0));
        assert.equal(pill.dataset.noCache, "true", "expected cache row hidden on Windows psutil");
        assert.doesNotMatch(pill.title, /Page cache/);
    } finally {
        globalThis.setInterval = origSetInterval;
        globalThis.clearInterval = origClearInterval;
        globalThis.__MINIMAX_TEST_API__.fetchApi = origFetch;
    }
}

// #11: video_compare_ui.js zero-encode interactive A/B widget (wipe, side, flick, diff, frame step + skip offset)
{
    await loadExt("video_compare_ui.js");
    const cmpExt = registered["shini_nodes.video_compare_ui"];
    assert.ok(cmpExt, "video_compare_ui registered");

    const NT = makeNodeType("VideoCompareFilesFast");
    await cmpExt.beforeRegisterNodeDef(NT, { name: "VideoCompareFilesFast" });
    const node = new NT();
    node.onExecuted({
        minimax_compare: [{
            source: { filename: "src.mp4", subfolder: "", type: "input" },
            output: { filename: "out.mp4", subfolder: "sub", type: "output" },
            skip_first_frames: 24,
            fps: 24,
            width: 512,
            height: 768,
            output_frames: 120,
            source_frames: 240,
        }],
    });

    const w = node.widgets.find((x) => x.name === "minimax_ab_compare");
    assert.ok(w && w._abCompare, "expected minimax_ab_compare widget created");
    const ab = w._abCompare;
    assert.match(ab.vidA.src, /filename=src\.mp4/);
    assert.match(ab.vidB.src, /filename=out\.mp4/);
    assert.equal(ab.vidA.muted, true);
    assert.equal(ab.vidB.volume, 0.15);
    // skip_first_frames=24 at 24fps -> vidA offset by +1.0s
    assert.ok(Math.abs(ab.vidA.currentTime - 1.0) < 1e-6);

    // Step forward 1 frame -> vidB = 1/24s, vidA = 25/24s
    ab.stepFrame(1);
    assert.ok(Math.abs(ab.vidB.currentTime - 1 / 24) < 1e-6);
    assert.ok(Math.abs(ab.vidA.currentTime - 25 / 24) < 1e-6);
    assert.equal(ab.readout.textContent, "f1 / 120");

    // Drag wipe slider to 25%
    ab.updateSplitFromClientX(100); // rect width 400 -> 0.25
    assert.equal(ab.divider.style.left, "25%");
    assert.equal(ab.vidA.style.clipPath, "inset(0 75.0% 0 0)");

    // Side, Flick, Diff modes
    ab.setMode("side");
    assert.equal(ab.vidA.style.width, "50%");
    assert.equal(ab.vidB.style.left, "50%");

    ab.setMode("flick");
    assert.equal(ab.vidA.style.display, "none");
    assert.equal(ab.vidB.style.display, "");
    ab.stage.dispatch("pointerdown", { pointerId: 1, clientX: 50 });
    assert.equal(ab.vidA.style.display, "");
    assert.equal(ab.vidB.style.display, "none");
    ab.stage.dispatch("pointerup", {});
    assert.equal(ab.vidA.style.display, "none");

    ab.setMode("diff");
    assert.equal(ab.diffCanvas.style.display, "");

    // Space key toggles play/pause
    ab.root.dispatch("keydown", { key: " ", code: "Space" });
    assert.equal(ab.vidB.paused, false);
    ab.root.dispatch("keydown", { key: " ", code: "Space" });
    assert.equal(ab.vidB.paused, true);

    // Regression: stage absorbs full remaining height inside node on afterResize (bar stays docked at bottom)
    assert.match(ab.stage.style.cssText, /flex:\s*1 1 0%/);
    node.size = [600, 540];
    w.last_y = 160;
    w.options.afterResize();
    assert.equal(ab.root.style.height, "364px");
    // Hidden preview must not be forced open by afterResize
    w.hidden = true;
    ab.root.style.height = "100%";
    w.options.afterResize();
    assert.equal(ab.root.style.height, "100%");
    w.hidden = false;

    // Switching to save_output=True removes A/B widget cleanly (tears down src + canvases exactly once)
    const offA = ab.state.offA;
    const offB = ab.state.offB;
    const loadBeforeA = ab.vidA._loadCount || 0;
    node.onExecuted({ images: [{ filename: "saved.mp4", type: "output", subfolder: "" }] });
    assert.equal(node.widgets.find((x) => x.name === "minimax_ab_compare"), undefined);
    assert.equal(ab.vidA._removedSrcCount, 1, "expected destroy() to run exactly once (no duplicate destroy)");
    assert.equal(ab.vidA._loadCount, loadBeforeA + 1, "expected load() after removeAttribute('src')");
    assert.equal(ab.diffCanvas.width, 0);
    assert.equal(ab.diffCanvas.height, 0);
    assert.equal(offA.width, 0);
    assert.equal(offB.height, 0);
}

// #11b: video_compare_ui hardening (preview_toggle Side preservation, uniform Diff scaling & ImageData cache,
//       padded-tail seek clamp without thrashing, visibility-hidden Diff + vidA/vidB seeked/loadeddata, codec error & play.catch)
{
    const cmpExt = registered["shini_nodes.video_compare_ui"];
    const NT = makeNodeType("VideoCompareFilesFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "VideoCompareFilesFast" });
    await cmpExt.beforeRegisterNodeDef(NT, { name: "VideoCompareFilesFast" });
    const node = new NT();
    node.onExecuted({
        minimax_compare: [{
            source: { filename: "src.mp4", subfolder: "", type: "input" },
            output: { filename: "out.mp4", subfolder: "", type: "output" },
            skip_first_frames: 0,
            fps: 24,
            width: 768,
            height: 1344,
            output_frames: 120,
            source_frames: 100,
        }],
    });
    await Promise.resolve();
    const w = node.widgets.find((x) => x.name === "minimax_ab_compare");
    const ab = w._abCompare;

    // preview_toggle must NOT wipe display:flex on video_compare_ui root (hide -> show OR unhidden pass)
    ab.root.style.display = "flex";
    const optsInit = [];
    node.getExtraMenuOptions(null, optsInit);
    assert.equal(ab.root.style.display, "flex");
    ab.setMode("side");
    assert.equal(ab.vidA.style.width, "50%");
    assert.equal(ab.vidB.style.width, "50%");
    const opts = [];
    node.getExtraMenuOptions(null, opts);
    ab.vidB.paused = false;
    opts[0].callback(); // Hide preview -> pauses videos
    assert.equal(ab.vidB.paused, true);
    assert.equal(ab.root.style.display, "none");
    const opts2 = [];
    node.getExtraMenuOptions(null, opts2);
    opts2[0].callback(); // Show preview -> must preserve display:flex AND 50% side-by-side width!
    assert.equal(ab.root.style.display, "flex");
    assert.equal(ab.vidA.style.width, "50%");
    assert.equal(ab.vidB.style.width, "50%");

    // Uniform Diff canvas scaling for 768x1344 -> 366x640 (preserves aspect ratio, no 1:1 squashing)
    ab.setMode("diff");
    assert.equal(ab.diffCanvas.width, 366);
    assert.equal(ab.diffCanvas.height, 640);
    // Diff mode hides videos via visibility/opacity (not display:none) so Chromium keeps decoding
    assert.equal(ab.vidA.style.display, "");
    assert.equal(ab.vidB.style.display, "");
    assert.equal(ab.vidA.style.visibility, "hidden");
    assert.equal(ab.vidB.style.visibility, "hidden");
    assert.equal(ab.vidA.style.opacity, "0");
    assert.equal(ab.vidB.style.opacity, "0");
    // ImageData cached across frames; both vidA & vidB seeked/loadeddata trigger renderDiffFrame
    const outCtx = ab.diffCanvas.getContext("2d");
    const puts0 = outCtx.putImageDataCalls;
    assert.equal(outCtx.createImageDataCalls, 1);
    ab.vidA.dispatch("seeked");
    ab.vidA.dispatch("loadeddata");
    ab.vidB.dispatch("loadeddata");
    assert.equal(outCtx.putImageDataCalls, puts0 + 3);
    assert.equal(outCtx.createImageDataCalls, 1, "expected state.diffImg reused across frames");

    // Padded tail: vidA.loop is false, pauses & clamps to durA - 1e-3 without re-seeking on subsequent ticks
    assert.equal(ab.vidA.loop, false);
    ab.vidA.duration = 4.0;
    ab.vidB.duration = 5.0;
    ab.vidB.paused = false;
    ab.vidA.paused = false;
    ab.vidB.currentTime = 4.5; // past durA
    let seekWrites = 0;
    let curA = 3.9;
    Object.defineProperty(ab.vidA, "currentTime", {
        get() { return curA; },
        set(v) { seekWrites++; curA = v; },
        configurable: true,
    });
    ab.syncAToB(false);
    assert.equal(ab.vidA.paused, true);
    assert.ok(Math.abs(curA - (4.0 - 1e-3)) < 1e-6);
    assert.equal(seekWrites, 1);
    // Repeated 60Hz ticks during padded tail must NOT re-seek vidA
    ab.syncAToB(false);
    ab.syncAToB(false);
    assert.equal(seekWrites, 1, "expected zero seek thrashing while parked in padded tail");
    // When vidB loops back to 0, vidA resumes playback
    ab.vidB.currentTime = 0.0;
    ab.syncAToB(false);
    assert.equal(ab.vidA.paused, false);
    assert.equal(curA, 0.0);

    // Codec error shows actionable hint; play().catch resets playBtn text
    ab.vidA.dispatch("error");
    assert.equal(ab.errorHint.style.display, "");
    assert.match(ab.errorHint.textContent, /Unsupported codec/);
    ab.vidB.paused = true;
    ab.vidB.play = () => Promise.reject(new Error("NotSupportedError"));
    ab.togglePlay();
    await new Promise((r) => setTimeout(r, 0));
    assert.equal(ab.playBtn.textContent, "▶");
}

// #12: #5a LoadVideoFast visual trim bar (frame readout, step, [In]/[Out] undo-safe widget writes)
{
    const NT = makeNodeType("LoadVideoFast");
    await previewExt.beforeRegisterNodeDef(NT, { name: "LoadVideoFast" });
    const node = new NT();
    const rateW = makeBaseWidget("force_rate", "number", 24, { min: 0, max: 240 });
    const capW = makeBaseWidget("frame_load_cap", "number", 0, { min: 0, max: 100000 });
    const skipW = makeBaseWidget("skip_first_frames", "number", 0, { min: 0, max: 100000 });
    node.widgets.push(rateW, capW, skipW);

    const prevEl = makeFakeElement("div");
    const vid = makeFakeElement("video");
    vid.duration = 311 / 24;
    vid.currentTime = 142 / 24;
    prevEl.appendChild(vid);
    const pw = node.addDOMWidget("video-preview", "preview", prevEl);
    node.onNodeCreated();
    await Promise.resolve();
    node.onExecuted({
        minimax_video_meta: [{ fps: 24, orig_frames: 311, source_frames: 311, skip_first_frames: 0, frame_load_cap: 0 }],
    });

    const bar = prevEl.querySelector(".mm-trim-bar");
    assert.ok(bar && bar._mmApi, "expected trim bar attached to LoadVideoFast preview");
    assert.match(bar.title, /VFR/);
    assert.equal(bar._mmApi.readout.textContent, "f142 / 311");

    // Step +1 frame -> f143
    bar._mmApi.nextBtn.dispatch("click");
    assert.equal(bar._mmApi.readout.textContent, "f143 / 311");

    // Click [In] -> sets skip_first_frames=143 with undo hooks
    bar._mmApi.inBtn.dispatch("click");
    assert.equal(skipW.value, 143);
    assert.equal(node.graph.beforeCalls, 1);
    assert.equal(node.graph.afterCalls, 1);

    // Seek to f200 and click [Out] -> frame_load_cap = 200 - 143 + 1 = 58
    vid.currentTime = 200 / 24;
    vid.dispatch("seeked");
    assert.equal(bar._mmApi.readout.textContent, "f200 / 311");
    bar._mmApi.outBtn.dispatch("click");
    assert.equal(capW.value, 58);
    assert.equal(node.graph.beforeCalls, 2);

    // [UI] Trim bar sits at top:6px (clears native controls) and stops pointerdown/mousedown propagation
    assert.match(bar.style.cssText, /top:6px/);
    let propStopped = 0;
    bar.dispatch("pointerdown", { stopPropagation() { propStopped++; } });
    bar.dispatch("mousedown", { stopPropagation() { propStopped++; } });
    assert.equal(propStopped, 2);

    // [Out] when curFrame < skip_first_frames clamps skip down to cur and sets frame_load_cap = 1
    vid.currentTime = 40 / 24;
    vid.dispatch("seeked");
    bar._mmApi.outBtn.dispatch("click");
    assert.equal(skipW.value, 40);
    assert.equal(capW.value, 1);

    // resolveFps prefers live force_rate > 0 over stale _minimaxVideoMeta.fps, and falls back when force_rate == 0
    rateW.value = 12;
    vid.currentTime = 2.0; // 24 frames at 12fps (not 48 at stale 24fps)
    vid.dispatch("seeked");
    assert.equal(bar._mmApi.readout.textContent, "f24 / 311");
    rateW.value = 0; // falls back to _minimaxVideoMeta.fps (24)
    vid.dispatch("seeked");
    assert.equal(bar._mmApi.readout.textContent, "f48 / 311");

    // Regression: unchanged readout textContent must NOT be rewritten (avoids MutationObserver childList spin loop)
    // and mutations targeting inside .mm-trim-bar are ignored.
    const obsPre = observers[observers.length - 1];
    let textWrites = 0;
    let storedText = bar._mmApi.readout.textContent;
    Object.defineProperty(bar._mmApi.readout, "textContent", {
        configurable: true,
        get() { return storedText; },
        set(v) { textWrites += 1; storedText = String(v); },
    });
    obsPre.cb();
    obsPre.cb([{ target: bar._mmApi.readout }]);
    obsPre.cb([{ target: bar }]);
    assert.equal(textWrites, 0, "expected zero redundant textContent writes on unchanged frame");
    vid.currentTime = 2.5;
    vid.dispatch("seeked");
    assert.equal(textWrites, 1, "expected exactly one textContent write when frame actually changed");

    // Trim bar must opt into pointer-events:auto (ComfyUI preview wrapper can disable pointer-events)
    // and stop pointer/click/dblclick/touch propagation so clicks don't fall through to <video>.
    assert.match(bar.style.cssText, /pointer-events:\s*auto/);
    assert.match(bar._mmApi.prevBtn.style.cssText, /pointer-events:\s*auto/);
    assert.match(bar._mmApi.inBtn.style.cssText, /pointer-events:\s*auto/);
    for (const ev of ["pointerdown", "pointerup", "mousedown", "mouseup", "click", "dblclick", "touchstart"]) {
        let stopped = false;
        bar.dispatch(ev, { stopPropagation: () => { stopped = true; } });
        assert.equal(stopped, true, `expected .mm-trim-bar to stopPropagation on ${ev}`);
    }

    // Swapping <video> inside prevEl rebuilds trim bar bound to the new <video> (no detached video ref)
    const obs = observers[observers.length - 1];
    vid.remove();
    const vid2 = makeFakeElement("video");
    vid2.duration = 10.0;
    vid2.currentTime = 1.0; // f24 at 24fps
    prevEl.appendChild(vid2);
    obs.cb();
    const bar2 = prevEl.querySelector(".mm-trim-bar");
    assert.ok(bar2 && bar2 !== bar, "expected trim bar rebuilt for swapped <video>");
    assert.equal(bar2._mmVideo, vid2);
    assert.equal(bar2._mmApi.readout.textContent, "f24 / 311");
    bar2._mmApi.nextBtn.dispatch("click");
    assert.ok(Math.abs(vid2.currentTime - 25 / 24) < 1e-6, "expected step button to drive new <video>");

    // Removing widget cleans up trim bar
    pw.onRemove();
    assert.equal(prevEl.querySelector(".mm-trim-bar"), null);
}

// #13: #7a profiler_ui.js Easy-Use timing badges, subgraph totals, and 1-line stage breakdown
{
    state.toasts.length = 0;
    const settingListeners = {};
    globalThis.__MINIMAX_TEST_APP__.ui = {
        settings: {
            addEventListener: (ev, cb) => { settingListeners[ev] = cb; },
        },
    };
    await loadExt("profiler_ui.js");
    const profExt = registered["shini_nodes.profiler_ui"];
    assert.ok(profExt, "profiler_ui registered");

    const MaskNT = makeNodeType("MaskPrepFast");
    const SampNT = makeNodeType("SamplerCustomAdvanced");
    const SubNT = makeNodeType("0da2565e-b5ba-49b2-a3ef-53ff9b7ac5e2");
    const InnerNT = makeNodeType("H3SLAAttention");
    await profExt.beforeRegisterNodeDef(MaskNT, { name: "MaskPrepFast" });
    await profExt.beforeRegisterNodeDef(SampNT, { name: "SamplerCustomAdvanced" });
    await profExt.beforeRegisterNodeDef(SubNT, { name: "0da2565e-b5ba-49b2-a3ef-53ff9b7ac5e2" });
    await profExt.beforeRegisterNodeDef(InnerNT, { name: "H3SLAAttention" });

    const maskNode = new MaskNT(); maskNode.id = 10;
    const sampNode = new SampNT(); sampNode.id = 125;
    const innerNode = new InnerNT(); innerNode.id = 9769;
    const sg = { _nodes: [innerNode], subgraphs: new Map() };
    const subNode = new SubNT(); subNode.id = 166; subNode.subgraph = sg;

    state.graph = { _nodes: [maskNode, sampNode, subNode], subgraphs: new Map([["sg", sg]]) };

    let fakeNow = 1000;
    const origPerf = globalThis.performance;
    globalThis.performance = { now: () => fakeNow };
    try {
        profExt.setup();
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("execution_start", {});
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", "10");
        fakeNow += 1250; // 1.25s Mask
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", "166:9769");
        fakeNow += 500; // 0.50s inside subgraph
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", "125");
        fakeNow += 65200; // 65.2s Sample (1m 5.2s)
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", null);

        assert.ok(Math.abs(maskNode._shiniExecDuration - 1.25) < 1e-6);
        assert.ok(Math.abs(innerNode._shiniExecDuration - 0.5) < 1e-6);
        assert.ok(Math.abs(subNode._shiniExecDuration - 0.5) < 1e-6);
        assert.ok(Math.abs(sampNode._shiniExecDuration - 65.2) < 1e-6);

        // Easy-Use badge drawn above top-left title bar (x=0, y=-30-20=-50)
        const ctx = makeMockCtx();
        sampNode.onDrawForeground(ctx);
        const box = ctx.ops.find((o) => o.op === "roundRect" || o.op === "rect");
        const txt = ctx.ops.find((o) => o.op === "fillText");
        assert.equal(box.x, 0);
        assert.equal(box.y, -50);
        assert.equal(txt.text, "1m 5.2s");

        // 1-line stage breakdown toast emitted
        assert.equal(state.toasts.length, 1);
        assert.match(state.toasts[0].detail, /Mask 1\.25s/);
        assert.match(state.toasts[0].detail, /Sample 1m 5\.2s/);
        assert.match(state.toasts[0].detail, /Total 1m 7\.0s/);

        // Low zoom hides badge
        state.canvas.ds.scale = 0.25;
        const ctxZoom = makeMockCtx();
        sampNode.onDrawForeground(ctxZoom);
        assert.equal(ctxZoom.ops.length, 0);
        state.canvas.ds.scale = 1;

        // Disabling setting hides badge
        settingListeners["shini_nodes.show_node_timings.change"]({ detail: { value: false } });
        const ctxOff = makeMockCtx();
        sampNode.onDrawForeground(ctxOff);
        assert.equal(ctxOff.ops.length, 0);

        // Re-enable for regression checks
        settingListeners["shini_nodes.show_node_timings.change"]({ detail: { value: true } });

        // Regression #13b: object executing payload { node: null, prompt_id } MUST trigger finishRun,
        // and executed/executing with display_node works cleanly
        state.toasts.length = 0;
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("execution_start", {});
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", { display_node: "166:9769", node: "9769", prompt_id: "p1" });
        fakeNow += 400;
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executed", { display_node: "166:9769", node: "9769" });
        fakeNow += 100;
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", { node: null, prompt_id: "p1" });
        assert.ok(Math.abs(innerNode._shiniExecDuration - 0.4) < 1e-6);
        assert.equal(state.toasts.length, 1, "expected finishRun toast on { node: null, prompt_id }");

        // Regression #13c: 100%-cached run emits NO toast spam and leaves no _shiniExecCached state
        state.toasts.length = 0;
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("execution_start", {});
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("execution_cached", { nodes: ["10", "125"] });
        fakeNow += 50;
        globalThis.__MINIMAX_TEST_API__.dispatchEvent("executing", { node: null, prompt_id: "p2" });
        assert.equal(state.toasts.length, 0, "expected 100%-cached run to suppress run-timings toast");
        assert.equal(maskNode._shiniExecCached, undefined);

        // Regression #13d: prototype chain wrapping draws timing badge ONCE (re-entrancy guard)
        function BaseNode() { this.id = 900; this._shiniExecDuration = 2.5; }
        BaseNode.prototype.onDrawForeground = function () {};
        function SubNode() { BaseNode.call(this); }
        SubNode.prototype = Object.create(BaseNode.prototype);
        SubNode.prototype.constructor = SubNode;
        SubNode.prototype.onDrawForeground = function (ctx, ...rest) {
            return BaseNode.prototype.onDrawForeground.apply(this, [ctx, ...rest]);
        };
        await profExt.beforeRegisterNodeDef(BaseNode, { name: "BaseNode" });
        await profExt.beforeRegisterNodeDef(SubNode, { name: "SubNode" });
        const subInst = new SubNode();
        const ctxChain = makeMockCtx();
        subInst.onDrawForeground(ctxChain);
        const textOps = ctxChain.ops.filter((o) => o.op === "fillText");
        assert.equal(textOps.length, 1, "expected timing badge drawn exactly once on prototype chain");

        // Regression #13e: titleless node (LiteGraph.NO_TITLE) positions badge at y = -badgeH - 4 (-24)
        globalThis.LiteGraph.NO_TITLE = 2;
        subInst.title_mode = globalThis.LiteGraph.NO_TITLE;
        const ctxNoTitle = makeMockCtx();
        subInst.onDrawForeground(ctxNoTitle);
        const boxNoTitle = ctxNoTitle.ops.find((o) => o.op === "roundRect" || o.op === "rect");
        assert.equal(boxNoTitle.y, -24, "expected titleless badge at y = -badgeH - 4");
    } finally {
        globalThis.performance = origPerf;
    }
}

console.log("test_frontend_js.mjs: ALL PASSED");
