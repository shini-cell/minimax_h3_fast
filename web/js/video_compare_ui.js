import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const COMPARE_WIDGET_NAME = "minimax_ab_compare";
const DEFAULT_VIDEO_VOLUME = 0.15;
const DIFF_GAINS = [1, 4, 8, 16];

function buildViewUrl(saved) {
    if (!saved || !saved.filename) return "";
    const params = new URLSearchParams({
        filename: String(saved.filename),
        type: String(saved.type || "temp"),
        subfolder: String(saved.subfolder || ""),
    });
    const path = `/view?${params.toString()}`;
    return typeof api.apiURL === "function" ? api.apiURL(path) : path;
}

function clamp(v, lo, hi) {
    return Math.min(hi, Math.max(lo, v));
}

function createCompareWidget(node) {
    const root = document.createElement("div");
    root.className = "mm-ab-compare";
    root.tabIndex = 0;
    root.style.cssText =
        "display:flex;flex-direction:column;width:100%;height:100%;min-height:180px;" +
        "background:#14161a;border:1px solid #303540;border-radius:6px;overflow:hidden;" +
        "font-family:system-ui,-apple-system,'Segoe UI',sans-serif;color:#e5e7eb;" +
        "box-sizing:border-box;user-select:none;outline:none;";

    // Viewport
    const stage = document.createElement("div");
    stage.className = "mm-ab__stage";
    stage.style.cssText =
        "position:relative;flex:1 1 0%;min-height:120px;background:#0d0f12;" +
        "overflow:hidden;display:flex;align-items:center;justify-content:center;cursor:ew-resize;";

    const vidB = document.createElement("video");
    vidB.className = "mm-ab__vid mm-ab__vid--b";
    vidB.playsInline = true;
    vidB.loop = true;
    vidB.preload = "auto";
    vidB.volume = DEFAULT_VIDEO_VOLUME;
    vidB.dataset.minimaxVolumeInit = "1";
    vidB.style.cssText =
        "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none;";

    const vidA = document.createElement("video");
    vidA.className = "mm-ab__vid mm-ab__vid--a";
    vidA.playsInline = true;
    vidA.loop = false;
    vidA.muted = true;
    vidA.preload = "auto";
    vidA.dataset.minimaxVolumeInit = "1";
    vidA.style.cssText =
        "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none;";

    const diffCanvas = document.createElement("canvas");
    diffCanvas.className = "mm-ab__diff";
    diffCanvas.style.cssText =
        "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none;pointer-events:none;";

    const divider = document.createElement("div");
    divider.className = "mm-ab__divider";
    divider.style.cssText =
        "position:absolute;top:0;bottom:0;left:50%;width:2px;background:#f4f5f7;" +
        "box-shadow:0 0 6px rgba(0,0,0,0.8);pointer-events:none;transform:translateX(-1px);";

    const handle = document.createElement("div");
    handle.className = "mm-ab__handle";
    handle.textContent = "A|B";
    handle.style.cssText =
        "position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);" +
        "padding:2px 6px;border-radius:999px;background:rgba(20,22,26,0.9);" +
        "border:1px solid #93c5fd;color:#f4f5f7;font:600 10px/1.2 monospace;pointer-events:none;";
    divider.appendChild(handle);

    const badgeA = document.createElement("span");
    badgeA.className = "mm-ab__badge mm-ab__badge--a";
    badgeA.textContent = "A · Source";
    badgeA.style.cssText =
        "position:absolute;top:6px;left:6px;padding:2px 6px;border-radius:3px;" +
        "background:rgba(20,22,26,0.78);border:1px solid rgba(255,255,255,0.16);" +
        "color:#cbd5e1;font:600 10px/1.2 monospace;pointer-events:none;";

    const badgeB = document.createElement("span");
    badgeB.className = "mm-ab__badge mm-ab__badge--b";
    badgeB.textContent = "B · Output";
    badgeB.style.cssText =
        "position:absolute;top:6px;right:6px;padding:2px 6px;border-radius:3px;" +
        "background:rgba(20,22,26,0.78);border:1px solid rgba(96,165,250,0.45);" +
        "color:#dbeafe;font:600 10px/1.2 monospace;pointer-events:none;";

    const errorHint = document.createElement("div");
    errorHint.className = "mm-ab__error";
    errorHint.style.cssText =
        "position:absolute;left:8px;right:8px;bottom:8px;padding:6px 8px;border-radius:4px;" +
        "background:rgba(127,29,29,0.92);border:1px solid #f87171;color:#fee2e2;" +
        "font:500 11px/1.35 system-ui,sans-serif;text-align:center;display:none;pointer-events:none;z-index:5;";

    stage.appendChild(vidB);
    stage.appendChild(vidA);
    stage.appendChild(diffCanvas);
    stage.appendChild(divider);
    stage.appendChild(badgeA);
    stage.appendChild(badgeB);
    stage.appendChild(errorHint);

    // Controls bar
    const bar = document.createElement("div");
    bar.className = "mm-ab__bar";
    bar.style.cssText =
        "display:flex;flex-wrap:wrap;flex-shrink:0;align-items:center;gap:4px;padding:5px 7px;" +
        "background:#1e2024;border-top:1px solid #303540;font-size:11px;";

    const btnCss =
        "padding:2px 6px;border-radius:3px;border:1px solid #3a3f4b;background:#262930;" +
        "color:#d1d5db;font:500 10px/1.3 system-ui,sans-serif;cursor:pointer;";

    const makeBtn = (label, title) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = label;
        if (title) b.title = title;
        b.style.cssText = btnCss;
        return b;
    };

    const modeBtns = {};
    for (const [key, label, title] of [
        ["wipe", "Wipe", "Draggable A/B split slider"],
        ["side", "Side", "Synced side-by-side view"],
        ["flick", "Flick", "Hold pointer (or F) to flick between B and A"],
        ["diff", "Diff", "Amplified |A - B| * gain difference view"],
    ]) {
        const b = makeBtn(label, title);
        b.dataset.mode = key;
        modeBtns[key] = b;
        bar.appendChild(b);
    }

    const gainBtn = makeBtn("4x", "Cycle amplified diff gain (1x / 4x / 8x / 16x)");
    gainBtn.className = "mm-ab__gain";
    gainBtn.style.display = "none";
    bar.appendChild(gainBtn);

    const playBtn = makeBtn("▶", "Play / Pause (Space)");
    const prevBtn = makeBtn("←", "Step -1 frame (Left Arrow)");
    const nextBtn = makeBtn("→", "Step +1 frame (Right Arrow)");
    bar.appendChild(playBtn);
    bar.appendChild(prevBtn);
    bar.appendChild(nextBtn);

    const scrubber = document.createElement("input");
    scrubber.type = "range";
    scrubber.min = "0";
    scrubber.max = "100";
    scrubber.step = "1";
    scrubber.value = "0";
    scrubber.style.cssText = "flex:1 1 80px;min-width:60px;height:14px;accent-color:#60a5fa;cursor:pointer;";
    bar.appendChild(scrubber);

    const readout = document.createElement("span");
    readout.className = "mm-ab__readout";
    readout.textContent = "f0 / 0";
    readout.style.cssText =
        "min-width:7ch;text-align:right;font:500 10px/1 monospace;color:#cbd5e1;" +
        "font-variant-numeric:tabular-nums;";
    bar.appendChild(readout);

    root.appendChild(stage);
    root.appendChild(bar);

    const state = {
        mode: "wipe",
        split: 0.5,
        flickShowA: false,
        gainIdx: 1, // 4x
        fps: 24,
        skipFirstFrames: 0,
        totalFrames: 0,
        width: 0,
        height: 0,
        dragging: false,
        destroyed: false,
        rafId: null,
        offA: null,
        offB: null,
        diffImg: null,
    };

    const offsetSec = () => Math.max(0, state.skipFirstFrames) / Math.max(1e-3, state.fps);

    const syncAToB = (force = false) => {
        const target = Math.max(0, (Number(vidB.currentTime) || 0) + offsetSec());
        const durA = Number(vidA.duration);
        const hasDurA = Number.isFinite(durA) && durA > 0;
        const maxT = hasDurA ? Math.max(0, durA - 1e-3) : target;
        const pastEnd = hasDurA && target >= durA;
        const clamped = pastEnd ? maxT : (hasDurA ? Math.min(maxT, target) : target);
        if (pastEnd) {
            if (!vidA.paused) vidA.pause?.();
            if (force || Math.abs((Number(vidA.currentTime) || 0) - clamped) > 0.04) {
                try {
                    vidA.currentTime = clamped;
                } catch {
                    // ignore seek before metadata
                }
            }
            return;
        }
        if (force || Math.abs((Number(vidA.currentTime) || 0) - clamped) > 0.04) {
            try {
                vidA.currentTime = clamped;
            } catch {
                // ignore seek before metadata
            }
        }
        if (!vidB.paused && vidA.paused) {
            vidA.play?.().catch?.(() => {});
        }
    };

    const currentFrame = () => Math.max(0, Math.round((Number(vidB.currentTime) || 0) * state.fps));

    const effectiveTotalFrames = () => {
        if (state.totalFrames > 0) return state.totalFrames;
        const d = Number(vidB.duration);
        if (Number.isFinite(d) && d > 0) return Math.max(1, Math.round(d * state.fps));
        return 0;
    };

    const updateReadout = () => {
        const f = currentFrame();
        const tot = effectiveTotalFrames();
        readout.textContent = tot > 0 ? `f${f} / ${tot}` : `f${f}`;
        if (tot > 0) {
            scrubber.max = String(Math.max(0, tot - 1));
            scrubber.value = String(clamp(f, 0, tot - 1));
        }
    };

    const renderDiffFrame = () => {
        if (state.mode !== "diff") return;
        const w0 = state.width || vidB.videoWidth || 320;
        const h0 = state.height || vidB.videoHeight || 240;
        if (w0 <= 0 || h0 <= 0) return;
        const s = Math.min(1, 640 / Math.max(w0, h0));
        const cw = Math.max(2, Math.round(w0 * s));
        const ch = Math.max(2, Math.round(h0 * s));
        if (!state.offA) state.offA = document.createElement("canvas");
        if (!state.offB) state.offB = document.createElement("canvas");
        if (diffCanvas.width !== cw || diffCanvas.height !== ch) {
            diffCanvas.width = cw;
            diffCanvas.height = ch;
            state.offA.width = cw;
            state.offA.height = ch;
            state.offB.width = cw;
            state.offB.height = ch;
            state.diffImg = null;
        }
        const ctxA = state.offA.getContext?.("2d", { willReadFrequently: true });
        const ctxB = state.offB.getContext?.("2d", { willReadFrequently: true });
        const ctxOut = diffCanvas.getContext?.("2d");
        if (!ctxA || !ctxB || !ctxOut) return;
        try {
            ctxA.drawImage(vidA, 0, 0, cw, ch);
            ctxB.drawImage(vidB, 0, 0, cw, ch);
            const imgA = ctxA.getImageData(0, 0, cw, ch).data;
            const imgB = ctxB.getImageData(0, 0, cw, ch).data;
            if (!state.diffImg || state.diffImg.width !== cw || state.diffImg.height !== ch) {
                state.diffImg = ctxOut.createImageData(cw, ch);
            }
            const outImg = state.diffImg;
            const dst = outImg.data;
            const gain = DIFF_GAINS[state.gainIdx] || 4;
            for (let i = 0; i < dst.length; i += 4) {
                dst[i] = Math.min(255, Math.abs(imgA[i] - imgB[i]) * gain);
                dst[i + 1] = Math.min(255, Math.abs(imgA[i + 1] - imgB[i + 1]) * gain);
                dst[i + 2] = Math.min(255, Math.abs(imgA[i + 2] - imgB[i + 2]) * gain);
                dst[i + 3] = 255;
            }
            ctxOut.putImageData(outImg, 0, 0);
        } catch {
            // ignore before video frame ready
        }
    };

    const stopLoop = () => {
        if (state.rafId != null) {
            cancelAnimationFrame(state.rafId);
            state.rafId = null;
        }
    };

    const tickLoop = () => {
        if (vidB.paused && state.mode !== "diff") {
            state.rafId = null;
            return;
        }
        if (!vidB.paused) {
            syncAToB(false);
            updateReadout();
        }
        if (state.mode === "diff") {
            renderDiffFrame();
        }
        if (!vidB.paused) {
            state.rafId = requestAnimationFrame(tickLoop);
        } else {
            state.rafId = null;
        }
    };

    const applyLayout = () => {
        const pct = Math.round(state.split * 1000) / 10;
        for (const [k, b] of Object.entries(modeBtns)) {
            const active = k === state.mode;
            b.style.background = active ? "#2563eb" : "#262930";
            b.style.borderColor = active ? "#60a5fa" : "#3a3f4b";
            b.style.color = active ? "#ffffff" : "#d1d5db";
        }
        gainBtn.style.display = state.mode === "diff" ? "" : "none";
        gainBtn.textContent = `${DIFF_GAINS[state.gainIdx]}x`;

        if (state.mode === "wipe") {
            stage.style.cursor = "ew-resize";
            vidA.style.display = "";
            vidB.style.display = "";
            vidA.style.visibility = "";
            vidB.style.visibility = "";
            vidA.style.opacity = "";
            vidB.style.opacity = "";
            vidA.style.position = "absolute";
            vidB.style.position = "absolute";
            vidA.style.width = "100%";
            vidB.style.width = "100%";
            vidA.style.left = "0";
            vidB.style.left = "0";
            vidA.style.clipPath = `inset(0 ${(100 - pct).toFixed(1)}% 0 0)`;
            vidB.style.clipPath = "";
            diffCanvas.style.display = "none";
            divider.style.display = "";
            divider.style.left = `${pct}%`;
            badgeA.style.display = "";
            badgeB.style.display = "";
            badgeA.textContent = "A · Source";
            badgeB.textContent = "B · Output";
        } else if (state.mode === "side") {
            stage.style.cursor = "default";
            vidA.style.display = "";
            vidB.style.display = "";
            vidA.style.visibility = "";
            vidB.style.visibility = "";
            vidA.style.opacity = "";
            vidB.style.opacity = "";
            vidA.style.position = "absolute";
            vidB.style.position = "absolute";
            vidA.style.width = "50%";
            vidB.style.width = "50%";
            vidA.style.left = "0";
            vidB.style.left = "50%";
            vidA.style.clipPath = "";
            vidB.style.clipPath = "";
            diffCanvas.style.display = "none";
            divider.style.display = "";
            divider.style.left = "50%";
            badgeA.style.display = "";
            badgeB.style.display = "";
            badgeA.textContent = "A · Source";
            badgeB.textContent = "B · Output";
        } else if (state.mode === "flick") {
            stage.style.cursor = "pointer";
            vidA.style.visibility = "";
            vidB.style.visibility = "";
            vidA.style.opacity = "";
            vidB.style.opacity = "";
            vidA.style.position = "absolute";
            vidB.style.position = "absolute";
            vidA.style.width = "100%";
            vidB.style.width = "100%";
            vidA.style.left = "0";
            vidB.style.left = "0";
            vidA.style.clipPath = "";
            vidB.style.clipPath = "";
            vidA.style.display = state.flickShowA ? "" : "none";
            vidB.style.display = state.flickShowA ? "none" : "";
            diffCanvas.style.display = "none";
            divider.style.display = "none";
            badgeA.style.display = state.flickShowA ? "" : "none";
            badgeB.style.display = state.flickShowA ? "none" : "";
            badgeA.textContent = "A · Source (hold)";
            badgeB.textContent = "B · Output (hold for A)";
        } else if (state.mode === "diff") {
            stage.style.cursor = "default";
            // Keep display active so Chromium does not suspend video frame decoding while rendering diffCanvas.
            vidA.style.display = "";
            vidB.style.display = "";
            vidA.style.visibility = "hidden";
            vidB.style.visibility = "hidden";
            vidA.style.opacity = "0";
            vidB.style.opacity = "0";
            vidA.style.pointerEvents = "none";
            vidB.style.pointerEvents = "none";
            diffCanvas.style.display = "";
            divider.style.display = "none";
            badgeA.style.display = "";
            badgeB.style.display = "none";
            badgeA.textContent = `Diff |A - B| ×${DIFF_GAINS[state.gainIdx]}`;
            renderDiffFrame();
        }
    };

    const setMode = (m) => {
        state.mode = m;
        state.flickShowA = false;
        applyLayout();
    };

    const togglePlay = () => {
        if (vidB.paused) {
            playBtn.textContent = "⏸";
            syncAToB(true);
            const pB = vidB.play?.();
            if (pB && typeof pB.catch === "function") {
                pB.catch(() => {
                    vidB.pause?.();
                    vidA.pause?.();
                    playBtn.textContent = "▶";
                    stopLoop();
                });
            }
            const target = Math.max(0, (Number(vidB.currentTime) || 0) + offsetSec());
            const durA = Number(vidA.duration);
            const pastEnd = Number.isFinite(durA) && durA > 0 && target >= durA;
            if (!pastEnd) {
                const pA = vidA.play?.();
                if (pA && typeof pA.catch === "function") {
                    pA.catch(() => {
                        if (vidB.paused) playBtn.textContent = "▶";
                    });
                }
            }
            stopLoop();
            state.rafId = requestAnimationFrame(tickLoop);
        } else {
            vidB.pause?.();
            vidA.pause?.();
            playBtn.textContent = "▶";
            stopLoop();
            syncAToB(true);
            updateReadout();
            if (state.mode === "diff") renderDiffFrame();
        }
    };

    const seekToFrame = (frameIdx) => {
        vidB.pause?.();
        vidA.pause?.();
        playBtn.textContent = "▶";
        stopLoop();
        const tot = effectiveTotalFrames();
        const clampedF = tot > 0 ? clamp(Math.round(frameIdx), 0, tot - 1) : Math.max(0, Math.round(frameIdx));
        const tB = clampedF / Math.max(1e-3, state.fps);
        try {
            vidB.currentTime = tB;
        } catch {
            // ignore before metadata
        }
        syncAToB(true);
        updateReadout();
        if (state.mode === "diff") renderDiffFrame();
    };

    const stepFrame = (delta) => {
        seekToFrame(currentFrame() + delta);
    };

    const updateSplitFromClientX = (clientX) => {
        const rect = stage.getBoundingClientRect?.();
        if (!rect || rect.width <= 0) return;
        state.split = clamp((clientX - rect.left) / rect.width, 0, 1);
        applyLayout();
    };

    for (const [k, b] of Object.entries(modeBtns)) {
        b.addEventListener?.("click", () => setMode(k));
    }
    gainBtn.addEventListener?.("click", () => {
        state.gainIdx = (state.gainIdx + 1) % DIFF_GAINS.length;
        applyLayout();
    });
    playBtn.addEventListener?.("click", () => togglePlay());
    prevBtn.addEventListener?.("click", () => stepFrame(-1));
    nextBtn.addEventListener?.("click", () => stepFrame(1));
    scrubber.addEventListener?.("input", () => seekToFrame(Number(scrubber.value) || 0));

    stage.addEventListener?.("pointerdown", (e) => {
        root.focus?.();
        if (state.mode === "wipe") {
            state.dragging = true;
            stage.setPointerCapture?.(e.pointerId);
            updateSplitFromClientX(e.clientX);
        } else if (state.mode === "flick") {
            state.flickShowA = true;
            applyLayout();
        }
    });
    stage.addEventListener?.("pointermove", (e) => {
        if (state.mode === "wipe" && state.dragging) {
            updateSplitFromClientX(e.clientX);
        }
    });
    const endPointer = () => {
        state.dragging = false;
        if (state.mode === "flick" && state.flickShowA) {
            state.flickShowA = false;
            applyLayout();
        }
    };
    stage.addEventListener?.("pointerup", endPointer);
    stage.addEventListener?.("pointercancel", endPointer);

    root.addEventListener?.("keydown", (e) => {
        if (e.key === " " || e.code === "Space") {
            e.preventDefault?.();
            togglePlay();
        } else if (e.key === "ArrowLeft") {
            e.preventDefault?.();
            stepFrame(-1);
        } else if (e.key === "ArrowRight") {
            e.preventDefault?.();
            stepFrame(1);
        } else if ((e.key === "f" || e.key === "F") && state.mode === "flick") {
            state.flickShowA = true;
            applyLayout();
        }
    });
    root.addEventListener?.("keyup", (e) => {
        if ((e.key === "f" || e.key === "F") && state.mode === "flick") {
            state.flickShowA = false;
            applyLayout();
        }
    });

    const showCodecError = (which) => {
        if (state.destroyed) return;
        const vid = which === "A" ? vidA : vidB;
        if (!vid.src && !vid.getAttribute?.("src")) return;
        errorHint.textContent = `${which}: Unsupported codec — set save_output=True or h264-8bit`;
        errorHint.style.display = "";
    };

    vidA.addEventListener?.("loadedmetadata", () => {
        syncAToB(true);
        if (state.mode === "diff") renderDiffFrame();
    });
    vidA.addEventListener?.("loadeddata", () => {
        if (state.mode === "diff") renderDiffFrame();
    });
    vidA.addEventListener?.("seeked", () => {
        if (state.mode === "diff") renderDiffFrame();
    });
    vidA.addEventListener?.("error", () => showCodecError("A"));

    vidB.addEventListener?.("loadedmetadata", () => {
        syncAToB(true);
        updateReadout();
        if (state.mode === "diff") renderDiffFrame();
    });
    vidB.addEventListener?.("loadeddata", () => {
        updateReadout();
        if (state.mode === "diff") renderDiffFrame();
    });
    vidB.addEventListener?.("timeupdate", () => {
        updateReadout();
    });
    vidB.addEventListener?.("seeked", () => {
        syncAToB(true);
        updateReadout();
        if (state.mode === "diff") renderDiffFrame();
    });
    vidB.addEventListener?.("error", () => showCodecError("B"));

    let widget = null;
    const syncWidgetHeight = () => {
        if (!widget || widget.hidden || root.hidden) return;
        const nodeH = Number(node?.size?.[1]) || 0;
        const topY = Number.isFinite(widget.last_y)
            ? widget.last_y
            : (Number.isFinite(widget.y) ? widget.y : 0);
        if (nodeH <= 0 || topY <= 0) return;
        const avail = Math.max(180, Math.round(nodeH - topY - 16));
        root.style.height = `${avail}px`;
    };

    const loadPayload = (payload) => {
        state.destroyed = false;
        stopLoop();
        vidB.pause?.();
        vidA.pause?.();
        playBtn.textContent = "▶";
        errorHint.style.display = "none";
        errorHint.textContent = "";

        state.fps = Math.max(1e-3, Number(payload.fps) || 24);
        state.skipFirstFrames = Math.max(0, Math.round(Number(payload.skip_first_frames) || 0));
        state.totalFrames = Math.max(0, Math.round(Number(payload.output_frames) || 0));
        state.width = Math.max(0, Math.round(Number(payload.width) || 0));
        state.height = Math.max(0, Math.round(Number(payload.height) || 0));

        vidA.src = buildViewUrl(payload.source);
        vidB.src = buildViewUrl(payload.output);
        vidA.load?.();
        vidB.load?.();
        try {
            vidB.currentTime = 0;
        } catch {
            // ignore
        }
        syncAToB(true);
        applyLayout();
        updateReadout();
        syncWidgetHeight();
        if (typeof globalThis.requestAnimationFrame === "function") {
            globalThis.requestAnimationFrame(syncWidgetHeight);
        }
    };

    const destroy = () => {
        state.destroyed = true;
        stopLoop();
        vidA.pause?.();
        vidB.pause?.();
        vidA.removeAttribute?.("src");
        vidB.removeAttribute?.("src");
        vidA.load?.();
        vidB.load?.();
        diffCanvas.width = 0;
        diffCanvas.height = 0;
        if (state.offA) {
            state.offA.width = 0;
            state.offA.height = 0;
            state.offA = null;
        }
        if (state.offB) {
            state.offB.width = 0;
            state.offB.height = 0;
            state.offB = null;
        }
        state.diffImg = null;
    };

    applyLayout();

    const apiHandle = {
        root,
        stage,
        vidA,
        vidB,
        diffCanvas,
        divider,
        readout,
        scrubber,
        playBtn,
        errorHint,
        state,
        loadPayload,
        setMode,
        stepFrame,
        seekToFrame,
        togglePlay,
        syncAToB,
        renderDiffFrame,
        updateSplitFromClientX,
        destroy,
    };

    widget = node.addDOMWidget(COMPARE_WIDGET_NAME, "preview", root, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 220,
        afterResize: syncWidgetHeight,
    });
    widget.serialize = false;
    widget._abCompare = apiHandle;
    syncWidgetHeight();
    const origOnRemove = widget.onRemove;
    widget.onRemove = function (...args) {
        destroy();
        return origOnRemove?.apply(this, args);
    };
    return widget;
}

function removeCompareWidget(node) {
    if (!Array.isArray(node.widgets)) return;
    const idx = node.widgets.findIndex((w) => w?.name === COMPARE_WIDGET_NAME);
    if (idx !== -1) {
        const [w] = node.widgets.splice(idx, 1);
        w.onRemove?.();
        w.element?.remove?.();
    }
}

app.registerExtension({
    name: "shini_nodes.video_compare_ui",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "VideoCompareFilesFast") return;

        const origExecuted = nodeType.prototype.onExecuted;
        nodeType.prototype.onExecuted = function (output, ...rest) {
            const payload = output?.minimax_compare?.[0];
            if (payload && typeof payload === "object" && payload.source && payload.output) {
                // Remove any legacy single-video preview widget when entering zero-encode A/B mode
                if (Array.isArray(this.widgets)) {
                    for (let i = this.widgets.length - 1; i >= 0; i--) {
                        const w = this.widgets[i];
                        if (w && w.name !== COMPARE_WIDGET_NAME && (w.name === "videopreview" || w.type === "preview")) {
                            w.onRemove?.();
                            w.element?.remove?.();
                            this.widgets.splice(i, 1);
                        }
                    }
                }
                let widget = this.widgets?.find((w) => w?.name === COMPARE_WIDGET_NAME);
                if (!widget) {
                    widget = createCompareWidget(this);
                }
                widget._abCompare.loadPayload(payload);
                const res = origExecuted?.apply(this, [output, ...rest]);
                this.setDirtyCanvas?.(true, true);
                return res;
            }
            // Normal save_output=True path: remove A/B widget so standard PreviewVideo displays cleanly
            removeCompareWidget(this);
            return origExecuted?.apply(this, [output, ...rest]);
        };

        const origRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function (...args) {
            removeCompareWidget(this);
            return origRemoved?.apply(this, args);
        };
    },
});
