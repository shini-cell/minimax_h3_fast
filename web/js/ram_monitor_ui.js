import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const RAM_SETTING_ID = "shini_nodes.show_true_ram";
const GPU_SETTING_ID = "shini_nodes.show_gpu_stats";
const STYLE_ID = "minimax-ram-monitor-css";
const POLL_MS = 2000;
const GIB = 1024 * 1024 * 1024;

function ensureStylesheet() {
    if (document.getElementById?.(STYLE_ID)) return;
    const head = document.head;
    if (!head || typeof head.appendChild !== "function") return;
    const link = document.createElement("link");
    link.id = STYLE_ID;
    link.rel = "stylesheet";
    link.href = new URL("./ram_monitor_ui.css", import.meta.url).href;
    head.appendChild(link);
}

function fmtGiB(bytes) {
    const g = (Number(bytes) || 0) / GIB;
    return g >= 100 ? `${g.toFixed(0)}` : `${g.toFixed(1)}`;
}

function levelForPct(pct) {
    if (pct >= 90) return "crit";
    if (pct >= 75) return "warn";
    return "ok";
}

function levelForTemp(tempC) {
    if (tempC >= 83) return "crit";
    if (tempC >= 72) return "warn";
    return "ok";
}

function supportsCache(data) {
    if (!data) return false;
    const src = data.source;
    if (src === "cgroup_v2" || src === "cgroup_v1" || src === "proc_meminfo") return true;
    return (Number(data.cache_bytes) || 0) > 0;
}

function buildTooltip(data, showRam, showGpu) {
    const lines = [];
    if (showRam && data && data.source !== "unavailable") {
        const real = data.real_bytes || 0;
        const lim = data.limit_bytes || 0;
        const cache = data.cache_bytes || 0;
        const pct = lim > 0 ? ` (${Math.round((real / lim) * 100)}%)` : "";
        lines.push(`Real RAM: ${fmtGiB(real)} / ${fmtGiB(lim)} GiB${pct}`);
        if (supportsCache(data)) {
            lines.push(`Page cache (reclaimable): ${fmtGiB(cache)} GiB`);
        }
        const b = data.breakdown;
        if (b) {
            if ("anon_bytes" in b) {
                lines.push(
                    `Breakdown: anon ${fmtGiB(b.anon_bytes)}, shmem ${fmtGiB(b.shmem_bytes)}, kernel ${fmtGiB(b.kernel_bytes)} GiB`
                );
            } else if ("rss_bytes" in b) {
                lines.push(`Breakdown: rss ${fmtGiB(b.rss_bytes)}, shmem ${fmtGiB(b.shmem_bytes)} GiB`);
            }
        }
        const p = data.process;
        if (p) {
            const parts = [];
            if (p.rss_anon_bytes != null) parts.push(`RssAnon ${fmtGiB(p.rss_anon_bytes)}`);
            if (p.vm_rss_bytes != null) parts.push(`RSS ${fmtGiB(p.vm_rss_bytes)}`);
            if (p.vm_hwm_bytes != null) parts.push(`Peak ${fmtGiB(p.vm_hwm_bytes)}`);
            if (parts.length) lines.push(`ComfyUI: ${parts.join(", ")} GiB`);
        }
        if (data.source) lines.push(`Source: ${data.source}`);
    }

    const gpu = showGpu ? data?.gpu : null;
    if (gpu) {
        if (lines.length) lines.push("");
        if (gpu.name) lines.push(`GPU: ${gpu.name}`);
        if (gpu.util_pct != null) lines.push(`Compute: ${gpu.util_pct}%`);
        if (gpu.vram_used_bytes != null && gpu.vram_total_bytes != null) {
            const vpct = gpu.vram_total_bytes > 0 ? ` (${Math.round((gpu.vram_used_bytes / gpu.vram_total_bytes) * 100)}%)` : "";
            const peakStr = gpu.vram_peak_bytes > 0 ? ` | Torch Peak ${fmtGiB(gpu.vram_peak_bytes)} GiB` : "";
            lines.push(`VRAM: ${fmtGiB(gpu.vram_used_bytes)} / ${fmtGiB(gpu.vram_total_bytes)} GiB${vpct}${peakStr}`);
        }
        const therm = [];
        if (gpu.temp_c != null) therm.push(`Temp ${gpu.temp_c}\u00b0C`);
        if (gpu.power_w != null) {
            const pLim = gpu.power_limit_w != null ? ` / ${Math.round(gpu.power_limit_w)}W` : "";
            therm.push(`Power ${Math.round(gpu.power_w)}W${pLim}`);
        }
        if (therm.length) lines.push(therm.join(" | "));
    }
    return lines.join("\n");
}

function appendMeterRow(parent, labelText, kind) {
    const label = document.createElement("span");
    label.className = `mm-ram__label mm-ram__label--${kind}`;
    label.textContent = labelText;

    const track = document.createElement("span");
    track.className = `mm-ram__track mm-ram__track--${kind}`;
    const fill = document.createElement("span");
    fill.className = `mm-ram__fill mm-ram__fill--${kind}`;
    track.appendChild(fill);

    const val = document.createElement("span");
    val.className = `mm-ram__val mm-ram__val--${kind}`;
    val.textContent = "\u2014";

    parent.appendChild(label);
    parent.appendChild(track);
    parent.appendChild(val);
    return { label, track, fill, val };
}

function createWidget() {
    const wrap = document.createElement("div");
    wrap.id = "minimax-true-ram-monitor";
    wrap.className = "mm-ram";
    wrap.setAttribute("role", "group");
    wrap.setAttribute("aria-label", "System RAM and GPU monitor");
    wrap.setAttribute("tabindex", "0");
    wrap.dataset.level = "ok";
    wrap.dataset.vramLevel = "ok";
    wrap.dataset.tempLevel = "ok";

    const ramSection = document.createElement("div");
    ramSection.className = "mm-ram__sec mm-ram__sec--ram";
    const realRow = appendMeterRow(ramSection, "Real RAM", "real");
    const cacheRow = appendMeterRow(ramSection, "Cache", "cache");

    const divider = document.createElement("span");
    divider.className = "mm-ram__divider";

    const gpuSection = document.createElement("div");
    gpuSection.className = "mm-ram__sec mm-ram__sec--gpu";
    const gpuRow = appendMeterRow(gpuSection, "GPU", "gpu");
    const tempVal = document.createElement("span");
    tempVal.className = "mm-ram__pill mm-ram__pill--temp";
    tempVal.textContent = "\u2014";
    gpuSection.appendChild(tempVal);

    const vramRow = appendMeterRow(gpuSection, "VRAM", "vram");
    const powerVal = document.createElement("span");
    powerVal.className = "mm-ram__pill mm-ram__pill--power";
    powerVal.textContent = "\u2014";
    gpuSection.appendChild(powerVal);

    wrap.appendChild(ramSection);
    wrap.appendChild(divider);
    wrap.appendChild(gpuSection);

    return { wrap, ramSection, divider, gpuSection, realRow, cacheRow, gpuRow, vramRow, tempVal, powerVal };
}

function mountWidget(el) {
    const anchor = app.menu?.settingsGroup?.element;
    if (anchor && typeof anchor.before === "function") {
        anchor.before(el);
        return true;
    }
    const rightMenu = document.querySelector?.(".comfyui-menu-right");
    if (rightMenu && typeof rightMenu.prepend === "function") {
        rightMenu.prepend(el);
        return true;
    }
    if (document.body && typeof document.body.appendChild === "function") {
        el.classList?.add("is-fixed");
        document.body.appendChild(el);
        return true;
    }
    return false;
}

app.registerExtension({
    name: "shini_nodes.ram_monitor_ui",
    settings: [
        {
            id: RAM_SETTING_ID,
            name: "Show Real/Cache RAM monitor",
            type: "boolean",
            defaultValue: true,
        },
        {
            id: GPU_SETTING_ID,
            name: "Show GPU / VRAM / Temp / Power monitor",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        ensureStylesheet();
        const ui = createWidget();
        let showRam = app.extensionManager?.setting?.get?.(RAM_SETTING_ID) ?? true;
        let showGpu = app.extensionManager?.setting?.get?.(GPU_SETTING_ID) ?? true;
        let gpuAvailable = false;
        let timer = null;
        let inflight = false;
        let activeController = null;
        let pollGen = 0;
        let lastTooltip = "";

        const anyEnabled = () => Boolean(showRam || showGpu);

        const markStale = () => {
            ui.wrap.dataset.stale = "true";
            ui.wrap.title = lastTooltip
                ? `${lastTooltip}\nStatus: stale (reconnecting...)`
                : "System stats unavailable (reconnecting...)";
        };

        const applyVisible = () => {
            const visible = anyEnabled();
            if (ui.wrap.classList) {
                ui.wrap.classList.toggle("is-hidden", !visible);
            } else {
                ui.wrap.hidden = !visible;
            }
            const ramVis = Boolean(showRam);
            const gpuVis = Boolean(showGpu && gpuAvailable);
            ui.wrap.dataset.noRam = ramVis ? "false" : "true";
            ui.wrap.dataset.noGpu = gpuVis ? "false" : "true";
            ui.ramSection.hidden = !ramVis;
            ui.gpuSection.hidden = !gpuVis;
            ui.divider.hidden = !(ramVis && gpuVis);
        };

        const poll = async () => {
            if (!anyEnabled() || inflight || document.hidden) return;
            inflight = true;
            const myGen = ++pollGen;
            const ctrl = typeof AbortController === "function" ? new AbortController() : null;
            activeController = ctrl;
            const timeoutId = ctrl ? setTimeout(() => ctrl.abort(), 5000) : null;
            const url = showGpu ? "/shini_nodes/ram_stats?gpu=1" : "/shini_nodes/ram_stats";
            try {
                const fetchOpts = ctrl ? { cache: "no-store", signal: ctrl.signal } : { cache: "no-store" };
                const res = await api.fetchApi(url, fetchOpts);
                if (!anyEnabled() || myGen !== pollGen || ctrl?.signal.aborted) return;
                if (!res.ok) {
                    markStale();
                    return;
                }
                const data = await res.json();
                if (!anyEnabled() || myGen !== pollGen || ctrl?.signal.aborted) return;
                if (!data || (data.source === "unavailable" && !data.gpu)) {
                    markStale();
                    return;
                }

                delete ui.wrap.dataset.stale;

                if (showRam && data.source !== "unavailable") {
                    const real = Number(data.real_bytes) || 0;
                    const cache = Number(data.cache_bytes) || 0;
                    const lim = Number(data.limit_bytes) || 0;
                    const realFrac = lim > 0 ? Math.min(1, Math.max(0, real / lim)) : 0;
                    const cacheFrac = lim > 0 ? Math.min(1, Math.max(0, cache / lim)) : 0;

                    ui.wrap.dataset.level = levelForPct(realFrac * 100);
                    ui.realRow.fill.style.transform = `scaleX(${realFrac.toFixed(4)})`;
                    ui.realRow.val.textContent =
                        lim > 0 ? `${fmtGiB(real)}/${fmtGiB(lim)}G` : `${fmtGiB(real)}G`;

                    const hasCache = supportsCache(data);
                    if (hasCache) {
                        delete ui.wrap.dataset.noCache;
                        ui.cacheRow.fill.style.transform = `scaleX(${cacheFrac.toFixed(4)})`;
                        ui.cacheRow.val.textContent = `${fmtGiB(cache)}G`;
                    } else {
                        ui.wrap.dataset.noCache = "true";
                    }
                }

                const gpu = showGpu ? data.gpu : null;
                if (gpu && typeof gpu === "object") {
                    gpuAvailable = true;
                    const util = gpu.util_pct != null ? Math.min(100, Math.max(0, Number(gpu.util_pct))) : null;
                    ui.gpuRow.fill.style.transform = `scaleX(${((util ?? 0) / 100).toFixed(4)})`;
                    ui.gpuRow.val.textContent = util != null ? `${Math.round(util)}%` : "\u2014";

                    const vUsed = Number(gpu.vram_used_bytes) || 0;
                    const vTot = Number(gpu.vram_total_bytes) || 0;
                    const vFrac = vTot > 0 ? Math.min(1, Math.max(0, vUsed / vTot)) : 0;
                    ui.wrap.dataset.vramLevel = levelForPct(vFrac * 100);
                    ui.vramRow.fill.style.transform = `scaleX(${vFrac.toFixed(4)})`;
                    ui.vramRow.val.textContent =
                        vTot > 0 ? `${fmtGiB(vUsed)}/${fmtGiB(vTot)}G` : "\u2014";

                    if (gpu.temp_c != null) {
                        const t = Math.round(Number(gpu.temp_c));
                        ui.wrap.dataset.tempLevel = levelForTemp(t);
                        ui.tempVal.textContent = `${t}\u00b0C`;
                    } else {
                        ui.wrap.dataset.tempLevel = "ok";
                        ui.tempVal.textContent = "\u2014";
                    }

                    ui.powerVal.textContent =
                        gpu.power_w != null ? `${Math.round(Number(gpu.power_w))}W` : "\u2014";
                } else {
                    gpuAvailable = false;
                }

                applyVisible();
                lastTooltip = buildTooltip(data, showRam, showGpu && gpuAvailable);
                ui.wrap.title = lastTooltip;
            } catch {
                if (anyEnabled() && myGen === pollGen && !ctrl?.signal.aborted) {
                    markStale();
                }
            } finally {
                if (timeoutId != null) clearTimeout(timeoutId);
                if (myGen === pollGen) {
                    if (activeController === ctrl) activeController = null;
                    inflight = false;
                }
            }
        };

        const start = () => {
            if (timer != null) return;
            poll();
            timer = setInterval(poll, POLL_MS);
        };

        const stop = () => {
            pollGen += 1;
            if (activeController) {
                activeController.abort();
                activeController = null;
            }
            inflight = false;
            if (timer == null) return;
            clearInterval(timer);
            timer = null;
        };

        const restart = () => {
            stop();
            applyVisible();
            if (anyEnabled()) start();
        };

        mountWidget(ui.wrap);
        applyVisible();
        if (anyEnabled()) start();

        document.addEventListener?.("visibilitychange", () => {
            if (!document.hidden && anyEnabled()) poll();
        });

        app.ui?.settings?.addEventListener?.(`${RAM_SETTING_ID}.change`, (e) => {
            showRam = Boolean(e?.detail?.value);
            restart();
        });

        app.ui?.settings?.addEventListener?.(`${GPU_SETTING_ID}.change`, (e) => {
            showGpu = Boolean(e?.detail?.value);
            if (!showGpu) gpuAvailable = false;
            restart();
        });
    },
});
