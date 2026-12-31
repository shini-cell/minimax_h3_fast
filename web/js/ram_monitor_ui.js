import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const SETTING_ID = "shini_nodes.show_true_ram";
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

function supportsCache(data) {
    if (!data) return false;
    const src = data.source;
    if (src === "cgroup_v2" || src === "cgroup_v1" || src === "proc_meminfo") return true;
    return (Number(data.cache_bytes) || 0) > 0;
}

function buildTooltip(data) {
    const lines = [];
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
    wrap.setAttribute("aria-label", "Real and cache RAM usage");
    wrap.setAttribute("tabindex", "0");
    wrap.dataset.level = "ok";

    const realRow = appendMeterRow(wrap, "Real RAM", "real");
    const cacheRow = appendMeterRow(wrap, "Cache", "cache");
    return { wrap, realRow, cacheRow };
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
            id: SETTING_ID,
            name: "Show Real/Cache RAM monitor",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        ensureStylesheet();
        const ui = createWidget();
        let enabled = app.extensionManager?.setting?.get?.(SETTING_ID) ?? true;
        let timer = null;
        let inflight = false;
        let activeController = null;
        let pollGen = 0;
        let lastTooltip = "";

        const markStale = () => {
            ui.wrap.dataset.stale = "true";
            ui.wrap.title = lastTooltip
                ? `${lastTooltip}\nStatus: stale (reconnecting...)`
                : "RAM stats unavailable (reconnecting...)";
        };

        const applyVisible = () => {
            if (ui.wrap.classList) {
                ui.wrap.classList.toggle("is-hidden", !enabled);
            } else {
                ui.wrap.hidden = !enabled;
            }
        };

        const poll = async () => {
            if (!enabled || inflight || document.hidden) return;
            inflight = true;
            const myGen = ++pollGen;
            const ctrl = typeof AbortController === "function" ? new AbortController() : null;
            activeController = ctrl;
            const timeoutId = ctrl ? setTimeout(() => ctrl.abort(), 5000) : null;
            try {
                const fetchOpts = ctrl ? { cache: "no-store", signal: ctrl.signal } : { cache: "no-store" };
                const res = await api.fetchApi("/shini_nodes/ram_stats", fetchOpts);
                if (!enabled || myGen !== pollGen || ctrl?.signal.aborted) return;
                if (!res.ok) {
                    markStale();
                    return;
                }
                const data = await res.json();
                if (!enabled || myGen !== pollGen || ctrl?.signal.aborted) return;
                if (!data || data.source === "unavailable") {
                    markStale();
                    return;
                }
                const real = Number(data.real_bytes) || 0;
                const cache = Number(data.cache_bytes) || 0;
                const lim = Number(data.limit_bytes) || 0;
                const realFrac = lim > 0 ? Math.min(1, Math.max(0, real / lim)) : 0;
                const cacheFrac = lim > 0 ? Math.min(1, Math.max(0, cache / lim)) : 0;

                delete ui.wrap.dataset.stale;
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

                lastTooltip = buildTooltip(data);
                ui.wrap.title = lastTooltip;
            } catch {
                // ignore aborts; flag stale on transient network/server-restart errors
                if (enabled && myGen === pollGen && !ctrl?.signal.aborted) {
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

        mountWidget(ui.wrap);
        applyVisible();
        if (enabled) start();

        document.addEventListener?.("visibilitychange", () => {
            if (!document.hidden && enabled) poll();
        });

        app.ui?.settings?.addEventListener?.(`${SETTING_ID}.change`, (e) => {
            enabled = Boolean(e?.detail?.value);
            applyVisible();
            if (enabled) start();
            else stop();
        });
    },
});
