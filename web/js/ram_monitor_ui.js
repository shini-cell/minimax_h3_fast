import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const SETTING_ID = "minimax_h3_fast.show_true_ram";
const POLL_MS = 2000;
const GIB = 1024 * 1024 * 1024;

function fmtGiB(bytes) {
    const g = (Number(bytes) || 0) / GIB;
    return g >= 100 ? `${g.toFixed(0)}` : `${g.toFixed(1)}`;
}

function pctColor(pct) {
    if (pct >= 90) return "#ef4444";
    if (pct >= 75) return "#f59e0b";
    return "#22c55e";
}

function buildTooltip(data) {
    const lines = [];
    const real = data.real_bytes || 0;
    const lim = data.limit_bytes || 0;
    const cache = data.cache_bytes || 0;
    const pct = lim > 0 ? ` (${Math.round((real / lim) * 100)}%)` : "";
    lines.push(`True RAM: ${fmtGiB(real)} / ${fmtGiB(lim)} GiB${pct}`);
    lines.push(`Page cache (reclaimable): ${fmtGiB(cache)} GiB`);
    const b = data.breakdown;
    if (b) {
        if ("anon_bytes" in b) {
            lines.push(
                `Breakdown: anon ${fmtGiB(b.anon_bytes)} + shmem ${fmtGiB(b.shmem_bytes)} + kernel ${fmtGiB(b.kernel_bytes)} GiB`
            );
        } else if ("rss_bytes" in b) {
            lines.push(`Breakdown: rss ${fmtGiB(b.rss_bytes)} + shmem ${fmtGiB(b.shmem_bytes)} GiB`);
        }
    }
    const p = data.process;
    if (p) {
        const parts = [];
        if (p.rss_anon_bytes != null) parts.push(`RssAnon ${fmtGiB(p.rss_anon_bytes)}`);
        if (p.vm_rss_bytes != null) parts.push(`RSS ${fmtGiB(p.vm_rss_bytes)}`);
        if (p.vm_hwm_bytes != null) parts.push(`Peak ${fmtGiB(p.vm_hwm_bytes)}`);
        if (parts.length) lines.push(`ComfyUI: ${parts.join(" \u00b7 ")} GiB`);
    }
    if (data.source) lines.push(`Source: ${data.source}`);
    return lines.join("\n");
}

function createWidget() {
    const wrap = document.createElement("div");
    wrap.id = "minimax-true-ram-monitor";
    Object.assign(wrap.style, {
        display: "inline-flex",
        alignItems: "center",
        gap: "6px",
        padding: "2px 8px",
        margin: "0 4px",
        borderRadius: "4px",
        background: "rgba(24, 24, 28, 0.85)",
        border: "1px solid rgba(255, 255, 255, 0.14)",
        fontFamily: "monospace",
        fontSize: "11px",
        lineHeight: "16px",
        color: "#e5e7eb",
        cursor: "default",
        userSelect: "none",
        whiteSpace: "nowrap",
    });

    const barOuter = document.createElement("div");
    Object.assign(barOuter.style, {
        width: "44px",
        height: "8px",
        borderRadius: "2px",
        background: "rgba(255, 255, 255, 0.12)",
        overflow: "hidden",
        flexShrink: "0",
    });

    const barFill = document.createElement("div");
    Object.assign(barFill.style, {
        width: "0%",
        height: "100%",
        background: "#22c55e",
        transition: "width 0.3s ease, background-color 0.3s ease",
    });
    barOuter.appendChild(barFill);

    const label = document.createElement("span");
    label.textContent = "RAM \u2014";

    wrap.appendChild(barOuter);
    wrap.appendChild(label);
    return { wrap, barFill, label };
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
        Object.assign(el.style, { position: "fixed", bottom: "8px", right: "8px", zIndex: "9999" });
        document.body.appendChild(el);
        return true;
    }
    return false;
}

app.registerExtension({
    name: "minimax_h3_fast.ram_monitor_ui",
    settings: [
        {
            id: SETTING_ID,
            name: "Show True RAM monitor (excludes page cache)",
            type: "boolean",
            defaultValue: true,
        },
    ],
    setup() {
        const ui = createWidget();
        let enabled = app.extensionManager?.setting?.get?.(SETTING_ID) ?? true;
        let timer = null;
        let inflight = false;

        const applyVisible = () => {
            ui.wrap.style.display = enabled ? "inline-flex" : "none";
        };

        const poll = async () => {
            if (!enabled || inflight || document.hidden) return;
            inflight = true;
            try {
                const res = await api.fetchApi("/minimax_h3_fast/ram_stats", { cache: "no-store" });
                if (!res.ok) return;
                const data = await res.json();
                if (!data || data.source === "unavailable") return;
                const real = Number(data.real_bytes) || 0;
                const lim = Number(data.limit_bytes) || 0;
                const pct = lim > 0 ? Math.min(100, Math.max(0, (real / lim) * 100)) : 0;
                ui.barFill.style.width = `${pct.toFixed(1)}%`;
                ui.barFill.style.background = pctColor(pct);
                ui.label.textContent =
                    lim > 0
                        ? `RAM ${fmtGiB(real)}/${fmtGiB(lim)}G`
                        : `RAM ${fmtGiB(real)}G`;
                ui.wrap.title = buildTooltip(data);
            } catch {
                // ignore transient network errors while server restarts
            } finally {
                inflight = false;
            }
        };

        const start = () => {
            if (timer != null) return;
            poll();
            timer = setInterval(poll, POLL_MS);
        };

        const stop = () => {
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
