/* GridPulse 11kV 3D — Interactive 3D Surfaces, Animated Power Flow Twin, Diagnostics & BESS UI */

const state = {
  overview: null,
  activeTab: "overview",
  selectedFeederId: null,
  feederDetail: null,
  histDayIdx: null,
  procurement: null,
  selectedProcFeeders: new Set(),
  ppaSliderInitialized: false,
  // Realtime SCADA streaming
  rtPlaying: false,
  rtTimer: null,
  rtIntervalMs: 850,
  rtLatest: null,
  rtHistory: [],
  rtEvents: [],
  // 3D controllers & overview mode
  overviewHeroMode: "2d",
  overview3d: null,
  feeder3d: null,
  twin3d: null,
  cnnViz: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function fmtNum(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toLocaleString("en-IN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtCurrency(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return "₹" + Math.round(Number(v)).toLocaleString("en-IN");
}

function setStatus(text, busy = false) {
  const el = $("#topStatusText");
  el.textContent = text;
  const dot = document.querySelector(".pulse-dot");
  if (dot) {
    dot.style.background = busy ? "var(--amber)" : "var(--emerald)";
    dot.style.boxShadow = busy ? "0 0 8px var(--amber)" : "0 0 8px var(--emerald)";
  }
}

async function apiGet(url) {
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

async function apiPost(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/* ==================== Shared Canvas & Tooltip Helpers ==================== */

function setupCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(260, Math.floor(rect.width));
  const height = Math.max(130, Math.floor(rect.height));
  if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

const tooltipEl = () => $("#chartTooltip");

function showTooltip(clientX, clientY, title, rows) {
  const el = tooltipEl();
  el.innerHTML =
    `<div class="tt-title">${title}</div>` +
    rows
      .map(
        (r) =>
          `<div class="tt-row"><span style="color:${r.color || "#94a3b8"}">${r.label}</span><span class="mono">${r.value}</span></div>`
      )
      .join("");
  el.classList.remove("hidden");
  const pad = 14;
  const maxX = window.innerWidth - el.offsetWidth - 12;
  const maxY = window.innerHeight - el.offsetHeight - 12;
  el.style.left = `${Math.min(maxX, clientX + pad)}px`;
  el.style.top = `${Math.min(maxY, clientY + pad)}px`;
}

function hideTooltip() {
  tooltipEl().classList.add("hidden");
}

function heatColor(t, alpha = 1.0) {
  const k = Math.max(0, Math.min(1, t));
  let r, g, b;
  // Obsidian Forest -> Luminous Emerald -> Burnished Gold -> Molten Amber-Gold
  if (k < 0.42) {
    const s = k / 0.42;
    r = Math.round(8 + s * 8);
    g = Math.round(44 + s * 141);
    b = Math.round(32 + s * 97);
  } else if (k < 0.78) {
    const s = (k - 0.42) / 0.36;
    r = Math.round(16 + s * 229);
    g = Math.round(185 + s * 15);
    b = Math.round(129 - s * 54);
  } else {
    const s = (k - 0.78) / 0.22;
    r = Math.round(245 + s * 9);
    g = Math.round(200 - s * 55);
    b = Math.round(75 - s * 32);
  }
  return alpha >= 0.999 ? `rgb(${r},${g},${b})` : `rgba(${r},${g},${b},${alpha})`;
}

/* ==================== 2D Interactive Charts ==================== */

function renderLineBandChart(canvas, config) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 16, right: 16, bottom: 28, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const labels = config.labels || [];
  const n = labels.length;
  if (n === 0) return;

  let yMin = Infinity;
  let yMax = -Infinity;
  const allArrays = [];
  if (config.band) allArrays.push(config.band.low, config.band.high);
  for (const s of config.series) allArrays.push(s.data);
  if (config.threshold !== undefined && config.threshold !== null) {
    yMax = Math.max(yMax, config.threshold * 1.03);
  }
  for (const arr of allArrays) {
    for (const v of arr) {
      if (v !== null && v !== undefined && !Number.isNaN(v)) {
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
  }
  if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) {
    yMin = 0;
    yMax = 100;
  }
  const span = Math.max(1e-3, yMax - yMin);
  yMin = config.allowNegative ? yMin - span * 0.1 : Math.max(0, yMin - span * 0.08);
  yMax = yMax + span * 0.08;

  const xAt = (i) => pad.left + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yAt = (v) => pad.top + plotH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const draw = (hoverIdx = -1) => {
    ctx.clearRect(0, 0, width, height);

    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";
    for (let t = 0; t <= 5; t++) {
      const frac = t / 5;
      const y = pad.top + plotH - frac * plotH;
      const val = yMin + frac * (yMax - yMin);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const lblTxt = Math.abs(val) >= 100 ? Math.round(val).toString() : span < 0.8 ? val.toFixed(2) : val.toFixed(1);
      ctx.fillText(lblTxt, pad.left - 8, y);
    }

    const maxXTicks = Math.max(3, Math.floor(plotW / 96));
    const xTicks = Math.min(maxXTicks, n);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let k = 0; k < xTicks; k++) {
      const idx = Math.round((k / Math.max(1, xTicks - 1)) * (n - 1));
      const x = xAt(idx);
      const rawL = String(labels[idx]);
      const lbl = rawL.length > 10 ? rawL.replace("T", " ").slice(5, 16) : rawL;
      ctx.fillText(lbl, x, pad.top + plotH + 8);
    }

    if (config.maskedFlags) {
      const colW = Math.max(2, plotW / n);
      ctx.fillStyle = "rgba(244, 63, 94, 0.16)";
      for (let i = 0; i < n; i++) {
        if (config.maskedFlags[i]) ctx.fillRect(xAt(i) - colW / 2, pad.top, colW, plotH);
      }
    }

    if (config.band) {
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const x = xAt(i);
        const y = yAt(config.band.high[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      for (let i = n - 1; i >= 0; i--) ctx.lineTo(xAt(i), yAt(config.band.low[i]));
      ctx.closePath();
      ctx.fillStyle = config.band.fill || "rgba(34, 211, 238, 0.16)";
      ctx.fill();
    }

    if (config.threshold !== undefined && config.threshold !== null) {
      const ty = yAt(config.threshold);
      ctx.save();
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = "rgba(244, 63, 94, 0.78)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(pad.left, ty);
      ctx.lineTo(pad.left + plotW, ty);
      ctx.stroke();
      ctx.fillStyle = "#f43f5e";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(config.thresholdLabel || `Limit ${Math.round(config.threshold)}`, pad.left + plotW - 4, ty - 3);
      ctx.restore();
    }

    for (const s of config.series) {
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      if (s.dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i < n; i++) {
        const v = s.data[i];
        if (v === null || v === undefined || Number.isNaN(v)) {
          started = false;
          continue;
        }
        const x = xAt(i);
        const y = yAt(v);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();

      ctx.fillStyle = s.color;
      for (let i = 0; i < n; i++) {
        const v = s.data[i];
        if (v === null || v === undefined || Number.isNaN(v)) continue;
        const prevNull = i === 0 || s.data[i - 1] === null || s.data[i - 1] === undefined;
        const nextNull = i === n - 1 || s.data[i + 1] === null || s.data[i + 1] === undefined;
        if (prevNull && nextNull) {
          ctx.beginPath();
          ctx.arc(xAt(i), yAt(v), 2.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }

    if (hoverIdx >= 0 && hoverIdx < n) {
      const hx = xAt(hoverIdx);
      ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.stroke();

      for (const s of config.series) {
        const v = s.data[hoverIdx];
        if (v !== null && v !== undefined && !Number.isNaN(v)) {
          ctx.fillStyle = s.color;
          ctx.beginPath();
          ctx.arc(hx, yAt(v), 4, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
  };

  draw(-1);

  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    if (mx < pad.left || mx > pad.left + plotW) {
      draw(-1);
      hideTooltip();
      return;
    }
    const idx = Math.max(0, Math.min(n - 1, Math.round(((mx - pad.left) / plotW) * (n - 1))));
    draw(idx);
    const rows = config.series.map((s) => {
      const v = s.data[idx];
      const u = s.unit || config.unit || "kW";
      return {
        label: s.name,
        value: v === null || v === undefined ? "MASKED" : `${fmtNum(v, u === "MW" ? 2 : 1)} ${u}`,
        color: s.color,
      };
    });
    if (config.band) {
      const u = config.unit || "kW";
      rows.push({
        label: "P10–P90",
        value: `${fmtNum(config.band.low[idx], u === "MW" ? 2 : 1)}–${fmtNum(config.band.high[idx], u === "MW" ? 2 : 1)} ${u}`,
        color: "#22d3ee",
      });
    }
    if (config.maskedFlags && config.maskedFlags[idx]) {
      rows.push({ label: "Status", value: "MASKED / IMPUTED", color: "#f43f5e" });
    }
    showTooltip(ev.clientX, ev.clientY, String(labels[idx]).replace("T", " "), rows);
  };
  canvas.onmouseleave = () => {
    draw(-1);
    hideTooltip();
  };
}

function renderBarChart(canvas, labels, values, colors, unit = "count", titlePrefix = "") {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 14, right: 12, bottom: 26, left: 44 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const n = values.length;
  if (n === 0) return;

  let yMin = Math.min(0, ...values);
  let yMax = Math.max(1e-3, ...values) * 1.12;
  if (yMin < 0) yMin *= 1.1;

  const yAt = (v) => pad.top + plotH - ((v - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;
  const zeroY = yAt(0);
  const barW = plotW / n;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10.5px Consolas, monospace";
  for (let t = 0; t <= 4; t++) {
    const val = yMin + ((yMax - yMin) * t) / 4;
    const y = yAt(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(Math.abs(val) >= 20 ? Math.round(val).toString() : val.toFixed(1), pad.left - 6, y);
  }

  for (let i = 0; i < n; i++) {
    const v = values[i];
    const x = pad.left + i * barW + 1;
    const w = Math.max(2, barW - 2);
    const yV = yAt(v);
    ctx.fillStyle = Array.isArray(colors) ? colors[i] : colors;
    ctx.fillRect(x, Math.min(yV, zeroY), w, Math.max(1, Math.abs(zeroY - yV)));
  }

  const maxXTicks = Math.max(3, Math.floor(plotW / 70));
  const step = Math.max(1, Math.floor(n / maxXTicks));
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i < n; i += step) {
    ctx.fillText(labels[i], pad.left + (i + 0.5) * barW, pad.top + plotH + 6);
  }

  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    if (mx < pad.left || mx > pad.left + plotW) {
      hideTooltip();
      return;
    }
    const idx = Math.max(0, Math.min(n - 1, Math.floor((mx - pad.left) / barW)));
    showTooltip(ev.clientX, ev.clientY, `${titlePrefix}${labels[idx]}`, [
      { label: "Value", value: `${fmtNum(values[idx], 1)} ${unit}`, color: "#22d3ee" },
    ]);
  };
  canvas.onmouseleave = hideTooltip;
}

function renderProcurementStackChart(canvas, schedule) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 16, right: 16, bottom: 28, left: 52 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const n = schedule.length;
  if (n === 0) return;

  let yMax = 1;
  for (const r of schedule) yMax = Math.max(yMax, r.total_bid_mw, r.p90_mw);
  yMax *= 1.08;

  const barW = plotW / n;
  const yAt = (mw) => pad.top + plotH - (mw / yMax) * plotH;

  const draw = (hoverIdx = -1) => {
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";
    for (let t = 0; t <= 5; t++) {
      const val = (yMax * t) / 5;
      const y = yAt(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(val.toFixed(1), pad.left - 8, y);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i < n; i += 12) {
      ctx.fillText(schedule[i].time, pad.left + (i + 0.5) * barW, pad.top + plotH + 8);
    }

    for (let i = 0; i < n; i++) {
      const r = schedule[i];
      const x = pad.left + i * barW;
      const w = Math.max(1, barW - 1);

      const y0 = yAt(0);
      const yPpa = yAt(r.base_ppa_mw);
      const yDam = yAt(r.base_ppa_mw + r.dam_bid_mw);
      const yRes = yAt(r.total_bid_mw);

      ctx.fillStyle = hoverIdx === i ? "rgba(16, 185, 129, 0.92)" : "rgba(16, 185, 129, 0.64)";
      ctx.fillRect(x, yPpa, w, y0 - yPpa);

      ctx.fillStyle = hoverIdx === i ? "rgba(245, 200, 75, 0.96)" : "rgba(245, 200, 75, 0.72)";
      ctx.fillRect(x, yDam, w, yPpa - yDam);

      ctx.fillStyle = hoverIdx === i ? "rgba(251, 146, 60, 0.95)" : "rgba(251, 146, 60, 0.68)";
      ctx.fillRect(x, yRes, w, yDam - yRes);
    }

    ctx.save();
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 1.8;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = pad.left + (i + 0.5) * barW;
      const y = yAt(schedule[i].p90_mw);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  };

  draw(-1);
  canvas.onmousemove = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    if (mx < pad.left || mx > pad.left + plotW) {
      draw(-1);
      hideTooltip();
      return;
    }
    const idx = Math.max(0, Math.min(n - 1, Math.floor((mx - pad.left) / barW)));
    draw(idx);
    const r = schedule[idx];
    showTooltip(ev.clientX, ev.clientY, `Block #${r.slot} (${r.time})`, [
      { label: "Base PPA", value: `${r.base_ppa_mw.toFixed(2)} MW`, color: "#10b981" },
      { label: "DAM Bid", value: `${r.dam_bid_mw.toFixed(2)} MW`, color: "#22d3ee" },
      { label: "RTM Reserve", value: `${r.reserve_mw.toFixed(2)} MW`, color: "#f59e0b" },
      { label: "Net / Gross P50", value: `${r.net_p50_mw.toFixed(2)} / ${r.p50_mw.toFixed(2)} MW`, color: "#e2e8f0" },
      { label: "P90 Envelope", value: `${r.p90_mw.toFixed(2)} MW`, color: "#f43f5e" },
    ]);
  };
  canvas.onmouseleave = () => {
    draw(-1);
    hideTooltip();
  };
}

function renderBessTodChart(canvas, schedule) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 18, right: 54, bottom: 28, left: 50 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const n = schedule.length;
  if (n === 0) return;

  const prices = schedule.map((s) => s.dam_price_mwh);
  const pMin = Math.min(...prices) * 0.88;
  const pMax = Math.max(...prices) * 1.08;
  const maxDisp = Math.max(1.0, ...schedule.map((s) => Math.abs(s.bess_mw))) * 1.2;

  const xAt = (i) => pad.left + (i / (n - 1)) * plotW;
  const ySoc = (pct) => pad.top + plotH - (pct / 100.0) * plotH;
  const yPrice = (pr) => pad.top + plotH - ((pr - pMin) / Math.max(1, pMax - pMin)) * plotH;
  const yDisp = (mw) => pad.top + plotH * 0.5 - (mw / maxDisp) * (plotH * 0.42);

  const draw = (hoverIdx = -1) => {
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Consolas, monospace";

    for (let t = 0; t <= 4; t++) {
      const pct = t * 25;
      const y = ySoc(pct);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(`${pct}%`, pad.left - 8, y);

      const pr = pMin + ((pMax - pMin) * t) / 4;
      ctx.textAlign = "left";
      ctx.fillStyle = "#f59e0b";
      ctx.fillText(`₹${Math.round(pr)}`, pad.left + plotW + 6, y);
      ctx.fillStyle = "#94a3b8";
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let i = 0; i < n; i += 12) {
      ctx.fillText(schedule[i].time, xAt(i), pad.top + plotH + 8);
    }

    // BESS dispatch bars (+discharge cyan, -charge indigo)
    const barW = Math.max(2, plotW / n - 1);
    const midY = yDisp(0);
    for (let i = 0; i < n; i++) {
      const d = schedule[i].bess_mw;
      if (Math.abs(d) < 0.01) continue;
      const x = xAt(i) - barW / 2;
      const y = yDisp(d);
      ctx.fillStyle = d > 0 ? "rgba(245, 200, 75, 0.62)" : "rgba(52, 211, 153, 0.50)";
      ctx.fillRect(x, Math.min(y, midY), barW, Math.abs(y - midY));
    }

    // SoC % line
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    schedule.forEach((r, i) => {
      const x = xAt(i);
      const y = ySoc(r.bess_soc_pct);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    // ToD Price line
    ctx.strokeStyle = "#fb923c";
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    schedule.forEach((r, i) => {
      const x = xAt(i);
      const y = yPrice(r.dam_price_mwh);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    if (hoverIdx >= 0 && hoverIdx < n) {
      const hx = xAt(hoverIdx);
      ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
      ctx.beginPath();
      ctx.moveTo(hx, pad.top);
      ctx.lineTo(hx, pad.top + plotH);
      ctx.stroke();
    }
  };

  draw(-1);
  canvas.onmousemove = (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    if (mx < pad.left || mx > pad.left + plotW) {
      draw(-1);
      hideTooltip();
      return;
    }
    const idx = Math.max(0, Math.min(n - 1, Math.round(((mx - pad.left) / plotW) * (n - 1))));
    draw(idx);
    const r = schedule[idx];
    const mode = r.bess_mw > 0.02 ? `Discharging +${r.bess_mw.toFixed(2)} MW` : r.bess_mw < -0.02 ? `Charging ${r.bess_mw.toFixed(2)} MW` : "Idle";
    showTooltip(ev.clientX, ev.clientY, `Block #${r.slot} (${r.time})`, [
      { label: "ToD DAM Price", value: `₹${r.dam_price_mwh.toFixed(0)}/MWh`, color: "#f59e0b" },
      { label: "BESS State", value: mode, color: "#22d3ee" },
      { label: "Battery SoC", value: `${r.bess_soc_pct.toFixed(1)}%`, color: "#10b981" },
    ]);
  };
  canvas.onmouseleave = () => {
    draw(-1);
    hideTooltip();
  };
}

function renderHeatmap(canvas, matrix) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 10, right: 16, bottom: 26, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  let vMin = Infinity;
  let vMax = -Infinity;
  for (const row of matrix) {
    for (const v of row) {
      if (v < vMin) vMin = v;
      if (v > vMax) vMax = v;
    }
  }
  const cellW = plotW / 96;
  const cellH = plotH / 7;

  for (let d = 0; d < 7; d++) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(days[d], pad.left - 8, pad.top + (d + 0.5) * cellH);
    for (let s = 0; s < 96; s++) {
      ctx.fillStyle = heatColor((matrix[d][s] - vMin) / Math.max(1, vMax - vMin));
      ctx.fillRect(pad.left + s * cellW, pad.top + d * cellH, Math.ceil(cellW), Math.ceil(cellH - 1));
    }
  }

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let s = 0; s < 96; s += 12) {
    const hh = String(Math.floor((s * 15) / 60)).padStart(2, "0");
    ctx.fillText(`${hh}:00`, pad.left + (s + 0.5) * cellW, pad.top + plotH + 6);
  }

  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    if (mx < pad.left || mx > pad.left + plotW || my < pad.top || my > pad.top + plotH) {
      hideTooltip();
      return;
    }
    const s = Math.max(0, Math.min(95, Math.floor((mx - pad.left) / cellW)));
    const d = Math.max(0, Math.min(6, Math.floor((my - pad.top) / cellH)));
    const mins = s * 15;
    const slotStr = `${String(Math.floor(mins / 60)).padStart(2, "0")}:${String(mins % 60).padStart(2, "0")}`;
    showTooltip(ev.clientX, ev.clientY, `${days[d]} @ ${slotStr} (Slot ${s + 1})`, [
      { label: "Avg Demand", value: `${fmtNum(matrix[d][s], 1)} kW`, color: "#22d3ee" },
    ]);
  };
  canvas.onmouseleave = hideTooltip;
}

function renderYearScrubber(canvas, dailySummary, selectedDayIdx, onSelectDay) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 12, right: 14, bottom: 22, left: 48 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const n = dailySummary.length;
  if (n === 0) return;

  const peaks = dailySummary.map((d) => d.peak_kw);
  const means = dailySummary.map((d) => d.mean_kw);
  const yMin = Math.min(...means) * 0.9;
  const yMax = Math.max(...peaks) * 1.06;

  const xAt = (i) => pad.left + (n === 1 ? plotW / 2 : (i / (n - 1)) * plotW);
  const yAt = (v) => pad.top + plotH - ((v - yMin) / Math.max(1, yMax - yMin)) * plotH;

  ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "10.5px Consolas, monospace";
  for (let t = 0; t <= 2; t++) {
    const val = yMin + ((yMax - yMin) * t) / 2;
    const y = yAt(val);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + plotW, y);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(Math.round(val).toString(), pad.left - 6, y);
  }

  // Masked-slot amber tick intensity along bottom
  for (let i = 0; i < n; i++) {
    if (dailySummary[i].masked_slots > 0) {
      const x = xAt(i);
      const h = Math.min(18, 3 + dailySummary[i].masked_slots * 0.45);
      ctx.fillStyle = "rgba(245, 158, 11, 0.55)";
      ctx.fillRect(x - 1, pad.top + plotH - h, Math.max(2, plotW / n), h);
    }
  }

  // Mean & Peak area
  ctx.strokeStyle = "#22d3ee";
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  dailySummary.forEach((d, i) => {
    const x = xAt(i);
    const y = yAt(d.peak_kw);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  dailySummary.forEach((d, i) => {
    const x = xAt(i);
    const y = yAt(d.mean_kw);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Selected day cursor
  if (selectedDayIdx >= 0 && selectedDayIdx < n) {
    const sx = xAt(selectedDayIdx);
    ctx.strokeStyle = "#f43f5e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(sx, pad.top);
    ctx.lineTo(sx, pad.top + plotH);
    ctx.stroke();
  }

  // Month/date ticks
  ctx.fillStyle = "#94a3b8";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const ticks = Math.min(7, n);
  for (let k = 0; k < ticks; k++) {
    const idx = Math.round((k / Math.max(1, ticks - 1)) * (n - 1));
    ctx.fillText(dailySummary[idx].date, xAt(idx), pad.top + plotH + 6);
  }

  const pickIdx = (ev) => {
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    if (mx < pad.left || mx > pad.left + plotW) return -1;
    return Math.max(0, Math.min(n - 1, Math.round(((mx - pad.left) / plotW) * (n - 1))));
  };

  let dragging = false;
  canvas.onmousedown = (ev) => {
    dragging = true;
    const idx = pickIdx(ev);
    if (idx >= 0) onSelectDay(idx);
  };
  canvas.onmouseup = () => {
    dragging = false;
  };
  canvas.onmousemove = (ev) => {
    if ((ev.buttons & 1) === 0) dragging = false;
    const idx = pickIdx(ev);
    if (idx < 0) {
      hideTooltip();
      return;
    }
    const d = dailySummary[idx];
    showTooltip(ev.clientX, ev.clientY, `Day ${idx + 1} (${d.date})`, [
      { label: "Peak Load", value: `${fmtNum(d.peak_kw, 1)} kW`, color: "#22d3ee" },
      { label: "Mean Load", value: `${fmtNum(d.mean_kw, 1)} kW`, color: "#10b981" },
      { label: "Masked Slots", value: `${d.masked_slots} / 96`, color: "#f59e0b" },
    ]);
    if (dragging) onSelectDay(idx);
  };
  canvas.onmouseleave = () => {
    dragging = false;
    hideTooltip();
  };
}

function makeSparklineSvg(values) {
  if (!values || values.length === 0) return "";
  const w = 96;
  const h = 24;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const span = Math.max(1, max - min);
  const pts = values
    .map((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = h - 2 - ((v - min) / span) * (h - 4);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><polyline fill="none" stroke="#f5c84b" stroke-width="1.7" points="${pts}"/></svg>`;
}

/* ==================== Interactive 3D Surface Engine ==================== */

class Interactive3DSurface {
  constructor(canvas) {
    this.canvas = canvas;
    this.yaw = -0.62;
    this.pitch = 0.62;
    this.zoom = 1.08;
    this.autoOrbit = false;
    this.rows = [];
    this.rowLabels = [];
    this.unit = "kW";
    this.hoverPt = null;
    this._raf = null;
    this._projected = [];
    this._bindEvents();
  }

  setData(matrixRows, rowLabels, unit = "kW") {
    const rawRows = matrixRows || [];
    const rawLabels = rowLabels || [];
    if (rawRows.length === 1) {
      this.rows = [rawRows[0], rawRows[0]];
      this.rowLabels = [rawLabels[0] || "Row 1", rawLabels[0] || "Row 1"];
    } else {
      this.rows = rawRows;
      this.rowLabels = rawLabels;
    }
    this.unit = unit;
    this.render();
  }

  resetCamera() {
    this.yaw = -0.62;
    this.pitch = 0.62;
    this.zoom = 1.08;
    this.render();
  }

  setAutoOrbit(enabled) {
    this.autoOrbit = enabled;
    if (enabled && !this._raf) this._loop();
    if (!enabled && this._raf) {
      cancelAnimationFrame(this._raf);
      this._raf = null;
    }
  }

  _loop() {
    if (!this.autoOrbit) {
      this._raf = null;
      return;
    }
    this.yaw += 0.0045;
    this.render();
    this._raf = requestAnimationFrame(() => this._loop());
  }

  _project(nx, ny, nz, width, height) {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);

    // Rotate around vertical Z axis (yaw), then tilt (pitch)
    const x1 = nx * cy - ny * sy;
    const y1 = nx * sy + ny * cy;
    const z1 = nz;

    const y2 = y1 * cp - z1 * sp;
    const z2 = y1 * sp + z1 * cp;

    const camDist = 3.2;
    const persp = (camDist / Math.max(0.8, camDist - y2)) * this.zoom * Math.min(width, height) * 0.42;
    return {
      sx: width * 0.5 + x1 * persp,
      sy: height * 0.56 - z2 * persp,
      depth: y2,
    };
  }

  render() {
    if (!this.canvas || !this.canvas.parentElement || this.rows.length === 0) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;

    const { ctx, width, height } = setupCanvas(this.canvas);
    const nRows = this.rows.length;
    const nCols = this.rows[0].length;
    // Downsample 96 slots -> 32 columns for smooth shaded 3D quads
    const stride = Math.max(1, Math.floor(nCols / 32));
    const colIndices = [];
    for (let c = 0; c < nCols; c += stride) colIndices.push(c);
    if (colIndices[colIndices.length - 1] !== nCols - 1) colIndices.push(nCols - 1);

    let vMin = Infinity;
    let vMax = -Infinity;
    for (const r of this.rows) {
      for (const v of r) {
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
    }
    const span = Math.max(1, vMax - vMin);

    // Build projected vertices
    const grid = [];
    this._projected = [];
    for (let r = 0; r < nRows; r++) {
      const rowPts = [];
      const ny = (r / Math.max(1, nRows - 1) - 0.5) * 1.15;
      for (let ci = 0; ci < colIndices.length; ci++) {
        const c = colIndices[ci];
        const val = this.rows[r][c];
        const norm = (val - vMin) / span;
        const nx = (ci / Math.max(1, colIndices.length - 1) - 0.5) * 1.85;
        const nz = norm * 0.85 - 0.25;
        const pt = this._project(nx, ny, nz, width, height);
        pt.val = val;
        pt.norm = norm;
        pt.row = r;
        pt.slot = c;
        rowPts.push(pt);
        this._projected.push(pt);
      }
      grid.push(rowPts);
    }

    // Draw subtle 3D base floor grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    for (let k = 0; k <= 4; k++) {
      const f = -0.5 + k * 0.25;
      const a = this._project(f * 1.85, -0.575, -0.27, width, height);
      const b = this._project(f * 1.85, 0.575, -0.27, width, height);
      ctx.beginPath();
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      ctx.stroke();
    }

    // Painter's algorithm: collect quads and sort back-to-front
    const quads = [];
    for (let r = 0; r < nRows - 1; r++) {
      for (let ci = 0; ci < colIndices.length - 1; ci++) {
        const p00 = grid[r][ci];
        const p10 = grid[r + 1][ci];
        const p11 = grid[r + 1][ci + 1];
        const p01 = grid[r][ci + 1];
        const avgDepth = (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25;
        const avgNorm = (p00.norm + p10.norm + p11.norm + p01.norm) * 0.25;
        quads.push({ p00, p10, p11, p01, avgDepth, avgNorm });
      }
    }
    quads.sort((a, b) => a.avgDepth - b.avgDepth);

    for (const q of quads) {
      ctx.beginPath();
      ctx.moveTo(q.p00.sx, q.p00.sy);
      ctx.lineTo(q.p10.sx, q.p10.sy);
      ctx.lineTo(q.p11.sx, q.p11.sy);
      ctx.lineTo(q.p01.sx, q.p01.sy);
      ctx.closePath();
      ctx.fillStyle = heatColor(q.avgNorm, 0.84);
      ctx.fill();
      ctx.strokeStyle = "rgba(7, 11, 20, 0.45)";
      ctx.lineWidth = 0.7;
      ctx.stroke();
    }

    // Highlight hovered vertex
    if (this.hoverPt) {
      ctx.fillStyle = "#ffffff";
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(this.hoverPt.sx, this.hoverPt.sy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }

    // HUD hint
    ctx.fillStyle = "rgba(148, 163, 184, 0.75)";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Drag to orbit 3D surface • Scroll to zoom", 12, height - 10);
  }

  _bindEvents() {
    let dragging = false;
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener("mousedown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });

    window.addEventListener("mouseup", () => {
      dragging = false;
    });

    this.canvas.addEventListener("mousemove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      if (dragging) {
        this.yaw += (e.clientX - lastX) * 0.008;
        this.pitch = Math.max(0.22, Math.min(1.35, this.pitch + (e.clientY - lastY) * 0.006));
        lastX = e.clientX;
        lastY = e.clientY;
        this.hoverPt = null;
        hideTooltip();
        this.render();
        return;
      }

      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let best = null;
      let bestD2 = 400;
      for (const pt of this._projected) {
        const dx = pt.sx - mx;
        const dy = pt.sy - my;
        const d2 = dx * dx + dy * dy;
        if (d2 < bestD2) {
          bestD2 = d2;
          best = pt;
        }
      }
      this.hoverPt = best;
      if (best) {
        const mins = best.slot * 15;
        const tStr = `${String(Math.floor(mins / 60)).padStart(2, "0")}:${String(mins % 60).padStart(2, "0")}`;
        const rowLbl = this.rowLabels[best.row] || `Row ${best.row + 1}`;
        showTooltip(e.clientX, e.clientY, `${rowLbl} @ ${tStr} (Slot ${best.slot + 1})`, [
          { label: "Demand", value: `${fmtNum(best.val, 1)} ${this.unit}`, color: "#22d3ee" },
        ]);
      } else {
        hideTooltip();
      }
      if (!this.autoOrbit) this.render();
    });

    this.canvas.addEventListener("mouseleave", () => {
      this.hoverPt = null;
      hideTooltip();
      if (!this.autoOrbit) this.render();
    });

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom = Math.max(0.65, Math.min(1.9, this.zoom - e.deltaY * 0.0008));
        this.render();
      },
      { passive: false }
    );
  }
}

/* ==================== Interactive 3D Substation & Animated Power Flow Twin ==================== */

class Interactive3DGridTwin {
  constructor(canvas) {
    this.canvas = canvas;
    this.yaw = 0.42;
    this.pitch = 0.66;
    this.zoom = 1.0;
    this.autoOrbit = true;
    this.data = null;
    this.smoothLoad = {};
    this.phase = 0;
    this._raf = null;
    this._hitNodes = [];
    this._dragging = false;
    this._bindEvents();
  }

  updateData(tickPayload) {
    this.data = tickPayload;
    if (tickPayload && tickPayload.feeders) {
      for (const f of tickPayload.feeders) {
        if (this.smoothLoad[f.feeder_id] === undefined) {
          this.smoothLoad[f.feeder_id] = f.loading_pct;
        }
      }
    }
  }

  resetCamera() {
    this.yaw = 0.42;
    this.pitch = 0.66;
    this.zoom = 1.0;
  }

  setAutoOrbit(enabled) {
    this.autoOrbit = enabled;
  }

  start() {
    if (this._raf) return;
    const step = () => {
      this.phase = (this.phase + 0.016) % 1000;
      if (this.autoOrbit && !this._dragging && state.activeTab === "live3d") {
        this.yaw += 0.0028;
      }
      if (state.activeTab === "live3d") this.render();
      this._raf = requestAnimationFrame(step);
    };
    this._raf = requestAnimationFrame(step);
  }

  _project(x, y, z, width, height) {
    const cy = Math.cos(this.yaw);
    const sy = Math.sin(this.yaw);
    const cp = Math.cos(this.pitch);
    const sp = Math.sin(this.pitch);

    const x1 = x * cy - y * sy;
    const y1 = x * sy + y * cy;
    const y2 = y1 * cp - z * sp;
    const z2 = y1 * sp + z * cp;

    const cam = 3.8;
    const scale = (cam / Math.max(1.0, cam - y2)) * this.zoom * Math.min(width, height) * 0.33;
    return {
      sx: width * 0.5 + x1 * scale,
      sy: height * 0.60 - z2 * scale,
      depth: y2,
      scale,
    };
  }

  _drawPrism(ctx, cx, cy, halfW, h, width, height, topColor, sideColor, edgeColor) {
    const ptsBot = [
      this._project(cx - halfW, cy - halfW, 0, width, height),
      this._project(cx + halfW, cy - halfW, 0, width, height),
      this._project(cx + halfW, cy + halfW, 0, width, height),
      this._project(cx - halfW, cy + halfW, 0, width, height),
    ];
    const ptsTop = [
      this._project(cx - halfW, cy - halfW, h, width, height),
      this._project(cx + halfW, cy - halfW, h, width, height),
      this._project(cx + halfW, cy + halfW, h, width, height),
      this._project(cx - halfW, cy + halfW, h, width, height),
    ];

    // Draw visible side faces with subtle vertical specular-to-shadow gradient
    const faces = [];
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      const d = (ptsBot[i].depth + ptsBot[j].depth + ptsTop[i].depth + ptsTop[j].depth) * 0.25;
      faces.push({ pts: [ptsBot[i], ptsBot[j], ptsTop[j], ptsTop[i]], depth: d, fill: sideColor });
    }
    faces.sort((a, b) => a.depth - b.depth);
    for (const f of faces) {
      const minY = Math.min(f.pts[0].sy, f.pts[1].sy, f.pts[2].sy, f.pts[3].sy);
      const maxY = Math.max(f.pts[0].sy, f.pts[1].sy, f.pts[2].sy, f.pts[3].sy);
      const grad = ctx.createLinearGradient(0, minY, 0, Math.max(minY + 2, maxY));
      grad.addColorStop(0, f.fill);
      grad.addColorStop(1, "rgba(2, 8, 6, 0.88)");
      ctx.beginPath();
      ctx.moveTo(f.pts[0].sx, f.pts[0].sy);
      for (let k = 1; k < 4; k++) ctx.lineTo(f.pts[k].sx, f.pts[k].sy);
      ctx.closePath();
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = 0.95;
      ctx.stroke();
    }

    ctx.beginPath();
    ctx.moveTo(ptsTop[0].sx, ptsTop[0].sy);
    for (let k = 1; k < 4; k++) ctx.lineTo(ptsTop[k].sx, ptsTop[k].sy);
    ctx.closePath();
    ctx.fillStyle = topColor;
    ctx.fill();
    ctx.strokeStyle = edgeColor;
    ctx.stroke();
    return this._project(cx, cy, h, width, height);
  }

  render() {
    if (!this.canvas || !this.canvas.parentElement) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;

    const { ctx, width, height } = setupCanvas(this.canvas);
    const feeders = this.data ? this.data.feeders : [];

    // Pulsing radial core aura on ground plane
    const centerGround = this._project(0, 0, 0, width, height);
    const auraR = 95 + Math.sin(this.phase * 2.5) * 10;
    const grad = ctx.createRadialGradient(centerGround.sx, centerGround.sy, 8, centerGround.sx, centerGround.sy, auraR);
    grad.addColorStop(0, "rgba(245, 200, 75, 0.22)");
    grad.addColorStop(0.5, "rgba(16, 185, 129, 0.12)");
    grad.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(centerGround.sx, centerGround.sy, auraR, 0, Math.PI * 2);
    ctx.fill();

    // 3D base floor rings & HUD degree ticks
    ctx.strokeStyle = "rgba(245, 200, 75, 0.18)";
    ctx.lineWidth = 1;
    for (let r of [0.55, 1.05, 1.38]) {
      ctx.beginPath();
      for (let a = 0; a <= 48; a++) {
        const ang = (a / 48) * Math.PI * 2;
        const p = this._project(Math.cos(ang) * r, Math.sin(ang) * r, 0, width, height);
        if (a === 0) ctx.moveTo(p.sx, p.sy);
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.stroke();
    }
    ctx.strokeStyle = "rgba(52, 211, 153, 0.28)";
    for (let t = 0; t < 24; t++) {
      const ang = (t / 24) * Math.PI * 2;
      const p1 = this._project(Math.cos(ang) * 1.32, Math.sin(ang) * 1.32, 0, width, height);
      const p2 = this._project(Math.cos(ang) * 1.40, Math.sin(ang) * 1.40, 0, width, height);
      ctx.beginPath();
      ctx.moveTo(p1.sx, p1.sy);
      ctx.lineTo(p2.sx, p2.sy);
      ctx.stroke();
    }

    // Build drawables list (feeders + central busbar + BESS tower) for depth sorting
    const drawables = [];
    const n = feeders.length;
    for (let i = 0; i < n; i++) {
      const f = feeders[i];
      const ang = (i / Math.max(1, n)) * Math.PI * 2 - Math.PI * 0.5;
      const fx = Math.cos(ang) * 1.08;
      const fy = Math.sin(ang) * 1.08;
      const centerP = this._project(fx, fy, 0, width, height);

      // Smoothly interpolate column height
      this.smoothLoad[f.feeder_id] =
        (this.smoothLoad[f.feeder_id] || f.loading_pct) * 0.82 + f.loading_pct * 0.18;

      drawables.push({
        kind: "feeder",
        feeder: f,
        fx,
        fy,
        depth: centerP.depth,
      });
    }

    const hubP = this._project(0, 0, 0, width, height);
    drawables.push({ kind: "hub", depth: hubP.depth });

    const bessP = this._project(0.45, -0.25, 0, width, height);
    drawables.push({ kind: "bess", depth: bessP.depth });

    // Draw connecting feeder lines + animated power flow particles first on ground plane
    const originP = this._project(0, 0, 0.04, width, height);
    for (const d of drawables) {
      if (d.kind !== "feeder") continue;
      const f = d.feeder;
      const endP = this._project(d.fx, d.fy, 0.04, width, height);
      const lineCol = f.is_masked
        ? "rgba(251, 146, 60, 0.68)"
        : f.loading_pct >= 90
        ? "rgba(251, 113, 133, 0.72)"
        : "rgba(245, 200, 75, 0.50)";

      ctx.strokeStyle = lineCol;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(originP.sx, originP.sy);
      ctx.lineTo(endP.sx, endP.sy);
      ctx.stroke();

      // Animated gold/emerald energy flow pulses traveling along 3D line
      const speed = 0.45 + (f.loading_pct / 100.0) * 1.1;
      for (let k = 0; k < 3; k++) {
        const t = (this.phase * speed + k / 3) % 1.0;
        const px = d.fx * t;
        const py = d.fy * t;
        const pp = this._project(px, py, 0.05, width, height);
        ctx.fillStyle = f.is_masked ? "#fb923c" : f.loading_pct >= 90 ? "#fb7185" : "#f5c84b";
        ctx.beginPath();
        ctx.arc(pp.sx, pp.sy, 3.4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // BESS link & directional particles
    if (this.data) {
      const bGround = this._project(0.45, -0.25, 0.04, width, height);
      ctx.strokeStyle = "rgba(16, 185, 129, 0.55)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(originP.sx, originP.sy);
      ctx.lineTo(bGround.sx, bGround.sy);
      ctx.stroke();

      if (Math.abs(this.data.bess_mw) > 0.02) {
        const dir = this.data.bess_mw > 0 ? -1 : 1; // +discharge -> toward hub
        for (let k = 0; k < 2; k++) {
          let t = (this.phase * 1.1 + k * 0.5) % 1.0;
          if (dir < 0) t = 1.0 - t;
          const bp = this._project(0.45 * t, -0.25 * t, 0.05, width, height);
          ctx.fillStyle = this.data.bess_mw > 0 ? "#34d399" : "#f5c84b";
          ctx.beginPath();
          ctx.arc(bp.sx, bp.sy, 3.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // Sort 3D columns back-to-front
    drawables.sort((a, b) => a.depth - b.depth);
    this._hitNodes = [];

    for (const d of drawables) {
      if (d.kind === "hub") {
        const top = this._drawPrism(
          ctx,
          0,
          0,
          0.14,
          0.38,
          width,
          height,
          "rgba(245, 200, 75, 0.90)",
          "rgba(184, 134, 11, 0.68)",
          "#fef08a"
        );
        ctx.fillStyle = "#fef08a";
        ctx.font = "bold 11px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText("33/11kV BUS", top.sx, top.sy - 10);
      } else if (d.kind === "bess") {
        const soc = this.data ? this.data.bess_soc_pct : 50;
        const h = 0.14 + (soc / 100.0) * 0.36;
        const top = this._drawPrism(
          ctx,
          0.45,
          -0.25,
          0.09,
          h,
          width,
          height,
          "rgba(52, 211, 153, 0.88)",
          "rgba(5, 150, 105, 0.68)",
          "#a7f3d0"
        );
        ctx.fillStyle = "#34d399";
        ctx.font = "10.5px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(`BESS ${Math.round(soc)}%`, top.sx, top.sy - 8);
      } else {
        const f = d.feeder;
        const pct = this.smoothLoad[f.feeder_id] || f.loading_pct;
        const h = 0.12 + (Math.min(115, pct) / 100.0) * 0.62;

        let topCol = "rgba(16, 185, 129, 0.86)";
        let sideCol = "rgba(6, 95, 70, 0.70)";
        let edgeCol = "#34d399";
        if (f.is_masked) {
          topCol = "rgba(251, 146, 60, 0.90)";
          sideCol = "rgba(194, 65, 12, 0.68)";
          edgeCol = "#fed7aa";
        } else if (pct >= 90) {
          topCol = "rgba(251, 113, 133, 0.90)";
          sideCol = "rgba(190, 18, 60, 0.68)";
          edgeCol = "#fecdd3";
        } else if (pct >= 75) {
          topCol = "rgba(245, 200, 75, 0.90)";
          sideCol = "rgba(161, 98, 7, 0.68)";
          edgeCol = "#fef08a";
        }

        const top = this._drawPrism(ctx, d.fx, d.fy, 0.085, h, width, height, topCol, sideCol, edgeCol);

        // Pulsing halo ring if masked or perturbed
        if (f.is_masked || f.perturbed) {
          const pulseR = 14 + Math.sin(this.phase * 6) * 4;
          ctx.strokeStyle = f.is_masked ? "#f59e0b" : "#f43f5e";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(top.sx, top.sy, pulseR, 0, Math.PI * 2);
          ctx.stroke();
        }

        ctx.fillStyle = "#e2e8f0";
        ctx.font = "10.5px Consolas, monospace";
        ctx.textAlign = "center";
        ctx.fillText(f.feeder_id.replace("FDR_11KV_", "F"), top.sx, top.sy - 10);
        this._hitNodes.push({ sx: top.sx, sy: top.sy, feeder: f });
      }
    }

    ctx.fillStyle = "rgba(156, 179, 168, 0.85)";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText("Drag to orbit • Scroll to zoom • Click a 3D feeder tower to target", 12, height - 10);
  }

  _bindEvents() {
    let lastX = 0;
    let lastY = 0;
    let moved = false;

    this.canvas.addEventListener("mousedown", (e) => {
      this._dragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("mouseup", () => {
      this._dragging = false;
    });
    this.canvas.addEventListener("click", (e) => {
      if (moved) return;
      const rect = this.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      for (const node of this._hitNodes) {
        if ((node.sx - mx) ** 2 + (node.sy - my) ** 2 < 520) {
          const sel = $("#rtInjectFeeder");
          if (sel) sel.value = node.feeder.feeder_id;
          break;
        }
      }
    });
    this.canvas.addEventListener("mousemove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      if (this._dragging) {
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        if (Math.abs(dx) + Math.abs(dy) > 2) moved = true;
        this.yaw += dx * 0.008;
        this.pitch = Math.max(0.24, Math.min(1.32, this.pitch + dy * 0.006));
        lastX = e.clientX;
        lastY = e.clientY;
        hideTooltip();
        return;
      }
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      let hit = null;
      for (const node of this._hitNodes) {
        if ((node.sx - mx) ** 2 + (node.sy - my) ** 2 < 520) {
          hit = node.feeder;
          break;
        }
      }
      if (hit) {
        showTooltip(e.clientX, e.clientY, `${hit.feeder_id} (${hit.substation_zone})`, [
          { label: "Live Load", value: `${fmtNum(hit.effective_kw, 1)} kW (${hit.loading_pct}%)`, color: "#f5c84b" },
          { label: "P50 Forecast", value: `${fmtNum(hit.p50_kw, 1)} kW`, color: "#34d399" },
          { label: "Telemetry", value: hit.is_masked ? "MASKED (Fallback P50)" : "Live Meter OK", color: hit.is_masked ? "#fb923c" : "#34d399" },
        ]);
      } else {
        hideTooltip();
      }
    });
    this.canvas.addEventListener("mouseleave", hideTooltip);
    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        this.zoom = Math.max(0.65, Math.min(1.85, this.zoom - e.deltaY * 0.0008));
      },
      { passive: false }
    );
  }
}

/* ==================== Tab & View Rendering ==================== */

function switchTab(tabName) {
  state.activeTab = tabName;
  $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));

  const titles = {
    overview: ["Substation & 11kV Fleet Overview", "Reconstructing masked 15-minute feeder telemetry into probabilistic supply, 3D load surfaces & DAM+BESS procurement"],
    live3d: ["3D Grid Twin & Live SCADA", "Interactive 3D substation power flow, real-time 15-min telemetry feeding, and contingency injection"],
    feeder: ["Feeder Deep Dive & Diagnostics", "365-day historical scrubber, per-slot (1–96) error explorer, Ridge alpha tuning & weekly 3D load terrain"],
    ml: ["ML & PyTorch Dilated 1D-CNN Studio", "Multi-feeder Temporal Convolutional Network (Conv1d + SE Attention), GBRT trees & inverse-WAPE stacked ensemble"],
    procurement: ["Utility Power Procurement & BESS", "Optimize PPA baseload, ToD Day-Ahead Market bids, battery peak-shaving & multi-day schedules"],
    datalab: ["Data Integrity & Masking Lab", "Evaluate model resilience under meter dropouts or ingest custom masked 11kV feeder CSV telemetry"],
  };
  $("#pageTitle").textContent = titles[tabName][0];
  $("#pageSubtitle").textContent = titles[tabName][1];

  requestAnimationFrame(() => {
    if (tabName === "overview" && state.overview) renderOverviewCharts();
    if (tabName === "live3d") {
      if (!state.twin3d) {
        state.twin3d = new Interactive3DGridTwin($("#chart3DTopology"));
      }
      state.twin3d.start();
      if (!state.rtLatest) {
        seedRealtimeBuffer().then(() => {
          if (!state.rtPlaying) startRealtimeFeed();
        });
      } else if (!state.rtPlaying) {
        startRealtimeFeed();
      }
    }
    if (tabName === "feeder" && state.feederDetail) renderFeederCharts();
    if (tabName === "ml") renderMlStudio();
    if (tabName === "procurement" && state.procurement) renderProcurementView();
  });
}

function renderOverview() {
  const ov = state.overview;
  const k = ov.fleet_kpis;
  const procSum = ov.procurement.summary;

  $("#sidebarSource").textContent = ov.dataset_source;
  $("#sidebarLatency").textContent = `${ov.train_duration_ms} ms`;
  $("#sidebarExtraMask").textContent = `+${ov.extra_mask_rate_pct}%`;

  $("#kpiFeeders").textContent = `${k.feeder_count} Feeders`;
  $("#kpiSlotsSub").textContent = `${k.slots_per_feeder.toLocaleString()} slots / feeder`;

  $("#kpiMaskedSlots").textContent = `${k.total_masked_slots.toLocaleString()} (${k.avg_masked_pct}%)`;
  $("#kpiImpMape").textContent =
    k.avg_imputation_mape !== null ? `Imputation Recovery MAPE: ${k.avg_imputation_mape}%` : "Uploaded Masked Telemetry";

  const ensWape = k.avg_ensemble_wape !== undefined ? k.avg_ensemble_wape : k.avg_ridge_wape;
  $("#kpiWape").textContent = `${ensWape}%`;
  const impPts = (k.avg_naive_wape - ensWape).toFixed(2);
  $("#kpiWapeSub").textContent = `1D-CNN ${k.avg_cnn_wape ?? ensWape}% · Naive ${k.avg_naive_wape}% (-${impPts} pp)`;

  $("#kpiGridPeak").textContent = `${procSum.peak_p50_mw} / ${procSum.peak_p90_mw} MW`;
  $("#kpiSavingsSub").textContent = `Est. Daily Savings: ${fmtCurrency(procSum.daily_savings)}`;

  const riskEl = $("#riskList");
  const topAlerts = ov.procurement.feeder_alerts.slice(0, 4);
  const restCount = Math.max(0, ov.procurement.feeder_alerts.length - topAlerts.length);
  riskEl.innerHTML =
    topAlerts
      .map((a) => {
        const badgeCls =
          a.risk_level === "CRITICAL" ? "badge-critical" : a.risk_level === "ELEVATED" ? "badge-elevated" : "badge-nominal";
        const barColor =
          a.risk_level === "CRITICAL" ? "var(--rose)" : a.risk_level === "ELEVATED" ? "var(--amber)" : "var(--emerald)";
        return `
          <div class="risk-item" data-fid="${a.feeder_id}">
            <div class="risk-top">
              <div>
                <strong class="mono">${a.feeder_id}</strong>
                <div style="font-size:11.5px;color:var(--text-muted)">${a.inferred_archetype} &bull; Peak @ ${a.peak_time}</div>
              </div>
              <span class="badge ${badgeCls}">${a.risk_level} (${a.loading_pct_p90}%)</span>
            </div>
            <div class="risk-bar-bg">
              <div class="risk-bar-fill" style="width:${Math.min(100, a.loading_pct_p90)}%;background:${barColor}"></div>
            </div>
          </div>
        `;
      })
      .join("") +
    (restCount > 0
      ? `<div class="risk-summary-foot"><span>+${restCount} remaining feeders all NOMINAL</span><span class="mono accent-emerald">100% Monitored</span></div>`
      : "");

  $$("#riskList .risk-item").forEach((el) => {
    el.onclick = () => openFeederDeepDive(el.dataset.fid);
  });

  // Substation Zone summary pills inside Fleet Directory modal
  const zoneTotals = {};
  for (const f of ov.feeders) {
    if (!zoneTotals[f.substation_zone]) zoneTotals[f.substation_zone] = { count: 0, peakKw: 0 };
    zoneTotals[f.substation_zone].count += 1;
    zoneTotals[f.substation_zone].peakKw += f.peak_kw;
  }
  $("#fleetZonePills").innerHTML = Object.entries(zoneTotals)
    .map(([zone, info]) => `<span class="zone-pill"><span>${zone}</span><strong>${info.count} FDR</strong><span>${(info.peakKw / 1000).toFixed(2)} MW</span></span>`)
    .join("");

  $("#overviewTableBody").innerHTML = ov.feeders
    .map((f) => {
      const impTxt = f.imputation_mape !== null ? `${f.imputation_mape}%` : "N/A";
      return `
        <tr class="clickable-row" data-fid="${f.feeder_id}">
          <td class="mono"><strong>${f.feeder_id}</strong><div style="font-size:11px;color:var(--text-muted)">${f.substation_zone}</div></td>
          <td><span class="badge badge-tag">${f.inferred_archetype}</span></td>
          <td class="mono"><strong>${fmtNum(f.peak_kw, 0)}</strong> / ${fmtNum(f.rated_kw, 0)} kW</td>
          <td class="mono">${(f.load_factor * 100).toFixed(1)}%</td>
          <td class="mono accent-amber">${f.masked_pct}%</td>
          <td class="mono">${impTxt}</td>
          <td class="mono accent-cyan"><strong>${f.ridge_wape}%</strong> <span style="color:var(--text-muted);font-size:11px">(vs ${f.naive_wape}%)</span></td>
          <td>${makeSparklineSvg(f.typical_day_curve)}</td>
          <td><button class="btn btn-ghost btn-sm inspect-btn" data-fid="${f.feeder_id}">Inspect</button></td>
        </tr>
      `;
    })
    .join("");

  $$("#overviewTableBody tr").forEach((row) => {
    row.onclick = () => {
      closeFleetModal();
      openFeederDeepDive(row.dataset.fid);
    };
  });

  const optsHtml = ov.feeders.map((f) => `<option value="${f.feeder_id}">${f.feeder_id} — ${f.inferred_archetype}</option>`).join("");
  $("#feederSelect").innerHTML = optsHtml;
  $("#rtInjectFeeder").innerHTML = optsHtml;
  $("#mlFeederSelect").innerHTML = optsHtml;
  if (!state.selectedFeederId || !ov.feeders.some((f) => f.feeder_id === state.selectedFeederId)) {
    state.selectedFeederId = ov.feeders[0].feeder_id;
  }
  $("#feederSelect").value = state.selectedFeederId;
  $("#mlFeederSelect").value = state.selectedFeederId;

  if (state.selectedProcFeeders.size === 0) {
    ov.feeders.forEach((f) => state.selectedProcFeeders.add(f.feeder_id));
  } else {
    const validIds = new Set(ov.feeders.map((f) => f.feeder_id));
    state.selectedProcFeeders = new Set([...state.selectedProcFeeders].filter((id) => validIds.has(id)));
    if (state.selectedProcFeeders.size === 0) ov.feeders.forEach((f) => state.selectedProcFeeders.add(f.feeder_id));
  }
  renderProcChips();

  if (state.activeTab === "overview") renderOverviewCharts();
  renderDataLab();
}

function renderDataLab() {
  const ov = state.overview;
  if (!ov) return;
  const k = ov.fleet_kpis;
  const totalPts = k.total_telemetry_points || k.feeder_count * k.slots_per_feeder;
  const nanSlots = k.total_nan_slots !== undefined ? k.total_nan_slots : k.total_masked_slots;
  const freezeSlots = k.total_freeze_slots !== undefined ? k.total_freeze_slots : 0;

  $("#labForensicsKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Total Telemetry Points</div>
      <div class="kpi-value mono accent-cyan">${totalPts.toLocaleString()}</div>
      <div class="kpi-sub">${k.feeder_count} feeders &times; ${k.slots_per_feeder.toLocaleString()} slots</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Dropout / Masked Slots</div>
      <div class="kpi-value mono accent-amber">${nanSlots.toLocaleString()}</div>
      <div class="kpi-sub">${k.avg_masked_pct}% fleet masking rate</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Frozen-Meter Glitches</div>
      <div class="kpi-value mono">${freezeSlots.toLocaleString()}</div>
      <div class="kpi-sub">Caught via &ge;6-slot flatline detector</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Imputation Recovery MAPE</div>
      <div class="kpi-value mono accent-emerald">${k.avg_imputation_mape !== null ? k.avg_imputation_mape + "%" : "N/A"}</div>
      <div class="kpi-sub">Pipeline Fit Latency: ${ov.train_duration_ms} ms</div>
    </div>
  `;

  $("#labForensicsBody").innerHTML = ov.feeders
    .map((f) => {
      const nanS = f.nan_slots !== undefined ? f.nan_slots : f.masked_slots;
      const frzS = f.freeze_slots !== undefined ? f.freeze_slots : 0;
      const impMape = f.imputation_mape !== null ? `${f.imputation_mape}%` : "N/A";
      const impRmse = f.imputation_rmse_kw !== null && f.imputation_rmse_kw !== undefined ? `${f.imputation_rmse_kw} kW` : "N/A";
      return `
        <tr>
          <td class="mono"><strong>${f.feeder_id}</strong></td>
          <td class="mono">${(f.total_slots || k.slots_per_feeder).toLocaleString()}</td>
          <td class="mono accent-amber">${nanS.toLocaleString()}</td>
          <td class="mono">${frzS.toLocaleString()}</td>
          <td class="mono"><strong>${f.masked_pct}%</strong></td>
          <td class="mono accent-emerald">${impMape}</td>
          <td class="mono">${impRmse}</td>
          <td class="mono accent-cyan">${f.ridge_wape}%</td>
        </tr>
      `;
    })
    .join("");
}

function openFleetModal() {
  $("#fleetModalOverlay").classList.remove("hidden");
}

function closeFleetModal() {
  $("#fleetModalOverlay").classList.add("hidden");
}

function renderOverviewCharts() {
  const sched = state.overview.procurement.schedule;
  renderLineBandChart($("#chartOverviewAgg"), {
    labels: sched.map((s) => s.timestamp),
    unit: "MW",
    band: {
      low: sched.map((s) => s.p10_mw),
      high: sched.map((s) => s.p90_mw),
      fill: "rgba(245, 200, 75, 0.16)",
    },
    series: [
      { name: "P50 Forecast", data: sched.map((s) => s.p50_mw), color: "#f5c84b", width: 2.4 },
      { name: "Total Scheduled Bid", data: sched.map((s) => s.total_bid_mw), color: "#34d399", width: 1.9, dashed: true },
    ],
  });

  if (!state.overview3d) {
    state.overview3d = new Interactive3DSurface($("#chartFleet3DSurface"));
    state.overview3d.setAutoOrbit(true);
  }
  state.overview3d.setData(
    state.overview.feeders.map((f) => f.next_24h_p50),
    state.overview.feeders.map((f) => f.feeder_id),
    "kW"
  );
}

/* ==================== Real-Time SCADA Stream & 3D Twin ==================== */

function buildFallbackRealtimeTick(slotIdx, extraPayload = {}) {
  if (!state.overview || !state.overview.feeders || !state.overview.procurement) return null;
  const sched = state.overview.procurement.schedule;
  const idx = ((slotIdx % sched.length) + sched.length) % sched.length;
  const row = sched[idx];
  const injFid = extraPayload.inject_feeder || null;

  const feeders = state.overview.feeders.map((f) => {
    const p50 = Number(f.next_24h_p50[idx] ?? f.mean_kw);
    const p90 = Number(f.next_24h_p90[idx] ?? p50 * 1.06);
    const isInj = injFid === f.feeder_id;
    const isMasked = isInj && extraPayload.force_mask ? true : false;
    const spikeMul = isInj && extraPayload.spike_pct ? 1 + Number(extraPayload.spike_pct) / 100 : 1;
    const jitter = 1 + (Math.sin(idx * 1.7 + f.feeder_id.charCodeAt(f.feeder_id.length - 1)) * 0.015);
    const effectiveKw = isMasked ? Math.round(p50 * 10) / 10 : Math.round(p50 * spikeMul * jitter * 10) / 10;
    return {
      feeder_id: f.feeder_id,
      substation_zone: f.substation_zone,
      archetype: f.inferred_archetype,
      rated_kw: f.rated_kw,
      p50_kw: Math.round(p50 * 10) / 10,
      p90_kw: Math.round(p90 * 10) / 10,
      observed_kw: isMasked ? null : effectiveKw,
      effective_kw: effectiveKw,
      is_masked: isMasked,
      loading_pct: Math.round((effectiveKw / Math.max(f.rated_kw, 1)) * 1000) / 10,
      perturbed: isInj,
    };
  });

  const totalEffMw = feeders.reduce((acc, f) => acc + f.effective_kw, 0) / 1000;
  return {
    cursor: idx,
    horizon_slots: sched.length,
    timestamp: row.timestamp,
    slot_of_day: row.slot,
    day_index: 1,
    total_effective_mw: Math.round(totalEffMw * 1000) / 1000,
    total_p50_mw: row.p50_mw,
    base_ppa_mw: row.base_ppa_mw,
    dam_bid_mw: row.dam_bid_mw,
    reserve_mw: row.reserve_mw,
    bess_mw: row.bess_mw,
    bess_soc_pct: row.bess_soc_pct,
    dam_price_mwh: row.dam_price_mwh,
    feeders,
  };
}

async function seedRealtimeBuffer() {
  if (state.rtHistory.length >= 8) return;
  for (let i = 0; i < 8; i++) {
    await stepRealtimeTick({ advance: true });
  }
}

async function stepRealtimeTick(extraPayload = {}) {
  let tick = null;
  try {
    tick = await apiPost("/api/realtime/tick", {
      confidence_tier: $("#procConfidence") ? $("#procConfidence").value : "p75",
      use_tod_pricing: $("#todPricingToggle") ? $("#todPricingToggle").value === "true" : true,
      bess_capacity_mwh: $("#bessCapMw") ? Number($("#bessCapMw").value) : 6.0,
      bess_power_mw: $("#bessPowerMw") ? Number($("#bessPowerMw").value) : 2.0,
      ...extraPayload,
    });
  } catch (err) {
    // Graceful local SCADA simulation fallback if backend is older or temporarily unreachable
    const nextCursor = extraPayload.reset
      ? 0
      : state.rtLatest
      ? state.rtLatest.cursor + (extraPayload.advance === false ? 0 : 1)
      : 0;
    tick = buildFallbackRealtimeTick(nextCursor, extraPayload);
    if (!tick) {
      console.error("Realtime tick failed:", err);
      return;
    }
  }

  state.rtLatest = tick;
  state.rtHistory.push(tick);
  if (state.rtHistory.length > 48) state.rtHistory.shift();

  if (!state.twin3d) {
    state.twin3d = new Interactive3DGridTwin($("#chart3DTopology"));
  }
  state.twin3d.updateData(tick);
  if (state.activeTab === "live3d") state.twin3d.start();
  renderRealtimeView();
}

function startRealtimeFeed() {
  stopRealtimeFeed();
  state.rtPlaying = true;
  $("#btnRtToggle").textContent = "Pause Feed";
  $("#sidebarRtClock").textContent = "Streaming";
  state.rtTimer = setInterval(() => {
    if (state.activeTab === "live3d") stepRealtimeTick({ advance: true });
  }, state.rtIntervalMs);
}

function stopRealtimeFeed() {
  state.rtPlaying = false;
  if (state.rtTimer) {
    clearInterval(state.rtTimer);
    state.rtTimer = null;
  }
  $("#btnRtToggle").textContent = "Resume Feed";
  $("#sidebarRtClock").textContent = "Paused";
}

function renderRealtimeView() {
  const rt = state.rtLatest;
  if (!rt) return;

  $("#rtTimestampBadge").textContent = `${rt.timestamp.replace("T", " ")} | Day ${rt.day_index} Slot #${rt.slot_of_day}/96`;
  $("#sidebarRtClock").textContent = rt.timestamp.slice(11, 16);
  $("#hudBusMw").textContent = `${rt.total_effective_mw.toFixed(2)} MW`;
  $("#hudBessSoc").textContent = `${rt.bess_soc_pct.toFixed(0)}%`;

  // Push structured SCADA events into live audit log
  const timeTag = rt.timestamp.slice(11, 16);
  for (const f of rt.feeders) {
    if (f.is_masked) {
      state.rtEvents.unshift({ cls: "warn", time: timeTag, msg: `${f.feeder_id} meter masked → imputed ${fmtNum(f.effective_kw, 0)} kW (P50)` });
    } else if (f.loading_pct >= 90) {
      state.rtEvents.unshift({ cls: "alert", time: timeTag, msg: `${f.feeder_id} thermal alert (${f.loading_pct}% @ ${fmtNum(f.effective_kw, 0)} kW)` });
    }
  }
  if (Math.abs(rt.bess_mw) > 0.25) {
    const verb = rt.bess_mw > 0 ? `BESS discharging +${rt.bess_mw.toFixed(2)} MW (ToD ₹${Math.round(rt.dam_price_mwh)})` : `BESS charging ${rt.bess_mw.toFixed(2)} MW`;
    state.rtEvents.unshift({ cls: "bess", time: timeTag, msg: verb });
  }
  if (state.rtEvents.length > 18) state.rtEvents.length = 18;
  $("#rtEventLog").innerHTML =
    state.rtEvents.length > 0
      ? state.rtEvents
          .map(
            (ev) => `
          <div class="event-item ${ev.cls}">
            <span class="mono" style="font-size:10.5px;color:var(--gold)">[${ev.time}]</span>
            <span>${ev.msg}</span>
          </div>`
          )
          .join("")
      : `<div class="event-item"><span class="mono" style="font-size:10.5px;color:var(--gold)">[${timeTag}]</span><span>All 8 11kV feeders operating nominally within envelope.</span></div>`;

  $("#rtKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Live Grid Load</div>
      <div class="kpi-value mono accent-cyan">${rt.total_effective_mw.toFixed(2)} MW</div>
      <div class="kpi-sub">P50 Target: ${rt.total_p50_mw.toFixed(2)} MW</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Active PPA + DAM</div>
      <div class="kpi-value mono">${rt.base_ppa_mw.toFixed(2)} / ${rt.dam_bid_mw.toFixed(2)} MW</div>
      <div class="kpi-sub">Reserve: ${rt.reserve_mw.toFixed(2)} MW</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">ToD Clearing Price</div>
      <div class="kpi-value mono accent-amber">₹${Math.round(rt.dam_price_mwh)}</div>
      <div class="kpi-sub">per MWh (Slot #${rt.slot_of_day})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">BESS Dispatch / SoC</div>
      <div class="kpi-value mono accent-emerald">${rt.bess_mw >= 0 ? "+" : ""}${rt.bess_mw.toFixed(2)} MW</div>
      <div class="kpi-sub">Battery SoC: ${rt.bess_soc_pct.toFixed(1)}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Live Masked Nodes</div>
      <div class="kpi-value mono ${rt.feeders.some((f) => f.is_masked) ? "accent-amber" : "accent-emerald"}">${rt.feeders.filter((f) => f.is_masked).length} / ${rt.feeders.length}</div>
      <div class="kpi-sub">Auto-imputed in real time</div>
    </div>
  `;

  $("#rtFeederFeedList").innerHTML = rt.feeders
    .map((f) => {
      const badgeCls = f.is_masked
        ? "badge-elevated"
        : f.loading_pct >= 90
        ? "badge-critical"
        : f.loading_pct >= 75
        ? "badge-tag"
        : "badge-nominal";
      const statusTxt = f.is_masked ? "MASKED → IMPUTED" : `${f.loading_pct}% LOAD`;
      return `
        <div class="risk-item">
          <div class="risk-top">
            <div>
              <strong class="mono">${f.feeder_id}</strong>
              <div style="font-size:11px;color:var(--text-muted)">${f.archetype}</div>
            </div>
            <span class="badge ${badgeCls}">${statusTxt}</span>
          </div>
          <div style="display:flex;justify-content:space-between;font-size:12px" class="mono">
            <span>Live: <strong class="accent-cyan">${fmtNum(f.effective_kw, 0)} kW</strong></span>
            <span style="color:var(--text-muted)">P50: ${fmtNum(f.p50_kw, 0)} kW</span>
          </div>
        </div>
      `;
    })
    .join("");

  if (state.rtHistory.length > 0) {
    renderLineBandChart($("#chartRealtimeStream"), {
      labels: state.rtHistory.map((h) => h.timestamp),
      unit: "MW",
      series: [
        { name: "Live Grid Demand", data: state.rtHistory.map((h) => h.total_effective_mw), color: "#f5c84b", width: 2.4 },
        { name: "P50 Forecast", data: state.rtHistory.map((h) => h.total_p50_mw), color: "#34d399", width: 1.8, dashed: true },
        { name: "Base PPA Floor", data: state.rtHistory.map((h) => h.base_ppa_mw), color: "#fb923c", width: 1.5, dashed: true },
      ],
    });
  }
}

/* ==================== Feeder Deep Dive & Diagnostics ==================== */

async function openFeederDeepDive(feederId) {
  state.selectedFeederId = feederId;
  state.histDayIdx = null;
  $("#feederSelect").value = feederId;
  switchTab("feeder");
  await loadFeederDetail();
}

async function loadFeederDetail() {
  if (!state.selectedFeederId) return;
  setStatus(`Loading ${state.selectedFeederId}...`, true);
  const q = state.histDayIdx !== null ? `&day_idx=${state.histDayIdx}` : "";
  state.feederDetail = await apiGet(`/api/feeder?id=${encodeURIComponent(state.selectedFeederId)}${q}`);
  state.histDayIdx = state.feederDetail.inspector_day.day_idx;
  $("#btnExportFeeder").href = `/api/export/forecast.csv?id=${encodeURIComponent(state.selectedFeederId)}`;

  const alpha = state.feederDetail.metrics.ridge_alpha || 14.0;
  $("#alphaSlider").value = alpha;
  $("#alphaVal").textContent = Number(alpha).toFixed(1);

  renderFeederDetail();
  setStatus("Model Ready", false);
}

function renderFeederDetail() {
  const fd = state.feederDetail;
  if (!fd) return;
  const p = fd.profile;
  const m = fd.metrics;
  const ms = fd.masking_stats;

  $("#feederSummaryStrip").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Inferred Profile</div>
      <div class="kpi-value" style="font-size:16px;color:var(--indigo)">${p.inferred_archetype}</div>
      <div class="kpi-sub">Peak @ ${p.typical_peak_time} | Wknd ${p.weekend_delta_pct > 0 ? "+" : ""}${p.weekend_delta_pct}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Rated Capacity</div>
      <div class="kpi-value mono">${fmtNum(fd.rated_kw, 0)} kW</div>
      <div class="kpi-sub">${fmtNum(fd.rated_kva, 0)} kVA @ ${fd.power_factor} PF</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Masked Telemetry</div>
      <div class="kpi-value mono accent-amber">${ms.masked_pct}%</div>
      <div class="kpi-sub">${ms.nan_slots} dropouts + ${ms.freeze_slots} frozen</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Ensemble WAPE (α=${m.ridge_alpha})</div>
      <div class="kpi-value mono accent-cyan">${(m.ensemble ? m.ensemble.wape_pct : m.ridge.wape_pct)}%</div>
      <div class="kpi-sub">CNN: ${m.cnn ? m.cnn.wape_pct : m.ridge.wape_pct}% | Naive: ${m.naive.wape_pct}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Max 15m Ramp</div>
      <div class="kpi-value mono">${fmtNum(p.max_15m_ramp_kw, 0)} kW</div>
      <div class="kpi-sub">Load Factor: ${(p.load_factor * 100).toFixed(1)}%</div>
    </div>
  `;

  const impMapeStr = ms.imputation_mape !== null ? `${ms.imputation_mape}% MAPE` : "Uploaded CSV";
  const impRmseStr = ms.imputation_rmse_kw !== null ? `${ms.imputation_rmse_kw} kW RMSE` : "Unlabeled";
  $("#feederIntelPanel").innerHTML = `
    <div class="panel-header">
      <div>
        <h2 class="panel-title">Executive Feeder Intelligence Brief &mdash; ${fd.feeder_id}</h2>
        <p class="panel-sub">Behavioral signature inferred solely from anonymized 1-year 15-min telemetry (${fd.substation_zone})</p>
      </div>
      <span class="badge badge-tag">${p.inferred_archetype}</span>
    </div>
    <div class="intel-grid">
      <div class="intel-cell">
        <div class="intel-cell-label">Demand Range (Min / Mean / Peak)</div>
        <div class="intel-cell-val mono">${fmtNum(p.min_kw, 0)} / ${fmtNum(p.mean_kw, 0)} / <span class="accent-cyan">${fmtNum(p.peak_kw, 0)} kW</span></div>
        <div class="intel-cell-sub">P95 Load: ${fmtNum(p.p95_kw, 0)} kW (${p.utilization_pct}% of rated)</div>
      </div>
      <div class="intel-cell">
        <div class="intel-cell-label">Peak-to-Avg &amp; Weekend Shift</div>
        <div class="intel-cell-val mono">${p.peak_to_avg_ratio}x PAR &bull; ${p.weekend_delta_pct > 0 ? "+" : ""}${p.weekend_delta_pct}%</div>
        <div class="intel-cell-sub">Typical Daily Peak @ ${p.typical_peak_time}</div>
      </div>
      <div class="intel-cell">
        <div class="intel-cell-label">Masking Reconstruction Quality</div>
        <div class="intel-cell-val mono accent-emerald">${impMapeStr}</div>
        <div class="intel-cell-sub">${impRmseStr} across ${ms.masked_slots.toLocaleString()} masked slots</div>
      </div>
      <div class="intel-cell">
        <div class="intel-cell-label">Model Gain vs Naive Baseline</div>
        <div class="intel-cell-val mono accent-cyan">-${m.wape_improvement_pct} pp WAPE</div>
        <div class="intel-cell-sub">Ridge ${m.ridge.wape_pct}% vs Naive ${m.naive.wape_pct}%</div>
      </div>
    </div>
  `;

  if (state.activeTab === "feeder") renderFeederCharts();
}

function renderFeederCharts() {
  const fd = state.feederDetail;
  if (!fd) return;

  // 365-Day Historical Scrubber
  $("#scrubberSelectedLabel").textContent = `Day ${fd.inspector_day.day_idx + 1} (${fd.inspector_day.date})`;
  renderYearScrubber($("#chartYearScrubber"), fd.daily_summary, fd.inspector_day.day_idx, async (dayIdx) => {
    if (dayIdx === state.histDayIdx) return;
    state.histDayIdx = dayIdx;
    await loadFeederDetail();
  });

  // 15-Min Forecast Chart
  const hDays = Number($("#horizonSelect").value || 7);
  const hSlots = Math.min(fd.forecast.timestamps.length, hDays * 96);
  renderLineBandChart($("#chartFeederForecast"), {
    labels: fd.forecast.timestamps.slice(0, hSlots),
    unit: "kW",
    threshold: fd.rated_kw,
    thresholdLabel: `Rated ${Math.round(fd.rated_kw)} kW`,
    band: {
      low: fd.forecast.p10_kw.slice(0, hSlots),
      high: fd.forecast.p90_kw.slice(0, hSlots),
      fill: "rgba(245, 200, 75, 0.16)",
    },
    series: [{ name: "P50 Forecast", data: fd.forecast.p50_kw.slice(0, hSlots), color: "#f5c84b", width: 2.2 }],
  });

  // Backtest Chart (multi-model overlay)
  const btDays = Number($("#backtestDaysSelect").value || 7);
  const btSlots = Math.min(fd.backtest.timestamps.length, btDays * 96);
  const start = fd.backtest.timestamps.length - btSlots;
  const btMode = $("#btModelSelect") ? $("#btModelSelect").value : "all";
  const ensW = fd.metrics.ensemble ? fd.metrics.ensemble.wape_pct : fd.metrics.ridge.wape_pct;
  const cnnW = fd.metrics.cnn ? fd.metrics.cnn.wape_pct : fd.metrics.ridge.wape_pct;
  $("#backtestSub").textContent = `Out-of-sample (${btDays}d) • Ensemble ${ensW}% | 1D-CNN ${cnnW}% | Ridge ${fd.metrics.ridge.wape_pct}% | Naive ${fd.metrics.naive.wape_pct}%`;

  const btSeries = [
    { name: "Actual / Imputed", data: fd.backtest.imputed_kw.slice(start), color: "#34d399", width: 2.1 },
  ];
  if (btMode === "all" || btMode === "ensemble") {
    btSeries.push({ name: "Stacked Ensemble", data: fd.backtest.predicted_kw.slice(start), color: "#f5c84b", width: 2.0 });
  }
  if ((btMode === "all" || btMode === "cnn") && fd.backtest.cnn_kw) {
    btSeries.push({ name: "PyTorch 1D-CNN", data: fd.backtest.cnn_kw.slice(start), color: "#38bdf8", width: 1.7 });
  }
  if (btMode === "gbrt" && fd.backtest.gbrt_kw) {
    btSeries.push({ name: "GBRT Trees", data: fd.backtest.gbrt_kw.slice(start), color: "#fb923c", width: 1.8 });
  }
  if ((btMode === "all" || btMode === "ridge") && fd.backtest.ridge_kw) {
    btSeries.push({ name: "Ridge Linear", data: fd.backtest.ridge_kw.slice(start), color: "#c084fc", width: 1.4, dashed: true });
  }
  btSeries.push({ name: "Seasonal Naive", data: fd.backtest.naive_kw.slice(start), color: "#64748b", width: 1.3, dashed: true });

  renderLineBandChart($("#chartBacktest"), {
    labels: fd.backtest.timestamps.slice(start),
    unit: "kW",
    maskedFlags: fd.backtest.is_masked.slice(start),
    series: btSeries,
  });

  // Masked Imputation Inspector
  const insp = fd.inspector_day;
  $("#inspectorDateBadge").textContent = insp.date;
  $("#inspectorSub").textContent = `${insp.masked_slots_in_day} masked/frozen slots reconstructed on ${insp.date} (rose columns)`;
  const inspSeries = [
    { name: "Imputed Output", data: insp.imputed_kw, color: "#f5c84b", width: 2.2 },
    { name: "Raw Meter", data: insp.raw_masked_kw, color: "#34d399", width: 1.8 },
  ];
  if (insp.true_kw) inspSeries.push({ name: "Ground Truth", data: insp.true_kw, color: "#fb923c", width: 1.5, dashed: true });
  renderLineBandChart($("#chartImputation"), {
    labels: insp.timestamps,
    unit: "kW",
    maskedFlags: insp.is_masked,
    series: inspSeries,
  });

  // Diagnostics: Per-Slot Error & Bias
  const diag = fd.diagnostics;
  if (diag) {
    $("#worstSlotsBadges").innerHTML = diag.worst_slots
      .slice(0, 3)
      .map((w) => `<span class="badge badge-elevated">${w.time} (${w.mae_kw} kW)</span>`)
      .join("");

    const slotLabels = Array.from({ length: 96 }, (_, s) => {
      const m = s * 15;
      return `${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`;
    });
    renderLineBandChart($("#chartSlotDiagnostics"), {
      labels: slotLabels,
      unit: "kW",
      allowNegative: true,
      series: [
        { name: "Slot MAE", data: diag.slot_mae_kw, color: "#f5c84b", width: 2.0 },
        { name: "Signed Bias", data: diag.slot_bias_kw, color: "#34d399", width: 1.6 },
      ],
    });

    // Residual Histogram
    renderBarChart(
      $("#chartResidualHist"),
      diag.residual_histogram.map((b) => `${Math.round(b.bin_start)}`),
      diag.residual_histogram.map((b) => b.count),
      diag.residual_histogram.map((b) => (b.bin_start + b.bin_end >= 0 ? "rgba(245,200,75,0.75)" : "rgba(52,211,153,0.72)")),
      "slots",
      "Residual ~"
    );

    // Alpha Sweep Curve
    renderLineBandChart($("#chartAlphaSweep"), {
      labels: diag.alpha_sweep.map((a) => `α=${a.alpha}`),
      unit: "%",
      series: [{ name: "Backtest WAPE", data: diag.alpha_sweep.map((a) => a.wape_pct), color: "#10b981", width: 2.2 }],
    });
  }

  // 2D Heatmap & 3D Weekly Load Surface
  renderHeatmap($("#chartHeatmap"), fd.heatmap_7x96);

  if (!state.feeder3d) {
    state.feeder3d = new Interactive3DSurface($("#chartFeeder3DSurface"));
  }
  state.feeder3d.setData(fd.heatmap_7x96, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], "kW");
}

/* ==================== ML & Deep CNN Studio ==================== */

class CnnPipelineVisualizer {
  constructor(canvas) {
    this.canvas = canvas;
    this.phase = 0;
    this.fd = null;
    this._raf = null;
  }

  setFeeder(fd) {
    this.fd = fd;
    this.render();
  }

  start() {
    if (this._raf) return;
    const tick = () => {
      this.phase = (this.phase + 0.0045) % 1.0;
      if (state.activeTab === "ml") this.render();
      this._raf = requestAnimationFrame(tick);
    };
    this._raf = requestAnimationFrame(tick);
  }

  render() {
    if (!this.canvas || !this.canvas.parentElement || !this.fd) return;
    const rect = this.canvas.parentElement.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;

    const { ctx, width, height } = setupCanvas(this.canvas);
    const ml = this.fd.ml_artifacts;
    const fc = this.fd.forecast;
    if (!ml) return;

    const padX = 18;
    const topY = 34;
    const boxH = height - 56;
    const gap = 22;
    const stage1W = (width - padX * 2 - gap * 3) * 0.25;
    const stage2W = (width - padX * 2 - gap * 3) * 0.22;
    const stage3W = (width - padX * 2 - gap * 3) * 0.30;
    const stage4W = (width - padX * 2 - gap * 3) * 0.23;

    const x1 = padX;
    const x2 = x1 + stage1W + gap;
    const x3 = x2 + stage2W + gap;
    const x4 = x3 + stage3W + gap;

    const drawStageCard = (x, w, title, subtitle) => {
      ctx.fillStyle = "rgba(6, 20, 15, 0.72)";
      ctx.strokeStyle = "rgba(245, 200, 75, 0.28)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(x, topY, w, boxH, 10);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = "#f5c84b";
      ctx.font = "bold 11px Consolas, monospace";
      ctx.textAlign = "left";
      ctx.fillText(title, x + 10, topY - 16);
      ctx.fillStyle = "#9cb3a8";
      ctx.font = "10.5px Inter, sans-serif";
      ctx.fillText(subtitle, x + 10, topY - 4);
    };

    // Animated connector arrows with glowing pulse beads
    const drawFlowLink = (ax, bx) => {
      const cy = topY + boxH * 0.5;
      ctx.strokeStyle = "rgba(52, 211, 153, 0.32)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(ax, cy);
      ctx.lineTo(bx, cy);
      ctx.stroke();
      const px = ax + (bx - ax) * ((this.phase * 3) % 1.0);
      ctx.fillStyle = "#f5c84b";
      ctx.beginPath();
      ctx.arc(px, cy, 3.5, 0, Math.PI * 2);
      ctx.fill();
    };
    drawFlowLink(x1 + stage1W, x2);
    drawFlowLink(x2 + stage2W, x3);
    drawFlowLink(x3 + stage3W, x4);

    // Stage 1: Input Tensor [8 x 96]
    drawStageCard(x1, stage1W, "INPUT TENSOR [8×96]", "24h Lags + Mask + Temp");
    const inp = ml.day1_input_norm && ml.day1_input_norm.length ? ml.day1_input_norm : Array(96).fill(0);
    const minI = Math.min(...inp);
    const maxI = Math.max(...inp);
    const spanI = Math.max(0.1, maxI - minI);
    const innerPad = 14;
    ctx.strokeStyle = "#34d399";
    ctx.lineWidth = 1.9;
    ctx.beginPath();
    inp.forEach((v, i) => {
      const px = x1 + innerPad + (i / 95) * (stage1W - innerPad * 2);
      const py = topY + boxH - 22 - ((v - minI) / spanI) * (boxH - 46);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    // Sweeping Conv1D receptive kernel window
    const kernelX = x1 + innerPad + this.phase * (stage1W - innerPad * 2 - 22);
    ctx.fillStyle = "rgba(245, 200, 75, 0.16)";
    ctx.strokeStyle = "#f5c84b";
    ctx.lineWidth = 1.4;
    ctx.fillRect(kernelX, topY + 14, 22, boxH - 28);
    ctx.strokeRect(kernelX, topY + 14, 22, boxH - 28);

    // Stage 2: Dilated Conv1D Blocks + SE Attention
    drawStageCard(x2, stage2W, "DILATED TCN STACK", "Conv1d k=5 + SE Attention");
    const blocks = ["Conv1d d=1 (5 slots)", "Conv1d d=2 (2.5h)", "Conv1d d=4 (5.0h)", "SE Channel Attn", "Feeder Emb (12-D)"];
    const bH = (boxH - 28) / blocks.length;
    blocks.forEach((lbl, bi) => {
      const by = topY + 14 + bi * bH;
      const activeGlow = Math.abs(((this.phase * blocks.length) % blocks.length) - bi) < 0.85;
      ctx.fillStyle = activeGlow ? "rgba(245, 200, 75, 0.22)" : "rgba(16, 185, 129, 0.12)";
      ctx.strokeStyle = activeGlow ? "#f5c84b" : "rgba(52, 211, 153, 0.35)";
      ctx.beginPath();
      ctx.roundRect(x2 + 10, by + 3, stage2W - 20, bH - 8, 6);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = activeGlow ? "#fef08a" : "#e2e8f0";
      ctx.font = "10.5px Consolas, monospace";
      ctx.textAlign = "center";
      ctx.fillText(lbl, x2 + stage2W * 0.5, by + bH * 0.5 + 2);
    });

    // Stage 3: Real Conv1D Feature Map Activations [12 x 96]
    drawStageCard(x3, stage3W, "CONV1D ACTIVATIONS", "Real PyTorch Filter Maps [12×96]");
    const acts = ml.cnn_activations || [];
    if (acts.length > 0) {
      let aMin = Infinity;
      let aMax = -Infinity;
      for (const row of acts) {
        for (const v of row) {
          if (v < aMin) aMin = v;
          if (v > aMax) aMax = v;
        }
      }
      const aSpan = Math.max(0.05, aMax - aMin);
      const hmW = stage3W - 20;
      const hmH = boxH - 26;
      const cellW = hmW / 96;
      const cellH = hmH / acts.length;
      for (let r = 0; r < acts.length; r++) {
        for (let c = 0; c < 96; c += 2) {
          const norm = (acts[r][c] - aMin) / aSpan;
          ctx.fillStyle = heatColor(norm, 0.9);
          ctx.fillRect(x3 + 10 + c * cellW, topY + 13 + r * cellH, Math.ceil(cellW * 2), Math.ceil(cellH - 1));
        }
      }
      const sweepX = x3 + 10 + this.phase * (hmW - 4);
      ctx.strokeStyle = "#fef08a";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sweepX, topY + 13);
      ctx.lineTo(sweepX, topY + 13 + hmH);
      ctx.stroke();
    }

    // Stage 4: Quantile Forecast Head (P10 / P50 / P90)
    drawStageCard(x4, stage4W, "QUANTILE HEAD", "96-Slot P10 / P50 / P90");
    const p10 = (fc.cnn_p10_kw || fc.p10_kw).slice(0, 96);
    const p50 = (fc.cnn_p50_kw || fc.p50_kw).slice(0, 96);
    const p90 = (fc.cnn_p90_kw || fc.p90_kw).slice(0, 96);
    const qMin = Math.min(...p10) * 0.95;
    const qMax = Math.max(...p90) * 1.05;
    const qSpan = Math.max(10, qMax - qMin);

    const qx = (i) => x4 + 12 + (i / 95) * (stage4W - 24);
    const qy = (v) => topY + boxH - 20 - ((v - qMin) / qSpan) * (boxH - 40);

    ctx.beginPath();
    p90.forEach((v, i) => (i === 0 ? ctx.moveTo(qx(i), qy(v)) : ctx.lineTo(qx(i), qy(v))));
    for (let i = 95; i >= 0; i--) ctx.lineTo(qx(i), qy(p10[i]));
    ctx.closePath();
    ctx.fillStyle = "rgba(245, 200, 75, 0.20)";
    ctx.fill();

    ctx.strokeStyle = "#f5c84b";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    p50.forEach((v, i) => (i === 0 ? ctx.moveTo(qx(i), qy(v)) : ctx.lineTo(qx(i), qy(v))));
    ctx.stroke();
  }
}

function renderEmbeddingScatter(canvas, embeddings) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { top: 22, right: 24, bottom: 32, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  if (!embeddings || embeddings.length === 0) return;

  const xs = embeddings.map((e) => e.x);
  const ys = embeddings.map((e) => e.y);
  const xMin = Math.min(...xs) - 0.35;
  const xMax = Math.max(...xs) + 0.35;
  const yMin = Math.min(...ys) - 0.35;
  const yMax = Math.max(...ys) + 0.35;

  const xAt = (v) => pad.left + ((v - xMin) / Math.max(0.01, xMax - xMin)) * plotW;
  const yAt = (v) => pad.top + plotH - ((v - yMin) / Math.max(0.01, yMax - yMin)) * plotH;

  // Crosshair axes
  ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
  ctx.lineWidth = 1;
  const zx = xAt(0);
  const zy = yAt(0);
  ctx.beginPath();
  ctx.moveTo(pad.left, zy);
  ctx.lineTo(pad.left + plotW, zy);
  ctx.moveTo(zx, pad.top);
  ctx.lineTo(zx, pad.top + plotH);
  ctx.stroke();

  const pts = [];
  for (const e of embeddings) {
    const sx = xAt(e.x);
    const sy = yAt(e.y);
    const isSel = e.feeder_id === state.selectedFeederId;

    ctx.fillStyle = isSel ? "rgba(245, 200, 75, 0.24)" : "rgba(52, 211, 153, 0.16)";
    ctx.beginPath();
    ctx.arc(sx, sy, isSel ? 13 : 9, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = isSel ? "#f5c84b" : "#34d399";
    ctx.strokeStyle = "#030907";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(sx, sy, isSel ? 6 : 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = isSel ? "#fef08a" : "#e2e8f0";
    ctx.font = "10.5px Consolas, monospace";
    ctx.textAlign = "center";
    ctx.fillText(e.feeder_id.replace("FDR_11KV_", "F"), sx, sy - 11);
    pts.push({ sx, sy, e });
  }

  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left;
    const my = ev.clientY - r.top;
    let best = null;
    for (const p of pts) {
      if ((p.sx - mx) ** 2 + (p.sy - my) ** 2 < 320) {
        best = p.e;
        break;
      }
    }
    if (best) {
      showTooltip(ev.clientX, ev.clientY, `${best.feeder_id}`, [
        { label: "Profile", value: best.archetype, color: "#34d399" },
        { label: "1D-CNN WAPE", value: `${best.cnn_wape}%`, color: "#f5c84b" },
        { label: "Ensemble WAPE", value: `${best.ensemble_wape}%`, color: "#e2e8f0" },
      ]);
    } else {
      hideTooltip();
    }
  };
  canvas.onmouseleave = hideTooltip;
}

function renderHorizontalImportance(canvas, impDict) {
  const { ctx, width, height } = setupCanvas(canvas);
  const items = Object.entries(impDict || {})
    .sort((a, b) => b[1] - a[1])
    .slice(0, 8);
  if (items.length === 0) return;

  const pad = { top: 12, right: 44, bottom: 16, left: 135 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;
  const maxVal = Math.max(5, ...items.map((x) => x[1]));
  const rowH = plotH / items.length;

  items.forEach(([name, val], i) => {
    const y = pad.top + i * rowH;
    const barW = (val / maxVal) * plotW;

    ctx.fillStyle = "#cbd5e1";
    ctx.font = "11px Inter, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(name, pad.left - 8, y + rowH * 0.5);

    ctx.fillStyle = "rgba(148, 163, 184, 0.12)";
    ctx.fillRect(pad.left, y + rowH * 0.25, plotW, rowH * 0.5);

    const grad = ctx.createLinearGradient(pad.left, 0, pad.left + barW, 0);
    grad.addColorStop(0, "#10b981");
    grad.addColorStop(1, "#f5c84b");
    ctx.fillStyle = grad;
    ctx.fillRect(pad.left, y + rowH * 0.25, Math.max(2, barW), rowH * 0.5);

    ctx.fillStyle = "#f5c84b";
    ctx.font = "11px Consolas, monospace";
    ctx.textAlign = "left";
    ctx.fillText(`${val.toFixed(1)}%`, pad.left + barW + 6, y + rowH * 0.5);
  });
}

function renderMlStudio() {
  const ov = state.overview;
  const fd = state.feederDetail;
  if (!ov || !ov.ml_summary) return;
  const k = ov.fleet_kpis;
  const cnn = ov.ml_summary.cnn || {};
  const arch = cnn.architecture || {};
  const covAvg =
    ov.feeders.reduce((acc, f) => acc + (f.cnn_coverage_pct || 80), 0) / Math.max(1, ov.feeders.length);

  $("#mlKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Ensemble WAPE (Production)</div>
      <div class="kpi-value mono accent-cyan">${k.avg_ensemble_wape ?? k.avg_ridge_wape}%</div>
      <div class="kpi-sub">Inverse-WAPE&sup2; blend (CNN + Ridge + GBRT)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">PyTorch Dilated 1D-CNN</div>
      <div class="kpi-value mono accent-emerald">${k.avg_cnn_wape ?? "—"}%</div>
      <div class="kpi-sub">${(arch.total_params || 0).toLocaleString()} params &bull; ${arch.epochs || 14} epochs</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Gradient Boosted Trees</div>
      <div class="kpi-value mono">${k.avg_gbrt_wape ?? "—"}%</div>
      <div class="kpi-sub">16 depth-3 trees / feeder</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">CNN P10–P90 Calibration</div>
      <div class="kpi-value mono accent-amber">${covAvg.toFixed(1)}%</div>
      <div class="kpi-sub">Target 80% Pinball interval coverage</div>
    </div>
  `;

  if (fd && arch.name) {
    $("#cnnArchSub").textContent = `${arch.name} (${arch.hidden_channels}ch, ${(arch.total_params || 0).toLocaleString()} params) inspecting ${fd.feeder_id}`;
  }

  if (!state.cnnViz) {
    state.cnnViz = new CnnPipelineVisualizer($("#chartCnnPipeline"));
  }
  if (fd) state.cnnViz.setFeeder(fd);
  state.cnnViz.start();

  // Benchmark bar chart
  const models = ov.ml_summary.models || [];
  renderBarChart(
    $("#chartModelBenchmark"),
    models.map((m) => m.key.toUpperCase()),
    models.map((m) => m.avg_wape),
    ["#f5c84b", "#34d399", "#38bdf8", "#fb923c", "#64748b"],
    "% WAPE",
    "Model: "
  );

  // Pinball Loss Curve
  const lh = cnn.loss_history || [];
  if (lh.length > 0) {
    renderLineBandChart($("#chartCnnLoss"), {
      labels: lh.map((x) => `Ep ${x.epoch}`),
      unit: "loss",
      series: [
        { name: "Train Loss", data: lh.map((x) => x.train_loss), color: "#f5c84b", width: 2.2 },
        { name: "Val Loss", data: lh.map((x) => x.val_loss), color: "#34d399", width: 2.0 },
      ],
    });
  }

  // Embedding Scatter & GBRT Feature Importance
  renderEmbeddingScatter($("#chartCnnEmbeddings"), cnn.embeddings || []);
  if (fd && fd.ml_artifacts) {
    renderHorizontalImportance($("#chartFeatureImportance"), fd.ml_artifacts.gbrt_feature_importances);
  }

  // Per-feeder Leaderboard Table
  $("#mlLeaderboardBody").innerHTML = ov.feeders
    .map((f) => {
      const ew = f.ensemble_weights || { cnn: 0.33, ridge: 0.34, gbrt: 0.33 };
      return `
        <tr class="clickable-row" data-fid="${f.feeder_id}">
          <td class="mono"><strong>${f.feeder_id}</strong></td>
          <td><span class="badge badge-tag">${f.inferred_archetype}</span></td>
          <td class="mono accent-cyan"><strong>${f.ensemble_wape}%</strong></td>
          <td class="mono accent-emerald">${f.cnn_wape}%</td>
          <td class="mono">${f.ridge_wape}%</td>
          <td class="mono">${f.gbrt_wape}%</td>
          <td class="mono" style="color:var(--text-muted)">${f.naive_wape}%</td>
          <td class="mono">${ew.cnn} / ${ew.ridge} / ${ew.gbrt}</td>
          <td class="mono">${f.cnn_coverage_pct}%</td>
        </tr>
      `;
    })
    .join("");

  $$("#mlLeaderboardBody tr").forEach((row) => {
    row.onclick = async () => {
      state.selectedFeederId = row.dataset.fid;
      $("#feederSelect").value = row.dataset.fid;
      $("#mlFeederSelect").value = row.dataset.fid;
      await loadFeederDetail();
      renderMlStudio();
    };
  });
}

/* ==================== Power Procurement & BESS Planner ==================== */

function renderProcChips() {
  const wrap = $("#procFeederChips");
  wrap.innerHTML = state.overview.feeders
    .map((f) => {
      const sel = state.selectedProcFeeders.has(f.feeder_id) ? "selected" : "";
      return `<button type="button" class="feeder-chip ${sel}" data-fid="${f.feeder_id}">${f.feeder_id}</button>`;
    })
    .join("");

  $$("#procFeederChips .feeder-chip").forEach((chip) => {
    chip.onclick = () => {
      const fid = chip.dataset.fid;
      if (state.selectedProcFeeders.has(fid)) {
        if (state.selectedProcFeeders.size === 1) return;
        state.selectedProcFeeders.delete(fid);
      } else {
        state.selectedProcFeeders.add(fid);
      }
      renderProcChips();
      state.ppaSliderInitialized = false;
      simulateProcurement();
    };
  });
}

async function simulateProcurement() {
  const payload = {
    selected_feeders: [...state.selectedProcFeeders],
    day_offset: Number($("#procDayOffset").value || 0),
    confidence_tier: $("#procConfidence").value || "p75",
    base_ppa_mw: state.ppaSliderInitialized ? Number($("#procPpaMw").value) : null,
    ppa_rate_per_mwh: Number($("#ratePpa").value || 4200),
    dam_rate_per_mwh: Number($("#rateDam").value || 5400),
    dsm_penalty_per_mwh: Number($("#rateDsm").value || 9200),
    use_tod_pricing: $("#todPricingToggle").value === "true",
    bess_capacity_mwh: Number($("#bessCapMw").value || 6),
    bess_power_mw: Number($("#bessPowerMw").value || 2),
  };

  state.procurement = await apiPost("/api/procurement/simulate", payload);
  const sum = state.procurement.summary;

  const slider = $("#procPpaMw");
  slider.max = Math.max(5, Math.ceil(sum.peak_p90_mw * 1.1));
  if (!state.ppaSliderInitialized) {
    slider.value = sum.base_ppa_mw;
    state.ppaSliderInitialized = true;
  }
  $("#procPpaVal").textContent = `${Number(slider.value).toFixed(2)} MW`;
  $("#bessCapVal").textContent = `${payload.bess_capacity_mwh.toFixed(1)} MWh`;
  $("#bessPowerVal").textContent = `${payload.bess_power_mw.toFixed(1)} MW`;

  const qs = new URLSearchParams({
    day_offset: payload.day_offset,
    confidence_tier: payload.confidence_tier,
    base_ppa_mw: slider.value,
    feeders: payload.selected_feeders.join(","),
    use_tod_pricing: String(payload.use_tod_pricing),
    bess_capacity_mwh: payload.bess_capacity_mwh,
    bess_power_mw: payload.bess_power_mw,
  }).toString();
  $("#btnExportProcTable").href = `/api/export/procurement.csv?${qs}`;
  $("#btnExportTop").href = `/api/export/procurement.csv?${qs}`;
  $("#btnExportMultiday").href = `/api/export/procurement_multiday.csv?${qs}`;

  if (state.activeTab === "procurement") renderProcurementView();
}

function renderProcurementView() {
  const p = state.procurement;
  if (!p) return;
  const s = p.summary;

  $("#procKpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Grid Energy (${p.date})</div>
      <div class="kpi-value mono accent-cyan">${fmtNum(s.total_demand_mwh, 1)} MWh</div>
      <div class="kpi-sub">Gross ${s.peak_p50_mw} MW &rarr; Net ${s.net_peak_mw} MW (Shaved ${s.peak_shaved_mw} MW)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Supply Split (PPA / DAM / Res)</div>
      <div class="kpi-value mono" style="font-size:18px">${fmtNum(s.ppa_energy_mwh, 0)} / ${fmtNum(s.dam_energy_mwh, 0)} / ${fmtNum(s.reserve_energy_mwh, 0)}</div>
      <div class="kpi-sub">BESS Discharged: ${fmtNum(s.bess_discharged_mwh, 1)} MWh (${p.confidence_tier})</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Forecasted Plan Cost</div>
      <div class="kpi-value mono">${fmtCurrency(s.planned_cost)}</div>
      <div class="kpi-sub">vs Naive Baseline: ${fmtCurrency(s.naive_cost)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Est. ToD + BESS Savings</div>
      <div class="kpi-value mono accent-emerald">${fmtCurrency(s.daily_savings)} / day</div>
      <div class="kpi-sub">Annualized: ${fmtCurrency(s.annualized_savings)} / yr</div>
    </div>
  `;

  renderProcurementStackChart($("#chartProcurementStack"), p.schedule);
  renderBessTodChart($("#chartBessTod"), p.schedule);

  const cb = p.cost_breakdown;
  if (cb) {
    const totalCost = Math.max(1, s.planned_cost);
    const items = [
      { label: "Base PPA Contract", val: cb.ppa_cost, color: "#34d399" },
      { label: "ToD DAM Market", val: cb.dam_cost, color: "#f5c84b" },
      { label: "RTM Reserve Option", val: cb.reserve_cost, color: "#fb923c" },
      { label: "Residual DSM Risk", val: cb.dsm_risk_cost, color: "#fb7185" },
      { label: "Net Daily Savings", val: s.daily_savings, color: "#10b981", isSavings: true },
    ];
    $("#procCostBreakdown").innerHTML = `
      <div class="panel-header">
        <div>
          <h2 class="panel-title">Procurement Cost Waterfall &amp; Arbitrage Economics</h2>
          <p class="panel-sub">Itemized daily spend across Base PPA, ToD Day-Ahead Market, RTM Reserve, and avoided DSM imbalance penalties</p>
        </div>
        <span class="badge badge-nominal">Avoided Naive Cost: ${fmtCurrency(s.naive_cost)}</span>
      </div>
      <div class="cost-bars">
        ${items
          .map((it) => {
            const pct = it.isSavings ? Math.min(100, (it.val / Math.max(1, s.naive_cost)) * 100 * 4) : Math.min(100, (it.val / totalCost) * 100);
            return `
              <div class="cost-item">
                <div class="intel-cell-label">${it.label}</div>
                <div class="mono" style="font-size:17px;font-weight:800;color:${it.color}">${it.isSavings ? "+" : ""}${fmtCurrency(it.val)}</div>
                <div class="cost-bar-track"><div class="cost-bar-fill" style="width:${pct.toFixed(1)}%;background:${it.color}"></div></div>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  $("#procTableBody").innerHTML = p.schedule
    .map(
      (r) => `
      <tr>
        <td class="mono">#${r.slot}</td>
        <td class="mono">${r.time}</td>
        <td class="mono">${r.p50_mw.toFixed(2)} / <strong class="accent-cyan">${r.net_p50_mw.toFixed(2)}</strong></td>
        <td class="mono accent-emerald">${r.base_ppa_mw.toFixed(2)}</td>
        <td class="mono">${r.dam_bid_mw.toFixed(2)}</td>
        <td class="mono accent-amber">${r.reserve_mw.toFixed(2)}</td>
        <td class="mono" style="color:${r.bess_mw > 0 ? "#f5c84b" : r.bess_mw < 0 ? "#34d399" : "#9cb3a8"}">${r.bess_mw > 0 ? "+" : ""}${r.bess_mw.toFixed(2)}</td>
        <td class="mono">${r.bess_soc_pct.toFixed(0)}%</td>
        <td class="mono">₹${Math.round(r.dam_price_mwh)}</td>
        <td class="mono"><strong>${r.total_bid_mw.toFixed(2)}</strong></td>
      </tr>
    `
    )
    .join("");
}

/* ==================== Bootstrap & Event Wiring ==================== */

async function waitForBackendReady() {
  for (let attempt = 0; attempt < 90; attempt++) {
    try {
      const h = await apiGet("/api/health");
      if (h.ready || h.status === "ok") return;
      if (h.status === "error") throw new Error("Backend model initialization failed.");
      setStatus("Warming up 1D-CNN & Ridge models...", true);
    } catch (err) {
      if (err.message && err.message.includes("initialization failed")) throw err;
    }
    await new Promise((r) => setTimeout(r, 1800));
  }
  throw new Error("Timed out waiting for backend models to warm up.");
}

async function loadInitial() {
  try {
    setStatus("Connecting to GridPulse 11kV...", true);
    await waitForBackendReady();
    setStatus("Loading forecasts & 3D surfaces...", true);
    state.overview = await apiGet("/api/overview");
    state.procurement = state.overview.procurement;
    renderOverview();
    await loadFeederDetail();
    await simulateProcurement();
    // Pre-seed initial realtime snapshot so 3D Twin renders immediately on switch
    if (!state.rtLatest) {
      const snap = buildFallbackRealtimeTick(0);
      if (snap) {
        state.rtLatest = snap;
        state.rtHistory = [snap];
        if (!state.twin3d) state.twin3d = new Interactive3DGridTwin($("#chart3DTopology"));
        state.twin3d.updateData(snap);
        renderRealtimeView();
      }
    }
    setStatus("Model Ready", false);
  } catch (err) {
    setStatus("Error: " + err.message, true);
    console.error(err);
  }
}

function wireEvents() {
  $$(".nav-btn").forEach((btn) => {
    btn.onclick = () => switchTab(btn.dataset.tab);
  });

  $("#btnOpenFleetModal").onclick = openFleetModal;
  $("#btnOpenFleetFromRisk").onclick = openFleetModal;
  $("#kpiCardFeeders").onclick = openFleetModal;
  $("#btnCloseFleetModal").onclick = closeFleetModal;
  $("#fleetModalOverlay").onclick = (e) => {
    if (e.target === $("#fleetModalOverlay")) closeFleetModal();
  };
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeFleetModal();
  });
  $("#btnOverview3dAuto").onclick = () => {
    if (!state.overview3d) return;
    const next = !state.overview3d.autoOrbit;
    state.overview3d.setAutoOrbit(next);
    $("#btnOverview3dAuto").textContent = `Auto-Orbit: ${next ? "ON" : "OFF"}`;
  };
  $("#btnOverview3dReset").onclick = () => state.overview3d && state.overview3d.resetCamera();
  $("#btnFeeder3dReset").onclick = () => state.feeder3d && state.feeder3d.resetCamera();
  $("#btn3dTopologyReset").onclick = () => state.twin3d && state.twin3d.resetCamera();
  $("#btn3dTwinOrbit").onclick = () => {
    if (!state.twin3d) return;
    const next = !state.twin3d.autoOrbit;
    state.twin3d.setAutoOrbit(next);
    $("#btn3dTwinOrbit").textContent = `Orbit: ${next ? "ON" : "OFF"}`;
  };

  // Realtime SCADA controls
  $("#btnRtToggle").onclick = () => {
    if (state.rtPlaying) stopRealtimeFeed();
    else startRealtimeFeed();
  };
  $("#btnRtStep").onclick = () => stepRealtimeTick({ advance: true });
  $("#rtSpeedSelect").onchange = (e) => {
    state.rtIntervalMs = Number(e.target.value || 850);
    if (state.rtPlaying) startRealtimeFeed();
  };
  $("#btnInjectSurge").onclick = () => {
    const fid = $("#rtInjectFeeder").value;
    stepRealtimeTick({ advance: true, inject_feeder: fid, spike_pct: 35, ttl: 6 });
  };
  $("#btnInjectMask").onclick = () => {
    const fid = $("#rtInjectFeeder").value;
    stepRealtimeTick({ advance: true, inject_feeder: fid, force_mask: true, ttl: 6 });
  };
  $("#btnClearInject").onclick = () => {
    stepRealtimeTick({ advance: false, clear_injections: true });
  };

  // Feeder & Alpha controls
  $("#feederSelect").onchange = async (e) => {
    state.selectedFeederId = e.target.value;
    $("#mlFeederSelect").value = e.target.value;
    state.histDayIdx = null;
    await loadFeederDetail();
  };
  $("#mlFeederSelect").onchange = async (e) => {
    state.selectedFeederId = e.target.value;
    $("#feederSelect").value = e.target.value;
    state.histDayIdx = null;
    await loadFeederDetail();
    renderMlStudio();
  };
  $("#btnRetrainCnn").onclick = async () => {
    const hc = Number($("#cnnChannelsSelect").value || 16);
    const ep = Number($("#cnnEpochsSelect").value || 14);
    const lr = Number($("#cnnLrSelect").value || 0.01);
    setStatus(`Training PyTorch 1D-CNN (${hc}ch, ${ep}ep)...`, true);
    $("#btnRetrainCnn").disabled = true;
    try {
      state.overview = await apiPost("/api/ml/retrain", {
        hidden_channels: hc,
        epochs: ep,
        lr: lr,
      });
      state.ppaSliderInitialized = false;
      renderOverview();
      await loadFeederDetail();
      await simulateProcurement();
      renderMlStudio();
      setStatus("Model Ready", false);
    } catch (err) {
      setStatus("CNN Retrain Failed", true);
      console.error(err);
    } finally {
      $("#btnRetrainCnn").disabled = false;
    }
  };
  $("#horizonSelect").onchange = renderFeederCharts;
  $("#backtestDaysSelect").onchange = renderFeederCharts;
  $("#btModelSelect").onchange = renderFeederCharts;
  $("#alphaSlider").oninput = (e) => {
    $("#alphaVal").textContent = Number(e.target.value).toFixed(1);
  };
  $("#btnRetrainAlpha").onclick = async () => {
    if (!state.selectedFeederId) return;
    const alpha = Number($("#alphaSlider").value);
    setStatus(`Retraining ${state.selectedFeederId} (α=${alpha})...`, true);
    state.feederDetail = await apiPost("/api/feeder/tune", {
      feeder_id: state.selectedFeederId,
      ridge_alpha: alpha,
    });
    renderFeederDetail();
    state.overview = await apiGet("/api/overview");
    renderOverview();
    setStatus("Model Ready", false);
  };

  $("#btnPrevHistDay").onclick = async () => {
    if (!state.feederDetail) return;
    state.histDayIdx = Math.max(0, state.histDayIdx - 1);
    await loadFeederDetail();
  };
  $("#btnNextHistDay").onclick = async () => {
    if (!state.feederDetail) return;
    const maxDay = state.feederDetail.daily_summary.length - 1;
    state.histDayIdx = Math.min(maxDay, state.histDayIdx + 1);
    await loadFeederDetail();
  };

  // Procurement & BESS controls
  ["procDayOffset", "procConfidence", "ratePpa", "rateDam", "rateDsm", "todPricingToggle"].forEach((id) => {
    $(`#${id}`).onchange = simulateProcurement;
  });
  $("#procPpaMw").oninput = () => {
    $("#procPpaVal").textContent = `${Number($("#procPpaMw").value).toFixed(2)} MW`;
  };
  $("#procPpaMw").onchange = simulateProcurement;

  $("#bessCapMw").oninput = () => {
    $("#bessCapVal").textContent = `${Number($("#bessCapMw").value).toFixed(1)} MWh`;
  };
  $("#bessCapMw").onchange = simulateProcurement;

  $("#bessPowerMw").oninput = () => {
    $("#bessPowerVal").textContent = `${Number($("#bessPowerMw").value).toFixed(1)} MW`;
  };
  $("#bessPowerMw").onchange = simulateProcurement;

  // Stress testing & CSV upload
  $("#stressSlider").oninput = (e) => {
    $("#stressVal").textContent = `+${e.target.value}%`;
  };
  $("#btnRunStress").onclick = async () => {
    const rate = Number($("#stressSlider").value) / 100.0;
    setStatus("Injecting masking & retraining...", true);
    state.overview = await apiPost("/api/dataset/stress", { extra_mask_rate: rate });
    state.ppaSliderInitialized = false;
    renderOverview();
    await loadFeederDetail();
    await simulateProcurement();
    // Pre-seed initial realtime snapshot so 3D Twin renders immediately on switch
    if (!state.rtLatest) {
      const snap = buildFallbackRealtimeTick(0);
      if (snap) {
        state.rtLatest = snap;
        state.rtHistory = [snap];
        if (!state.twin3d) state.twin3d = new Interactive3DGridTwin($("#chart3DTopology"));
        state.twin3d.updateData(snap);
        renderRealtimeView();
      }
    }
    setStatus("Model Ready", false);
  };

  const resetFn = async () => {
    setStatus("Resetting 1-year benchmark...", true);
    state.overview = await apiPost("/api/dataset/reset", {});
    state.ppaSliderInitialized = false;
    state.rtLatest = null;
    state.rtEvents = [];
    state.rtHistory = [];
    renderOverview();
    await loadFeederDetail();
    await simulateProcurement();
    // Pre-seed initial realtime snapshot so 3D Twin renders immediately on switch
    if (!state.rtLatest) {
      const snap = buildFallbackRealtimeTick(0);
      if (snap) {
        state.rtLatest = snap;
        state.rtHistory = [snap];
        if (!state.twin3d) state.twin3d = new Interactive3DGridTwin($("#chart3DTopology"));
        state.twin3d.updateData(snap);
        renderRealtimeView();
      }
    }
    setStatus("Model Ready", false);
  };
  $("#btnClearStress").onclick = resetFn;
  $("#btnResetDataset").onclick = resetFn;

  $("#csvFileInput").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    $("#csvTextInput").value = await file.text();
    $("#uploadStatus").textContent = `Loaded file: ${file.name}`;
  };

  const dz = $("#csvDropzone");
  if (dz) {
    dz.addEventListener("dragover", (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", async (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      const file = e.dataTransfer.files[0];
      if (!file) return;
      $("#csvTextInput").value = await file.text();
      $("#uploadStatus").textContent = `Dropped file: ${file.name}`;
    });
  }

  $("#btnUploadCsv").onclick = async () => {
    const txt = $("#csvTextInput").value.trim();
    if (!txt) {
      $("#uploadStatus").textContent = "Please choose a CSV file or paste CSV data first.";
      return;
    }
    try {
      setStatus("Imputing & training on CSV...", true);
      $("#uploadStatus").textContent = "Running pipeline...";
      state.overview = await apiPost("/api/dataset/upload", { csv_text: txt });
      state.selectedProcFeeders.clear();
      state.ppaSliderInitialized = false;
      state.histDayIdx = null;
      state.rtLatest = null;
      state.rtEvents = [];
      state.rtHistory = [];
      renderOverview();
      await loadFeederDetail();
      await simulateProcurement();
      $("#uploadStatus").textContent = `Loaded ${state.overview.fleet_kpis.feeder_count} feeder(s) successfully!`;
      setStatus("Model Ready", false);
      switchTab("overview");
    } catch (err) {
      $("#uploadStatus").textContent = "Upload error: " + err.message;
      setStatus("Upload Failed", true);
    }
  };

  window.addEventListener("resize", () => {
    if (state.activeTab === "overview" && state.overview) renderOverviewCharts();
    if (state.activeTab === "feeder" && state.feederDetail) renderFeederCharts();
    if (state.activeTab === "ml" && state.overview) renderMlStudio();
    if (state.activeTab === "procurement" && state.procurement) renderProcurementView();
  });
}

wireEvents();
loadInitial();
