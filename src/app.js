import {
  SEAS,
  ISLANDS,
  MAX_ROUNDS,
  createSimulation,
  runRound,
  boundaryY,
} from "./federated.mjs";

const $ = (selector) => document.querySelector(selector);
const LAYOUT_WIDE = Object.freeze({ width: 820, height: 600, x: 74, y: 22, size: 516, side: true, compact: false });
const LAYOUT_COMPACT = Object.freeze({ width: 680, height: 650, x: 68, y: 22, size: 548, side: false, compact: true });
const compactQuery = window.matchMedia("(max-width: 680px)");
let layout = LAYOUT_WIDE;

const dom = {
  seaTitle: $("#seaTitle"),
  seaNote: $("#seaNote"),
  chart: $("#islesChart"),
  chartWrap: $("#chartWrap"),
  ghostToggle: $("#ghostToggle"),
  ghostState: $("#ghostState"),
  islandPills: $("#islandPills"),
  roundValue: $("#roundValue"),
  roundMax: $("#roundMax"),
  accuracyValue: $("#accuracyValue"),
  accuracyChange: $("#accuracyChange"),
  historyBars: $("#historyBars"),
  weightBias: $("#weightBias"),
  weightX: $("#weightX"),
  weightY: $("#weightY"),
  weightQ: $("#weightQ"),
  avgLocalValue: $("#avgLocalValue"),
  gainValue: $("#gainValue"),
  consensusCompare: $("#consensusCompare"),
  consensusCaption: $("#consensusCaption"),
  stepBtn: $("#stepBtn"),
  stepLabel: $("#stepLabel"),
  autoBtn: $("#autoBtn"),
  autoIcon: $("#autoIcon"),
  autoLabel: $("#autoLabel"),
  resetBtn: $("#resetBtn"),
  newSeaBtn: $("#newSeaBtn"),
  skewRange: $("#skewRange"),
  skewOutput: $("#skewOutput"),
  skewHint: $("#skewHint"),
  skewDescription: $("#skewDescription"),
  logMessage: $("#logMessage"),
  parcelIntro: $("#parcelIntro"),
  parcelValue: $("#parcelValue"),
  aboutBtn: $("#aboutBtn"),
  aboutDialog: $("#aboutDialog"),
  aboutClose: $("#aboutClose"),
  aboutCloseBottom: $("#aboutCloseBottom"),
  toast: $("#toast"),
  liveRegion: $("#liveRegion"),
};

let seaIndex = 0;
let state = null;
let showGhosts = false;
let autoTimer = 0;
let toastTimer = 0;

function fmtPct(value) {
  return (value * 100).toFixed(1);
}

function signed(value, digits = 1) {
  const abs = Math.abs(value).toFixed(digits);
  if (Math.abs(value) < 0.5 * 10 ** -digits) return `±${abs}`;
  return `${value > 0 ? "+" : "−"}${abs}`;
}

function formatParam(value) {
  const rounded = Math.round(value * 100) / 100;
  return (Object.is(rounded, -0) ? 0 : rounded).toFixed(2);
}

function sx(x) {
  return layout.x + ((x + 1) / 2) * layout.size;
}

function sy(y) {
  return layout.y + ((1 - y) / 2) * layout.size;
}

function currentSea() {
  return SEAS[seaIndex];
}

function updateSkewUi() {
  const skew = Number(dom.skewRange.value);
  dom.skewOutput.textContent = `${skew}%`;
  dom.skewRange.style.setProperty("--fill", `${skew}%`);
  const hints = {
    0: "三岛同看整片海",
    25: "只偏了一点点",
    50: "一半自家，一半全海",
    75: "大多只看自家",
    100: "各看各的海域",
  };
  dom.skewHint.textContent = hints[skew] || "偏科程度";
  const descriptions = {
    0: "偏科程度 0%：三座岛的每一条样本都来自全海域的均匀抽样。",
    25: "偏科程度 25%：每座岛约四分之一的样本来自自家门口，四分之三来自全海域。",
    50: "偏科程度 50%：每座岛约一半样本来自自家门口，一半来自全海域。",
    75: "偏科程度 75%：每座岛约四分之三的样本来自自家门口，四分之一来自全海域。",
    100: "偏科程度 100%：西屿只看左侧海域，中洲只看中间，东岬只看右侧。",
  };
  dom.skewDescription.textContent = descriptions[skew] || "";
  return skew;
}

function introMessage(skew) {
  const sea = currentSea();
  if (skew >= 75) {
    return `${sea.name}已经就位。偏科程度 ${skew}%：三座岛几乎只看得见各自门口的海域。升起第一轮共识，看看会发生什么。`;
  }
  if (skew > 0) {
    return `${sea.name}已经就位。偏科程度 ${skew}%：有的样本来自自家门口，有的来自整片海。试着交换一轮见识。`;
  }
  return `${sea.name}已经就位。三座岛都能看到整片海，各自为战已经不差——联邦还能再多补一点吗？`;
}

function setLog(message) {
  dom.logMessage.textContent = message;
  dom.liveRegion.textContent = message;
}

function showToast(message, duration = 2400) {
  dom.toast.textContent = message;
  dom.toast.classList.add("is-visible");
  dom.liveRegion.textContent = message;
  window.clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => dom.toast.classList.remove("is-visible"), duration);
}

function boundaryPath(weights) {
  let d = "";
  for (let i = 0; i <= 120; i++) {
    const x = -1 + (2 * i) / 120;
    const y = boundaryY(weights, x);
    if (y === null) continue;
    d += `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)} ${sy(y).toFixed(1)} `;
  }
  return d.trim();
}

function classOneZonePath(weights) {
  if (Math.abs(weights[2]) < 1e-9) return "";
  const x0 = layout.x;
  const y0 = layout.y;
  const x1 = x0 + layout.size;
  const y1 = y0 + layout.size;
  const parts = [];
  for (let i = 0; i <= 80; i++) {
    const x = -1 + (2 * i) / 80;
    parts.push(`${sx(x).toFixed(1)} ${sy(boundaryY(weights, x)).toFixed(1)}`);
  }
  const boundary = parts.join(" L ");
  if (weights[2] < 0) {
    // z > 0 means y is below the boundary when the coefficient of y is negative.
    return `M ${x0} ${y1} L ${boundary} L ${x1} ${y1} Z`;
  }
  return `M ${x0} ${y0} L ${boundary} L ${x1} ${y0} Z`;
}

function dataPointsMarkup() {
  const compact = layout.compact;
  const radius = compact ? 10.4 : 6.6;
  const halfWidth = compact ? 11.4 : 7.6;
  const triHeight = compact ? 12.3 : 8.0;
  const strokeWidth = compact ? 2.7 : 1.65;
  return state.islands
    .map((island) =>
      island.data
        .map((point) => {
          const px = sx(point.x).toFixed(1);
          const py = sy(point.y).toFixed(1);
          if (point.label === 0) {
            return `<circle class="data-point data-point--moon" cx="${px}" cy="${py}" r="${radius}" fill="${island.color}" stroke="#12303c" stroke-width="${strokeWidth}"><title>${island.name} · 月贝</title></circle>`;
          }
          return `<path class="data-point data-point--reef" d="M ${px} ${(Number(py) - triHeight).toFixed(1)} L ${(Number(px) + halfWidth).toFixed(1)} ${(Number(py) + halfWidth * 0.78).toFixed(1)} L ${(Number(px) - halfWidth).toFixed(1)} ${(Number(py) + halfWidth * 0.78).toFixed(1)} Z" fill="${island.color}" stroke="#12303c" stroke-width="${strokeWidth}" stroke-linejoin="round"><title>${island.name} · 夜礁</title></path>`;
        })
        .join(""),
    )
    .join("");
}

function chartSideMarkup(last) {
  const x = layout.x + layout.size + 24;
  const y = layout.y;
  const edge = x + 186;
  return `
    <g class="chart-side" aria-hidden="true">
      <text x="${x}" y="${y + 34}" class="side-kicker">READING THE SEA</text>
      <text x="${x}" y="${y + 69}" class="side-title">模型眼里的海，</text>
      <text x="${x}" y="${y + 94}" class="side-title">被分成两种颜色。</text>
      <rect x="${x}" y="${y + 116}" width="33" height="33" rx="8" fill="#ffb79e" stroke="#8e5b4b" stroke-width="1.2"/>
      <text x="${x + 46}" y="${y + 130}" class="side-subtitle">珊瑚色海域</text>
      <text x="${x + 46}" y="${y + 148}" class="side-copy">模型此刻猜：夜礁</text>
      <rect x="${x}" y="${y + 170}" width="33" height="33" rx="8" fill="#c7e8df" stroke="#3e7774" stroke-width="1.2"/>
      <text x="${x + 46}" y="${y + 184}" class="side-subtitle">浅青色海域</text>
      <text x="${x + 46}" y="${y + 202}" class="side-copy">模型此刻猜：月贝</text>
      <line x1="${x}" y1="${y + 236}" x2="${edge}" y2="${y + 236}" stroke="#12303c" stroke-width="1" opacity=".17"/>
      <text x="${x}" y="${y + 261}" class="side-kicker">BOUNDARIES</text>
      <line x1="${x}" y1="${y + 286}" x2="${x + 34}" y2="${y + 286}" stroke="#12303c" stroke-width="4" stroke-linecap="round"/>
      <text x="${x + 46}" y="${y + 284}" class="side-subtitle">灯塔共识</text>
      <text x="${x + 46}" y="${y + 302}" class="side-copy">三座岛共用的那条线</text>
      <line x1="${x}" y1="${y + 333}" x2="${edge}" y2="${y + 333}" stroke="#12303c" stroke-width="1" opacity=".17"/>
      <text x="${x}" y="${y + 359}" class="side-kicker">THE TINY NUMBERS</text>
      <text x="${x}" y="${y + 400}" class="side-number"><tspan class="side-big">3 × 36</tspan><tspan class="side-desc" dx="6">枚本地样本</tspan></text>
      <text x="${x}" y="${y + 439}" class="side-number"><tspan class="side-big">4</tspan><tspan class="side-desc" dx="6">个参数离开岛</tspan></text>
      <text x="${x}" y="${y + 478}" class="side-number"><tspan class="side-big">0</tspan><tspan class="side-desc" dx="6">条原始数据离岛</tspan></text>
      <text x="${x}" y="${y + 510}" class="side-foot">${last ? `共识海图已走到第 ${state.round} 轮` : "还没有升起共识海图"}</text>
    </g>`;
}

function chartAriaLabel() {
  const sea = currentSea();
  const last = state.history.at(-1);
  const base = `${sea.name}的决策海图。每个点是一枚本地样本；颜色表示它来自西屿、中洲还是东岬，圆形是月贝，三角形是夜礁。`;
  const result = last
    ? `深色实线是第 ${state.round} 轮的灯塔共识边界，全海域准确率为 ${fmtPct(last.accuracy)}%。`
    : "还没有升起灯塔共识边界。";
  const ghosts = showGhosts ? "三条彩色虚线是各岛只用自己的数据训练出的边界。" : "";
  return base + result + ghosts;
}

function renderChart() {
  layout = compactQuery.matches ? LAYOUT_COMPACT : LAYOUT_WIDE;
  const x0 = layout.x;
  const y0 = layout.y;
  const size = layout.size;
  const x1 = x0 + size;
  const y1 = y0 + size;
  const centerX = x0 + size / 2;
  const centerY = y0 + size / 2;
  const sea = currentSea();
  const last = state.history.at(-1);
  const weights = last ? state.weights : null;
  const gridLines = [-0.5, 0, 0.5]
    .map((tick) => {
      const gx = sx(tick).toFixed(1);
      const gy = sy(tick).toFixed(1);
      const isCenter = tick === 0;
      return `
        <line x1="${gx}" y1="${y0}" x2="${gx}" y2="${y1}" stroke="#17444d" stroke-width="${isCenter ? 1.2 : 1}" opacity="${isCenter ? 0.2 : 0.11}" stroke-dasharray="${isCenter ? "none" : "2 7"}"/>
        <line x1="${x0}" y1="${gy}" x2="${x1}" y2="${gy}" stroke="#17444d" stroke-width="${isCenter ? 1.2 : 1}" opacity="${isCenter ? 0.2 : 0.11}" stroke-dasharray="${isCenter ? "none" : "2 7"}"/>`;
    })
    .join("");

  const zone = weights
    ? `<path class="predict-zone" d="${classOneZonePath(weights)}" fill="#ffb79e" opacity=".48"/>`
    : "";

  const ghosts = `<g class="ghost-paths" aria-hidden="true">${ISLANDS.map(
    (island, index) =>
      `<path d="${boundaryPath(state.localOnlyWeights[index])}" fill="none" stroke="${island.color}" stroke-width="2.8" stroke-linecap="round" stroke-dasharray="9 7" opacity=".93"/>`,
  ).join("")}</g>`;

  const globalBoundary = weights
    ? `<g class="global-boundary">
        <path d="${boundaryPath(weights)}" fill="none" stroke="#fbf8ea" stroke-width="9" stroke-linecap="round" opacity=".8"/>
        <path d="${boundaryPath(weights)}" fill="none" stroke="#12303c" stroke-width="4.3" stroke-linecap="round"/>
      </g>`
    : "";

  const ticks = [-1, 0, 1];
  const tickLabels = ticks
    .map((tick) => {
      const gx = sx(tick).toFixed(1);
      const gy = sy(tick).toFixed(1);
      return `<text x="${gx}" y="${y1 + 21}" text-anchor="middle" class="axis-tick">${tick}</text>
        <text x="${x0 - 13}" y="${Number(gy) + 3.5}" text-anchor="end" class="axis-tick">${tick}</text>`;
    })
    .join("");

  dom.chart.setAttribute("viewBox", `0 0 ${layout.width} ${layout.height}`);
  dom.chart.classList.toggle("show-ghosts", showGhosts);
  dom.chart.setAttribute("aria-label", chartAriaLabel());
  dom.chart.innerHTML = `
    <defs>
      <clipPath id="plot-clip"><rect x="${x0}" y="${y0}" width="${size}" height="${size}" rx="24"/></clipPath>
      <pattern id="plot-dots" width="27.8" height="27.8" patternUnits="userSpaceOnUse">
        <circle cx="1.2" cy="1.2" r="1.05" fill="#17444d" opacity=".24"/>
      </pattern>
      <linearGradient id="plot-sea" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="#e7f4f0"/>
        <stop offset=".55" stop-color="#dbece8"/>
        <stop offset="1" stop-color="#d1e7e2"/>
      </linearGradient>
    </defs>
    <rect x="${x0}" y="${y0}" width="${size}" height="${size}" rx="24" fill="url(#plot-sea)" stroke="#12303c" stroke-width="1.8"/>
    <g clip-path="url(#plot-clip)">
      <rect x="${x0}" y="${y0}" width="${size}" height="${size}" fill="url(#plot-dots)"/>
      <ellipse cx="${centerX + 8}" cy="${centerY - 12}" rx="${size * 0.43}" ry="${size * 0.39}" fill="none" stroke="#1c7f7f" stroke-width="1.2" opacity=".13"/>
      <ellipse cx="${centerX - 4}" cy="${centerY + 14}" rx="${size * 0.35}" ry="${size * 0.29}" fill="none" stroke="#1c7f7f" stroke-width="1.1" opacity=".12" transform="rotate(-12 ${centerX - 4} ${centerY + 14})"/>
      <ellipse cx="${centerX + 18}" cy="${centerY - 22}" rx="${size * 0.25}" ry="${size * 0.22}" fill="none" stroke="#1c7f7f" stroke-width="1" opacity=".11"/>
      ${gridLines}
      ${zone}
      <g class="data-points">${dataPointsMarkup()}</g>
      ${ghosts}
      ${globalBoundary}
      <text x="${x1 - 15}" y="${y0 + 24}" text-anchor="end" class="plot-caption">潮纹海域 · 特征空间</text>
    </g>
    ${tickLabels}
    <text x="${centerX}" y="${y1 + 43}" text-anchor="middle" class="axis-title">潮纹特征 x₁ →</text>
    <text transform="translate(24 ${centerY}) rotate(-90)" text-anchor="middle" class="axis-title">微光特征 x₂ →</text>
    ${layout.side ? chartSideMarkup(last) : ""}
  `;
  dom.chart.classList.toggle("has-boundary", Boolean(weights));
  dom.chart.classList.toggle("show-ghosts", showGhosts);
}

function renderHistory() {
  const bars = Array.from({ length: MAX_ROUNDS }, (_, index) => {
    const entry = state.history[index];
    if (!entry) return '<i class="history-bar is-empty" aria-hidden="true"></i>';
    const scaled = Math.max(0, Math.min(1, (entry.accuracy - 0.7) / 0.3));
    const height = (6 + scaled * 38).toFixed(1);
    const isLatest = index === state.round - 1;
    return `<i class="history-bar${isLatest ? " is-latest" : ""}" style="--bar-h:${height}px" title="第 ${index + 1} 轮：${fmtPct(entry.accuracy)}%" aria-hidden="true"></i>`;
  }).join("");
  dom.historyBars.innerHTML = bars;
  dom.historyBars.setAttribute(
    "aria-label",
    state.history.length
      ? `各轮群岛共识准确率：${state.history.map((entry, index) => `第${index + 1}轮 ${fmtPct(entry.accuracy)}%`).join("，")}`
      : "准确率历史尚未开始",
  );
}

function renderIslandPills() {
  dom.islandPills.innerHTML = ISLANDS.map((island, index) => {
    const solo = fmtPct(state.soloAccuracies[index]);
    return `<span class="island-pill" style="--island-color:${island.color}" title="${island.name}独自学习时，在全海域留出集上的准确率 ${solo}%"><i aria-hidden="true"></i>${island.name}<b>${solo}%</b></span>`;
  }).join("");
}

function renderParcel() {
  if (state.lastLocalUpdates) {
    const numbers = state.lastLocalUpdates[0].map(formatParam);
    dom.parcelIntro.textContent = `上一轮，西屿寄出的全部内容：`;
    dom.parcelValue.textContent = `[ ${numbers.join(", ")} ]`;
  } else {
    dom.parcelIntro.textContent = "每轮每座岛只寄出 4 个模型参数。";
    dom.parcelValue.textContent = "[ ?, ?, ?, ? ]";
  }
}

function renderPilot() {
  const last = state.history.at(-1);
  const isFinished = state.round >= MAX_ROUNDS;
  const autoRunning = Boolean(autoTimer);

  dom.roundValue.textContent = String(state.round).padStart(2, "0");
  dom.roundMax.textContent = String(MAX_ROUNDS);
  dom.accuracyValue.textContent = last ? fmtPct(last.accuracy) : "--.-";
  dom.accuracyValue.classList.toggle("is-placeholder", !last);
  dom.weightBias.textContent = formatParam(state.weights[0]);
  dom.weightX.textContent = formatParam(state.weights[1]);
  dom.weightY.textContent = formatParam(state.weights[2]);
  dom.weightQ.textContent = formatParam(state.weights[3]);
  dom.avgLocalValue.innerHTML = `${fmtPct(state.avgLocalAccuracy)}<small>%</small>`;

  if (last) {
    const diff = last.accuracy - state.avgLocalAccuracy;
    dom.consensusCompare.innerHTML = `${fmtPct(last.accuracy)}<small>%</small>`;
    dom.consensusCaption.textContent = isFinished ? "十轮之后 · 全海域" : `已完成 ${state.round} / ${MAX_ROUNDS} 轮`;
    dom.gainValue.innerHTML = `${signed(diff * 100)}<small>pp</small>`;
    dom.gainValue.parentElement.dataset.trend = diff > 0.0005 ? "up" : diff < -0.0005 ? "down" : "even";
    if (state.round === 1) {
      dom.accuracyChange.textContent =
        Math.abs(diff) < 0.0005
          ? "和各自为战的均值打平，才刚刚开始。"
          : `比各自为战的均值${diff > 0 ? "高" : "低"} ${Math.abs(diff * 100).toFixed(1)} 个百分点。`;
    } else {
      const delta = last.delta * 100;
      dom.accuracyChange.textContent =
        Math.abs(delta) < 0.05
          ? "与上一轮几乎持平，海图已经稳定。"
          : `较上一轮 ${signed(delta)} 个百分点${delta < 0 ? "，不是每轮都会上涨。" : "。"}`;
    }
  } else {
    dom.consensusCompare.textContent = "—";
    dom.consensusCaption.textContent = "十轮后看结果";
    dom.gainValue.textContent = "—";
    if (dom.gainValue.parentElement.dataset) dom.gainValue.parentElement.dataset.trend = "idle";
    dom.accuracyChange.textContent = "升起第一轮共识，看看它会落在哪儿。";
  }

  dom.stepLabel.textContent = isFinished
    ? "十轮航程已完成"
    : state.round === 0
      ? "升起第一轮共识"
      : `升起第 ${state.round + 1} 轮共识`;
  dom.stepBtn.disabled = isFinished || autoRunning;

  dom.autoIcon.textContent = isFinished ? "✓" : autoRunning ? "❚❚" : "▶";
  dom.autoLabel.textContent = isFinished ? "航程已完成" : autoRunning ? "暂停航行" : "自动航行";
  dom.autoBtn.classList.toggle("is-running", autoRunning);
  dom.autoBtn.setAttribute("aria-pressed", autoRunning ? "true" : "false");
  dom.autoBtn.setAttribute("aria-label", autoRunning ? "暂停自动航行" : isFinished ? "自动航行已完成" : "自动航行，连续完成剩余轮次");
  dom.autoBtn.disabled = isFinished && !autoRunning;
  dom.resetBtn.disabled = state.round === 0 && !autoRunning;

  dom.ghostToggle.setAttribute("aria-pressed", showGhosts ? "true" : "false");
  dom.ghostState.textContent = showGhosts ? "对照：开" : "对照：关";
  dom.ghostToggle.classList.toggle("is-on", showGhosts);
  renderHistory();
  renderIslandPills();
  renderParcel();
}

function renderAll() {
  const sea = currentSea();
  dom.seaTitle.textContent = sea.name;
  dom.seaNote.textContent = sea.note;
  updateSkewUi();
  renderChart();
  renderPilot();
}

function clearAuto() {
  if (autoTimer) {
    window.clearInterval(autoTimer);
    autoTimer = 0;
  }
}

function logRound() {
  const entry = state.history.at(-1);
  const acc = fmtPct(entry.accuracy);
  if (state.round === 1) {
    const gap = (entry.accuracy - state.avgLocalAccuracy) * 100;
    const comparison =
      Math.abs(gap) < 0.05
        ? "和各自为战的均值打平"
        : `${gap > 0 ? "比各自为战高" : "比各自为战低"} ${Math.abs(gap).toFixed(1)} 个百分点`;
    setLog(`第 1 轮 · 三座岛各学一步 → 只寄 4 个参数 → 灯塔取平均。全海域准确率 ${acc}%，${comparison}。`);
    return;
  }
  if (state.round < MAX_ROUNDS) {
    const delta = entry.delta * 100;
    if (delta < 0) {
      setLog(`第 ${state.round} 轮 · 新海图广播回三座岛，准确率 ${acc}%（较上轮 ${signed(delta)} 个百分点）。联邦平均不是轮轮都涨。`);
    } else {
      setLog(`第 ${state.round} 轮 · 新海图广播回三座岛，准确率 ${acc}%（较上轮 ${signed(delta)} 个百分点）。`);
    }
    return;
  }
  const gap = (entry.accuracy - state.avgLocalAccuracy) * 100;
  const tail = entry.delta < -0.0005 ? "最后一步略有回落：步数并非越多越好。" : "十轮走完，没有哪座岛交出自己的任何一条样本。";
  setLog(`${MAX_ROUNDS} 轮结束 · 群岛共识 ${acc}%，比三座岛各自为战的平均 ${fmtPct(state.avgLocalAccuracy)}% ${gap >= 0 ? "高" : "低"} ${Math.abs(gap).toFixed(1)} 个百分点。${tail}`);
}

function startFresh({ message = "", toast = "" } = {}) {
  clearAuto();
  state = createSimulation({ seed: currentSea().seed, skew: Number(dom.skewRange.value) });
  renderAll();
  setLog(message || introMessage(Number(dom.skewRange.value)));
  if (toast) showToast(toast);
}

function doStep() {
  if (state.round >= MAX_ROUNDS || !state) return;
  state = runRound(state);
  renderChart();
  renderPilot();
  logRound();
  if (state.round >= MAX_ROUNDS) {
    clearAuto();
    renderPilot();
    showToast(`十轮航程完成：群岛共识 ${fmtPct(state.history.at(-1).accuracy)}%。`, 2600);
  }
}

function startAuto() {
  if (autoTimer || state.round >= MAX_ROUNDS) return;
  autoTimer = window.setInterval(() => {
    if (state.round >= MAX_ROUNDS) {
      clearAuto();
      renderPilot();
      return;
    }
    doStep();
  }, 850);
  doStep();
  if (autoTimer) renderPilot();
}

function pauseAuto() {
  if (!autoTimer) return;
  clearAuto();
  renderPilot();
}

function bindEvents() {
  dom.stepBtn.addEventListener("click", doStep);
  dom.autoBtn.addEventListener("click", () => {
    if (autoTimer) pauseAuto();
    else startAuto();
  });
  dom.resetBtn.addEventListener("click", () => {
    startFresh({ toast: "海面恢复了平静，实验从头开始。" });
  });
  dom.newSeaBtn.addEventListener("click", () => {
    clearAuto();
    seaIndex = (seaIndex + 1) % SEAS.length;
    startFresh({ toast: `换片海：${currentSea().name}。同样的算法，换一套贝壳样本。` });
  });
  dom.skewRange.addEventListener("input", () => {
    const skew = updateSkewUi();
    startFresh();
    dom.liveRegion.textContent = `偏科程度改为 ${skew}%，实验重新开始。`;
  });
  dom.ghostToggle.addEventListener("click", () => {
    showGhosts = !showGhosts;
    renderPilot();
    renderChart();
  });
  dom.aboutBtn.addEventListener("click", () => dom.aboutDialog.showModal());
  dom.aboutClose.addEventListener("click", () => dom.aboutDialog.close());
  dom.aboutCloseBottom.addEventListener("click", () => dom.aboutDialog.close());
  dom.aboutDialog.addEventListener("click", (event) => {
    if (event.target === dom.aboutDialog) dom.aboutDialog.close();
  });
  compactQuery.addEventListener("change", () => {
    if (state) renderChart();
  });
}

bindEvents();
startFresh();
