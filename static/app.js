const $ = (s) => document.querySelector(s);
const FIELDS = [
  { key: "rainfall",      label: "Rain",     unit: "mm", min: 0, max: 500, step: 0.1 },
  { key: "river_level",   label: "River",    unit: "m",  min: 0, max: 20,  step: 0.01 },
  { key: "humidity",      label: "Humidity", unit: "%",  min: 0, max: 100, step: 1 },
  { key: "temperature",   label: "Temp",     unit: "°C", min: -10, max: 55, step: 0.1 },
  { key: "soil_moisture", label: "Soil",     unit: "%",  min: 0, max: 100, step: 1 },
];
const GAUGE_MAX = 12;
const state = { presets: [], samples: [], chart: null, lossChart: null };
const pct = (v) => (v * 100).toFixed(v < 0.01 && v > 0 ? 1 : 0) + "%";

Chart.defaults.color = "#8fb0bd";
Chart.defaults.font.family = '"Instrument Sans", sans-serif';
Chart.defaults.borderColor = "rgba(143,176,189,.15)";

/* ---------- input grid ---------- */
function buildGrid() {
  let h = "<thead><tr><th scope='col'>Day</th>" +
    FIELDS.map((f) => `<th scope="col">${f.label}<span>${f.unit}</span></th>`).join("") + "</tr></thead><tbody>";
  for (let d = 0; d < 7; d++) {
    const n = 6 - d;
    const lbl = n === 0 ? "Today" : `${n} day${n > 1 ? "s" : ""} ago`;
    h += `<tr><th scope="row">${lbl}</th>` + FIELDS.map((f) =>
      `<td><input type="number" inputmode="decimal" data-d="${d}" data-k="${f.key}" min="${f.min}" max="${f.max}" step="${f.step}" aria-label="${f.label} ${lbl}"></td>`
    ).join("") + "</tr>";
  }
  $("#grid").innerHTML = h + "</tbody>";
}
function fill(history) {
  history.forEach((row, d) => FIELDS.forEach((f) => {
    document.querySelector(`input[data-d="${d}"][data-k="${f.key}"]`).value = row[f.key];
  }));
}
function readGrid() {
  const rows = [];
  for (let d = 0; d < 7; d++) {
    const row = {};
    for (const f of FIELDS) {
      const el = document.querySelector(`input[data-d="${d}"][data-k="${f.key}"]`);
      const v = parseFloat(el.value);
      if (Number.isNaN(v)) throw new Error("Fill in every box before predicting.");
      if (v < f.min || v > f.max) throw new Error(`${f.label} must be between ${f.min} and ${f.max} ${f.unit}.`);
      row[f.key] = v;
    }
    rows.push(row);
  }
  return rows;
}
function buildPresets() {
  const box = $("#presets");
  box.innerHTML = "";
  state.presets.forEach((p) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "chip"; b.dataset.id = p.id;
    b.innerHTML = `${p.name}<small>${p.note}</small>`;
    b.onclick = () => { selectChip(p.id); fill(p.history); predict(); };
    box.appendChild(b);
  });
  const r = document.createElement("button");
  r.type = "button"; r.className = "chip"; r.dataset.id = "random";
  r.innerHTML = "Random day<small>From unseen test data</small>";
  r.onclick = () => {
    selectChip("random");
    fill(state.samples[Math.floor(Math.random() * state.samples.length)]);
    predict();
  };
  box.appendChild(r);
}
function selectChip(id) {
  document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("on", c.dataset.id === id));
}

/* ---------- prediction ---------- */
async function predict() {
  const err = $("#error"), btn = $("#run");
  err.hidden = true;
  let history;
  try { history = readGrid(); } catch (e) { err.textContent = e.message; err.hidden = false; return; }
  btn.disabled = true; btn.textContent = "Forecasting...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ history }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "The server could not make a forecast.");
    render(data, history);
  } catch (e) {
    err.textContent = e.message.includes("fetch") ? "Can't reach the server. Is app.py still running?" : e.message;
    err.hidden = false;
  } finally {
    btn.disabled = false; btn.textContent = "Predict flood risk";
  }
}

function gaugeSVG(now, pred, danger) {
  const top = 14, bot = 336, H = bot - top;
  const y = (v) => bot - (Math.min(v, GAUGE_MAX) / GAUGE_MAX) * H;
  let ticks = "";
  for (let m = 0; m <= GAUGE_MAX; m += 2) {
    ticks += `<line x1="44" x2="52" y1="${y(m)}" y2="${y(m)}" stroke="#3b6a80"/><text x="38" y="${y(m) + 4}" text-anchor="end">${m}</text>`;
  }
  const scale = Math.min(pred, GAUGE_MAX) / GAUGE_MAX;
  const over = pred >= danger;
  return `<svg class="gauge" viewBox="0 0 140 350" role="img" aria-label="River level gauge. Forecast ${pred.toFixed(1)} metres, danger mark ${danger} metres.">
    <rect x="52" y="${top}" width="30" height="${H}" rx="6" fill="#08202e" stroke="#1f4a61"/>
    <clipPath id="tube"><rect x="52" y="${top}" width="30" height="${H}" rx="6"/></clipPath>
    <g clip-path="url(#tube)">
      <rect class="fill" id="fill" x="52" y="${top}" width="30" height="${H}" fill="${over ? "#ef5b5b" : "#3fc1d1"}" opacity=".85" data-scale="${scale}"/>
    </g>
    ${ticks}
    <line x1="48" x2="134" y1="${y(danger)}" y2="${y(danger)}" stroke="#ef5b5b" stroke-width="1.5" stroke-dasharray="4 3"/>
    <text class="lab-d" x="86" y="${y(danger) - 5}">Danger ${danger} m</text>
    <line x1="52" x2="82" y1="${y(now)}" y2="${y(now)}" stroke="#e8f4f5" stroke-width="2"/>
    <text x="88" y="${y(now) + (Math.abs(y(now) - y(pred)) < 14 ? 16 : 4)}">Now ${now.toFixed(1)} m</text>
    <text class="lab-f" x="88" y="${y(pred) + 4}">Tomorrow ${pred.toFixed(1)} m</text>
  </svg>`;
}

function render(r, history) {
  const e = r.ensemble;
  $("#result").innerHTML = `
    <div class="verdict risk-${e.risk}">
      ${gaugeSVG(r.current_level, r.lstm.predicted_level, r.danger_level)}
      <div class="risk-text">
        <p class="label">Tomorrow's flood risk</p>
        <p class="big">${e.label}</p>
        <p class="prob"><b>${pct(e.probability)}</b> chance the river reaches ${r.danger_level} m</p>
        <p class="advice">${e.advice}</p>
      </div>
    </div>
    <div class="models-row">
      <div class="mini"><h3>Random Forest</h3><div class="v">${pct(r.random_forest.probability)}</div>
        <p>flood probability from today's conditions</p><div class="bar"><i data-w="${r.random_forest.probability * 100}"></i></div></div>
      <div class="mini"><h3>LSTM network</h3><div class="v">${r.lstm.predicted_level.toFixed(2)} m</div>
        <p>forecast level, ${pct(r.lstm.probability)} flood probability</p><div class="bar"><i data-w="${r.lstm.probability * 100}"></i></div></div>
    </div>
    <div class="chartbox"><canvas id="chart" role="img" aria-label="Chart of the last seven days of river level and rainfall with tomorrow's forecast"></canvas></div>`;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    const f = $("#fill"); if (f) f.style.transform = `scaleY(${f.dataset.scale})`;
    document.querySelectorAll(".bar i").forEach((i) => (i.style.width = i.dataset.w + "%"));
  }));
  drawChart(r, history);
}

function drawChart(r, history) {
  if (state.chart) state.chart.destroy();
  const labels = ["-6d", "-5d", "-4d", "-3d", "-2d", "Yesterday", "Today", "Tomorrow"];
  const levels = history.map((h) => h.river_level).concat([null]);
  const rain = history.map((h) => h.rainfall).concat([null]);
  const forecast = Array(6).fill(null).concat([history[6].river_level, r.lstm.predicted_level]);
  const danger = Array(8).fill(r.danger_level);
  state.chart = new Chart($("#chart"), {
    data: {
      labels,
      datasets: [
        { type: "bar", label: "Rain (mm)", data: rain, yAxisID: "y2", backgroundColor: "rgba(143,176,189,.28)", borderRadius: 4, order: 4 },
        { type: "line", label: "River level (m)", data: levels, borderColor: "#3fc1d1", backgroundColor: "#3fc1d1", tension: .3, pointRadius: 3, borderWidth: 2.5, order: 2 },
        { type: "line", label: "LSTM forecast", data: forecast, borderColor: "#e8f4f5", borderDash: [6, 4], pointRadius: [0, 0, 0, 0, 0, 0, 0, 6], pointBackgroundColor: "#e8f4f5", borderWidth: 2, order: 1 },
        { type: "line", label: "Danger level", data: danger, borderColor: "#ef5b5b", borderDash: [3, 3], pointRadius: 0, borderWidth: 1.5, order: 3 },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: "index", intersect: false },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, usePointStyle: true } } },
      scales: {
        y: { title: { display: true, text: "River level (m)" }, suggestedMin: 0, suggestedMax: Math.max(7, r.lstm.predicted_level + 1) },
        y2: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Rain (mm)" }, suggestedMax: 250, min: 0 },
      },
    },
  });
}

/* ---------- model performance ---------- */
const NICE = {
  rain_today: "Rain today", rain_3day: "Rain, 3 days", rain_7day: "Rain, 7 days", river_level: "River level",
  river_change: "Level change", humidity: "Humidity", temperature: "Temperature", soil_moisture: "Soil moisture",
};
function metricCard(title, sub, rows) {
  return `<div class="panel m-card"><h3>${title}<span>${sub}</span></h3><dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl></div>`;
}
const f3 = (v) => (v == null ? "n/a" : Number(v).toFixed(3));
async function loadMetrics() {
  const m = await (await fetch("/api/metrics")).json();
  const d = m.dataset;
  $("#m-note").textContent = `Tested on ${d.test.toLocaleString()} unseen days from ${d.days.toLocaleString()} (${d.source} data). Floods happen on ${(d.flood_rate * 100).toFixed(0)}% of days, so recall and F1 matter more than accuracy.`;
  const clf = (x) => [["Accuracy", f3(x.accuracy)], ["Precision", f3(x.precision)], ["Recall", f3(x.recall)], ["F1 score", f3(x.f1)], ["ROC AUC", f3(x.roc_auc)]];
  $("#m-grid").innerHTML =
    metricCard("Random Forest", "classifier", clf(m.random_forest)) +
    metricCard("LSTM", "level forecast", [["Mean error", f3(m.lstm.mae) + " m"], ["RMSE", f3(m.lstm.rmse) + " m"], ["R²", f3(m.lstm.r2)], ["Flood recall", f3(m.lstm.recall)], ["Flood F1", f3(m.lstm.f1)]]) +
    metricCard("Combined", "average of both", clf(m.ensemble));
  const imp = Object.entries(m.random_forest.feature_importance).sort((a, b) => b[1] - a[1]);
  const top = imp[0][1] || 1;
  $("#importance").innerHTML = imp.map(([k, v]) =>
    `<div class="imp"><span>${NICE[k] || k}</span><div class="bar"><i style="width:${(v / top) * 100}%"></i></div><em>${(v * 100).toFixed(0)}%</em></div>`).join("");
  const h = m.lstm.history;
  state.lossChart = new Chart($("#loss"), {
    type: "line",
    data: { labels: h.loss.map((_, i) => i + 1), datasets: [
      { label: "Training", data: h.loss, borderColor: "#3fc1d1", pointRadius: 0, tension: .3 },
      { label: "Validation", data: h.val_loss, borderColor: "#f2c14e", pointRadius: 0, tension: .3 }] },
    options: { responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: "bottom", labels: { usePointStyle: true, boxWidth: 10 } } },
      scales: { x: { title: { display: true, text: "Epoch" } }, y: { title: { display: true, text: "Loss (scaled MSE)" } } } },
  });
}

/* ---------- start ---------- */
(async function init() {
  buildGrid();
  $("#run").onclick = predict;
  try {
    const data = await (await fetch("/api/presets")).json();
    state.presets = data.presets; state.samples = data.samples;
    buildPresets();
    const start = state.presets.find((p) => p.id === "watch") || state.presets[0];
    selectChip(start.id); fill(start.history);
    await predict();
    loadMetrics();
  } catch (e) {
    $("#result").innerHTML = '<p class="empty">Could not reach the server. Start it with <code>python app.py</code> and reload.</p>';
  }
})();
