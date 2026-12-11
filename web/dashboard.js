"use strict";

const $ = (id) => document.getElementById(id);
const market = JSON.parse($("snapshot").textContent);
const rows = market.rows;
const signalLabels = {
  break_high: ["突破", "高点"],
  break_low: ["跌破", "低点"],
  near_high: ["接近", "高点"],
  near_low: ["接近", "低点"],
  neutral: ["区间内"],
  insufficient: ["历史不足"]
};
const digits = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 3 });
const percentages = new Intl.NumberFormat("zh-CN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const chartDigits = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 5 });
const collator = new Intl.Collator("zh-CN", { numeric: true });
const defaultDays = market.intervals.find((days) => days === 365) ?? market.intervals.at(-1);
const state = {
  panel: $("tab-table").getAttribute("aria-controls"),
  tableDays: defaultDays,
  trendDays: defaultDays,
  sort: "change",
  ascending: false,
  product: rows.find((row) => row.id === "SHFE.au")?.id ?? rows[0].id
};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

const number = (value) => value == null ? "—" : digits.format(value);
const percent = (value) => value == null ? "—" : percentages.format(value) + "%";
const signClass = (value) => value > 0 ? "up" : value < 0 ? "down" : "";
const signedPercent = (value) => (value > 0 ? "+" : "") + percent(value);
const nameOf = (row) => row.name === row.symbol ? row.symbol.toUpperCase() : row.name;

function signalLabel(row) {
  const [action, level] = signalLabels[row.signal];
  return level ? action + " " + row.signal_days + " 天" + level : action;
}

function signalStatus(row) {
  const [, level] = signalLabels[row.signal];
  const tone = row.signal.endsWith("_high") ? "high" : row.signal.endsWith("_low") ? "low" : "";
  const node = element("span", signalLabel(row), "signal " + tone);
  if (level) node.title = "参考" + level + " " + number(row.reference_price);
  return node;
}

function signalDistance(row) {
  if (row.distance == null) return element("span", "—", "signal-distance");
  const prefix = { break_high: "高出", break_low: "低于" }[row.signal] ?? "相距";
  return element("span", prefix + " " + percent(row.distance), "signal-distance");
}

function rangeTitle(row, range) {
  return "当前收盘 " + number(row.close) + " · 区间最低 " + number(range.low) +
    " · 区间最高 " + number(range.high);
}

function option(value, text) {
  const node = element("option", text);
  node.value = value;
  return node;
}

function renderMetrics() {
  const current = rows.filter((row) => row.date === market.date);
  const changes = current.filter((row) => row.change != null);
  const up = changes.filter((row) => row.change > 0).length;
  const down = changes.filter((row) => row.change < 0).length;
  const highs = current.filter((row) => row.signal.endsWith("_high")).length;
  const lows = current.filter((row) => row.signal.endsWith("_low")).length;
  const metrics = [
    { title: "覆盖品种", value: rows.length, detail: "覆盖 " + new Set(rows.map((row) => row.exchange)).size + " 家交易所", icon: "▦" },
    { title: "上涨品种", value: up, detail: "可比品种 " + changes.length + " 个", icon: "↗", tone: "up" },
    { title: "下跌品种", value: down, detail: "持平 " + (changes.length - up - down) + " 个", icon: "↘", tone: "down" },
    { title: "高低点提醒", value: highs + lows, detail: "高点 " + highs + " · 低点 " + lows, icon: "◈" }
  ];
  for (const metric of metrics) {
    const card = element("article", undefined, "metric");
    const header = element("div", metric.title, "metric-label");
    const icon = element("span", metric.icon, "metric-icon " + (metric.tone ?? ""));
    icon.setAttribute("aria-hidden", "true");
    header.append(icon);
    card.append(header, element("div", metric.value, "metric-value " + (metric.tone ?? "")),
      element("div", metric.detail, "metric-detail"));
    $("metrics").append(card);
  }
}

function filterRows() {
  const query = $("search").value.trim().toLowerCase();
  const signal = $("signal").value;
  const exchange = $("exchange").value;
  const candidates = rows.filter((row) =>
    (!query || (row.name + " " + row.id).toLowerCase().includes(query)) &&
    (!signal || row.signal === signal));
  return { candidates, matches: candidates.filter((row) => !exchange || row.exchange === exchange) };
}

function showTrend(id, days) {
  state.product = id;
  if (typeof days === "number") state.trendDays = days;
  activateTab($("tab-trend"), true);
}

function productName(row) {
  const node = element("span", nameOf(row), "product-name");
  if (row.name !== row.symbol) node.append(element("span", row.symbol, "code"));
  return node;
}

function renderOverview(matches, candidates) {
  const changes = matches.filter((row) => row.date === market.date && row.change != null);
  const gainers = changes.filter((row) => row.change > 0).sort((a, b) => b.change - a.change).slice(0, 5);
  const losers = changes.filter((row) => row.change < 0).sort((a, b) => a.change - b.change).slice(0, 5);
  const ranked = [...gainers, ...losers];
  const largest = Math.max(...ranked.map((row) => Math.abs(row.change)));
  const ranking = ranked.map((row) => {
    const button = element("button", undefined, "rank-row");
    button.type = "button";
    button.title = row.id + " · 查看走势";
    button.addEventListener("click", () => showTrend(row.id));
    const tone = signClass(row.change);
    const track = element("span", undefined, "bar-track");
    track.setAttribute("aria-hidden", "true");
    const bar = element("i", undefined, "bar " + tone);
    bar.style.setProperty("--width", (Math.abs(row.change) / largest * 50) + "%");
    track.append(bar);
    button.append(productName(row), track, element("span", signedPercent(row.change), "change " + tone));
    return button;
  });
  $("rank").replaceChildren(...(ranking.length ? ranking :
    [element("p", "当前筛选条件下没有可比较的涨跌日线。", "empty")]));

  const counts = Object.entries(market.exchanges).map(([code, name]) => ({
    code, name, count: candidates.filter((row) => row.exchange === code).length
  }));
  const maxCount = Math.max(1, ...counts.map(({ count }) => count));
  const distribution = counts.map(({ code, name, count }) => {
    const button = element("button", undefined, "exchange-row");
    button.type = "button";
    button.setAttribute("aria-pressed", String($("exchange").value === code));
    button.addEventListener("click", () => {
      $("exchange").value = $("exchange").value === code ? "" : code;
      render();
      $("distribution").querySelector('[data-exchange="' + code + '"]').focus();
    });
    button.dataset.exchange = code;
    const heading = element("span", name, "exchange-name");
    heading.append(element("span", code, "code"));
    const track = element("span", undefined, "exchange-track");
    track.setAttribute("aria-hidden", "true");
    const bar = element("i");
    bar.style.setProperty("--width", (count / maxCount * 100) + "%");
    track.append(bar);
    button.append(heading, track, element("span", count + " 个", "exchange-count"));
    return button;
  });
  $("distribution").replaceChildren(...distribution);
}

function productCell(row) {
  const cell = element("div", undefined, "product-cell");
  const button = element("button", nameOf(row), "product-link");
  button.type = "button";
  button.title = row.id + " · 查看走势";
  button.addEventListener("click", () => showTrend(row.id, state.panel === "table-view" ? state.tableDays : undefined));
  cell.append(button);
  if (row.name !== row.symbol) cell.append(element("span", row.symbol, "code"));
  if (row.date !== market.date) {
    const stale = element("span", row.date.slice(5), "stale");
    stale.title = "最新日线日期 " + row.date;
    cell.append(stale);
  }
  return cell;
}

function renderHeatmap(matches) {
  $("heat-empty").hidden = matches.length > 0;
  $("heat-scroll").hidden = matches.length === 0;
  const head = element("tr");
  for (const title of ["期货品种", ...market.intervals.map((days) => days + "天")]) {
    const th = element("th", title);
    th.scope = "col";
    head.append(th);
  }
  const grid = $("heat-grid");
  const header = element("thead");
  header.append(head);
  const body = element("tbody");
  for (const row of [...matches].sort((a, b) => collator.compare(a.id, b.id))) {
    const tr = element("tr");
    const th = element("th");
    th.scope = "row";
    th.append(productCell(row));
    tr.append(th);
    for (const days of market.intervals) {
      const window = row.windows[days];
      const button = element("button", percent(window.position), "heat-cell");
      button.type = "button";
      const missing = window.position == null;
      const high = window.position >= 50;
      const intensity = missing ? 0 : Math.abs(window.position - 50) / 50;
      button.classList.toggle("high", high);
      button.classList.toggle("missing", missing);
      // Switch to white text at the contrast threshold for each color.
      button.classList.toggle("strong", intensity >= (high ? 0.71 : 0.77));
      button.style.setProperty("--heat-strength", (intensity * 100) + "%");
      button.title = rangeTitle(row, window) + " · " + window.count + " 根日线";
      button.setAttribute("aria-label", nameOf(row) + " " + days + "天，收盘位置 " +
        percent(window.position) + "，" + button.title + "，查看走势");
      button.addEventListener("click", () => showTrend(row.id, days));
      const cell = element("td");
      cell.append(button);
      tr.append(cell);
    }
    body.append(tr);
  }
  grid.replaceChildren(header, body);
}

function sortedRows(matches, columns) {
  const column = columns.find(({ key }) => key === state.sort);
  return [...matches].sort((a, b) => {
    const left = column.get(a);
    const right = column.get(b);
    if (left == null || right == null) return Number(left == null) - Number(right == null);
    const order = typeof left === "number" ? left - right : collator.compare(left, right);
    return state.ascending ? order : -order;
  });
}

function tableColumns() {
  const periods = state.tableDays === "all" ? market.intervals : [state.tableDays];
  const ranges = periods.flatMap((days) => [
    { key: "high-" + days, label: days + "天最高", get: (r) => r.windows[days].high, format: number },
    { key: "low-" + days, label: days + "天最低", get: (r) => r.windows[days].low, format: number },
    { key: "position-" + days, label: days + "天收盘位置", get: (r) => r.windows[days].position,
      render: (row) => {
        const range = row.windows[days];
        const position = element("span", percent(range.position));
        position.title = rangeTitle(row, range);
        return position;
      } }
  ]);
  return [
    { key: "name", label: "期货品种", get: (r) => nameOf(r), render: productCell },
    { key: "close", label: "最近收盘", get: (r) => r.close, format: number },
    { key: "change", label: "日涨跌", get: (r) => r.change, render: (r) =>
      element("span", signedPercent(r.change), "change " + signClass(r.change)) },
    { key: "high", label: "日最高", get: (r) => r.high, format: number },
    { key: "low", label: "日最低", get: (r) => r.low, format: number },
    { key: "signal", label: "高低点状态", className: "signal-column", get: signalLabel, render: signalStatus },
    { key: "distance", label: "距高低点", get: (r) => r.distance, render: signalDistance },
    { key: "exchange", label: "交易所", get: (r) => r.exchange, format: (v) => market.exchanges[v] },
    ...ranges
  ];
}

function renderTable(matches) {
  $("table-empty").hidden = matches.length > 0;
  $("table-scroll").hidden = matches.length === 0;
  const columns = tableColumns();
  if (!columns.some((column) => column.key === state.sort)) {
    state.sort = "change";
    state.ascending = false;
  }
  const header = element("thead");
  const head = element("tr");
  for (const column of columns) {
    const th = element("th", undefined, column.className);
    th.scope = "col";
    const active = column.key === state.sort;
    if (active) th.setAttribute("aria-sort", state.ascending ? "ascending" : "descending");
    const button = element("button", column.label);
    button.type = "button";
    button.dataset.sort = column.key;
    const arrow = element("span", active ? (state.ascending ? "↑" : "↓") : "↕", "sort-arrow");
    arrow.setAttribute("aria-hidden", "true");
    button.append(arrow);
    button.addEventListener("click", () => {
      state.ascending = active ? !state.ascending : true;
      state.sort = column.key;
      renderTable(matches);
      $("detail-grid").querySelector('[data-sort="' + column.key + '"]').focus({ preventScroll: true });
    });
    th.append(button);
    head.append(th);
  }
  header.append(head);
  const body = element("tbody");
  for (const row of sortedRows(matches, columns)) {
    const tr = element("tr");
    for (const [index, column] of columns.entries()) {
      const cell = element(index === 0 ? "th" : "td", undefined, column.className);
      if (index === 0) cell.scope = "row";
      if (column.render) cell.append(column.render(row));
      else cell.textContent = column.format(column.get(row));
      tr.append(cell);
    }
    body.append(tr);
  }
  $("detail-grid").replaceChildren(header, body);
}

const canvas = $("chart");
const context = canvas.getContext("2d");
const chart = { bars: [], index: 0, left: 0, right: 0 };
const theme = getComputedStyle(document.documentElement);
const chartColors = Object.fromEntries([
  "line", "muted", "accent", "chart-guide", "chart-fill", "chart-fill-end"
].map((key) => [key, theme.getPropertyValue("--" + key).trim()]));

function drawChart() {
  const { bars, index } = chart;
  const { width, height } = canvas.getBoundingClientRect();
  if (!context || !bars.length || !width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.font = "11px system-ui, sans-serif";
  const closes = bars.map((bar) => bar[4]);
  const min = Math.min(...closes);
  const max = Math.max(...closes);
  const margin = (max - min) * 0.08 || Math.abs(min) * 0.01 || 1;
  const rawStep = (max - min + 2 * margin) / 4;
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const step = magnitude * [1, 2, 2.5, 5, 10].find((multiple) => multiple * magnitude >= rawStep);
  const floor = Math.floor((min - margin) / step) * step;
  const ceiling = Math.ceil((max + margin) / step) * step;
  const tickCount = Math.round((ceiling - floor) / step);
  const left = Math.max(context.measureText(chartDigits.format(floor)).width,
    context.measureText(chartDigits.format(ceiling)).width) + 13;
  const right = width - 12;
  const top = 12;
  const bottom = height - 29;
  const x = (i) => bars.length === 1 ? (left + right) / 2 : left + i / (bars.length - 1) * (right - left);
  const y = (price) => bottom - (price - floor) / (ceiling - floor) * (bottom - top);
  chart.left = left;
  chart.right = right;

  context.strokeStyle = chartColors.line;
  context.fillStyle = chartColors.muted;
  context.textBaseline = "middle";
  context.textAlign = "right";
  for (let tick = 0; tick <= tickCount; tick += 1) {
    const price = floor + step * tick;
    const line = y(price);
    context.beginPath();
    context.moveTo(left, line);
    context.lineTo(right, line);
    context.stroke();
    context.fillText(chartDigits.format(price), left - 8, line);
  }
  const ticks = Math.min(bars.length, width > 550 ? 6 : 3);
  for (let tick = 0; tick < ticks; tick += 1) {
    const point = ticks === 1 ? 0 : Math.round(tick * (bars.length - 1) / (ticks - 1));
    context.textAlign = ticks === 1 ? "center" : tick === 0 ? "left" : tick === ticks - 1 ? "right" : "center";
    context.fillText(bars[point][0].slice(5), x(point), height - 12);
  }

  context.beginPath();
  for (const [i, close] of closes.entries()) {
    if (i === 0) context.moveTo(x(i), y(close));
    else context.lineTo(x(i), y(close));
  }
  context.lineJoin = "round";
  context.lineWidth = 2;
  context.strokeStyle = chartColors.accent;
  context.stroke();
  const fill = context.createLinearGradient(0, top, 0, bottom);
  fill.addColorStop(0, chartColors["chart-fill"]);
  fill.addColorStop(1, chartColors["chart-fill-end"]);
  context.lineTo(x(bars.length - 1), bottom);
  context.lineTo(x(0), bottom);
  context.closePath();
  context.fillStyle = fill;
  context.fill();

  context.beginPath();
  context.setLineDash([4, 4]);
  context.lineWidth = 1;
  context.strokeStyle = chartColors["chart-guide"];
  context.moveTo(x(index), top);
  context.lineTo(x(index), bottom);
  context.stroke();
  context.setLineDash([]);
  context.beginPath();
  context.arc(x(index), y(closes[index]), 4, 0, Math.PI * 2);
  context.fillStyle = chartColors.accent;
  context.fill();
}

function showChartReading() {
  const [date, open, high, low, close] = chart.bars[chart.index];
  const reading = [["日期", date], ["开盘", number(open)], ["最高", number(high)], ["最低", number(low)], ["收盘", number(close)]];
  $("chart-values").replaceChildren(...reading.map(([label, value]) => {
    const field = element("span", label + " ");
    field.append(element("b", value));
    return field;
  }));
}

function renderTrend(matches) {
  const selected = matches.find((row) => row.id === state.product) ?? matches[0];
  $("trend-empty").hidden = Boolean(selected);
  $("trend-content").hidden = !selected;
  $("product").disabled = !selected;
  $("product").replaceChildren(...matches.map((row) => option(row.id, nameOf(row) + " · " + row.id)));
  if (!selected) {
    $("trend-meta").textContent = "";
    chart.bars = [];
    return;
  }

  state.product = selected.id;
  $("product").value = selected.id;
  const cutoff = new Date(selected.date + "T00:00:00Z");
  cutoff.setUTCDate(cutoff.getUTCDate() - state.trendDays + 1);
  chart.bars = selected.history.filter(([date]) => date >= cutoff.toISOString().slice(0, 10));
  chart.index = chart.bars.length - 1;
  const window = selected.windows[state.trendDays];
  $("trend-meta").textContent = market.exchanges[selected.exchange] + " · " + selected.id +
    " · " + chart.bars[0][0] + " 至 " + selected.date + " · " + window.count + " 根日线";
  const stats = [
    ["最近收盘", number(selected.close)], ["日涨跌", signedPercent(selected.change), signClass(selected.change)],
    ["区间最高", number(window.high)], ["区间最低", number(window.low)]
  ];
  $("trend-stats").replaceChildren(...stats.map(([label, value, tone]) => {
    const field = element("div", label, "trend-stat");
    field.append(element("strong", value, "change " + (tone ?? "")));
    return field;
  }));
  drawChart();
  showChartReading();
}

function updateChartIndex(index) {
  const next = Math.max(0, Math.min(chart.bars.length - 1, index));
  if (!chart.bars.length || next === chart.index) return;
  chart.index = next;
  drawChart();
  showChartReading();
}

function csvCell(value) {
  if (typeof value === "number") return String(Math.round(value * 1000000) / 1000000);
  const text = value == null ? "" : String(value);
  const safe = /^[\s]*[=+\-@\t\r\n]/.test(text) ? "'" + text : text;
  return '"' + safe.replaceAll('"', '""') + '"';
}

function downloadCsv() {
  const { matches } = filterRows();
  const header = ["品种", "代码", "交易所", "交易日", "开盘", "最高", "最低", "收盘", "日涨跌%",
    "高低点状态", "参考价", "距参考价%", "数据类型"];
  for (const days of market.intervals) {
    header.push(days + "天最高", days + "天最低", days + "天收盘位置%", days + "天日线数量");
  }
  const data = sortedRows(matches, tableColumns()).map((row) => {
    const cells = [row.name, row.symbol, row.exchange, row.date, row.open, row.high, row.low, row.close,
      row.change, signalLabel(row), row.reference_price, row.distance, market.demo ? "示例" : "天勤量化"];
    for (const days of market.intervals) {
      const window = row.windows[days];
      cells.push(window.high, window.low, window.position, window.count);
    }
    return cells;
  });
  const csv = [header, ...data].map((row) => row.map(csvCell).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob(["\uFEFF", csv], { type: "text/csv;charset=utf-8" }));
  const link = element("a");
  link.href = url;
  link.download = "期货行情-" + (market.demo ? "示例-" : "") + market.date + ".csv";
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

const tabs = [...document.querySelectorAll('[role="tab"]')];

function activateTab(tab, focus = false) {
  state.panel = tab.getAttribute("aria-controls");
  for (const item of tabs) {
    const active = item === tab;
    item.setAttribute("aria-selected", String(active));
    item.tabIndex = active ? 0 : -1;
    $(item.getAttribute("aria-controls")).hidden = !active;
  }
  render();
  if (focus) tab.focus();
}

function render() {
  const { matches, candidates } = filterRows();
  $("result-count").textContent = matches.length + " / " + rows.length + " 个品种";
  $("reset").hidden = !$("search").value && !$("exchange").value && !$("signal").value;
  $("download").disabled = matches.length === 0;
  const isTable = state.panel === "table-view";
  $("days-filter").hidden = state.panel !== "trend" && !isTable;
  const allOption = $("days").options[0];
  allOption.hidden = allOption.disabled = !isTable;
  $("days").value = isTable ? state.tableDays : state.trendDays;
  if (state.panel === "overview") renderOverview(matches, candidates);
  if (state.panel === "heatmap") renderHeatmap(matches);
  if (state.panel === "trend") renderTrend(matches);
  if (state.panel === "table-view") renderTable(matches);
}

$("session").dateTime = market.date;
$("session").textContent = market.date;
$("data-time").dateTime = market.data_time ?? market.date;
$("data-time").textContent = market.data_time
  ? market.data_time.slice(0, 16).replace("T", " ") + " 北京时间"
  : market.date;
$("source").lastElementChild.textContent = market.demo ? "示例数据" : "天勤量化";
$("source").classList.toggle("sample", market.demo);
const missing = market.expected - rows.length;
const older = rows.filter((row) => row.date !== market.date).length;
const coverage = [];
if (missing > 0) coverage.push(missing + " 个品种暂无可用指数日线");
if (older) coverage.push(older + " 个品种显示更早的日线");
$("coverage").hidden = coverage.length === 0;
$("coverage").textContent = coverage.join("，") + "。";

for (const [id, name] of Object.entries(market.exchanges)) $("exchange").append(option(id, name));
$("days").append(option("all", "全部周期"));
for (const days of market.intervals) $("days").append(option(days, days + "天"));
$("search").addEventListener("input", render);
$("exchange").addEventListener("change", render);
$("signal").addEventListener("change", render);
$("product").addEventListener("change", () => { state.product = $("product").value; render(); });
$("days").addEventListener("change", () => {
  const days = $("days").value;
  if (state.panel === "table-view") state.tableDays = days === "all" ? days : Number(days);
  if (state.panel === "trend") state.trendDays = Number(days);
  render();
});
$("reset").addEventListener("click", () => {
  for (const id of ["search", "exchange", "signal"]) $(id).value = "";
  render();
  $("search").focus();
});
$("download").addEventListener("click", downloadCsv);
$("method-link").addEventListener("click", () => { $("methodology").open = true; });

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", (event) => {
    const directions = { ArrowLeft: (index + tabs.length - 1) % tabs.length,
      ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 };
    const target = directions[event.key];
    if (target === undefined) return;
    event.preventDefault();
    activateTab(tabs[target], true);
  });
}

const moveChart = (event) => {
  const fraction = (event.offsetX - chart.left) / (chart.right - chart.left);
  updateChartIndex(Math.round(fraction * (chart.bars.length - 1)));
};
canvas.addEventListener("pointermove", moveChart);
canvas.addEventListener("pointerdown", moveChart);
canvas.addEventListener("keydown", (event) => {
  const indexes = { ArrowLeft: chart.index - 1, ArrowRight: chart.index + 1, Home: 0, End: chart.bars.length - 1 };
  if (!(event.key in indexes)) return;
  event.preventDefault();
  updateChartIndex(indexes[event.key]);
});
new ResizeObserver(drawChart).observe(canvas);
const tableScroll = $("table-scroll");
const tableSize = new ResizeObserver(() => {
  $("table-hint").hidden = tableScroll.clientWidth === 0 || tableScroll.scrollWidth <= tableScroll.clientWidth;
});
tableSize.observe(tableScroll);
tableSize.observe($("detail-grid"));
renderMetrics();
render();
