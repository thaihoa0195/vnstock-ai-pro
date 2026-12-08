/* VN-Stock AI Pro – giao diện */
const VN30 = ["ACB","BCM","BID","BVH","CTG","FPT","GAS","GVR","HDB","HPG","LPB","MBB","MSN","MWG","PLX",
  "SAB","SHB","SSB","SSI","STB","TCB","TPB","VCB","VHM","VIB","VIC","VJC","VNM","VPB","VRE"];
const $ = (s) => document.querySelector(s);
const state = { symbol: localStorage.getItem("sym") || "VHM", coneH: 10, btH: "10", topH: "10",
  pred: null, hist: null, bt: null, top: null, ready: false };
const ty = (v) => v == null ? "—" : v >= 1e9 ? (v / 1e9).toLocaleString("vi-VN", { maximumFractionDigits: v >= 1e10 ? 0 : 1 }) + " tỷ" : (v / 1e6).toFixed(0) + " tr";

/* ---------- định dạng ---------- */
const vnd = (k) => k == null ? "—" : Math.round(k * 1000).toLocaleString("vi-VN");
const pct = (x, d = 1) => x == null || isNaN(x) ? "—" : (x * 100).toFixed(d).replace(".", ",") + "%";
const spct = (x, d = 1) => x == null || isNaN(x) ? "—" : (x > 0 ? "+" : "") + pct(x, d);
const cls = (x) => x > 0 ? "up" : x < 0 ? "down" : "flat";
const pcls = (p) => p >= 0.55 ? "up" : p <= 0.45 ? "down" : "flat";
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

async function api(path) {
  const r = await fetch(path);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) { const e = new Error(typeof j.detail === "string" ? j.detail : (j.detail?.message || r.statusText)); e.status = r.status; e.body = j; throw e; }
  return j;
}

/* ---------- biểu đồ ---------- */
const LW = window.LightweightCharts;
const chartOpts = {
  layout: { background: { color: "transparent" }, textColor: "#8193b2", fontFamily: "Be Vietnam Pro" },
  grid: { vertLines: { color: "#13223a" }, horzLines: { color: "#13223a" } },
  rightPriceScale: { borderColor: "#1d2f4b" }, timeScale: { borderColor: "#1d2f4b" },
  crosshair: { mode: 0 },
};
let chart, candle, volume, lines = {}, eqChart, eqModel, eqBench;
function initCharts() {
  if (!LW) { $("#chart").innerHTML = '<div class="empty">Không tải được thư viện biểu đồ</div>'; return; }
  chart = LW.createChart($("#chart"), { ...chartOpts, autoSize: true });
  candle = chart.addCandlestickSeries({ upColor: "#22d3a0", downColor: "#f05d6c", borderVisible: false,
    wickUpColor: "#22d3a0", wickDownColor: "#f05d6c" });
  volume = chart.addHistogramSeries({ priceScaleId: "vol", priceFormat: { type: "volume" }, color: "#1f3b5c" });
  chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  candle.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: 0.22 } });
  const mk = (color, style) => chart.addLineSeries({ color, lineWidth: 2, lineStyle: style,
    priceLineVisible: false, lastValueVisible: true, crosshairMarkerVisible: false });
  lines.q90 = mk("#22d3a0", 2); lines.q50 = mk("#5aa9ff", 0); lines.q10 = mk("#f05d6c", 2);

  eqChart = LW.createChart($("#equity"), { ...chartOpts, autoSize: true });
  eqModel = eqChart.addLineSeries({ color: "#5aa9ff", lineWidth: 2, priceLineVisible: false });
  eqBench = eqChart.addLineSeries({ color: "#8193b2", lineWidth: 2, priceLineVisible: false });
}

function nextBusinessDays(from, n) {
  const out = []; const d = new Date(from + "T00:00:00Z");
  while (out.length < n) { d.setUTCDate(d.getUTCDate() + 1); const w = d.getUTCDay(); if (w && w !== 6) out.push(d.toISOString().slice(0, 10)); }
  return out;
}

function drawChart() {
  if (!chart || !state.hist) return;
  candle.setData(state.hist.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
  volume.setData(state.hist.map((b) => ({ time: b.time, value: b.volume,
    color: b.close >= b.open ? "rgba(34,211,160,.35)" : "rgba(240,93,108,.35)" })));
  drawCone();
}

function drawCone() {
  const p = state.pred; if (!chart || !p || !state.hist) { Object.values(lines).forEach((s) => s.setData([])); return; }
  const fc = p.horizons.find((x) => x.horizon === state.coneH); if (!fc) return;
  const last = state.hist[state.hist.length - 1];
  const days = nextBusinessDays(last.time, fc.horizon);
  const c0 = last.close;
  const build = (q, curved) => [{ time: last.time, value: c0 }].concat(days.map((t, i) => {
    const f = curved ? Math.sqrt((i + 1) / fc.horizon) : (i + 1) / fc.horizon;
    return { time: t, value: c0 * (1 + q * f) };
  }));
  lines.q90.setData(build(fc.ret_q90, true));
  lines.q50.setData(build(fc.ret_q50, false));
  lines.q10.setData(build(fc.ret_q10, true));
  chart.timeScale().setVisibleLogicalRange({ from: state.hist.length - 160, to: state.hist.length + fc.horizon + 3 });
}

/* ---------- trạng thái & thị trường ---------- */
async function pollStatus() {
  try {
    const s = await api("/api/status");
    const el = $("#status");
    el.className = "pill status " + (s.state === "error" ? "error" : (s.has_model && s.has_data ? "ready" : ""));
    let txt = s.message || s.state;
    if (s.has_model && s.has_data && s.trained_until) txt = `${s.message} · quét ${s.scanned} mã · học từ ${s.train_size} mã · dữ liệu đến ${s.trained_until}`;
    el.querySelector(".txt").textContent = txt;
    el.title = s.error || txt;
    const wasReady = state.ready;
    state.ready = s.has_model && s.has_data;
    if (s.state === "error" && !state.ready) banner(`Không tải được dữ liệu: ${s.error || ""}`, true);
    else if (!state.ready) banner(`Lần chạy đầu cần quét ${s.universe_size} mã toàn thị trường và huấn luyện mô hình (khoảng 15–25 phút trên máy chủ miễn phí). ${s.message || ""}`);
    else banner(null);
    if (state.ready && !wasReady) { loadSymbol(state.symbol); loadScan(); loadTop(); loadMarket(); }
    if (!state.bt && state.ready) loadBacktest();
  } catch (e) { $("#status .txt").textContent = "Mất kết nối máy chủ"; }
  setTimeout(pollStatus, state.ready && state.bt ? 60000 : 5000);
}

function banner(msg, err) {
  const b = $("#banner");
  if (!msg) { b.hidden = true; return; }
  b.hidden = false; b.className = "banner" + (err ? " err" : ""); b.textContent = msg;
}

async function loadMarket() {
  try {
    const m = await api("/api/market");
    $("#vnindex b").textContent = m.close.toLocaleString("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    const c = $("#vnindex .chg"); c.textContent = spct(m.change, 2); c.className = "mono chg " + cls(m.change);
    if (m.breadth_ma50 != null) $("#breadth b").textContent = pct(m.breadth_ma50, 0);
  } catch (e) {}
}

/* ---------- dự báo 1 mã ---------- */
async function loadSymbol(sym) {
  sym = sym.toUpperCase().trim(); if (!sym) return;
  state.symbol = sym; localStorage.setItem("sym", sym);
  document.querySelectorAll(".chip").forEach((c) => c.classList.toggle("active", c.dataset.s === sym));
  $("#symTitle").textContent = sym; $("#symSub").textContent = "Đang tải…";
  $("#forecast").innerHTML = '<div class="empty">Đang tính toán…</div>'; $("#drivers").innerHTML = "";
  try {
    const hist = await api(`/api/history/${sym}?days=500`);
    state.hist = hist;
    const last = hist[hist.length - 1], prev = hist[hist.length - 2];
    $("#symPrice").innerHTML = `${vnd(last.close)} <span class="small ${cls(last.close - prev.close)}">${spct(last.close / prev.close - 1, 2)}</span>`;
    $("#symDate").textContent = `Phiên ${last.time}`;
    drawChart();
  } catch (e) { $("#symSub").textContent = e.message; banner(`${sym}: ${e.message}`, true); return; }
  if (!state.ready) { $("#symSub").textContent = "Mô hình đang được huấn luyện…"; return; }
  try {
    const p = await api(`/api/predict/${sym}`);
    state.pred = p;
    $("#symSub").textContent = [p.name, p.exchange, p.liq ? `GTGD ${ty(p.liq)}/phiên` : "", p.in_universe ? "trong nhóm huấn luyện" : "ngoài nhóm huấn luyện"].filter(Boolean).join(" · ");
    if (p.liq != null && p.liq < 1e9) banner(`${sym} giao dịch rất ít (${ty(p.liq)}/phiên) – giá dễ bị làm giá, dự báo kém tin cậy.`, true);
    renderForecast(p); drawCone();
  } catch (e) { $("#forecast").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
}

function renderForecast(p) {
  const names = { 5: "1 tuần (5 phiên)", 10: "2 tuần (10 phiên)", 20: "1 tháng (20 phiên)" };
  $("#forecast").innerHTML = p.horizons.map((h) => `
    <div class="fc">
      <div class="fc-top">
        <div><div class="fc-h">Xác suất giá cao hơn hiện tại sau ${names[h.horizon] || h.horizon + " phiên"}</div>
          <div class="fc-p ${pcls(h.prob_up)}">${pct(h.prob_up)}</div></div>
        <span class="fc-v ${h.verdict.code}">${h.verdict.text}</span>
      </div>
      <div class="bar"><i style="width:${(h.prob_up * 100).toFixed(1)}%"></i><b></b></div>
      <div class="fc-range">
        <span>Xấu: <b class="down">${vnd(h.price_q10)}</b> <span class="muted">(${spct(h.ret_q10)})</span></span>
        <span>Giữa: <b>${vnd(h.price_q50)}</b></span>
        <span>Tốt: <b class="up">${vnd(h.price_q90)}</b> <span class="muted">(${spct(h.ret_q90)})</span></span>
      </div>
    </div>`).join("");

  $("#drvH").textContent = `(khung ${p.drivers_horizon} phiên, so với mức điển hình)`;
  const maxI = Math.max(0.01, ...p.drivers.map((d) => Math.abs(d.impact)));
  $("#drivers").innerHTML = p.drivers.length ? p.drivers.map((d) => {
    const w = (Math.abs(d.impact) / maxI) * 50;
    const pos = d.impact > 0;
    return `<div class="drv"><div class="lbl">${esc(d.label)}<div class="val">${fmtFeat(d.feature, d.value)} · điển hình ${fmtFeat(d.feature, d.typical)}</div></div>
      <div class="drv-bar"><i style="${pos ? "left:50%" : `left:${50 - w}%`};width:${w}%;background:${pos ? "var(--green)" : "var(--red)"}"></i></div>
      <div class="imp ${pos ? "up" : "down"}">${pos ? "+" : ""}${(d.impact * 100).toFixed(1).replace(".", ",")}đ</div></div>`;
  }).join("") : '<div class="muted small">Không có yếu tố nào nổi bật – các chỉ số đều gần mức bình thường.</div>';

  const c = p.data_coverage;
  $("#coverage").innerHTML = `Nguồn dữ liệu dùng cho mã này: giá & khối lượng ✓ · VN-Index & độ rộng thị trường ✓ ·
    khối ngoại ${c.foreign ? "✓" : "✗ (không lấy được)"} · P/E, P/B, ROE ${c.fundamentals ? "✓" : "✗ (không lấy được)"}<br>
    “đ” = điểm phần trăm xác suất mà yếu tố đó đang cộng/trừ. Mô hình huấn luyện đến ${p.model_trained_until}.`;
}

function fmtFeat(f, v) {
  if (v == null) return "—";
  if (["rsi_14"].includes(f)) return v.toFixed(0);
  if (["pe", "pb", "beta_60", "volu_ratio_20", "volu_trend", "vol_ratio_vol", "turnover_log"].includes(f)) return v.toFixed(2).replace(".", ",");
  return pct(v, 1);
}

/* ---------- kiểm thử ---------- */
async function loadBacktest() {
  try { state.bt = await api("/api/backtest"); renderBacktest(); renderTop(); }
  catch (e) { $("#btVerdict").textContent = e.message; }
}

function renderBacktest() {
  const bt = state.bt; if (!bt) return;
  const hs = Object.keys(bt.horizons);
  $("#btTabs").innerHTML = hs.map((h) => `<button class="tab ${h === state.btH ? "active" : ""}" data-h="${h}">${h} phiên</button>`).join("");
  const s = bt.horizons[state.btH];
  if (!s || !s.ok) { $("#btVerdict").textContent = "Chưa đủ dữ liệu để kiểm thử khung này."; return; }
  const edge = s.accuracy - s.baseline_accuracy;
  let v;
  if (s.auc < 0.52 || s.brier_skill <= 0) v = `<b class="flat">Lợi thế rất nhỏ hoặc không có.</b> Ở khung ${s.horizon} phiên, mô hình gần như không dự báo tốt hơn đoán theo tỷ lệ tăng trung bình. Hãy xem các con số chỉ như tham khảo.`;
  else if (s.auc < 0.56) v = `<b class="up">Có lợi thế nhỏ nhưng thật.</b> Ở khung ${s.horizon} phiên, mô hình phân biệt mã tăng/giảm tốt hơn ngẫu nhiên một chút (AUC ${s.auc.toFixed(3)}). Lợi thế này chỉ có ý nghĩa khi áp dụng cho nhiều lệnh, không đảm bảo cho từng lần.`;
  else v = `<b class="up">Có lợi thế rõ.</b> AUC ${s.auc.toFixed(3)} là mức tốt với dữ liệu chứng khoán, nhưng vẫn có nhiều lần sai.`;
  $("#btVerdict").innerHTML = `${v}<br><span class="muted small">Giai đoạn kiểm thử ${s.period[0]} → ${s.period[1]} · ${s.n_predictions.toLocaleString("vi-VN")} dự báo · cập nhật ${bt.created.slice(0, 10)}</span>`;

  const cu = s.confident_up, cd = s.confident_down;
  $("#btKpis").innerHTML = [
    ["Độ chính xác của mô hình", pct(s.accuracy), `${spct(edge)} so với đoán theo số đông`, cls(edge)],
    ["Đoán theo số đông", pct(s.baseline_accuracy), `luôn đoán "${s.base_rate >= 0.5 ? "tăng" : "giảm"}"`],
    ["Quy tắc kỹ thuật đơn giản", pct(s.momentum_accuracy), "tăng 1 tháng qua → đoán tăng"],
    ["AUC", s.auc.toFixed(3), "0,5 = đoán mò · 1 = hoàn hảo"],
    ["Khi mô hình nói ≥ 60% tăng", cu.hit_rate == null ? "—" : pct(cu.hit_rate), `${cu.n.toLocaleString("vi-VN")} lần · LN TB ${spct(cu.avg_return)}`],
    ["Khi mô hình nói ≤ 40% tăng", cd.hit_rate == null ? "—" : pct(cd.hit_rate), `giảm đúng · ${cd.n.toLocaleString("vi-VN")} lần · LN TB ${spct(cd.avg_return)}`],
  ].map(([k, v, s2, c]) => `<div class="kpi"><div class="k">${k}</div><div class="v ${c || ""}">${v}</div><div class="s">${s2 || ""}</div></div>`).join("");

  $("#calib").innerHTML = s.calibration.map((r) => `
    <div class="cal-row"><span class="mono muted">${r.bin}</span>
      <div class="cal-bars"><b class="mid"></b><i class="pr" style="width:${r.predicted * 100}%"></i><i class="ac" style="width:${r.actual * 100}%"></i></div>
      <span class="mono">${pct(r.actual, 0)} <span class="muted small">/ ${r.n.toLocaleString("vi-VN")}</span></span></div>`).join("")
    + `<div class="legend small"><span><i class="sw" style="border-color:var(--violet);border-top-style:solid"></i>Mô hình dự báo</span><span><i class="sw" style="border-color:var(--green);border-top-style:solid"></i>Thực tế tăng</span><span class="muted">Hai thanh càng dài bằng nhau → xác suất càng đáng tin</span></div>`;

  if (eqModel) {
    const cv = s.strategy.curve;
    eqModel.setData(cv.map((r) => ({ time: r.date, value: r.model })));
    eqBench.setData(cv.map((r) => ({ time: r.date, value: r.bench })));
    eqChart.timeScale().fitContent();
  }
}

/* ---------- radar & nhật ký ---------- */
let scanTimer;
async function loadScan() {
  const qs = new URLSearchParams({ exchange: $("#fEx").value, min_liq: $("#fLiq").value, sort: $("#fSort").value, q: $("#fQ").value.trim(), limit: 300 });
  try {
    const d = await api(`/api/scan?${qs}`);
    $("#scanSub").textContent = `${d.total.toLocaleString("vi-VN")} / ${d.scanned.toLocaleString("vi-VN")} mã khớp bộ lọc · hiện ${d.rows.length} mã đầu · cập nhật ${(d.updated || "").replace("T", " ")}`;
    $("#scanTable tbody").innerHTML = d.rows.length ? d.rows.map((r) => `<tr data-s="${r.symbol}">
      <td><b>${r.symbol}</b><div class="nm-cell">${esc(r.name || "")}</div></td><td>${r.exchange}</td><td>${vnd(r.close)}</td><td>${ty(r.liq)}</td>
      ${[r.p5, r.p10, r.p20].map((p) => `<td class="${pcls(p)}">${pct(p)}</td>`).join("")}
      <td class="${cls(r.m10)}">${spct(r.m10)}</td></tr>`).join("") : `<tr><td colspan="8" class="empty">Không có mã nào khớp bộ lọc</td></tr>`;
    loadTrack();
  } catch (e) { $("#scanTable tbody").innerHTML = `<tr><td colspan="8" class="empty">${esc(e.message)}</td></tr>`; }
}

async function loadTop() {
  try { state.top = await api("/api/top"); renderTop(); }
  catch (e) { $("#topPicks").innerHTML = `<div class="empty">${esc(e.message)}</div>`; }
}

function renderTop() {
  const t = state.top; if (!t || !t.picks) return;
  const names = { 5: "1 tuần", 10: "2 tuần", 20: "1 tháng" };
  $("#topTabs").innerHTML = Object.keys(t.picks).map((h) => `<button class="tab ${h === state.topH ? "active" : ""}" data-h="${h}">${names[h] || h + " phiên"}</button>`).join("");
  const picks = t.picks[state.topH] || [];
  $("#topPicks").innerHTML = picks.map((p, i) => `<div class="pick" data-s="${p.symbol}">
      <div class="r1"><span class="sy">${i + 1}. ${p.symbol}</span><span class="muted small">${p.exchange}</span></div>
      <div class="nm" title="${esc(p.name)}">${esc(p.name)}${p.sector ? " · " + esc(p.sector) : ""}</div>
      <div class="r1"><span class="pp ${pcls(p.prob_up)}">${pct(p.prob_up)}</span><span class="fc-v ${p.verdict.code}">${p.verdict.text}</span></div>
      <div class="rg">Giá ${vnd(p.close)} · GTGD ${ty(p.liq)}<br>Vùng 80%: <b class="down">${vnd(p.close * (1 + p.ret_q10))}</b> – <b class="up">${vnd(p.close * (1 + p.ret_q90))}</b><br>Trung vị: ${spct(p.ret_q50)}</div>
    </div>`).join("") || '<div class="empty">Chưa có dữ liệu</div>';
  $("#topSub").textContent = `chọn từ ${t.pool} mã có GTGD ≥ ${ty(t.min_liq)}/phiên · cập nhật ${(t.updated || "").replace("T", " ")}`;
  const s = state.bt && state.bt.horizons[state.topH];
  let note = "Xác suất ở đây là ước lượng thống kê, không phải khuyến nghị mua bán. ";
  if (s && s.ok) note += `Trong kiểm thử walk-forward khung ${state.topH} phiên, khi mô hình nói ≥ 60% thì thực tế tăng ${s.confident_up.hit_rate == null ? "—" : pct(s.confident_up.hit_rate)} số lần (${s.confident_up.n.toLocaleString("vi-VN")} lần); chiến lược mua 5 mã xác suất cao nhất: ${spct(s.strategy.cagr_model)}/năm so với ${spct(s.strategy.cagr_bench)}/năm của nhóm mã thanh khoản cao.`;
  else note += "Kết quả kiểm thử walk-forward đang được tính – hãy xem mức độ tin cậy khi có.";
  $("#topNote").textContent = note;
}

async function loadTrack() {
  try {
    const t = await api("/api/track");
    const parts = Object.entries(t.by_horizon).map(([h, v]) =>
      `<div class="kpi"><div class="k">Khung ${h} phiên</div><div class="v">${pct(v.hit_rate)}</div><div class="s">đúng hướng · ${v.n} lần · ${pct(v.in_range_rate, 0)} trong vùng dự báo</div></div>`);
    parts.push(`<div class="kpi"><div class="k">Đang chờ kết quả</div><div class="v">${t.pending}</div><div class="s">dự báo chưa đến hạn</div></div>`);
    $("#trackSum").innerHTML = parts.join("");
    $("#trackTable tbody").innerHTML = t.rows.length ? t.rows.map((r) => `<tr><td>${r.date}</td><td>${r.symbol}</td><td>${r.horizon}p</td>
      <td class="${pcls(r.prob_up)}">${pct(r.prob_up)}</td><td class="${cls(r.actual_return)}">${spct(r.actual_return)}</td>
      <td>${r.hit ? "✓ đúng" : "✗ sai"}</td></tr>`).join("")
      : `<tr><td colspan="6" class="empty">Chưa có dự báo nào đến hạn. Dự báo hôm nay sẽ được chấm điểm sau 5–20 phiên.</td></tr>`;
  } catch (e) {}
}

/* ---------- khởi tạo ---------- */
function init() {
  $("#chips").innerHTML = VN30.map((s) => `<span class="chip" data-s="${s}">${s}</span>`).join("");
  $("#chips").addEventListener("click", (e) => { const s = e.target.dataset.s; if (s) loadSymbol(s); });
  $("#searchForm").addEventListener("submit", (e) => { e.preventDefault(); loadSymbol($("#symbolInput").value); $("#symbolInput").value = ""; });
  $("#coneTabs").innerHTML = [5, 10, 20].map((h) => `<button class="tab ${h === state.coneH ? "active" : ""}" data-h="${h}">Vùng dự báo ${h} phiên</button>`).join("");
  $("#coneTabs").addEventListener("click", (e) => {
    const h = +e.target.dataset.h; if (!h) return; state.coneH = h;
    document.querySelectorAll("#coneTabs .tab").forEach((t) => t.classList.toggle("active", +t.dataset.h === h)); drawCone();
  });
  $("#btTabs").addEventListener("click", (e) => { const h = e.target.dataset.h; if (h) { state.btH = h; renderBacktest(); } });
  $("#topTabs").addEventListener("click", (e) => { const h = e.target.dataset.h; if (h) { state.topH = h; renderTop(); } });
  $("#topPicks").addEventListener("click", (e) => { const c = e.target.closest(".pick"); if (c) { loadSymbol(c.dataset.s); $(".chart-card").scrollIntoView({ behavior: "smooth" }); } });
  ["#fEx", "#fLiq", "#fSort"].forEach((id) => $(id).addEventListener("change", loadScan));
  $("#fQ").addEventListener("input", () => { clearTimeout(scanTimer); scanTimer = setTimeout(loadScan, 350); });
  api("/api/symbols").then((l) => { $("#symbolList").innerHTML = l.map((x) => `<option value="${x.s}">${esc(x.n)} (${x.e})</option>`).join(""); }).catch(() => {});
  $("#scanTable").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-s]"); if (tr) { loadSymbol(tr.dataset.s); window.scrollTo({ top: 0, behavior: "smooth" }); } });
  initCharts();
  loadMarket();
  loadSymbol(state.symbol);
  pollStatus();
  setInterval(loadMarket, 120000);
}
init();
