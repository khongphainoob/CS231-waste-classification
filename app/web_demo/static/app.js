/* Web demo phân loại rác tại nguồn — giao diện thuần JS, không phụ thuộc thư viện ngoài. */
"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  status: null,
  tab: "camera",
  stream: null,
  live: false,
  inflight: false,
  smooth: {},          // xác suất làm mượt theo từng mô hình khi chạy trực tiếp
  lastCapture: null,   // Blob ảnh vừa chụp (để lưu vào thư mục demo)
  gallerySrc: "demo",
  galleryTimer: null,
  fpsSamples: [],
};

const BIN = {
  recycle: { title: "Thùng tái chế", eyebrow: "Bỏ vào", icon: '<svg viewBox="0 0 24 24"><path d="M7 19 4.5 14.5 7 10M4.5 14.5H12M17 5l2.5 4.5L17 14M19.5 9.5H12M10 4.5 12 1l2 3.5"/></svg>' },
  organic: { title: "Thùng hữu cơ", eyebrow: "Bỏ vào", icon: '<svg viewBox="0 0 24 24"><path d="M5 19c0-8 5-13 14-14-1 9-6 14-14 14zM5 19l7-7"/></svg>' },
  unknown: { title: "Không xác định", eyebrow: "Cần kiểm tra lại", icon: '<svg viewBox="0 0 24 24"><path d="M9.2 9a3 3 0 1 1 4.3 2.7c-.9.4-1.5 1.2-1.5 2.2V15M12 18.5v.01"/></svg>' },
  idle: { icon: '<svg viewBox="0 0 24 24"><path d="M4 7h3l2-2h6l2 2h3a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V8a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/></svg>' },
};

const pct = (p, d = 1) => (p * 100).toFixed(d).replace(".", ",") + "%";
const ms = (v) => (v < 10 ? v.toFixed(1) : Math.round(v)).toString().replace(".", ",") + " ms";

function toast(msg, isErr = false) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.toggle("err", isErr);
  t.classList.add("show");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("show"), 2600);
}
const busy = (on) => $("busy").classList.toggle("hidden", !on);

/* ------------------------------------------------------------------ */
/* Khởi động                                                           */
/* ------------------------------------------------------------------ */
async function init() {
  bindTabs();
  bindCamera();
  bindUpload();
  bindGallery();
  bindKeys();
  renderVerdict(null);
  try {
    state.status = await (await fetch("/api/status")).json();
    renderPills();
    renderModelPlaceholders();
  } catch (e) {
    $("pills").innerHTML = '<span class="pill err"><span class="dot"></span>Không kết nối được server</span>';
  }
  loadGallery("demo", true);
}

function renderPills() {
  const s = state.status;
  const pills = [];
  for (const [key, m] of Object.entries(s.models)) {
    const role = key === s.primary ? "Chính" : "So sánh";
    pills.push(`<span class="pill" title="Ngưỡng từ chối τ = ${m.tau.toFixed(3)} (${m.tau_source})"><span class="dot"></span>${role}: ${m.name}</span>`);
  }
  for (const [key, e] of Object.entries(s.errors || {})) {
    pills.push(`<span class="pill err" title="${escapeHtml(e)}"><span class="dot"></span>Thiếu ${key.toUpperCase()}</span>`);
  }
  pills.push(`<span class="pill muted">${s.device}</span>`);
  $("pills").innerHTML = pills.join("");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

/* ------------------------------------------------------------------ */
/* Tabs                                                                */
/* ------------------------------------------------------------------ */
function bindTabs() {
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
}
function switchTab(tab) {
  if (tab === state.tab) return;
  state.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === "pane-" + tab));
  if (tab !== "camera") stopLive(false);
  else if (state.stream && !$("stage").classList.contains("is-frozen")) startLive();
  if (tab === "gallery") loadGallery(state.gallerySrc);
}

/* ------------------------------------------------------------------ */
/* Gọi server                                                          */
/* ------------------------------------------------------------------ */
async function predict(blob, { explain, models }) {
  const fd = new FormData();
  fd.append("image", blob, "frame.jpg");
  fd.append("explain", explain ? "true" : "false");
  fd.append("models", models);
  const res = await fetch("/api/predict", { method: "POST", body: fd });
  if (!res.ok) {
    let msg = "Lỗi server";
    try { msg = (await res.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

/* Phân tích đầy đủ: cả hai mô hình + Grad-CAM + HOG */
async function analyzeFull(blob, previewUrl) {
  busy(true);
  try {
    const data = await predict(blob, { explain: true, models: "cnn,svm" });
    state.smooth = {};
    renderResult(data, { full: true, previewUrl });
  } catch (e) {
    toast(e.message, true);
  } finally {
    busy(false);
  }
}

/* ------------------------------------------------------------------ */
/* Hiển thị kết quả                                                    */
/* ------------------------------------------------------------------ */
function renderVerdict(decision, live = false) {
  const v = $("verdict");
  if (!decision) {
    v.className = "card verdict idle";
    $("verdictIcon").innerHTML = BIN.idle.icon;
    $("verdictEyebrow").textContent = "Kết quả";
    $("verdictTitle").textContent = "Chưa có ảnh";
    $("verdictSub").textContent = "Bật camera, tải ảnh lên hoặc chọn một ảnh trong thư viện.";
    return;
  }
  const b = BIN[decision.bin];
  if (v.dataset.bin !== decision.bin) {
    v.className = "card verdict " + decision.bin;
    v.dataset.bin = decision.bin;
    $("verdictIcon").innerHTML = b.icon;
  }
  $("verdictEyebrow").textContent = (live ? "Trực tiếp · " : "") + b.eyebrow;
  $("verdictTitle").textContent = b.title;
  if (decision.bin === "unknown") {
    $("verdictSub").innerHTML =
      `Độ tin cậy cao nhất chỉ <b>${pct(decision.confidence)}</b> (gần nhất: ${decision.label_vi}), thấp hơn ngưỡng ${pct(decision.tau, 0)}. ` +
      "Có thể đây không phải một trong sáu loại rác (mặt người, tiền, pin…). Hãy đưa vật gần hơn hoặc bỏ vào thùng rác còn lại.";
  } else {
    $("verdictSub").innerHTML = `<b>${decision.label_vi}</b> · độ tin cậy ${pct(decision.confidence)} · ${decision.model}`;
  }
}

function renderModelPlaceholders() {
  const s = state.status;
  if (!s) return;
  const keys = orderedKeys(Object.keys(s.models));
  $("models").innerHTML = keys
    .map((k) => `<div class="card model placeholder" id="model-${k}">${s.models[k].name}<br>Kết quả sẽ hiện ở đây</div>`)
    .join("");
}

function orderedKeys(keys) {
  const p = state.status ? state.status.primary : "cnn";
  return keys.sort((a, b) => (a === p ? -1 : b === p ? 1 : 0));
}

function renderModelCard(key, r, isPrimary) {
  let card = $("model-" + key);
  if (!card) {
    card = document.createElement("div");
    card.id = "model-" + key;
    $("models").appendChild(card);
  }
  const fresh = !card.dataset.built;
  if (fresh) {
    card.className = "card model" + (isPrimary ? " primary" : "");
    card.dataset.built = "1";
    card.innerHTML = `
      <div class="model-head">
        <div><div class="model-role">${isPrimary ? "Mô hình chính" : "Mô hình so sánh"}</div><div class="model-name"></div></div>
        <div class="model-time"></div>
      </div>
      <div class="model-pred"><b></b><span></span><em class="tag"></em></div>
      <div class="bars">${r.probs
        .map(
          (p) => `<div class="bar" data-name="${p.name}"><span class="lbl">${p.label_vi}</span>
            <div class="track"><div class="fill"></div></div><span class="pct"></span></div>`
        )
        .join("")}</div>
      <div class="model-note"></div>`;
  }
  card.querySelector(".model-name").textContent = r.model;
  card.querySelector(".model-time").textContent = ms(r.latency_ms) + (r.explain_ms ? ` · giải thích ${ms(r.explain_ms)}` : "");
  card.querySelector(".model-pred b").textContent = r.accepted ? r.label_vi : "Không xác định";
  card.querySelector(".model-pred span").textContent = pct(r.confidence);
  const tag = card.querySelector(".tag");
  tag.className = "tag " + r.bin;
  tag.textContent = r.bin === "recycle" ? "Tái chế" : r.bin === "organic" ? "Hữu cơ" : "Dưới ngưỡng";
  const top = r.class_name;
  card.querySelectorAll(".bar").forEach((el) => {
    const p = r.probs.find((x) => x.name === el.dataset.name).p;
    el.classList.toggle("top", el.dataset.name === top);
    const fill = el.querySelector(".fill");
    fill.style.width = (p * 100).toFixed(1) + "%";
    fill.className = "fill " + (el.dataset.name === top ? r.bin : "");
    el.querySelector(".pct").textContent = pct(p, 0);
    let tau = el.querySelector(".tau");
    if (el.dataset.name === top) {
      if (!tau) { tau = document.createElement("i"); tau.className = "tau"; el.querySelector(".track").appendChild(tau); }
      tau.style.left = (r.tau * 100).toFixed(1) + "%";
      tau.title = "Ngưỡng τ = " + pct(r.tau, 0);
    } else if (tau) tau.remove();
  });
  card.querySelector(".model-note").textContent =
    `Ngưỡng từ chối τ = ${pct(r.tau, 0)} (${r.tau_source})` + (r.accepted ? "" : " · độ tin cậy dưới ngưỡng nên không kết luận");
}

function renderResult(data, { full, previewUrl, live }) {
  renderVerdict(data.decision, live);
  const keys = orderedKeys(Object.keys(data.results));
  if (full || !live) {
    // xóa thẻ cũ để vẽ lại đúng thứ tự, tránh giữ thẻ của mô hình không còn chạy
    $("models").innerHTML = "";
  }
  keys.forEach((k) => renderModelCard(k, data.results[k], k === data.primary));
  if (live) {
    const others = Object.keys(state.status.models).filter((k) => !keys.includes(k));
    others.forEach((k) => {
      const c = $("model-" + k);
      if (c) { c.className = "card model placeholder"; c.dataset.built = ""; c.innerHTML = `${state.status.models[k].name}<br>Bật “So sánh SVM” hoặc bấm Chụp &amp; phân tích`; }
    });
  }

  const vis = $("visuals");
  if (full) {
    vis.classList.remove("hidden");
    $("visInput").src = previewUrl;
    const cam = data.results.cnn && data.results.cnn.explanation;
    const hog = data.results.svm && data.results.svm.explanation;
    $("figCam").classList.toggle("hidden", !cam);
    $("figHog").classList.toggle("hidden", !hog);
    if (cam) $("visCam").src = cam;
    if (hog) $("visHog").src = hog;
    vis.classList.toggle("two", !(cam && hog));
  } else if (live) {
    vis.classList.add("hidden");
  }
  const [w, h] = data.image_size;
  $("foot").textContent = `Tổng thời gian xử lý ${ms(data.total_ms)} · ảnh gốc ${w}×${h} được đưa về 224×224`;
}

/* ------------------------------------------------------------------ */
/* Camera                                                              */
/* ------------------------------------------------------------------ */
function bindCamera() {
  $("btnStart").addEventListener("click", () => startCamera());
  $("btnCapture").addEventListener("click", capture);
  $("btnResume").addEventListener("click", resumeCamera);
  $("btnSave").addEventListener("click", saveCapture);
  $("camSelect").addEventListener("change", () => startCamera($("camSelect").value));
  $("compareLive").addEventListener("change", () => { state.smooth = {}; });
}

async function startCamera(deviceId) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    toast("Trình duyệt không hỗ trợ camera. Hãy mở bằng Chrome hoặc Edge qua http://127.0.0.1", true);
    return;
  }
  stopLive(false);
  if (state.stream) state.stream.getTracks().forEach((t) => t.stop());
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      video: deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
                      : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
      audio: false,
    });
  } catch (e) {
    toast("Không mở được camera: " + (e.message || e.name), true);
    return;
  }
  const video = $("video");
  video.srcObject = state.stream;
  await video.play();
  $("camEmpty").classList.add("hidden");
  $("btnCapture").disabled = false;
  await fillCameraList();
  resumeCamera();
}

async function fillCameraList() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
  const current = state.stream.getVideoTracks()[0].getSettings().deviceId;
  $("camSelect").innerHTML = devices
    .map((d, i) => `<option value="${d.deviceId}" ${d.deviceId === current ? "selected" : ""}>${escapeHtml(d.label || "Camera " + (i + 1))}</option>`)
    .join("");
  $("camSelect").classList.toggle("hidden", devices.length < 2);
}

/* Cắt vùng vuông giữa khung hình (đúng khung hướng dẫn) */
function grabSquare(size) {
  const video = $("video");
  const vw = video.videoWidth, vh = video.videoHeight;
  const side = Math.min(vw, vh);
  const canvas = grabSquare.canvas || (grabSquare.canvas = document.createElement("canvas"));
  canvas.width = canvas.height = size;
  canvas.getContext("2d").drawImage(video, (vw - side) / 2, (vh - side) / 2, side, side, 0, 0, size, size);
  return canvas;
}
const canvasToBlob = (c, q = 0.85) => new Promise((r) => c.toBlob(r, "image/jpeg", q));

function startLive() {
  if (!state.stream || state.live) return;
  state.live = true;
  state.smooth = {};
  state.fpsSamples = [];
  $("stage").classList.add("is-live");
  $("liveChip").classList.remove("hidden");
  $("fps").classList.remove("hidden");
  liveLoop();
}

function stopLive(resetUi = true) {
  state.live = false;
  $("stage").classList.remove("is-live");
  $("liveChip").classList.add("hidden");
  $("fps").classList.add("hidden");
  if (resetUi) $("stage").dataset.bin = "";
}

async function liveLoop() {
  while (state.live) {
    const video = $("video");
    if (video.readyState < 2) { await sleep(50); continue; }
    const t0 = performance.now();
    try {
      const blob = await canvasToBlob(grabSquare(320), 0.8);
      const models = $("compareLive").checked ? "cnn,svm" : (state.status && state.status.primary) || "cnn";
      const data = await predict(blob, { explain: false, models });
      if (!state.live) break;
      smoothLive(data);
      renderResult(data, { live: true });
      const d = data.decision;
      $("stage").dataset.bin = d.bin;
      $("liveChip").dataset.bin = d.bin;
      $("liveLabel").textContent = d.bin === "unknown" ? "Không xác định" : d.label_vi;
      $("liveConf").textContent = pct(d.confidence, 0);
    } catch (e) {
      toast(e.message, true);
      await sleep(800);
    }
    const dt = performance.now() - t0;   // thời gian xử lý một khung (chụp + gửi + nhận)
    await sleep(Math.max(0, 50 - dt));   // tối đa ~20 khung/giây, đủ mượt mà không làm nóng máy
    const period = performance.now() - t0;
    state.fpsSamples.push([period, dt]);
    if (state.fpsSamples.length > 15) state.fpsSamples.shift();
    const n = state.fpsSamples.length;
    const avgPeriod = state.fpsSamples.reduce((a, s) => a + s[0], 0) / n;
    const avgWork = state.fpsSamples.reduce((a, s) => a + s[1], 0) / n;
    $("fps").textContent = `${(1000 / avgPeriod).toFixed(1).replace(".", ",")} FPS · xử lý ${Math.round(avgWork)} ms/khung`;
  }
}

/* Làm mượt xác suất qua các khung để nhãn không nhảy liên tục */
function smoothLive(data) {
  const alpha = 0.45;
  for (const [k, r] of Object.entries(data.results)) {
    const prev = state.smooth[k];
    const cur = r.probs.map((p) => p.p);
    const sm = prev ? cur.map((p, i) => alpha * p + (1 - alpha) * prev[i]) : cur;
    state.smooth[k] = sm;
    r.probs.forEach((p, i) => (p.p = sm[i]));
    let best = 0;
    sm.forEach((p, i) => { if (p > sm[best]) best = i; });
    r.class_name = r.probs[best].name;
    r.label_vi = r.probs[best].label_vi;
    r.confidence = sm[best];
    r.accepted = r.confidence >= r.tau;
    r.bin = !r.accepted ? "unknown" : r.class_name === "biological" ? "organic" : "recycle";
  }
  const m = data.results[data.primary];
  Object.assign(data.decision, { bin: m.bin, class_name: m.class_name, label_vi: m.label_vi, confidence: m.confidence });
}

async function capture() {
  if (!state.stream) return;
  stopLive(false);
  const canvas = grabSquare(640);
  const blob = await canvasToBlob(canvas, 0.92);
  const url = canvas.toDataURL("image/jpeg", 0.9);
  state.lastCapture = blob;
  $("frozen").src = url;
  $("stage").classList.add("is-frozen");
  $("btnResume").classList.remove("hidden");
  $("btnSave").classList.remove("hidden");
  $("btnCapture").disabled = true;
  await analyzeFull(blob, url);
}

function resumeCamera() {
  $("stage").classList.remove("is-frozen");
  $("btnResume").classList.add("hidden");
  $("btnSave").classList.add("hidden");
  $("btnCapture").disabled = !state.stream;
  if (state.tab === "camera") startLive();
}

async function saveCapture() {
  if (!state.lastCapture) return;
  const fd = new FormData();
  fd.append("image", state.lastCapture, "capture.jpg");
  try {
    const res = await fetch("/api/demo/save", { method: "POST", body: fd });
    if (!res.ok) throw new Error("Không lưu được ảnh");
    const { saved } = await res.json();
    toast(`Đã lưu ${saved} vào thư mục ảnh demo`);
    $("btnSave").classList.add("hidden");
    if (state.gallerySrc === "demo") loadGallery("demo", true);
  } catch (e) {
    toast(e.message, true);
  }
}

/* ------------------------------------------------------------------ */
/* Tải ảnh lên                                                         */
/* ------------------------------------------------------------------ */
function bindUpload() {
  const drop = $("drop");
  $("fileInput").addEventListener("change", (e) => e.target.files[0] && handleFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && handleFile(e.dataTransfer.files[0]));
  // Cho phép thả ảnh ở bất kỳ đâu trên trang
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    if (e.dataTransfer.files[0]) { switchTab("upload"); handleFile(e.dataTransfer.files[0]); }
  });
  window.addEventListener("paste", (e) => {
    const item = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/"));
    if (item) { switchTab("upload"); handleFile(item.getAsFile()); }
  });
  $("btnPickAnother").addEventListener("click", () => $("fileInput").click());
}

function handleFile(file) {
  if (!file.type.startsWith("image/")) { toast("Chỉ nhận file ảnh (JPG, PNG, WEBP)", true); return; }
  const url = URL.createObjectURL(file);
  $("uploadImg").src = url;
  $("drop").classList.add("hidden");
  $("uploadPreview").classList.remove("hidden");
  analyzeFull(file, url);
}

/* ------------------------------------------------------------------ */
/* Thư viện ảnh                                                        */
/* ------------------------------------------------------------------ */
function bindGallery() {
  document.querySelectorAll("#gallerySeg .seg").forEach((b) =>
    b.addEventListener("click", () => loadGallery(b.dataset.src)));
  $("btnRefresh").addEventListener("click", () => loadGallery(state.gallerySrc, true));
  // Tự làm mới thư mục demo khi đang mở tab, để ảnh vừa chụp hiện ngay
  state.galleryTimer = setInterval(() => {
    if (state.tab === "gallery" && state.gallerySrc === "demo" && !document.hidden) loadGallery("demo", true, true);
  }, 4000);
}

const HINTS = {
  demo: (dir) => `Ảnh nhóm tự chụp. Chép ảnh vào <code>${escapeHtml(dir)}</code> (có thể chia thư mục con) hoặc dùng nút “Lưu vào thư mục demo” ở tab Camera.`,
  test: () => "8 ảnh ngẫu nhiên mỗi lớp từ tập test, mô hình chưa thấy khi huấn luyện.",
  outside: () => "Thứ hay xuất hiện trước camera thùng rác nhưng không thuộc 6 lớp: tay, mặt người, điện thoại, ví, tiền, pin, giày, quần áo… Mô hình tốt nên trả về “Không xác định”.",
};

async function loadGallery(src, force = false, silent = false) {
  const changed = src !== state.gallerySrc;
  state.gallerySrc = src;
  document.querySelectorAll("#gallerySeg .seg").forEach((b) => b.classList.toggle("active", b.dataset.src === src));
  $("galleryHint").innerHTML = HINTS[src](state.status ? state.status.demo_dir : "data/demo_images");
  if (!changed && !force && $("grid").dataset.src === src) return;
  let data;
  try {
    data = await (await fetch(`/api/gallery?src=${src}`)).json();
  } catch (e) {
    if (!silent) toast("Không tải được thư viện ảnh", true);
    return;
  }
  if (src === "demo") $("demoCount").textContent = data.items.length ? `(${data.items.length})` : "";
  if (state.gallerySrc !== src) return;
  const sig = data.items.map((i) => i.rel).join("|");
  if (silent && $("grid").dataset.sig === sig) return;   // không đổi thì không vẽ lại (tránh nháy)
  $("grid").dataset.src = src;
  $("grid").dataset.sig = sig;
  if (!data.items.length) {
    $("grid").innerHTML = `<div class="empty">Chưa có ảnh nào.<br>Hãy chụp ảnh rồi chép vào thư mục ảnh demo.</div>`;
    return;
  }
  $("grid").innerHTML = data.items
    .map((it) => {
      const q = `src=${it.src || src}&rel=${encodeURIComponent(it.rel)}`;
      return `<button class="thumb" data-q="${q}" title="${escapeHtml(it.name)}">
        <img loading="lazy" src="/api/thumb?${q}" alt="" onload="this.classList.add('ready')">
        ${it.group ? `<span>${escapeHtml(it.group)}</span>` : ""}</button>`;
    })
    .join("");
  $("grid").querySelectorAll(".thumb").forEach((b) => b.addEventListener("click", () => pickGallery(b)));
}

async function pickGallery(btn) {
  $("grid").querySelectorAll(".thumb.selected").forEach((b) => b.classList.remove("selected"));
  btn.classList.add("selected");
  try {
    const blob = await (await fetch(`/api/image?${btn.dataset.q}`)).blob();
    analyzeFull(blob, URL.createObjectURL(blob));
  } catch (e) {
    toast("Không mở được ảnh", true);
  }
}

/* ------------------------------------------------------------------ */
/* Phím tắt                                                            */
/* ------------------------------------------------------------------ */
function bindKeys() {
  window.addEventListener("keydown", (e) => {
    if (e.target.matches("input, select, textarea")) return;
    if (e.key === "1") switchTab("camera");
    else if (e.key === "2") switchTab("upload");
    else if (e.key === "3") switchTab("gallery");
    else if (state.tab === "camera" && e.code === "Space") {
      e.preventDefault();
      if (!$("btnCapture").disabled) capture();
    } else if (state.tab === "camera" && e.key === "Escape") resumeCamera();
  });
}

const sleep = (t) => new Promise((r) => setTimeout(r, t));
init();
