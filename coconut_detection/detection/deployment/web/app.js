"use strict";

const $ = (id) => document.getElementById(id);
const COLORS = { healthy: "#34d399", diseased: "#fbbf24", none: "#2dd4bf" };
let INFO = null;

function toast(msg, isErr = false) {
  const el = document.createElement("div");
  el.className = "toast" + (isErr ? " err" : "");
  el.textContent = msg;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), isErr ? 7000 : 3500);
}

async function api(url, opts) {
  let r;
  try {
    r = await fetch(url, opts);
  } catch (e) {
    throw new Error("Không kết nối được máy chủ");
  }
  if (!r.ok) {
    let detail = r.statusText;
    try { detail = (await r.json()).detail || detail; } catch (e) {  }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return r.json();
}

function setBusy(btn, busy) {
  btn.classList.toggle("busy", busy);
  btn.disabled = busy;
}

function animateNumber(el, to, ms = 700) {
  const from = parseInt(el.textContent, 10) || 0;
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / ms);
    el.textContent = Math.round(from + (to - from) * (1 - Math.pow(1 - k, 3)));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function setupDrop(dropId, inputId, onFile, multi = false) {
  const drop = $(dropId), input = $(inputId);
  const pick = (files) => onFile(multi ? Array.from(files) : files[0]);
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => { if (e.dataTransfer.files.length) pick(e.dataTransfer.files); });
  input.addEventListener("change", () => { if (input.files.length) pick(input.files); input.value = ""; });
}

function setupSeg(id, onChange) {
  const seg = $(id);
  seg.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled) return;
    seg.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    if (onChange) onChange(b.dataset.v);
  });
}
const segValue = (id) => $(id).querySelector("button.on").dataset.v;

document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + t.dataset.tab));
}));

async function loadInfo() {
  const pill = $("status-pill");
  try {
    INFO = await api("/api/info");
    const backend = INFO.detector.backend.replace(/_/g, " ").replace("openvino", "OpenVINO").replace("int8", "INT8");
    $("status-text").textContent = backend + " · " + INFO.device.toUpperCase();
    pill.title = "Detector: " + INFO.detector.run + "\nPhân loại tán: " + INFO.classifier.run + "\nPhân loại lá: " + INFO.leaf.run;
    pill.classList.add("ok");
    buildVideoModes();
  } catch (e) {
    $("status-text").textContent = "Mất kết nối";
    pill.classList.add("err");
    toast(e.message, true);
  }
}

const img = { file: null, bitmap: null, res: null };

setupSeg("img-profile");
$("img-classify").addEventListener("change", (e) => { $("img-classify-hint").hidden = !e.target.checked; });
setupDrop("img-drop", "img-file", (file) => {
  if (!file.type.startsWith("image/")) return toast("Hãy chọn một tệp ảnh", true);
  img.file = file;
  $("img-name").textContent = file.name;
  $("img-run").disabled = false;
});

$("img-run").addEventListener("click", async () => {
  const btn = $("img-run");
  setBusy(btn, true);
  try {
    const fd = new FormData();
    fd.append("file", img.file);
    fd.append("profile", segValue("img-profile"));
    fd.append("classify", $("img-classify").checked ? "true" : "false");
    const [res, bitmap] = await Promise.all([api("/api/count", { method: "POST", body: fd }), createImageBitmap(img.file)]);
    img.res = res;
    img.bitmap = bitmap;
    showImageResult();
  } catch (e) {
    toast(e.message, true);
  } finally {
    setBusy(btn, false);
    btn.disabled = !img.file;
  }
});

function boxColor(i) {
  const c = img.res.crowns && img.res.crowns[i];
  return COLORS[(c && c.kind) || "none"];
}

function showImageResult() {
  const r = img.res;
  $("img-empty").hidden = true;
  $("img-out").hidden = false;
  $("img-ms").textContent = (r.ms.inference + r.ms.fusion_count).toFixed(0) + " ms";
  $("img-size").textContent = r.width + " × " + r.height;
  const thr = r.postprocess.score_thr;
  const slider = $("img-thr");
  slider.min = thr;
  slider.value = thr;
  $("img-official").textContent = "Số đếm chính thức của mô hình dùng ngưỡng " + thr + " → " + r.count +
    " cây. Thanh trượt chỉ lọc khung hiển thị ở phía trình duyệt.";
  const note = $("img-crown-note");
  note.hidden = !r.crowns;
  note.textContent = r.crown_note || "";
  $("img-nboxes").textContent = r.boxes.length;
  $("img-tbody").innerHTML = r.boxes.map((b, i) => {
    const c = r.crowns && r.crowns[i];
    const lab = c && c.label ? c.label + " · P(bình thường) " + c.p.toFixed(2) : "-";
    return "<tr><td>" + (i + 1) + "</td><td>" + r.scores[i].toFixed(3) + "</td><td>" +
      Math.round(b[2] - b[0]) + " × " + Math.round(b[3] - b[1]) + "</td><td>" + lab + "</td></tr>";
  }).join("");
  $("img-count").textContent = "0";
  drawBoxes(true);
}

function drawBoxes(animate) {
  const r = img.res, cv = $("img-canvas");
  const thr = parseFloat($("img-thr").value);
  $("img-thr-val").textContent = thr.toFixed(2);
  cv.width = r.width;
  cv.height = r.height;
  const ctx = cv.getContext("2d");
  ctx.drawImage(img.bitmap, 0, 0, r.width, r.height);
  ctx.lineWidth = Math.max(2, Math.round(r.width / 450));
  let n = 0;
  r.boxes.forEach((b, i) => {
    if (r.scores[i] < thr) return;
    n++;
    ctx.strokeStyle = boxColor(i);
    ctx.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]);
  });
  if (animate) animateNumber($("img-count"), n);
  else $("img-count").textContent = n;
  document.querySelectorAll("#img-tbody tr").forEach((tr, i) => { tr.style.display = r.scores[i] < thr ? "none" : ""; });
}
$("img-thr").addEventListener("input", () => drawBoxes(false));

let pollTimer = null, lastState = "idle", streamOn = false;

function buildVideoModes() {
  const seg = $("vid-mode");
  seg.innerHTML = "";
  INFO.modes.forEach((m, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.v = m.name;
    b.textContent = m.name === "far" ? "Bay cao · chỉ phát hiện" : m.name === "near" ? "Bay gần · phát hiện + phân loại" : m.label;
    if (i === 0) b.classList.add("on");
    seg.appendChild(b);
  });
  $("vid-realtime").checked = INFO.realtime_default;
  $("vid-every").value = INFO.every_n_default;
  syncRealtime();
}
setupSeg("vid-mode");

function syncRealtime() {
  const rt = $("vid-realtime").checked;
  $("vid-every").disabled = rt;
  $("vid-every-hint").style.opacity = rt ? 1 : 0.6;
}
$("vid-realtime").addEventListener("change", syncRealtime);

async function loadVideos(selectName) {
  try {
    const r = await api("/api/videos");
    const sel = $("vid-select");
    const keep = selectName || sel.value;
    sel.innerHTML = r.videos.length
      ? r.videos.map((v) => '<option value="' + v + '">' + v + "</option>").join("")
      : '<option value="">(chưa có video)</option>';
    if (keep && r.videos.includes(keep)) sel.value = keep;
    $("vid-dir").textContent = "Thư mục: " + r.dir;
  } catch (e) {
    toast(e.message, true);
  }
}
$("vid-refresh").addEventListener("click", () => loadVideos());

setupDrop("vid-drop", "vid-file", async (file) => {
  if (!file.name.toLowerCase().endsWith(".mp4")) return toast("Chỉ nhận tệp .mp4", true);
  toast("Đang tải lên " + file.name + "...");
  try {
    const fd = new FormData();
    fd.append("file", file);
    const r = await api("/api/video/upload", { method: "POST", body: fd });
    await loadVideos(r.video);
    toast("Đã tải lên: " + r.video);
  } catch (e) {
    toast(e.message, true);
  }
});

$("vid-start").addEventListener("click", async () => {
  const video = $("vid-select").value;
  if (!video) return toast("Chưa chọn video", true);
  setBusy($("vid-start"), true);
  try {
    await api("/api/video/start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video, mode: segValue("vid-mode"), every_n: parseInt($("vid-every").value, 10) || 1,
        realtime: $("vid-realtime").checked,
      }),
    });
    $("vid-summary").hidden = true;
    $("vs-labels").innerHTML = "";
    $("vid-bar").style.width = "0";
    // clear the previous video's numbers so the panel visibly counts up from 0
    $("vs-frame").textContent = "- / -"; $("vs-trees").textContent = "0"; $("vs-fps").textContent = "-"; $("vs-kf").textContent = "0";
    attachStream();
    startPolling();
  } catch (e) {
    toast(e.message, true);
    setBusy($("vid-start"), false);
  }
});

const post = (path) => api(path, { method: "POST" }).catch((e) => toast(e.message, true));
$("vid-pause").addEventListener("click", () => post("/api/video/pause").then(poll));
$("vid-resume").addEventListener("click", () => post("/api/video/resume").then(poll));
$("vid-stop").addEventListener("click", () => post("/api/video/stop").then(poll));

function attachStream() {
  const im = $("vid-stream");
  im.src = "/api/video/stream?t=" + Date.now();
  im.hidden = false;
  $("vid-empty").hidden = true;
  streamOn = true;
}

function startPolling() {
  if (!pollTimer) pollTimer = setInterval(poll, 500);
  poll();
}

const STATE_TEXT = { loading: "Đang nạp mô hình...", preparing: "Đang thu video về Full HD (chỉ lần đầu)...", running: "Đang chạy", paused: "Tạm dừng", done: "Hoàn tất", error: "Lỗi" };

async function poll() {
  let s;
  try { s = await api("/api/video/status"); } catch (e) { return; }
  renderVideo(s);
  const active = !["idle", "done", "error"].includes(s.state);  // keep polling through any working state
  if (!active && pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  if (active && !pollTimer) pollTimer = setInterval(poll, 500);
  if (active && !streamOn) attachStream();
  lastState = s.state;
}

function renderVideo(s) {
  const active = !["idle", "done", "error"].includes(s.state);  // keep polling through any working state
  setBusy($("vid-start"), active);
  $("vid-pause").disabled = s.state !== "running";
  $("vid-resume").disabled = s.state !== "paused";
  $("vid-stop").disabled = !active || s.stopping;
  const badge = $("vid-state");
  badge.hidden = s.state === "idle";
  badge.textContent = (STATE_TEXT[s.state] || s.state) + (s.stopping ? " · đang dừng" : "");
  badge.className = "badge live-badge " + (s.state === "done" ? "good" : s.state === "paused" || s.state === "loading" || s.state === "preparing" ? "warn" : "");
  $("vid-msg").textContent = s.state === "error" ? "Lỗi: " + s.error : "Chọn video và bấm Bắt đầu";
  if (s.state === "error" && lastState !== "error") toast("Video lỗi: " + s.error, true);

  const st = s.stats || {};
  if (st.frame !== undefined) {
    $("vs-frame").textContent = st.frame + " / " + (st.frames_total || "?");
    $("vs-trees").textContent = st.trees;
    $("vs-fps").textContent = st.fps.toFixed(1);
    $("vs-kf").textContent = st.keyframes;
    $("vid-bar").style.width = (st.frames_total ? Math.min(100, 100 * st.frame / st.frames_total) : 0) + "%";
    renderLabels(st.labels);
  }
  if (s.state === "done" && s.summary) renderSummary(s);
}

function chip(name, n) {
  const cls = name === "Bình thường" ? "good" : name === "Có dấu hiệu" ? "warn" : "";
  return '<span class="badge ' + cls + '">' + name + ": " + n + "</span>";
}
function renderLabels(labels) {
  $("vs-labels").innerHTML = labels ? Object.entries(labels).map(([k, v]) => chip(k, v)).join("") : "";
}

function renderSummary(s) {
  const m = s.summary, box = $("vid-summary");
  $("vid-bar").style.width = "100%";
  const lab = m.labels ? '<li>Nhãn: <b>' + Object.entries(m.labels).map(([k, v]) => k + " " + v).join(", ") + "</b> (chưa kiểm chứng trên ảnh UAV)</li>" : "";
  box.innerHTML = "<h3>Kết quả " + s.video + " · " + s.mode + "</h3><ul>" +
    "<li>Số cây (track ≥ " + m.tracker.min_track_frames + " lần phát hiện): <b>" + m.trees_tracked + "</b> (chưa kiểm chứng, không có ground truth theo dõi)</li>" +
    "<li>Khung đã xử lý: <b>" + m.frames_processed + " / " + m.frames_total + "</b>, phát hiện " + m.keyframes_detected + " lần</li>" +
    "<li>Thời gian: <b>" + m.seconds + " s</b> · " + (m.processed_fps_incl_io || "-") + " khung/s (gồm đọc/ghi)</li>" + lab + "</ul>" +
    '<div class="links">' + Object.entries(s.files).map(([n, u]) => '<a href="' + u + '" download>' + n + "</a>").join("") + "</div>" +
    '<p class="hint">Lưu tại: ' + s.out_dir + "</p>";
  box.hidden = false;
}

const leaf = { files: [], rows: [], csvUrl: null };
const pct = (p) => (p * 100).toFixed(1) + "%";
const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

setupDrop("leaf-drop", "leaf-file", (files) => {
  files = files.filter((f) => f.type.startsWith("image/"));
  if (!files.length) return toast("Hãy chọn tệp ảnh", true);
  leaf.files = files;
  $("leaf-name").textContent = files.length === 1 ? files[0].name : files.length + " ảnh";
  $("leaf-run").querySelector(".t").textContent = files.length === 1 ? "Phân loại" : "Phân loại " + files.length + " ảnh";
  $("leaf-run").disabled = false;
}, true);

$("leaf-scan").addEventListener("change", () => {
  $("leaf-scan-opts").hidden = !$("leaf-scan").checked;
  $("leaf-scan-hint").hidden = !$("leaf-scan").checked;
});

function leafFigure(src, caption) {
  return '<figure class="leaf-fig"><img src="' + src + '" alt="' + esc(caption) + '" loading="lazy"><figcaption>' + esc(caption) + "</figcaption></figure>";
}

function leafCard(file, r) {
  const el = document.createElement("div");
  el.className = "leaf-item";
  if (!r.ok) {
    el.innerHTML = '<div class="leaf-row"><b>' + esc(file.name) + '</b><span class="badge">Lỗi</span></div><p class="hint warn">' + esc(r.error) + "</p>";
    return el;
  }
  const d = r.data;
  let figs = leafFigure(URL.createObjectURL(file), "Ảnh gốc " + d.width + "×" + d.height);
  if (d.cam) figs += leafFigure(d.cam.image, "Grad-CAM cả lá → " + d.cam.target_vi);
  if (d.scan) figs += leafFigure(d.scan.image, "Quét " + d.scan.windows + " ô " + d.scan.win + " px → " + d.scan.target_vi);
  const scan = d.scan
    ? '<p class="hint">Quét: ' + d.scan.flagged + "/" + d.scan.windows + " ô bị gọi Có dấu hiệu · P(Có dấu hiệu) lớn nhất " + pct(d.scan.max_p_diseased) + " · " + (d.scan.ms / 1000).toFixed(1) + " s</p>"
    : "";
  el.innerHTML =
    '<div class="leaf-row"><b>' + esc(file.name) + '</b><span class="badge ' + (d.label === "healthy" ? "good" : "warn") + '">' + esc(d.label_vi) + "</span>" +
    '<span class="ms">P(Bình thường) ' + pct(d.p_healthy) + " · " + d.ms + " ms</span></div>" +
    '<div class="mini-bar" title="Xanh = P(Bình thường), vạch trắng = ngưỡng 0.5"><div style="width:' + d.p_healthy * 100 + '%"></div><i></i></div>' +
    scan + '<div class="leaf-figs">' + figs + "</div>";
  el.querySelectorAll(".leaf-fig img").forEach((img) => img.addEventListener("click", () => img.closest(".leaf-fig").classList.toggle("zoom")));
  return el;
}

function leafCsv() {
  const head = ["file", "width", "height", "label", "p_healthy", "p_diseased", "threshold", "scan_win", "scan_windows", "scan_flagged", "scan_max_p_diseased", "error"];
  const cell = (v) => (v === undefined || v === null ? "" : '"' + String(v).replace(/"/g, '""') + '"');
  const lines = [head.join(",")].concat(leaf.rows.map((r) => {
    const d = r.data || {}, s = d.scan || {};
    return [r.name, d.width, d.height, d.label, d.p_healthy, d.p_diseased, d.threshold, s.win, s.windows, s.flagged, s.max_p_diseased, r.error].map(cell).join(",");
  }));
  if (leaf.csvUrl) URL.revokeObjectURL(leaf.csvUrl);
  leaf.csvUrl = URL.createObjectURL(new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv" }));
  $("leaf-csv").href = leaf.csvUrl;
  $("leaf-csv").hidden = false;
}

$("leaf-run").addEventListener("click", async () => {
  const btn = $("leaf-run"), files = leaf.files.slice();
  const scan = $("leaf-scan").checked;
  setBusy(btn, true);
  leaf.rows = [];
  $("leaf-list").innerHTML = "";
  $("leaf-csv").hidden = true;
  $("leaf-empty").hidden = true;
  $("leaf-out").hidden = false;
  const n = { done: 0, h: 0, d: 0, err: 0 };
  const show = () => {
    $("ls-done").textContent = n.done + "/" + files.length;
    $("ls-h").textContent = n.h;
    $("ls-d").textContent = n.d;
    $("ls-err").textContent = n.err;
  };
  show();
  for (const file of files) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("cam", $("leaf-cam").checked);
    fd.append("scan", scan);
    if (scan) {
      fd.append("win", $("leaf-win").value);
      fd.append("overlap", $("leaf-overlap").value);
    }
    let r;
    try {
      r = { ok: true, name: file.name, data: await api("/api/leaf", { method: "POST", body: fd }) };
      n[r.data.label === "healthy" ? "h" : "d"]++;
    } catch (e) {
      r = { ok: false, name: file.name, error: e.message };
      n.err++;
    }
    n.done++;
    leaf.rows.push(r);
    $("leaf-list").appendChild(leafCard(file, r));
    show();
  }
  leafCsv();
  setBusy(btn, false);
  btn.disabled = !leaf.files.length;
});

loadInfo().then(() => { loadVideos(); poll(); });
