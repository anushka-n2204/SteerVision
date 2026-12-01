const form = document.getElementById("perception-form");
const mediaSelect = document.getElementById("media-select");
const localSourceField = document.getElementById("local-source-field");
const uploadSourceField = document.getElementById("upload-source-field");
const fileUploadInput = document.getElementById("file-upload");
const uploadStatus = document.getElementById("upload-status");
const laneModeSelect = document.getElementById("lane-mode");
const laneModelField = document.getElementById("lane-model-field");
const confSlider = document.getElementById("conf-slider");
const confValue = document.getElementById("conf-value");
const startBtn = document.getElementById("start-btn");
const stopBtn = document.getElementById("stop-btn");
const statusPill = document.getElementById("status-pill");
const formError = document.getElementById("form-error");
const downloadLink = document.getElementById("download-link");

const stageEmpty = document.getElementById("stage-empty");
const liveFrameImg = document.getElementById("live-frame");
const playbackVideo = document.getElementById("playback-video");
const viewToggle = document.getElementById("view-toggle");
const btnViewLive = document.getElementById("btn-view-live");
const btnViewPlayback = document.getElementById("btn-view-playback");

const kpiFrame = document.getElementById("kpi-frame");
const kpiLatency = document.getElementById("kpi-latency");
const kpiObjects = document.getElementById("kpi-objects");
const kpiClasses = document.getElementById("kpi-classes");
const kpiLane = document.getElementById("kpi-lane");
const kpiOffset = document.getElementById("kpi-offset");
const kpiSpeed = document.getElementById("kpi-speed");
const kpiAvgSpeed = document.getElementById("kpi-avg-speed");
const driftMarker = document.getElementById("drift-marker");
const tracksBody = document.getElementById("tracks-body");

const objectsCanvas = document.getElementById("objects-chart");
const offsetCanvas = document.getElementById("offset-chart");

let activeWs = null;
let uploadedMediaPath = null;
let objectSeries = [];
let offsetSeries = [];
let peakSpeedObserved = 0;

function setStatus(label, cssClass) {
  statusPill.textContent = label;
  statusPill.className = `status-pill ${cssClass}`;
}

function showError(msg) {
  if (!msg) {
    formError.hidden = true;
    formError.textContent = "";
    return;
  }
  formError.textContent = msg;
  formError.hidden = false;
}

function getSelectedSource() {
  const checked = form.querySelector('input[name="source"]:checked');
  return checked ? checked.value : "local";
}

function syncSourceVisibility() {
  const source = getSelectedSource();
  localSourceField.hidden = source !== "local";
  uploadSourceField.hidden = source !== "upload";
}

function syncLaneModelVisibility() {
  laneModelField.hidden = laneModeSelect.value !== "yolo-seg";
}

async function refreshMediaList() {
  try {
    const resp = await fetch("/api/media");
    const data = await resp.json();
    mediaSelect.innerHTML = "";
    if (!data.media || data.media.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "Empty — use Demo or Upload";
      mediaSelect.appendChild(opt);
      return;
    }
    for (const item of data.media) {
      const opt = document.createElement("option");
      opt.value = item.path;
      opt.textContent = `${item.path} (${item.kind})`;
      mediaSelect.appendChild(opt);
    }
  } catch {
    showError("Failed to query /api/media from FastAPI backend.");
  }
}

function drawSparkline(canvas, values, color, zeroLine = false) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = "#263248";
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, w - 1, h - 1);

  const recent = values.slice(-90);
  if (recent.length === 0) return;

  const numeric = recent.filter((v) => v !== null && v !== undefined);
  if (numeric.length === 0) return;

  let minVal = Math.min(...numeric);
  let maxVal = Math.max(...numeric);
  if (zeroLine) {
    minVal = Math.min(minVal, -40);
    maxVal = Math.max(maxVal, 40);
  } else if (minVal === maxVal) {
    minVal = 0;
    maxVal = Math.max(1, maxVal + 1);
  }

  const pad = 12;
  const plotW = w - pad * 2;
  const plotH = h - pad * 2;
  const yFor = (val) => h - pad - ((val - minVal) / (maxVal - minVal || 1)) * plotH;

  if (zeroLine) {
    const y0 = yFor(0);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad, y0);
    ctx.lineTo(w - pad, y0);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  let started = false;
  recent.forEach((val, idx) => {
    if (val === null || val === undefined) {
      started = false;
      return;
    }
    const x = pad + (recent.length === 1 ? plotW / 2 : (idx / (recent.length - 1)) * plotW);
    const y = yFor(val);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();
}

function updateTracksTable(objects) {
  tracksBody.innerHTML = "";
  if (!objects || objects.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "muted-cell";
    td.textContent = "No detections";
    tr.appendChild(td);
    tracksBody.appendChild(tr);
    return;
  }

  for (const obj of objects) {
    const tr = document.createElement("tr");
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = obj.id !== null && obj.id !== undefined ? `#${obj.id}` : "—";

    const tdClass = document.createElement("td");
    tdClass.textContent = obj.label;

    const tdSpeed = document.createElement("td");
    tdSpeed.textContent = obj.speed_px_s.toFixed(1);

    const tdCenter = document.createElement("td");
    tdCenter.textContent = `(${obj.center[0]}, ${obj.center[1]})`;

    const tdPred = document.createElement("td");
    tdPred.textContent = obj.predicted ? `(${obj.predicted[0]}, ${obj.predicted[1]})` : "—";

    tr.append(th, tdClass, tdSpeed, tdCenter, tdPred);
    tracksBody.appendChild(tr);
  }
}

function updateDriftIndicator(offsetPx, laneStatus) {
  if (offsetPx === null || offsetPx === undefined) {
    driftMarker.style.insetInlineStart = "50%";
    driftMarker.style.backgroundColor = "#64748b";
    return;
  }
  const clamped = Math.max(-80, Math.min(80, offsetPx));
  const pct = 50 + (clamped / 80) * 45;
  driftMarker.style.insetInlineStart = `${pct}%`;
  driftMarker.style.backgroundColor = laneStatus === "Centered" ? "#22c55e" : "#f59e0b";
}

function switchStageView(mode) {
  if (mode === "playback") {
    liveFrameImg.hidden = true;
    playbackVideo.hidden = false;
    btnViewLive.classList.remove("active");
    btnViewPlayback.classList.add("active");
  } else {
    playbackVideo.hidden = true;
    liveFrameImg.hidden = false;
    btnViewPlayback.classList.remove("active");
    btnViewLive.classList.add("active");
  }
}

form.addEventListener("change", () => {
  syncSourceVisibility();
  syncLaneModelVisibility();
});

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
});

fileUploadInput.addEventListener("change", async () => {
  const file = fileUploadInput.files && fileUploadInput.files[0];
  if (!file) return;
  showError("");
  uploadStatus.textContent = `Uploading ${file.name}...`;
  const body = new FormData();
  body.append("file", file);
  try {
    const resp = await fetch("/api/upload", { method: "POST", body });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || "Upload failed");
    }
    uploadedMediaPath = data.path;
    uploadStatus.textContent = `Uploaded: ${data.name} (${data.kind})`;
    await refreshMediaList();
  } catch (err) {
    uploadedMediaPath = null;
    uploadStatus.textContent = "Upload failed.";
    showError(err.message);
  }
});

btnViewLive.addEventListener("click", () => switchStageView("live"));
btnViewPlayback.addEventListener("click", () => switchStageView("playback"));

stopBtn.addEventListener("click", () => {
  if (activeWs && activeWs.readyState === WebSocket.OPEN) {
    activeWs.send(JSON.stringify({ action: "stop" }));
    stopBtn.disabled = true;
  }
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  showError("");

  const source = getSelectedSource();
  let mediaPath = "";
  if (source === "local") {
    mediaPath = mediaSelect.value;
    if (!mediaPath) {
      showError("No local file found in data/. Choose 'Built-in demo drive' or upload a file.");
      return;
    }
  } else if (source === "upload") {
    if (!uploadedMediaPath) {
      showError("Please choose a file to upload first.");
      return;
    }
    mediaPath = uploadedMediaPath;
  }

  if (laneModeSelect.value === "yolo-seg" && !document.getElementById("lane-model").value.trim()) {
    showError("Provide custom lane segmentation weights for 'yolo-seg' mode.");
    return;
  }

  if (activeWs) {
    activeWs.close();
  }

  objectSeries = [];
  offsetSeries = [];
  peakSpeedObserved = 0;
  downloadLink.hidden = true;
  viewToggle.hidden = true;
  playbackVideo.pause();
  playbackVideo.removeAttribute("src");
  stageEmpty.hidden = true;
  switchStageView("live");

  const wsProto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${wsProto}//${window.location.host}/ws/run`);
  activeWs = ws;

  startBtn.disabled = true;
  stopBtn.disabled = false;
  setStatus("Connecting...", "status-running");

  ws.addEventListener("open", () => {
    setStatus("Streaming", "status-running");
    ws.send(
      JSON.stringify({
        source,
        media_path: mediaPath,
        model: document.getElementById("det-model").value.trim() || "yolov8n.pt",
        conf: Number(confSlider.value),
        lane_mode: laneModeSelect.value,
        lane_model: document.getElementById("lane-model").value.trim() || null,
        trail_length: Number(document.getElementById("trail-length").value),
        prediction_horizon: Number(document.getElementById("pred-horizon").value),
        max_frames: Number(document.getElementById("max-frames").value),
        include_all_classes: document.getElementById("all-classes").checked,
      })
    );
  });

  ws.addEventListener("message", (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "frame") {
      if (msg.image) {
        liveFrameImg.src = msg.image;
        liveFrameImg.hidden = false;
      }

      const totalLabel = msg.total_frames > 0 ? msg.total_frames : "?";
      kpiFrame.textContent = `${msg.frame_index} / ${totalLabel}`;
      kpiLatency.textContent = `${msg.inference_ms.toFixed(1)} ms · ${msg.fps} fps`;

      kpiObjects.textContent = String(msg.object_count);
      const classSummary = Object.entries(msg.class_counts || {})
        .map(([k, v]) => `${k} ${v}`)
        .join(" · ");
      kpiClasses.textContent = classSummary || "—";

      kpiLane.textContent = msg.lane_status;
      kpiOffset.textContent =
        msg.lateral_offset_px !== null ? `${msg.lateral_offset_px > 0 ? "+" : ""}${msg.lateral_offset_px} px` : "—";
      updateDriftIndicator(msg.lateral_offset_px, msg.lane_status);

      peakSpeedObserved = Math.max(peakSpeedObserved, msg.max_speed_px_s || 0);
      kpiSpeed.textContent = `${peakSpeedObserved.toFixed(0)} px/s`;
      kpiAvgSpeed.textContent = `Avg: ${msg.avg_speed_px_s.toFixed(0)}`;

      objectSeries.push(msg.object_count);
      offsetSeries.push(msg.lateral_offset_px);
      drawSparkline(objectsCanvas, objectSeries, "#38bdf8", false);
      drawSparkline(offsetCanvas, offsetSeries, "#22c55e", true);
      updateTracksTable(msg.objects);
    } else if (msg.type === "complete") {
      setStatus(msg.stopped ? "Stopped" : "Complete", "status-ok");
      startBtn.disabled = false;
      stopBtn.disabled = true;
      downloadLink.href = msg.output_url;
      downloadLink.download = msg.output_name;
      downloadLink.hidden = false;
      if (msg.kind === "video") {
        playbackVideo.src = `${msg.output_url}?t=${Date.now()}`;
        viewToggle.hidden = false;
      }
    } else if (msg.type === "error") {
      setStatus("Error", "status-error");
      showError(msg.message);
      startBtn.disabled = false;
      stopBtn.disabled = true;
    }
  });

  ws.addEventListener("close", () => {
    startBtn.disabled = false;
    stopBtn.disabled = true;
    if (statusPill.textContent === "Streaming" || statusPill.textContent === "Connecting...") {
      setStatus("Idle", "status-idle");
    }
  });
});

syncSourceVisibility();
syncLaneModelVisibility();
refreshMediaList();
