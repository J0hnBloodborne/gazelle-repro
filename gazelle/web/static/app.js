// Gaze-LLE Studio frontend controller: Image Studio, Live Webcam, and Short Video modes.

import { GazeStage } from "./canvas.js";
import { trackColor } from "./colormap.js";

const els = {
  modeTabs: [...document.querySelectorAll(".mode-tab")],
  modelSelect: document.getElementById("modelSelect"),
  modelStatus: document.getElementById("modelStatus"),
  devicePill: document.getElementById("devicePill"),
  stageWell: document.getElementById("stageWell"),
  stageCanvas: document.getElementById("stageCanvas"),
  webcamVideo: document.getElementById("webcamVideo"),
  clipVideo: document.getElementById("clipVideo"),
  emptyPrompt: document.getElementById("emptyPrompt"),
  stageBanner: document.getElementById("stageBanner"),
  stageBannerText: document.getElementById("stageBannerText"),
  stageBannerAction: document.getElementById("stageBannerAction"),
  stageBannerClose: document.getElementById("stageBannerClose"),

  imageBar: document.getElementById("imageBar"),
  imageUpload: document.getElementById("imageUpload"),
  sampleSelect: document.getElementById("sampleSelect"),
  detectBtn: document.getElementById("detectBtn"),
  clearBoxesBtn: document.getElementById("clearBoxesBtn"),
  exportImageBtn: document.getElementById("exportImageBtn"),
  imageTelemetry: document.getElementById("imageTelemetry"),

  webcamBar: document.getElementById("webcamBar"),
  webcamToggleBtn: document.getElementById("webcamToggleBtn"),
  freezeFrameBtn: document.getElementById("freezeFrameBtn"),
  webcamHint: document.getElementById("webcamHint"),
  webcamTelemetry: document.getElementById("webcamTelemetry"),

  videoBar: document.getElementById("videoBar"),
  videoUpload: document.getElementById("videoUpload"),
  videoFpsSelect: document.getElementById("videoFpsSelect"),
  videoPlayBtn: document.getElementById("videoPlayBtn"),
  videoPrevBtn: document.getElementById("videoPrevBtn"),
  videoNextBtn: document.getElementById("videoNextBtn"),
  exportVideoFrameBtn: document.getElementById("exportVideoFrameBtn"),
  videoTelemetry: document.getElementById("videoTelemetry"),
  videoScrubber: document.getElementById("videoScrubber"),
  inoutStrip: document.getElementById("inoutStrip"),

  headPromptToggle: document.getElementById("headPromptToggle"),
  vectorsToggle: document.getElementById("vectorsToggle"),
  heatmapToggle: document.getElementById("heatmapToggle"),
  opacitySlider: document.getElementById("opacitySlider"),
  opacityValue: document.getElementById("opacityValue"),
  drawBoxBtn: document.getElementById("drawBoxBtn"),
  peopleCount: document.getElementById("peopleCount"),
  peopleHint: document.getElementById("peopleHint"),
  peopleList: document.getElementById("peopleList"),
  metaBackbone: document.getElementById("metaBackbone"),
  metaGrid: document.getElementById("metaGrid"),
  metaParams: document.getElementById("metaParams"),
  metaInout: document.getElementById("metaInout"),
};

const state = {
  mode: "image",
  models: [],
  samples: [],
  activeModelId: "",
  disableHeadPrompt: false,

  // Image studio state
  imageBlob: null,
  imageEl: null,
  imageBoxes: [],
  imageLastPred: null,
  imageDetectMs: 0,
  predictSeq: 0,

  // Webcam state
  webcamRunning: false,
  webcamStream: null,
  webcamWs: null,
  webcamInFlight: false,
  webcamLastRes: null,
  webcamFpsEma: 0,
  webcamLastFrameAt: 0,
  webcamRaf: 0,

  // Video state
  videoData: null,
  videoFrameIdx: -1,
  videoRaf: 0,
};

const stage = new GazeStage(els.stageCanvas, {
  onBoxesEdited: (boxes, { exitDrawMode = false } = {}) => {
    hideBanner();
    state.imageBoxes = boxes.map((b) => [...b]);
    if (exitDrawMode) {
      els.drawBoxBtn.classList.remove("btn-active");
    }
    runImagePredict();
  },
  onHoverChange: (idx) => highlightPersonRow(idx),
  onSoloChange: () => syncPeopleList(),
  onSelectionChange: () => syncPeopleList(),
});

function showBanner(text, { isError = false, actionLabel = "", onAction = null } = {}) {
  els.stageBannerText.textContent = text;
  els.stageBanner.classList.toggle("is-error", isError);
  if (actionLabel && onAction) {
    els.stageBannerAction.textContent = actionLabel;
    els.stageBannerAction.hidden = false;
    els.stageBannerAction.onclick = () => {
      hideBanner();
      onAction();
    };
  } else {
    els.stageBannerAction.hidden = true;
    els.stageBannerAction.onclick = null;
  }
  els.stageBanner.hidden = false;
}

function hideBanner() {
  els.stageBanner.hidden = true;
}

els.stageBannerClose.addEventListener("click", hideBanner);

function getPreset(id) {
  return state.models.find((m) => m.id === id) || null;
}

function updateModelMeta(meta = null) {
  const preset = getPreset(state.activeModelId);
  els.metaBackbone.textContent = meta?.backbone || preset?.backbone || "-";
  const grid = meta?.featmap_size || preset?.featmap_size;
  els.metaGrid.textContent = grid ? `${grid[0]}x${grid[1]}` : "-";
  els.metaParams.textContent = meta?.trainable_params
    ? `${(meta.trainable_params / 1e6).toFixed(2)}M`
    : "-";
  const inout = meta?.inout ?? preset?.inout;
  els.metaInout.textContent = inout === undefined ? "-" : inout ? "Yes" : "No";
}

function formatSec(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const mins = Math.floor(s / 60);
  const rem = (s - mins * 60).toFixed(1).padStart(4, "0");
  return `${mins}:${rem}`;
}

function highlightPersonRow(hoveredIdx) {
  const solo = hoveredIdx >= 0 ? hoveredIdx : stage.pinnedSoloIndex;
  for (const li of els.peopleList.querySelectorAll(".person-row")) {
    const i = Number(li.dataset.index);
    li.classList.toggle("is-solo", i === solo);
  }
}

function syncPeopleList() {
  const boxes = stage.boxes;
  const trackIds = stage.trackIds;
  const peaks = stage.peaks;
  const inoutScores = stage.inoutScores;
  els.peopleCount.textContent = String(boxes.length);
  els.peopleList.innerHTML = "";

  if (!boxes.length) {
    const li = document.createElement("li");
    li.className = "people-empty";
    li.textContent =
      state.mode === "image"
        ? "No head boxes yet. Click Auto-detect or drag on the image."
        : "No people detected in the current frame.";
    els.peopleList.appendChild(li);
    return;
  }

  const solo = stage.activeSoloIndex();
  boxes.forEach((_, idx) => {
    const tid = trackIds[idx] ?? idx;
    const li = document.createElement("li");
    li.className = "person-row";
    li.dataset.index = String(idx);
    if (idx === solo) li.classList.add("is-solo");
    if (state.mode === "image" && idx === stage.selectedIndex) li.classList.add("is-selected");

    const dot = document.createElement("span");
    dot.className = "person-dot";
    dot.style.background = trackColor(tid);

    const name = document.createElement("span");
    name.className = "person-name mono";
    name.textContent = `P${tid + 1}`;

    li.appendChild(dot);
    li.appendChild(name);

    if (inoutScores && inoutScores[idx] !== undefined && inoutScores[idx] !== null) {
      const score = inoutScores[idx];
      const badge = document.createElement("span");
      badge.className = `inout-badge mono ${score >= 0.5 ? "is-in" : "is-out"}`;
      badge.textContent = `${score >= 0.5 ? "In" : "Out"} ${score.toFixed(2)}`;
      li.appendChild(badge);
    }

    if (peaks && peaks[idx]) {
      const coords = document.createElement("span");
      coords.className = "person-coords mono";
      coords.textContent = `(${peaks[idx][0].toFixed(2)}, ${peaks[idx][1].toFixed(2)})`;
      li.appendChild(coords);
    }

    if (state.mode === "image") {
      const rm = document.createElement("button");
      rm.className = "person-remove";
      rm.title = "Remove box";
      rm.setAttribute("aria-label", `Remove person ${tid + 1}`);
      rm.innerHTML = "&times;";
      rm.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.imageBoxes.splice(idx, 1);
        stage.pinnedSoloIndex = -1;
        stage.selectedIndex = -1;
        runImagePredict();
      });
      li.appendChild(rm);
    }

    li.addEventListener("mouseenter", () => {
      stage.setExternalHover(idx);
      highlightPersonRow(idx);
    });
    li.addEventListener("mouseleave", () => {
      stage.setExternalHover(-1);
      highlightPersonRow(-1);
    });
    li.addEventListener("click", () => {
      stage.togglePinnedSolo(idx);
      syncPeopleList();
    });
    els.peopleList.appendChild(li);
  });
}

function setModelBusy(label) {
  els.modelSelect.disabled = Boolean(label);
  els.modelStatus.textContent = label || "";
}

/* ==================== IMAGE STUDIO ==================== */

async function loadImageBlob(blob, { autoDetect = true, presetBoxes = null } = {}) {
  hideBanner();
  const url = URL.createObjectURL(blob);
  const img = new Image();
  await new Promise((resolve, reject) => {
    img.onload = resolve;
    img.onerror = () => reject(new Error("Could not decode image"));
    img.src = url;
  });
  URL.revokeObjectURL(url);

  state.imageBlob = blob;
  state.imageEl = img;
  state.imageDetectMs = 0;
  els.emptyPrompt.classList.add("is-hidden");
  stage.setEditable(true);
  stage.setMedia(img, { drawOnCanvas: true });

  if (presetBoxes) {
    state.imageBoxes = presetBoxes.map((b) => [...b]);
    await runImagePredict();
  } else if (autoDetect) {
    await runAutoDetect();
  } else {
    state.imageBoxes = [];
    stage.setPredictions({ boxes: [] });
    syncPeopleList();
  }
}

async function runAutoDetect() {
  if (!state.imageBlob) return;
  hideBanner();
  els.detectBtn.disabled = true;
  els.imageTelemetry.textContent = "Detecting faces...";
  try {
    const fd = new FormData();
    fd.append("image", state.imageBlob, "frame.jpg");
    const resp = await fetch("/api/detect", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `Detection failed (${resp.status})`);
    }
    state.imageBoxes = data.boxes || [];
    state.imageDetectMs = data.detect_ms || 0;
    if (!state.imageBoxes.length) {
      stage.setPredictions({ boxes: [] });
      syncPeopleList();
      els.imageTelemetry.textContent = `detect ${state.imageDetectMs.toFixed(1)} ms · 0 faces`;
      showBanner("No faces detected (common for back-facing heads). Drag on the image to draw a head box.");
      return;
    }
    await runImagePredict();
  } catch (err) {
    showBanner(err.message, { isError: true });
    els.imageTelemetry.textContent = "Detection error";
  } finally {
    els.detectBtn.disabled = false;
  }
}

async function runImagePredict() {
  if (!state.imageBlob || !state.activeModelId) return;
  const seq = ++state.predictSeq;
  const preset = getPreset(state.activeModelId);
  if (!state.imageBoxes.length) {
    stage.setPredictions({ boxes: [] });
    syncPeopleList();
    els.imageTelemetry.textContent = "0 head boxes";
    return;
  }

  setModelBusy(`Running ${preset?.label || state.activeModelId}...`);
  try {
    const fd = new FormData();
    fd.append("image", state.imageBlob, "frame.jpg");
    fd.append("boxes", JSON.stringify(state.imageBoxes));
    fd.append("model_id", state.activeModelId);
    fd.append("disable_head_prompt", String(state.disableHeadPrompt));

    const resp = await fetch("/api/predict", { method: "POST", body: fd });
    const data = await resp.json();
    if (seq !== state.predictSeq) return;
    if (!resp.ok) {
      throw new Error(data.detail || `Prediction failed (${resp.status})`);
    }
    state.imageLastPred = data;
    stage.setPredictions({
      boxes: data.boxes,
      peaks: data.peaks,
      inoutScores: data.inout_scores,
      heatmapsB64: data.heatmaps_b64,
    });
    updateModelMeta(data);
    syncPeopleList();
    const parts = [];
    if (state.imageDetectMs > 0) parts.push(`det ${state.imageDetectMs.toFixed(0)} ms`);
    parts.push(`infer ${data.infer_ms.toFixed(1)} ms`);
    if (state.disableHeadPrompt) parts.push("prompt off");
    els.imageTelemetry.textContent = parts.join(" · ");
  } catch (err) {
    if (seq === state.predictSeq) {
      showBanner(err.message, { isError: true });
      els.imageTelemetry.textContent = "Prediction error";
    }
  } finally {
    if (seq === state.predictSeq) setModelBusy("");
  }
}

/* ==================== WEBCAM MODE ==================== */

const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

function updateWebcamHint() {
  const preset = getPreset(state.activeModelId);
  if (preset && preset.backbone === "dinov2_vitl14") {
    els.webcamHint.textContent = "Tip: ViT-B or ViT-S runs ~2x faster on live camera.";
  } else {
    els.webcamHint.textContent = "";
  }
}

async function startWebcam() {
  hideBanner();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showBanner("Camera API unavailable in this browser context.", {
      isError: true,
      actionLabel: "Back to Image",
      onAction: () => switchMode("image"),
    });
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false,
    });
    state.webcamStream = stream;
    els.webcamVideo.srcObject = stream;
    await els.webcamVideo.play();
  } catch (err) {
    showBanner(`Camera access blocked (${err.name || "error"}). Allow camera permission in your browser and retry.`, {
      isError: true,
      actionLabel: "Back to Image",
      onAction: () => switchMode("image"),
    });
    return;
  }

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/webcam`);
  state.webcamWs = ws;
  state.webcamRunning = true;
  state.webcamInFlight = false;
  state.webcamFpsEma = 0;
  state.webcamLastFrameAt = performance.now();
  state.webcamLastRes = null;

  els.emptyPrompt.classList.add("is-hidden");
  els.webcamToggleBtn.textContent = "Stop camera";
  els.freezeFrameBtn.disabled = false;
  stage.setEditable(false);
  stage.setMedia(els.webcamVideo, {
    drawOnCanvas: true,
    width: els.webcamVideo.videoWidth || 640,
    height: els.webcamVideo.videoHeight || 480,
  });

  ws.onmessage = (ev) => {
    state.webcamInFlight = false;
    if (!state.webcamRunning) return;
    const data = JSON.parse(ev.data);
    if (data.error) {
      showBanner(data.error, { isError: true });
      return;
    }
    state.webcamLastRes = data;
    stage.setPredictions({
      boxes: data.boxes,
      trackIds: data.track_ids,
      peaks: data.peaks,
      inoutScores: data.inout_scores,
      heatmapsB64: data.heatmaps_b64,
    });
    updateModelMeta(data);
    syncPeopleList();

    const now = performance.now();
    const instFps = 1000 / Math.max(1, now - state.webcamLastFrameAt);
    state.webcamLastFrameAt = now;
    state.webcamFpsEma = state.webcamFpsEma ? state.webcamFpsEma * 0.75 + instFps * 0.25 : instFps;
    els.webcamTelemetry.textContent = `${state.webcamFpsEma.toFixed(1)} FPS · det ${data.detect_ms.toFixed(0)} + inf ${data.infer_ms.toFixed(0)} ms`;
  };

  ws.onerror = () => {
    if (state.webcamRunning) {
      showBanner("WebSocket connection error during live stream.", { isError: true });
    }
  };

  const pump = () => {
    if (!state.webcamRunning) return;
    stage.render();
    if (
      state.webcamWs &&
      state.webcamWs.readyState === WebSocket.OPEN &&
      !state.webcamInFlight &&
      els.webcamVideo.readyState >= 2
    ) {
      const vw = els.webcamVideo.videoWidth || 640;
      const vh = els.webcamVideo.videoHeight || 480;
      const scale = Math.min(1, 640 / vw);
      captureCanvas.width = Math.round(vw * scale);
      captureCanvas.height = Math.round(vh * scale);
      captureCtx.drawImage(els.webcamVideo, 0, 0, captureCanvas.width, captureCanvas.height);
      const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.75);
      state.webcamInFlight = true;
      state.webcamWs.send(
        JSON.stringify({
          image_b64: dataUrl,
          model_id: state.activeModelId,
          disable_head_prompt: state.disableHeadPrompt,
        })
      );
    }
    state.webcamRaf = requestAnimationFrame(pump);
  };
  state.webcamRaf = requestAnimationFrame(pump);
}

function stopWebcam() {
  state.webcamRunning = false;
  if (state.webcamRaf) cancelAnimationFrame(state.webcamRaf);
  state.webcamRaf = 0;
  if (state.webcamWs) {
    state.webcamWs.close();
    state.webcamWs = null;
  }
  if (state.webcamStream) {
    for (const track of state.webcamStream.getTracks()) track.stop();
    state.webcamStream = null;
  }
  els.webcamVideo.srcObject = null;
  els.webcamToggleBtn.textContent = "Start camera";
  els.freezeFrameBtn.disabled = true;
  els.webcamTelemetry.textContent = "Camera stopped";
}

async function freezeWebcamFrame() {
  if (!state.webcamRunning || els.webcamVideo.readyState < 2) return;
  const vw = els.webcamVideo.videoWidth || 640;
  const vh = els.webcamVideo.videoHeight || 480;
  captureCanvas.width = vw;
  captureCanvas.height = vh;
  captureCtx.drawImage(els.webcamVideo, 0, 0, vw, vh);
  const frozenBoxes = state.webcamLastRes ? state.webcamLastRes.boxes : [];
  const blob = await new Promise((resolve) => captureCanvas.toBlob(resolve, "image/jpeg", 0.92));
  stopWebcam();
  switchMode("image");
  if (blob) {
    await loadImageBlob(blob, { autoDetect: !frozenBoxes.length, presetBoxes: frozenBoxes.length ? frozenBoxes : null });
  }
}

/* ==================== VIDEO MODE ==================== */

function drawInoutTimeline(videoData) {
  const strip = els.inoutStrip;
  const rect = strip.getBoundingClientRect();
  strip.width = Math.max(1, Math.round(rect.width));
  strip.height = 6;
  const ctx = strip.getContext("2d");
  ctx.clearRect(0, 0, strip.width, strip.height);
  if (!videoData || !videoData.frames.length || !videoData.inout) {
    ctx.fillStyle = "#E2E6EB";
    ctx.fillRect(0, 0, strip.width, strip.height);
    return;
  }
  const n = videoData.frames.length;
  const segW = strip.width / n;
  for (let i = 0; i < n; i++) {
    const scores = videoData.frames[i].inout_scores;
    if (!scores || !scores.length) {
      ctx.fillStyle = "#CBD2DB";
    } else {
      const mean = scores.reduce((a, b) => a + b, 0) / scores.length;
      ctx.fillStyle = mean >= 0.5 ? "#16803C" : "#B91C1C";
    }
    ctx.fillRect(i * segW, 0, Math.ceil(segW), strip.height);
  }
}

function findFrameIndexAtTime(frames, t) {
  if (!frames || !frames.length) return -1;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function syncVideoOverlay(force = false) {
  if (state.mode !== "video" || !state.videoData) return;
  const v = els.clipVideo;
  const duration = state.videoData.duration_sec || v.duration || 1;
  const idx = findFrameIndexAtTime(state.videoData.frames, v.currentTime);
  if (force || idx !== state.videoFrameIdx) {
    state.videoFrameIdx = idx;
    if (idx >= 0) {
      const fr = state.videoData.frames[idx];
      stage.setPredictions({
        boxes: fr.boxes,
        trackIds: fr.track_ids,
        peaks: fr.peaks,
        inoutScores: fr.inout_scores,
        heatmapsB64: fr.heatmaps_b64,
      });
      syncPeopleList();
    }
  }
  if (!v.paused && !v.ended) {
    els.videoScrubber.value = String(Math.round((v.currentTime / duration) * 1000));
  }
  els.videoTelemetry.textContent = `${formatSec(v.currentTime)} / ${formatSec(duration)} · ${state.videoData.frames.length} sampled frames`;
}

function startVideoSyncLoop() {
  if (state.videoRaf) cancelAnimationFrame(state.videoRaf);
  const tick = () => {
    if (state.mode !== "video") return;
    syncVideoOverlay(false);
    state.videoRaf = requestAnimationFrame(tick);
  };
  state.videoRaf = requestAnimationFrame(tick);
}

async function handleVideoUpload(file) {
  if (!file) return;
  hideBanner();
  els.clipVideo.pause();
  setModelBusy("Processing video...");
  els.videoTelemetry.textContent = `Processing ${file.name}...`;
  els.videoPlayBtn.disabled = true;
  els.videoPrevBtn.disabled = true;
  els.videoNextBtn.disabled = true;
  els.videoScrubber.disabled = true;
  els.exportVideoFrameBtn.disabled = true;

  try {
    const fd = new FormData();
    fd.append("video", file, file.name);
    fd.append("model_id", state.activeModelId);
    fd.append("sample_fps", els.videoFpsSelect.value);
    fd.append("disable_head_prompt", String(state.disableHeadPrompt));

    const resp = await fetch("/api/video/process", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) {
      throw new Error(data.detail || `Video processing failed (${resp.status})`);
    }
    state.videoData = data;
    state.videoFrameIdx = -1;
    updateModelMeta(data);

    els.clipVideo.src = data.video_url;
    els.clipVideo.classList.add("is-visible");
    els.emptyPrompt.classList.add("is-hidden");
    await new Promise((resolve, reject) => {
      els.clipVideo.onloadedmetadata = resolve;
      els.clipVideo.onerror = () => reject(new Error("Browser could not decode video stream"));
    });

    stage.setEditable(false);
    stage.setMedia(els.clipVideo, {
      drawOnCanvas: false,
      width: data.width || els.clipVideo.videoWidth,
      height: data.height || els.clipVideo.videoHeight,
    });
    els.videoPlayBtn.disabled = false;
    els.videoPlayBtn.textContent = "Play";
    els.videoPrevBtn.disabled = false;
    els.videoNextBtn.disabled = false;
    els.videoScrubber.disabled = false;
    els.videoScrubber.value = "0";
    els.exportVideoFrameBtn.disabled = false;
    drawInoutTimeline(data);
    syncVideoOverlay(true);
    startVideoSyncLoop();
    showBanner(`Processed ${data.frames.length} sampled frames in ${data.process_sec.toFixed(1)} s.`);
  } catch (err) {
    showBanner(err.message, { isError: true });
    els.videoTelemetry.textContent = "Video error";
  } finally {
    setModelBusy("");
  }
}

/* ==================== MODE SWITCHING & EVENTS ==================== */

function switchMode(newMode) {
  if (state.mode === newMode) return;
  if (state.mode === "webcam" && state.webcamRunning) stopWebcam();
  if (state.mode === "video") {
    els.clipVideo.pause();
    els.clipVideo.classList.remove("is-visible");
    if (state.videoRaf) cancelAnimationFrame(state.videoRaf);
  }
  hideBanner();
  state.mode = newMode;

  for (const tab of els.modeTabs) {
    const active = tab.dataset.mode === newMode;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", String(active));
  }

  els.imageBar.hidden = newMode !== "image";
  els.webcamBar.hidden = newMode !== "webcam";
  els.videoBar.hidden = newMode !== "video";
  els.drawBoxBtn.hidden = newMode !== "image";
  stage.pinnedSoloIndex = -1;
  stage.hoveredIndex = -1;

  if (newMode === "image") {
    stage.setEditable(true);
    if (state.imageEl) {
      els.emptyPrompt.classList.add("is-hidden");
      stage.setMedia(state.imageEl, { drawOnCanvas: true });
      if (state.imageLastPred) {
        stage.setPredictions({
          boxes: state.imageLastPred.boxes,
          peaks: state.imageLastPred.peaks,
          inoutScores: state.imageLastPred.inout_scores,
          heatmapsB64: state.imageLastPred.heatmaps_b64,
        });
      } else {
        stage.setPredictions({ boxes: state.imageBoxes });
      }
    } else {
      stage.setMedia(null);
      stage.setPredictions({ boxes: [] });
      els.emptyPrompt.classList.remove("is-hidden");
      els.emptyPrompt.querySelector(".empty-title").textContent = "Drop a photo here or pick a sample scene";
      els.emptyPrompt.querySelector(".empty-sub").textContent = "Drag on the image at any time to draw a head box manually.";
    }
    syncPeopleList();
  } else if (newMode === "webcam") {
    stage.setEditable(false);
    stage.setMedia(null);
    stage.setPredictions({ boxes: [] });
    els.emptyPrompt.classList.remove("is-hidden");
    els.emptyPrompt.querySelector(".empty-title").textContent = "Click Start camera to stream live gaze";
    els.emptyPrompt.querySelector(".empty-sub").textContent = "Use Freeze frame at any moment to edit boxes in Image Studio.";
    updateWebcamHint();
    syncPeopleList();
  } else if (newMode === "video") {
    stage.setEditable(false);
    if (state.videoData) {
      els.clipVideo.classList.add("is-visible");
      els.emptyPrompt.classList.add("is-hidden");
      stage.setMedia(els.clipVideo, {
        drawOnCanvas: false,
        width: state.videoData.width,
        height: state.videoData.height,
      });
      drawInoutTimeline(state.videoData);
      syncVideoOverlay(true);
      startVideoSyncLoop();
    } else {
      stage.setMedia(null);
      stage.setPredictions({ boxes: [] });
      els.emptyPrompt.classList.remove("is-hidden");
      els.emptyPrompt.querySelector(".empty-title").textContent = "Upload a short video clip (MP4, WebM, MOV)";
      els.emptyPrompt.querySelector(".empty-sub").textContent = "Up to 30 seconds and 50 MB; overlays sync to native playback.";
      syncPeopleList();
    }
  }
}

for (const tab of els.modeTabs) {
  tab.addEventListener("click", () => switchMode(tab.dataset.mode));
}

els.modelSelect.addEventListener("change", () => {
  state.activeModelId = els.modelSelect.value;
  updateModelMeta();
  updateWebcamHint();
  if (state.mode === "image" && state.imageBlob && state.imageBoxes.length) {
    runImagePredict();
  }
});

els.headPromptToggle.addEventListener("change", () => {
  state.disableHeadPrompt = !els.headPromptToggle.checked;
  if (state.mode === "image" && state.imageBlob && state.imageBoxes.length) {
    runImagePredict();
  }
});

els.vectorsToggle.addEventListener("change", () => {
  stage.setOptions({ showVectors: els.vectorsToggle.checked });
});

els.heatmapToggle.addEventListener("change", () => {
  stage.setOptions({ showHeatmap: els.heatmapToggle.checked });
});

els.opacitySlider.addEventListener("input", () => {
  const pct = Number(els.opacitySlider.value);
  els.opacityValue.textContent = `${pct}%`;
  stage.setOptions({ opacity: pct / 100 });
});

els.drawBoxBtn.addEventListener("click", () => {
  const next = !stage.drawMode;
  stage.setDrawMode(next);
  els.drawBoxBtn.classList.toggle("btn-active", next);
});

els.imageUpload.addEventListener("change", async () => {
  const file = els.imageUpload.files?.[0];
  els.imageUpload.value = "";
  if (file) {
    els.sampleSelect.value = "";
    await loadImageBlob(file, { autoDetect: true });
  }
});

els.sampleSelect.addEventListener("change", async () => {
  const sid = els.sampleSelect.value;
  if (!sid) return;
  const sample = state.samples.find((s) => s.id === sid);
  if (!sample) return;
  try {
    const resp = await fetch(sample.url);
    if (!resp.ok) throw new Error("Failed to load sample image");
    const blob = await resp.blob();
    await loadImageBlob(blob, { autoDetect: true });
  } catch (err) {
    showBanner(err.message, { isError: true });
  }
});

els.detectBtn.addEventListener("click", () => runAutoDetect());

els.clearBoxesBtn.addEventListener("click", () => {
  state.imageBoxes = [];
  state.imageLastPred = null;
  stage.pinnedSoloIndex = -1;
  stage.selectedIndex = -1;
  stage.setPredictions({ boxes: [] });
  syncPeopleList();
  els.imageTelemetry.textContent = "Cleared boxes";
});

function triggerDownload(dataUrl, filename) {
  if (!dataUrl) return;
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  a.click();
}

els.exportImageBtn.addEventListener("click", () => {
  triggerDownload(stage.exportPng(), `gazelle_${state.activeModelId || "output"}.png`);
});

els.exportVideoFrameBtn.addEventListener("click", () => {
  triggerDownload(stage.exportPng(els.clipVideo), `gazelle_video_frame.png`);
});

els.webcamToggleBtn.addEventListener("click", () => {
  if (state.webcamRunning) stopWebcam();
  else startWebcam();
});

els.freezeFrameBtn.addEventListener("click", () => freezeWebcamFrame());

els.videoUpload.addEventListener("change", () => {
  const file = els.videoUpload.files?.[0];
  els.videoUpload.value = "";
  if (file) handleVideoUpload(file);
});

els.videoPlayBtn.addEventListener("click", () => {
  if (els.clipVideo.paused) {
    els.clipVideo.play();
    els.videoPlayBtn.textContent = "Pause";
  } else {
    els.clipVideo.pause();
    els.videoPlayBtn.textContent = "Play";
  }
});

els.clipVideo.addEventListener("ended", () => {
  els.videoPlayBtn.textContent = "Play";
});

els.videoScrubber.addEventListener("input", () => {
  if (!state.videoData) return;
  const dur = state.videoData.duration_sec || els.clipVideo.duration || 1;
  els.clipVideo.currentTime = (Number(els.videoScrubber.value) / 1000) * dur;
  syncVideoOverlay(true);
});

function stepSampledFrame(delta) {
  if (!state.videoData || !state.videoData.frames.length) return;
  els.clipVideo.pause();
  els.videoPlayBtn.textContent = "Play";
  const frames = state.videoData.frames;
  const next = Math.max(0, Math.min(frames.length - 1, (state.videoFrameIdx < 0 ? 0 : state.videoFrameIdx) + delta));
  const dur = state.videoData.duration_sec || els.clipVideo.duration || 1;
  els.clipVideo.currentTime = frames[next].t;
  els.videoScrubber.value = String(Math.round((frames[next].t / dur) * 1000));
  syncVideoOverlay(true);
}

els.videoPrevBtn.addEventListener("click", () => stepSampledFrame(-1));
els.videoNextBtn.addEventListener("click", () => stepSampledFrame(1));

// Drag-and-drop photos or videos directly onto the optical stage
els.stageWell.addEventListener("dragover", (ev) => {
  ev.preventDefault();
  els.stageWell.classList.add("is-dragover");
});
els.stageWell.addEventListener("dragleave", () => {
  els.stageWell.classList.remove("is-dragover");
});
els.stageWell.addEventListener("drop", async (ev) => {
  ev.preventDefault();
  els.stageWell.classList.remove("is-dragover");
  const file = ev.dataTransfer?.files?.[0];
  if (!file) return;
  if (file.type.startsWith("video/")) {
    switchMode("video");
    await handleVideoUpload(file);
  } else if (file.type.startsWith("image/")) {
    switchMode("image");
    els.sampleSelect.value = "";
    await loadImageBlob(file, { autoDetect: true });
  }
});

// Keyboard Delete/Backspace removes selected head box in Image mode
window.addEventListener("keydown", (ev) => {
  if (state.mode !== "image" || stage.selectedIndex < 0) return;
  if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
  if (ev.key === "Delete" || ev.key === "Backspace") {
    ev.preventDefault();
    state.imageBoxes.splice(stage.selectedIndex, 1);
    stage.selectedIndex = -1;
    stage.pinnedSoloIndex = -1;
    runImagePredict();
  }
});

/* ==================== BOOTSTRAP ==================== */

async function init() {
  try {
    const resp = await fetch("/api/models");
    const data = await resp.json();
    state.models = data.models || [];
    state.samples = data.samples || [];
    state.activeModelId = data.active_model_id || state.models[0]?.id || "";
    els.devicePill.textContent = data.device || "CPU";

    // Populate grouped model selector
    els.modelSelect.innerHTML = "";
    const groups = new Map();
    for (const m of state.models) {
      if (!groups.has(m.group)) groups.set(m.group, []);
      groups.get(m.group).push(m);
    }
    for (const [groupName, items] of groups.entries()) {
      const og = document.createElement("optgroup");
      og.label = groupName;
      for (const m of items) {
        const opt = document.createElement("option");
        opt.value = m.id;
        opt.textContent = m.label;
        if (m.id === state.activeModelId) opt.selected = true;
        og.appendChild(opt);
      }
      els.modelSelect.appendChild(og);
    }
    updateModelMeta();

    // Populate bundled sample scenes
    for (const s of state.samples) {
      const opt = document.createElement("option");
      opt.value = s.id;
      opt.textContent = s.label;
      els.sampleSelect.appendChild(opt);
    }

    // Open immediately on the first bundled multi-person sample so the stage is alive
    if (state.samples.length) {
      els.sampleSelect.value = state.samples[0].id;
      const sResp = await fetch(state.samples[0].url);
      if (sResp.ok) {
        await loadImageBlob(await sResp.blob(), { autoDetect: true });
      }
    } else {
      syncPeopleList();
    }
  } catch (err) {
    showBanner(`Failed to initialize app: ${err.message}`, { isError: true });
  }
}

init();
