// Gaze-LLE Studio v2 client controller: Workbench Compare/Single, Video UWTF, Webcam, and Results.

import { GazeStage } from "./canvas.js";
import { trackColor } from "./colormap.js";
import {
  renderCoreBackbones,
  renderDiagnosticsFurtherWork,
  renderEfficiency,
  renderRobustness,
  renderSecondaryTransfer,
} from "./charts.js";

const $ = (id) => document.getElementById(id);

const els = {
  navTabs: [...document.querySelectorAll(".nav-tab")],
  views: {
    workbench: $("view-workbench"),
    video: $("view-video"),
    webcam: $("view-webcam"),
    results: $("view-results"),
  },
  devicePill: $("devicePill"),
  devicePillText: $("devicePillText"),

  // Workbench
  wbModeBtns: [...document.querySelectorAll("[data-wb-mode]")],
  sampleSelect: $("sampleSelect"),
  imageUpload: $("imageUpload"),
  detectBtn: $("detectBtn"),
  clearBoxesBtn: $("clearBoxesBtn"),
  presetList: $("presetList"),
  leftCtrlHeading: $("leftCtrlHeading"),
  rightCtrlSection: $("rightCtrlSection"),
  leftModelSelect: $("leftModelSelect"),
  leftPromptToggle: $("leftPromptToggle"),
  leftGammaSlider: $("leftGammaSlider"),
  leftGammaVal: $("leftGammaVal"),
  rightModelSelect: $("rightModelSelect"),
  rightPromptToggle: $("rightPromptToggle"),
  rightGammaSlider: $("rightGammaSlider"),
  rightGammaVal: $("rightGammaVal"),
  vectorsToggle: $("vectorsToggle"),
  heatmapToggle: $("heatmapToggle"),
  gtToggle: $("gtToggle"),
  opacitySlider: $("opacitySlider"),
  opacityVal: $("opacityVal"),
  peopleCount: $("peopleCount"),
  drawBoxBtn: $("drawBoxBtn"),
  peopleList: $("peopleList"),
  wbSubtitle: $("wbSubtitle"),
  wbTelemetry: $("wbTelemetry"),
  exportImageBtn: $("exportImageBtn"),
  stageBanner: $("stageBanner"),
  stageBannerText: $("stageBannerText"),
  stageBannerAction: $("stageBannerAction"),
  stageBannerClose: $("stageBannerClose"),
  panesGrid: $("panesGrid"),
  paneLeft: $("paneLeft"),
  paneRight: $("paneRight"),
  paneLeftTitle: $("paneLeftTitle"),
  paneLeftStats: $("paneLeftStats"),
  paneRightTitle: $("paneRightTitle"),
  paneRightStats: $("paneRightStats"),
  canvasLeft: $("canvasLeft"),
  canvasRight: $("canvasRight"),
  wbInspector: $("wbInspector"),

  // Video
  videoUpload: $("videoUpload"),
  loadVideoReplayBtn: $("loadVideoReplayBtn"),
  videoModelSelect: $("videoModelSelect"),
  videoFpsSelect: $("videoFpsSelect"),
  videoGammaInput: $("videoGammaInput"),
  videoFilterBtns: [...document.querySelectorAll("[data-vfilt]")],
  vidRawJitter: $("vidRawJitter"),
  vidUwtfJitter: $("vidUwtfJitter"),
  vidRawFlips: $("vidRawFlips"),
  vidUwtfFlips: $("vidUwtfFlips"),
  videoPeopleList: $("videoPeopleList"),
  videoSubtitle: $("videoSubtitle"),
  videoTelemetry: $("videoTelemetry"),
  exportVideoFrameBtn: $("exportVideoFrameBtn"),
  videoPanesGrid: $("videoPanesGrid"),
  videoPanePrimaryTitle: $("videoPanePrimaryTitle"),
  videoPanePrimaryStats: $("videoPanePrimaryStats"),
  videoPaneSecondary: $("videoPaneSecondary"),
  videoPaneSecondaryStats: $("videoPaneSecondaryStats"),
  clipVideo: $("clipVideo"),
  clipVideoRaw: $("clipVideoRaw"),
  canvasVideo: $("canvasVideo"),
  canvasVideoRaw: $("canvasVideoRaw"),
  videoPlayBtn: $("videoPlayBtn"),
  videoPrevBtn: $("videoPrevBtn"),
  videoNextBtn: $("videoNextBtn"),
  videoScrubber: $("videoScrubber"),
  inoutStrip: $("inoutStrip"),
  videoTimeReadout: $("videoTimeReadout"),

  // Webcam
  webcamToggleBtn: $("webcamToggleBtn"),
  freezeFrameBtn: $("freezeFrameBtn"),
  webcamModelSelect: $("webcamModelSelect"),
  webcamUwtfToggle: $("webcamUwtfToggle"),
  webcamPromptToggle: $("webcamPromptToggle"),
  webcamGammaSlider: $("webcamGammaSlider"),
  webcamGammaVal: $("webcamGammaVal"),
  webcamHint: $("webcamHint"),
  webcamPeopleList: $("webcamPeopleList"),
  webcamTelemetry: $("webcamTelemetry"),
  webcamPaneStats: $("webcamPaneStats"),
  webcamVideo: $("webcamVideo"),
  canvasWebcam: $("canvasWebcam"),

  // Results
  subtabBtns: [...document.querySelectorAll(".subtab-btn")],
  resultsSourceBadge: $("resultsSourceBadge"),
  coreMetricBtns: [...document.querySelectorAll("#coreMetricToggle .seg-btn")],
  secDsBtns: [...document.querySelectorAll("#secondaryDatasetToggle .seg-btn")],
  robustMetricBtns: [...document.querySelectorAll("#robustMetricToggle .seg-btn")],
  pcdMetricBtns: [...document.querySelectorAll("#pcdMetricToggle .seg-btn")],
};

const state = {
  tab: "workbench",
  gpuMode: true,
  models: [],
  samples: [],
  storyPresets: [],
  replays: [],
  activePresetId: null,

  // Workbench
  wbMode: "compare",
  imageBlob: null,
  imageEl: null,
  imageBoxes: [],
  gtGaze: [],
  leftPred: null,
  rightPred: null,
  predictTimer: null,
  predictSeq: 0,
  hoveredPerson: -1,
  pinnedPerson: -1,

  // Video
  videoData: null,
  videoFilter: "uwtf",
  videoRafId: 0,
  videoFrameIdx: 0,

  // Webcam
  webcamStream: null,
  webcamWs: null,
  webcamRunning: false,
  webcamInFlight: false,
  webcamTimer: 0,
  webcamLastPred: null,
  webcamCaptureCanvas: document.createElement("canvas"),
  webcamFpsEma: 0,
  webcamLastRecv: 0,

  // Results
  resultsData: null,
  coreMetric: "auc",
  secDataset: "gooreal",
  robustMetric: "auc",
  pcdMetric: "auc",
};

function modelLabel(id) {
  return state.models.find((m) => m.id === id)?.label || id || "-";
}

function l2Dist(a, b) {
  if (!a || !b) return null;
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function meanL2(pred, gtGaze) {
  if (!pred?.peaks?.length || !gtGaze?.length) return null;
  const vals = [];
  for (let i = 0; i < Math.min(pred.peaks.length, gtGaze.length); i++) {
    const d = l2Dist(pred.peaks[i], gtGaze[i]);
    if (d !== null) vals.push(d);
  }
  return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
}

function showBanner(text, actionLabel = "", actionFn = null) {
  els.stageBannerText.textContent = text;
  if (actionLabel && actionFn) {
    els.stageBannerAction.textContent = actionLabel;
    els.stageBannerAction.hidden = false;
    els.stageBannerAction.onclick = () => {
      hideBanner();
      actionFn();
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

// Create synchronized GazeStage instances
function makeWorkbenchCallbacks() {
  return {
    onBoxesEdited: (boxes, { exitDrawMode = false } = {}) => {
      hideBanner();
      state.imageBoxes = boxes.map((b) => [...b]);
      state.activePresetId = null;
      highlightPreset(null);
      if (exitDrawMode) {
        els.drawBoxBtn.classList.remove("btn-active");
        stageLeft.setDrawMode(false);
        stageRight.setDrawMode(false);
      }
      if (state.gpuMode) {
        scheduleWorkbenchPredict(90);
      } else {
        stageLeft.setPredictions({ boxes: state.imageBoxes });
        stageRight.setPredictions({ boxes: state.imageBoxes });
        showBanner("Offline replay mode: live prediction requires a GPU server (run without --no-gpu).");
      }
    },
    onHoverChange: (idx) => {
      state.hoveredPerson = idx;
      stageLeft.setExternalHover(idx);
      stageRight.setExternalHover(idx);
      updateWbInspector(idx >= 0 ? idx : state.pinnedPerson);
    },
    onSoloChange: (idx) => {
      state.pinnedPerson = idx;
      stageLeft.pinnedSoloIndex = idx;
      stageRight.pinnedSoloIndex = idx;
      stageLeft._cachedHeatmapKey = "";
      stageRight._cachedHeatmapKey = "";
      stageLeft.render();
      stageRight.render();
      renderWorkbenchPeople();
      updateWbInspector(idx);
    },
  };
}

const stageLeft = new GazeStage(els.canvasLeft, makeWorkbenchCallbacks());
const stageRight = new GazeStage(els.canvasRight, makeWorkbenchCallbacks());
const stageVideo = new GazeStage(els.canvasVideo);
const stageVideoRaw = new GazeStage(els.canvasVideoRaw);
const stageWebcam = new GazeStage(els.canvasWebcam);
stageVideo.setEditable(false);
stageVideoRaw.setEditable(false);
stageWebcam.setEditable(false);

function populateSelectWithModels(selectEl, preferredId) {
  selectEl.innerHTML = "";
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
      og.appendChild(opt);
    }
    selectEl.appendChild(og);
  }
  if (preferredId && state.models.some((m) => m.id === preferredId)) {
    selectEl.value = preferredId;
  } else if (state.models.length) {
    selectEl.value = state.models[0].id;
  }
}

function populateSamples() {
  els.sampleSelect.innerHTML = '<option value="">Select sample scene</option>';
  for (const s of state.samples) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.label;
    els.sampleSelect.appendChild(opt);
  }
}

function renderStoryPresets() {
  els.presetList.innerHTML = "";
  for (const sp of state.storyPresets) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "preset-btn";
    btn.dataset.presetId = sp.id;
    btn.innerHTML = `<strong>${sp.label}</strong><span>${sp.subtitle}</span>`;
    btn.addEventListener("click", () => applyStoryPreset(sp));
    els.presetList.appendChild(btn);
  }
}

function highlightPreset(id) {
  for (const btn of els.presetList.querySelectorAll(".preset-btn")) {
    btn.classList.toggle("is-active", btn.dataset.presetId === id);
  }
}

function setWbMode(mode) {
  state.wbMode = mode;
  for (const btn of els.wbModeBtns) {
    const active = btn.dataset.wbMode === mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  const isCompare = mode === "compare";
  els.panesGrid.classList.toggle("is-compare", isCompare);
  els.paneRight.hidden = !isCompare;
  els.rightCtrlSection.hidden = !isCompare;
  els.leftCtrlHeading.textContent = isCompare ? "Left Pane" : "Model & Prompt";
  stageLeft._syncCanvasSize();
  if (isCompare) stageRight._syncCanvasSize();
  if (state.imageBlob && state.imageBoxes.length && state.gpuMode) {
    scheduleWorkbenchPredict(0);
  }
}

function syncDisplayOptions() {
  const opts = {
    showVectors: els.vectorsToggle.checked,
    showHeatmap: els.heatmapToggle.checked,
    showGt: els.gtToggle.checked,
    opacity: Number(els.opacitySlider.value) / 100,
  };
  els.opacityVal.textContent = `${els.opacitySlider.value}%`;
  for (const st of [stageLeft, stageRight, stageVideo, stageVideoRaw, stageWebcam]) {
    st.setOptions(opts);
  }
}

function loadImageBlob(blob) {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      URL.revokeObjectURL(url);
      resolve(img);
    };
    img.onerror = (err) => {
      URL.revokeObjectURL(url);
      reject(err);
    };
    img.src = url;
  });
}

function loadImageUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

function renderWorkbenchPanes() {
  const lp = state.leftPred;
  const rp = state.rightPred;
  const lTitle = `${modelLabel(els.leftModelSelect.value)}${els.leftPromptToggle.checked ? "" : " (No prompt)"}${Number(els.leftGammaSlider.value) !== 0 ? ` · PCD ${Number(els.leftGammaSlider.value).toFixed(2)}` : ""}`;
  const rTitle = `${modelLabel(els.rightModelSelect.value)}${els.rightPromptToggle.checked ? "" : " (No prompt)"}${Number(els.rightGammaSlider.value) !== 0 ? ` · PCD ${Number(els.rightGammaSlider.value).toFixed(2)}` : ""}`;
  els.paneLeftTitle.textContent = lTitle;
  els.paneRightTitle.textContent = rTitle;

  const lL2 = meanL2(lp, state.gtGaze);
  const rL2 = meanL2(rp, state.gtGaze);

  if (lp) {
    const parts = [`${lp.infer_ms.toFixed(1)} ms`];
    if (lL2 !== null) parts.push(`L2 ${lL2.toFixed(3)}`);
    els.paneLeftStats.textContent = parts.join(" · ");
    stageLeft.setPredictions({
      boxes: lp.boxes,
      peaks: lp.peaks,
      inoutScores: lp.inout_scores,
      heatmapsB64: lp.heatmaps_b64,
    });
  } else {
    els.paneLeftStats.textContent = "";
    stageLeft.setPredictions({ boxes: state.imageBoxes });
  }

  if (state.wbMode === "compare" && rp) {
    let html = `${rp.infer_ms.toFixed(1)} ms`;
    if (rL2 !== null) {
      html += ` · L2 ${rL2.toFixed(3)}`;
      if (lL2 !== null) {
        const diff = rL2 - lL2;
        const cls = diff < -0.001 ? "delta-good" : diff > 0.001 ? "delta-bad" : "";
        html += ` <span class="${cls}">(${diff >= 0 ? "+" : ""}${diff.toFixed(3)})</span>`;
      }
    }
    els.paneRightStats.innerHTML = html;
    stageRight.setPredictions({
      boxes: rp.boxes,
      peaks: rp.peaks,
      inoutScores: rp.inout_scores,
      heatmapsB64: rp.heatmaps_b64,
    });
  } else {
    els.paneRightStats.textContent = "";
    stageRight.setPredictions({ boxes: state.imageBoxes });
  }

  stageLeft.setGroundTruth(state.gtGaze);
  stageRight.setGroundTruth(state.gtGaze);
  renderWorkbenchPeople();
  updateWbInspector(state.hoveredPerson >= 0 ? state.hoveredPerson : state.pinnedPerson);
}

function updateWbInspector(idx) {
  const lp = state.leftPred;
  const rp = state.rightPred;
  if (!lp || !lp.boxes?.length) {
    els.wbInspector.textContent = "Draw a head box or pick a Story Preset to inspect gaze coordinates, heatmap entropy, and L2 deltas.";
    return;
  }
  const i = idx >= 0 && idx < lp.boxes.length ? idx : 0;
  const lPeak = lp.peaks?.[i];
  const lEnt = lp.entropies?.[i];
  const lIo = lp.inout_scores?.[i];
  const gt = state.gtGaze?.[i];
  const lErr = l2Dist(lPeak, gt);

  let text = `P${i + 1} | Left: (${lPeak ? `${lPeak[0].toFixed(2)}, ${lPeak[1].toFixed(2)}` : "-"})`;
  if (lEnt !== undefined) text += ` H=${lEnt.toFixed(3)}`;
  if (lIo !== undefined && lIo !== null) text += ` In=${lIo.toFixed(2)}`;
  if (lErr !== null) text += ` L2=${lErr.toFixed(3)}`;

  if (state.wbMode === "compare" && rp?.peaks?.[i]) {
    const rPeak = rp.peaks[i];
    const rEnt = rp.entropies?.[i];
    const rIo = rp.inout_scores?.[i];
    const rErr = l2Dist(rPeak, gt);
    text += `  ||  Right: (${rPeak[0].toFixed(2)}, ${rPeak[1].toFixed(2)})`;
    if (rEnt !== undefined) text += ` H=${rEnt.toFixed(3)}`;
    if (rIo !== undefined && rIo !== null) text += ` In=${rIo.toFixed(2)}`;
    if (rErr !== null) {
      const diff = rErr - lErr;
      text += ` L2=${rErr.toFixed(3)} (${diff >= 0 ? "+" : ""}${diff.toFixed(3)})`;
    }
  }
  els.wbInspector.textContent = text;
}

function renderWorkbenchPeople() {
  els.peopleList.innerHTML = "";
  const boxes = state.imageBoxes;
  els.peopleCount.textContent = String(boxes.length);
  const lp = state.leftPred;
  const rp = state.rightPred;

  for (let i = 0; i < boxes.length; i++) {
    const li = document.createElement("li");
    li.className = "person-row";
    if (state.pinnedPerson === i) li.classList.add("is-pinned");

    const sw = document.createElement("span");
    sw.className = "person-swatch";
    sw.style.background = trackColor(i);

    const main = document.createElement("div");
    main.className = "person-main";
    const top = document.createElement("div");
    top.className = "person-top";
    top.innerHTML = `<strong>P${i + 1}</strong>`;

    const io = lp?.inout_scores?.[i];
    if (io !== undefined && io !== null) {
      const badge = document.createElement("span");
      badge.className = `io-badge mono ${io >= 0.5 ? "io-in" : "io-out"}`;
      badge.textContent = `${io >= 0.5 ? "In" : "Out"} ${io.toFixed(2)}`;
      top.appendChild(badge);
    }

    const sub = document.createElement("span");
    sub.className = "person-sub mono";
    const gt = state.gtGaze?.[i];
    const lErr = l2Dist(lp?.peaks?.[i], gt);
    const rErr = state.wbMode === "compare" ? l2Dist(rp?.peaks?.[i], gt) : null;
    if (lErr !== null && rErr !== null) {
      sub.textContent = `L2 ${lErr.toFixed(3)} vs ${rErr.toFixed(3)}`;
    } else if (lErr !== null) {
      sub.textContent = `L2 ${lErr.toFixed(3)}`;
    } else if (lp?.peaks?.[i]) {
      sub.textContent = `(${lp.peaks[i][0].toFixed(2)}, ${lp.peaks[i][1].toFixed(2)})`;
    }

    main.append(top, sub);
    li.append(sw, main);

    if (state.gpuMode) {
      const del = document.createElement("button");
      del.type = "button";
      del.className = "row-del";
      del.innerHTML = "&times;";
      del.title = "Remove box";
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        state.imageBoxes.splice(i, 1);
        state.gtGaze.splice(i, 1);
        scheduleWorkbenchPredict(0);
      });
      li.appendChild(del);
    }

    li.addEventListener("mouseenter", () => {
      state.hoveredPerson = i;
      stageLeft.setExternalHover(i);
      stageRight.setExternalHover(i);
      updateWbInspector(i);
    });
    li.addEventListener("mouseleave", () => {
      state.hoveredPerson = -1;
      stageLeft.setExternalHover(-1);
      stageRight.setExternalHover(-1);
      updateWbInspector(state.pinnedPerson);
    });
    li.addEventListener("click", () => {
      const next = state.pinnedPerson === i ? -1 : i;
      state.pinnedPerson = next;
      stageLeft.pinnedSoloIndex = next;
      stageRight.pinnedSoloIndex = next;
      stageLeft._cachedHeatmapKey = "";
      stageRight._cachedHeatmapKey = "";
      stageLeft.render();
      stageRight.render();
      renderWorkbenchPeople();
      updateWbInspector(next);
    });
    els.peopleList.appendChild(li);
  }
}

function scheduleWorkbenchPredict(delayMs = 0) {
  clearTimeout(state.predictTimer);
  state.predictTimer = setTimeout(() => runWorkbenchPredict(), delayMs);
}

async function runWorkbenchPredict() {
  if (!state.imageBlob || !state.gpuMode) return;
  const seq = ++state.predictSeq;
  if (!state.imageBoxes.length) {
    state.leftPred = null;
    state.rightPred = null;
    els.wbTelemetry.textContent = "0 boxes";
    renderWorkbenchPanes();
    return;
  }
  els.wbTelemetry.textContent = "Running...";

  const fd = new FormData();
  fd.append("image", state.imageBlob, "frame.jpg");
  fd.append("boxes", JSON.stringify(state.imageBoxes));

  try {
    if (state.wbMode === "compare") {
      fd.append("left_model_id", els.leftModelSelect.value);
      fd.append("left_disable_prompt", String(!els.leftPromptToggle.checked));
      fd.append("left_pcd_gamma", els.leftGammaSlider.value);
      fd.append("right_model_id", els.rightModelSelect.value);
      fd.append("right_disable_prompt", String(!els.rightPromptToggle.checked));
      fd.append("right_pcd_gamma", els.rightGammaSlider.value);
      const resp = await fetch("/api/compare", { method: "POST", body: fd });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || `HTTP ${resp.status}`);
      const data = await resp.json();
      if (seq !== state.predictSeq) return;
      state.leftPred = data.left;
      state.rightPred = data.right;
      els.wbTelemetry.textContent = `L ${data.left.infer_ms.toFixed(1)} ms · R ${data.right.infer_ms.toFixed(1)} ms`;
    } else {
      fd.append("model_id", els.leftModelSelect.value);
      fd.append("disable_head_prompt", String(!els.leftPromptToggle.checked));
      fd.append("pcd_gamma", els.leftGammaSlider.value);
      const resp = await fetch("/api/predict", { method: "POST", body: fd });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || `HTTP ${resp.status}`);
      const data = await resp.json();
      if (seq !== state.predictSeq) return;
      state.leftPred = data;
      state.rightPred = null;
      els.wbTelemetry.textContent = `infer ${data.infer_ms.toFixed(1)} ms`;
    }
    renderWorkbenchPanes();
  } catch (err) {
    showBanner(`Inference failed: ${err.message}`);
    els.wbTelemetry.textContent = "Error";
  }
}

async function detectAndPredictBlob(blob, presetBoxes = null, gtGaze = [], subtitle = "") {
  hideBanner();
  state.imageBlob = blob;
  state.gtGaze = (gtGaze || []).map((g) => [...g]);
  if (subtitle) els.wbSubtitle.textContent = subtitle;
  const img = await loadImageBlob(blob);
  state.imageEl = img;
  stageLeft.setMedia(img);
  stageRight.setMedia(img);

  if (presetBoxes && presetBoxes.length) {
    state.imageBoxes = presetBoxes.map((b) => [...b]);
    await runWorkbenchPredict();
    return;
  }

  els.wbTelemetry.textContent = "Detecting faces...";
  const fd = new FormData();
  fd.append("image", blob, "frame.jpg");
  const resp = await fetch("/api/detect", { method: "POST", body: fd });
  if (!resp.ok) {
    showBanner(`Face detection failed (HTTP ${resp.status})`);
    return;
  }
  const det = await resp.json();
  state.imageBoxes = det.boxes || [];
  if (!state.imageBoxes.length) {
    state.leftPred = null;
    state.rightPred = null;
    renderWorkbenchPanes();
    showBanner("No faces detected automatically. Drag on the image to draw a head box manually.", "+ Draw box", () => {
      stageLeft.setDrawMode(true);
      stageRight.setDrawMode(true);
      els.drawBoxBtn.classList.add("btn-active");
    });
    return;
  }
  await runWorkbenchPredict();
}

async function applyStoryPreset(sp) {
  hideBanner();
  state.activePresetId = sp.id;
  highlightPreset(sp.id);
  els.wbSubtitle.textContent = `${sp.label}: ${sp.subtitle}`;
  setWbMode(sp.mode || "compare");

  if (state.models.some((m) => m.id === sp.left.model_id)) els.leftModelSelect.value = sp.left.model_id;
  els.leftPromptToggle.checked = !sp.left.disable_head_prompt;
  els.leftGammaSlider.value = String(sp.left.pcd_gamma ?? 0);
  els.leftGammaVal.textContent = Number(els.leftGammaSlider.value).toFixed(2);

  if (state.models.some((m) => m.id === sp.right.model_id)) els.rightModelSelect.value = sp.right.model_id;
  els.rightPromptToggle.checked = !sp.right.disable_head_prompt;
  els.rightGammaSlider.value = String(sp.right.pcd_gamma ?? 0);
  els.rightGammaVal.textContent = Number(els.rightGammaSlider.value).toFixed(2);

  els.sampleSelect.value = sp.sample_id || "";

  // In offline mode (or if replay is preferred when no GPU), load pre-recorded replay directly.
  if (!state.gpuMode) {
    try {
      const resp = await fetch(`/api/replays/${sp.id}`);
      if (!resp.ok) throw new Error(`Replay ${sp.id} not found`);
      const rep = await resp.json();
      const img = await loadImageUrl(rep.image_url);
      state.imageEl = img;
      state.imageBlob = null;
      state.imageBoxes = rep.boxes || [];
      state.gtGaze = rep.gt_gaze || [];
      state.leftPred = rep.left;
      state.rightPred = rep.right;
      stageLeft.setMedia(img);
      stageRight.setMedia(img);
      els.wbTelemetry.textContent = `Replay · L ${rep.left.infer_ms.toFixed(1)} ms · R ${rep.right.infer_ms.toFixed(1)} ms`;
      renderWorkbenchPanes();
      return;
    } catch (err) {
      showBanner(`Offline replay unavailable: ${err.message}`);
      return;
    }
  }

  // Live GPU mode: load sample image and run live Compare!
  const sample = state.samples.find((s) => s.id === sp.sample_id);
  if (!sample) {
    showBanner(`Sample ${sp.sample_id} not found locally.`);
    return;
  }
  const resp = await fetch(sample.url);
  if (!resp.ok) return;
  const blob = await resp.blob();
  const boxes = sp.use_gt_boxes && sample.gt_boxes?.length ? sample.gt_boxes : null;
  await detectAndPredictBlob(blob, boxes, sample.gt_gaze || [], `${sp.label}: ${sp.subtitle}`);
}

/* ==========================================================================
 * Video mode (Raw vs Window UWTF + Compare)
 * ========================================================================== */
function setVideoFilterMode(mode) {
  state.videoFilter = mode;
  for (const btn of els.videoFilterBtns) {
    const active = btn.dataset.vfilt === mode;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-pressed", String(active));
  }
  const isCmp = mode === "compare";
  els.videoPanesGrid.classList.toggle("is-compare", isCmp);
  els.videoPaneSecondary.hidden = !isCmp;
  els.videoPanePrimaryTitle.textContent = mode === "raw" ? "Raw Frame-by-Frame" : "Window UWTF";
  stageVideo._syncCanvasSize();
  if (isCmp) stageVideoRaw._syncCanvasSize();
  renderVideoFrameAtIndex(state.videoFrameIdx);
}

function drawInoutStrip(frames) {
  const c = els.inoutStrip;
  const ctx = c.getContext("2d");
  const w = Math.max(1, c.clientWidth || 400);
  c.width = w;
  c.height = 6;
  ctx.clearRect(0, 0, w, 6);
  if (!frames?.length) return;
  const step = w / frames.length;
  for (let i = 0; i < frames.length; i++) {
    const scores = frames[i].inout_scores;
    if (!scores || !scores.length) {
      ctx.fillStyle = "#CBD5E1";
    } else {
      const avg = scores.reduce((a, b) => a + b, 0) / scores.length;
      ctx.fillStyle = avg >= 0.5 ? "#047857" : "#BE123C";
    }
    ctx.fillRect(i * step, 0, Math.ceil(step), 6);
  }
}

function renderVideoFrameAtIndex(idx) {
  const vd = state.videoData;
  if (!vd || !vd.frames?.length) return;
  const clamped = Math.max(0, Math.min(idx, vd.frames.length - 1));
  state.videoFrameIdx = clamped;
  const rawFr = vd.frames[clamped];
  const uwtfFr = vd.uwtf_frames?.[clamped] || rawFr;
  const primaryFr = state.videoFilter === "raw" ? rawFr : uwtfFr;

  stageVideo.setPredictions({
    boxes: primaryFr.boxes,
    trackIds: primaryFr.track_ids,
    peaks: primaryFr.peaks,
    inoutScores: primaryFr.inout_scores,
    heatmapsB64: primaryFr.heatmaps_b64,
  });
  els.videoPanePrimaryStats.textContent = `f${clamped + 1}/${vd.frames.length} · t=${primaryFr.t.toFixed(2)}s`;

  if (state.videoFilter === "compare") {
    stageVideoRaw.setPredictions({
      boxes: rawFr.boxes,
      trackIds: rawFr.track_ids,
      peaks: rawFr.peaks,
      inoutScores: rawFr.inout_scores,
      heatmapsB64: rawFr.heatmaps_b64,
    });
    els.videoPaneSecondaryStats.textContent = `f${clamped + 1}/${vd.frames.length} · t=${rawFr.t.toFixed(2)}s`;
  }

  els.videoTimeReadout.textContent = `${primaryFr.t.toFixed(2)}s`;
  els.videoPeopleList.innerHTML = "";
  for (let i = 0; i < primaryFr.boxes.length; i++) {
    const tid = primaryFr.track_ids?.[i] ?? i;
    const io = primaryFr.inout_scores?.[i];
    const pk = primaryFr.peaks?.[i];
    const li = document.createElement("li");
    li.className = "person-row";
    li.innerHTML =
      `<span class="person-swatch" style="background:${trackColor(tid)}"></span>` +
      `<div class="person-main"><div class="person-top"><strong>P${tid + 1}</strong>` +
      (io != null ? `<span class="io-badge mono ${io >= 0.5 ? "io-in" : "io-out"}">${io >= 0.5 ? "In" : "Out"} ${io.toFixed(2)}</span>` : "") +
      `</div><span class="person-sub mono">${pk ? `(${pk[0].toFixed(2)}, ${pk[1].toFixed(2)})` : "-"}</span></div>`;
    els.videoPeopleList.appendChild(li);
  }
}

function nearestVideoFrame(t) {
  const frames = state.videoData?.frames;
  if (!frames?.length) return 0;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= t) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

function tickVideoLoop() {
  if (!state.videoData || els.clipVideo.paused) return;
  const t = els.clipVideo.currentTime;
  if (state.videoFilter === "compare" && Math.abs(els.clipVideoRaw.currentTime - t) > 0.08) {
    els.clipVideoRaw.currentTime = t;
  }
  const dur = els.clipVideo.duration || state.videoData.duration_sec || 1;
  els.videoScrubber.value = String(Math.round((t / dur) * 1000));
  renderVideoFrameAtIndex(nearestVideoFrame(t));
  state.videoRafId = requestAnimationFrame(tickVideoLoop);
}

function loadVideoPayload(data) {
  state.videoData = data;
  els.clipVideo.src = data.video_url;
  els.clipVideoRaw.src = data.video_url;
  els.clipVideo.onloadedmetadata = () => {
    stageVideo.setMedia(els.clipVideo, { drawOnCanvas: false, width: data.width, height: data.height });
    stageVideoRaw.setMedia(els.clipVideoRaw, { drawOnCanvas: false, width: data.width, height: data.height });
    renderVideoFrameAtIndex(0);
  };
  els.vidRawJitter.textContent = data.raw_metrics?.gaze_jitter != null ? data.raw_metrics.gaze_jitter.toFixed(4) : "-";
  els.vidUwtfJitter.textContent = data.uwtf_metrics?.gaze_jitter != null ? data.uwtf_metrics.gaze_jitter.toFixed(4) : "-";
  els.vidRawFlips.textContent = data.raw_metrics?.inout_flip_rate != null ? `${(data.raw_metrics.inout_flip_rate * 100).toFixed(1)}%` : "-";
  els.vidUwtfFlips.textContent = data.uwtf_metrics?.inout_flip_rate != null ? `${(data.uwtf_metrics.inout_flip_rate * 100).toFixed(1)}%` : "-";
  els.videoTelemetry.textContent = `${data.frames.length} frames · ${data.duration_sec}s · ${data.model_id}`;
  els.videoSubtitle.textContent = data.subtitle || `Loaded clip (${data.sample_fps} FPS, ${data.frames.length} sampled frames).`;
  drawInoutStrip(data.uwtf_frames || data.frames);
  els.videoPlayBtn.disabled = false;
  els.videoPrevBtn.disabled = false;
  els.videoNextBtn.disabled = false;
  els.videoScrubber.disabled = false;
  els.exportVideoFrameBtn.disabled = false;
}

/* ==========================================================================
 * Webcam mode (Live WebSocket + Online Causal UWTF + Freeze)
 * ========================================================================== */
function stopWebcam() {
  state.webcamRunning = false;
  clearTimeout(state.webcamTimer);
  if (state.webcamWs) {
    state.webcamWs.close();
    state.webcamWs = null;
  }
  if (state.webcamStream) {
    state.webcamStream.getTracks().forEach((t) => t.stop());
    state.webcamStream = null;
  }
  els.webcamToggleBtn.textContent = "Start camera";
  els.freezeFrameBtn.disabled = true;
  els.webcamTelemetry.textContent = "Camera stopped";
}

async function startWebcam() {
  if (!state.gpuMode) {
    els.webcamTelemetry.textContent = "Disabled in --no-gpu mode";
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 960 } }, audio: false });
    state.webcamStream = stream;
    els.webcamVideo.srcObject = stream;
    await els.webcamVideo.play();
    stageWebcam.setMedia(els.webcamVideo, { drawOnCanvas: true });

    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}/ws/webcam`);
    state.webcamWs = ws;
    state.webcamRunning = true;
    state.webcamInFlight = 0;
    state.webcamFpsEma = 0;
    state.webcamLastRecv = 0;
    els.webcamToggleBtn.textContent = "Stop camera";
    els.freezeFrameBtn.disabled = false;

    const MAX_IN_FLIGHT = 3;
    const SEND_INTERVAL_MS = 45;

    const sendFrame = () => {
      if (!state.webcamRunning || ws.readyState !== WebSocket.OPEN) return;
      if (state.webcamInFlight >= MAX_IN_FLIGHT) return;
      const vw = els.webcamVideo.videoWidth;
      const vh = els.webcamVideo.videoHeight;
      if (!vw || !vh) {
        state.webcamTimer = setTimeout(sendFrame, 60);
        return;
      }
      const scale = Math.min(1, 448 / vw);
      const cw = Math.round(vw * scale);
      const ch = Math.round(vh * scale);
      state.webcamCaptureCanvas.width = cw;
      state.webcamCaptureCanvas.height = ch;
      state.webcamCaptureCanvas.getContext("2d").drawImage(els.webcamVideo, 0, 0, cw, ch);
      const dataUrl = state.webcamCaptureCanvas.toDataURL("image/jpeg", 0.62);
      state.webcamInFlight += 1;
      ws.send(
        JSON.stringify({
          image_b64: dataUrl,
          model_id: els.webcamModelSelect.value,
          disable_head_prompt: !els.webcamPromptToggle.checked,
          pcd_gamma: Number(els.webcamGammaSlider.value),
          causal_uwtf: els.webcamUwtfToggle.checked,
        })
      );
      if (state.webcamRunning && state.webcamInFlight < MAX_IN_FLIGHT) {
        clearTimeout(state.webcamTimer);
        state.webcamTimer = setTimeout(sendFrame, SEND_INTERVAL_MS);
      }
    };

    ws.onopen = () => sendFrame();
    ws.onmessage = (ev) => {
      state.webcamInFlight = Math.max(0, state.webcamInFlight - 1);
      const data = JSON.parse(ev.data);
      if (data.error) {
        els.webcamTelemetry.textContent = data.error;
        return;
      }
      state.webcamLastPred = data;
      const now = performance.now();
      if (state.webcamLastRecv > 0) {
        const fps = 1000 / Math.max(1, now - state.webcamLastRecv);
        state.webcamFpsEma = state.webcamFpsEma ? 0.75 * state.webcamFpsEma + 0.25 * fps : fps;
      }
      state.webcamLastRecv = now;
      stageWebcam.setPredictions({
        boxes: data.boxes,
        trackIds: data.track_ids,
        peaks: data.peaks,
        inoutScores: data.inout_scores,
        heatmapsB64: data.heatmaps_b64,
      });
      els.webcamTelemetry.textContent = `${state.webcamFpsEma.toFixed(1)} FPS · det ${data.detect_ms.toFixed(0)} ms · infer ${data.infer_ms.toFixed(1)} ms`;
      els.webcamPaneStats.textContent = `${data.boxes.length} people${els.webcamUwtfToggle.checked ? " · Causal UWTF" : ""}`;
      if (state.webcamRunning) sendFrame();
    };
    ws.onclose = () => {
      if (state.webcamRunning) stopWebcam();
    };
  } catch (err) {
    els.webcamTelemetry.textContent = `Camera error: ${err.message}`;
  }
}

/* ==========================================================================
 * Results tab (5 pure-SVG sub-tabs)
 * ========================================================================== */
async function ensureResultsLoaded() {
  if (state.resultsData) {
    renderAllResults();
    return;
  }
  try {
    const resp = await fetch("/api/results");
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.resultsData = await resp.json();
    els.resultsSourceBadge.textContent =
      state.resultsData.source === "live_runs" ? "Source: live runs/" : "Source: offline snapshot";
    renderAllResults();
  } catch (err) {
    els.resultsSourceBadge.textContent = `Failed to load results (${err.message})`;
  }
}

function renderAllResults() {
  if (!state.resultsData) return;
  renderCoreBackbones(state.resultsData, state.coreMetric);
  renderSecondaryTransfer(state.resultsData, state.secDataset);
  renderRobustness(state.resultsData, state.robustMetric);
  renderDiagnosticsFurtherWork(state.resultsData, state.pcdMetric);
  renderEfficiency(state.resultsData);
}

/* ==========================================================================
 * Navigation & Event Bindings
 * ========================================================================== */
function switchTab(tab) {
  if (state.tab === "webcam" && tab !== "webcam" && state.webcamRunning) stopWebcam();
  if (state.tab === "video" && tab !== "video" && !els.clipVideo.paused) {
    els.clipVideo.pause();
    els.clipVideoRaw.pause();
    els.videoPlayBtn.textContent = "Play";
  }
  state.tab = tab;
  for (const btn of els.navTabs) {
    const active = btn.dataset.tab === tab;
    btn.classList.toggle("is-active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  for (const [key, sec] of Object.entries(els.views)) {
    sec.classList.toggle("is-active", key === tab);
  }
  if (tab === "workbench") {
    stageLeft._syncCanvasSize();
    if (state.wbMode === "compare") stageRight._syncCanvasSize();
  } else if (tab === "video") {
    stageVideo._syncCanvasSize();
    if (state.videoFilter === "compare") stageVideoRaw._syncCanvasSize();
  } else if (tab === "webcam") {
    stageWebcam._syncCanvasSize();
  } else if (tab === "results") {
    ensureResultsLoaded();
  }
}

function bindEvents() {
  els.navTabs.forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
  els.wbModeBtns.forEach((btn) => btn.addEventListener("click", () => setWbMode(btn.dataset.wbMode)));
  els.stageBannerClose.addEventListener("click", hideBanner);

  els.sampleSelect.addEventListener("change", async () => {
    const sid = els.sampleSelect.value;
    if (!sid) return;
    if (!state.gpuMode) {
      const matchingPreset = state.storyPresets.find((p) => p.sample_id === sid);
      if (matchingPreset) {
        await applyStoryPreset(matchingPreset);
      } else {
        showBanner("Offline replay mode supports the Story Presets on the left.");
      }
      return;
    }
    state.activePresetId = null;
    highlightPreset(null);
    const sample = state.samples.find((s) => s.id === sid);
    if (!sample) return;
    const resp = await fetch(sample.url);
    if (!resp.ok) return;
    const blob = await resp.blob();
    const useGt = sample.dataset === "GOO-Real" && sample.gt_boxes?.length;
    await detectAndPredictBlob(blob, useGt ? sample.gt_boxes : null, sample.gt_gaze || [], sample.label);
  });

  els.imageUpload.addEventListener("change", async () => {
    const file = els.imageUpload.files?.[0];
    els.imageUpload.value = "";
    if (!file) return;
    if (!state.gpuMode) {
      showBanner("Live upload is disabled in --no-gpu offline replay mode.");
      return;
    }
    state.activePresetId = null;
    highlightPreset(null);
    els.sampleSelect.value = "";
    await detectAndPredictBlob(file, null, [], file.name);
  });

  els.detectBtn.addEventListener("click", async () => {
    if (state.imageBlob && state.gpuMode) {
      await detectAndPredictBlob(state.imageBlob, null, state.gtGaze, els.wbSubtitle.textContent);
    }
  });

  els.clearBoxesBtn.addEventListener("click", () => {
    state.imageBoxes = [];
    state.leftPred = null;
    state.rightPred = null;
    renderWorkbenchPanes();
  });

  els.drawBoxBtn.addEventListener("click", () => {
    const next = !stageLeft.drawMode;
    stageLeft.setDrawMode(next);
    stageRight.setDrawMode(next);
    els.drawBoxBtn.classList.toggle("btn-active", next);
  });

  [els.leftModelSelect, els.rightModelSelect, els.leftPromptToggle, els.rightPromptToggle].forEach((el) => {
    el.addEventListener("change", () => {
      if (state.gpuMode && state.imageBlob) scheduleWorkbenchPredict(0);
    });
  });

  els.leftGammaSlider.addEventListener("input", () => {
    els.leftGammaVal.textContent = Number(els.leftGammaSlider.value).toFixed(2);
    if (state.gpuMode && state.imageBlob) scheduleWorkbenchPredict(120);
  });

  els.rightGammaSlider.addEventListener("input", () => {
    els.rightGammaVal.textContent = Number(els.rightGammaSlider.value).toFixed(2);
    if (state.gpuMode && state.imageBlob) scheduleWorkbenchPredict(120);
  });

  [els.vectorsToggle, els.heatmapToggle, els.gtToggle, els.opacitySlider].forEach((el) => {
    el.addEventListener("input", syncDisplayOptions);
    el.addEventListener("change", syncDisplayOptions);
  });

  els.exportImageBtn.addEventListener("click", () => {
    const url = stageLeft.exportPng();
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = "gazelle_workbench.png";
    a.click();
  });

  // Video bindings
  els.videoFilterBtns.forEach((btn) =>
    btn.addEventListener("click", () => setVideoFilterMode(btn.dataset.vfilt))
  );

  els.loadVideoReplayBtn.addEventListener("click", async () => {
    try {
      const resp = await fetch("/api/replays/video_childplay_uwtf");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      loadVideoPayload(await resp.json());
    } catch (err) {
      els.videoTelemetry.textContent = `Replay load failed: ${err.message}`;
    }
  });

  els.videoUpload.addEventListener("change", async () => {
    const file = els.videoUpload.files?.[0];
    els.videoUpload.value = "";
    if (!file) return;
    if (!state.gpuMode) {
      els.videoTelemetry.textContent = "Disabled in --no-gpu mode";
      return;
    }
    els.videoTelemetry.textContent = "Processing clip...";
    const fd = new FormData();
    fd.append("video", file);
    fd.append("model_id", els.videoModelSelect.value);
    fd.append("sample_fps", els.videoFpsSelect.value);
    fd.append("pcd_gamma", els.videoGammaInput.value);
    try {
      const resp = await fetch("/api/video/process", { method: "POST", body: fd });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || `HTTP ${resp.status}`);
      loadVideoPayload(await resp.json());
    } catch (err) {
      els.videoTelemetry.textContent = `Error: ${err.message}`;
    }
  });

  els.videoPlayBtn.addEventListener("click", () => {
    if (!state.videoData) return;
    if (els.clipVideo.paused) {
      els.clipVideo.play();
      if (state.videoFilter === "compare") {
        els.clipVideoRaw.currentTime = els.clipVideo.currentTime;
        els.clipVideoRaw.play();
      }
      els.videoPlayBtn.textContent = "Pause";
      tickVideoLoop();
    } else {
      els.clipVideo.pause();
      els.clipVideoRaw.pause();
      cancelAnimationFrame(state.videoRafId);
      els.videoPlayBtn.textContent = "Play";
    }
  });

  els.clipVideo.addEventListener("ended", () => {
    els.clipVideoRaw.pause();
    els.videoPlayBtn.textContent = "Play";
  });

  const seekToFrame = (idx) => {
    if (!state.videoData?.frames?.length) return;
    const clamped = Math.max(0, Math.min(idx, state.videoData.frames.length - 1));
    const t = state.videoData.frames[clamped].t;
    els.clipVideo.currentTime = t;
    els.clipVideoRaw.currentTime = t;
    const dur = els.clipVideo.duration || state.videoData.duration_sec || 1;
    els.videoScrubber.value = String(Math.round((t / dur) * 1000));
    renderVideoFrameAtIndex(clamped);
  };

  els.videoPrevBtn.addEventListener("click", () => seekToFrame(state.videoFrameIdx - 1));
  els.videoNextBtn.addEventListener("click", () => seekToFrame(state.videoFrameIdx + 1));
  els.videoScrubber.addEventListener("input", () => {
    if (!state.videoData) return;
    const dur = els.clipVideo.duration || state.videoData.duration_sec || 1;
    const t = (Number(els.videoScrubber.value) / 1000) * dur;
    els.clipVideo.currentTime = t;
    els.clipVideoRaw.currentTime = t;
    renderVideoFrameAtIndex(nearestVideoFrame(t));
  });

  els.exportVideoFrameBtn.addEventListener("click", () => {
    const url = stageVideo.exportPng(els.clipVideo);
    if (!url) return;
    const a = document.createElement("a");
    a.href = url;
    a.download = `gazelle_video_f${state.videoFrameIdx + 1}.png`;
    a.click();
  });

  // Webcam bindings
  els.webcamToggleBtn.addEventListener("click", () => {
    if (state.webcamRunning) stopWebcam();
    else startWebcam();
  });
  els.webcamGammaSlider.addEventListener("input", () => {
    els.webcamGammaVal.textContent = Number(els.webcamGammaSlider.value).toFixed(2);
  });
  els.freezeFrameBtn.addEventListener("click", async () => {
    if (!els.webcamVideo.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = els.webcamVideo.videoWidth;
    c.height = els.webcamVideo.videoHeight;
    c.getContext("2d").drawImage(els.webcamVideo, 0, 0);
    const boxes = state.webcamLastPred?.boxes || [];
    stopWebcam();
    c.toBlob(async (blob) => {
      if (!blob) return;
      switchTab("workbench");
      await detectAndPredictBlob(blob, boxes.length ? boxes : null, [], "Frozen webcam frame");
    }, "image/jpeg", 0.92);
  });

  // Results sub-tabs & metric toggles
  els.subtabBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      const target = btn.dataset.subtab;
      els.subtabBtns.forEach((b) => {
        const active = b.dataset.subtab === target;
        b.classList.toggle("is-active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".subtab-panel").forEach((p) => {
        p.classList.toggle("is-active", p.id === `subtab-${target}`);
      });
    })
  );

  els.coreMetricBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      state.coreMetric = btn.dataset.metric;
      els.coreMetricBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      renderCoreBackbones(state.resultsData, state.coreMetric);
    })
  );

  els.secDsBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      state.secDataset = btn.dataset.ds;
      els.secDsBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      renderSecondaryTransfer(state.resultsData, state.secDataset);
    })
  );

  els.robustMetricBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      state.robustMetric = btn.dataset.metric;
      els.robustMetricBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      renderRobustness(state.resultsData, state.robustMetric);
    })
  );

  els.pcdMetricBtns.forEach((btn) =>
    btn.addEventListener("click", () => {
      state.pcdMetric = btn.dataset.metric;
      els.pcdMetricBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
      renderDiagnosticsFurtherWork(state.resultsData, state.pcdMetric);
    })
  );
}

async function init() {
  bindEvents();
  syncDisplayOptions();
  try {
    const resp = await fetch("/api/models");
    const data = await resp.json();
    state.gpuMode = Boolean(data.gpu_mode);
    state.models = data.models || [];
    state.samples = data.samples || [];
    state.storyPresets = data.story_presets || [];
    state.replays = data.replays || [];

    els.devicePillText.textContent = data.device || "Unknown";
    els.devicePill.classList.add(state.gpuMode ? "is-live" : "is-offline");

    const defaultId = data.active_model_id || state.models[0]?.id;
    populateSelectWithModels(els.leftModelSelect, defaultId);
    populateSelectWithModels(els.rightModelSelect, "clip_vitb16");
    populateSelectWithModels(els.videoModelSelect, defaultId);
    populateSelectWithModels(els.webcamModelSelect, defaultId);
    populateSamples();
    renderStoryPresets();

    if (state.replays.some((r) => r.id === "video_childplay_uwtf")) {
      els.loadVideoReplayBtn.hidden = false;
    }

    if (!state.gpuMode) {
      els.detectBtn.disabled = true;
      els.clearBoxesBtn.disabled = true;
      els.drawBoxBtn.disabled = true;
      els.webcamToggleBtn.disabled = true;
      stageLeft.setEditable(false);
      stageRight.setEditable(false);
    }

    // Boot directly into the flagship Compare story preset!
    if (state.storyPresets.length) {
      await applyStoryPreset(state.storyPresets[0]);
    }
  } catch (err) {
    showBanner(`Failed to initialize Studio: ${err.message}`);
  }
}

init();
