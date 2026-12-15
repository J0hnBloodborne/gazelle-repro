// Interactive optical stage: reticles, tapered gaze rays, heatmaps, and head-box editing.

import { buildHeatmapCanvas, trackColor } from "./colormap.js";

const HANDLE_RADIUS = 7;
const MIN_BOX_PX = 12;

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class GazeStage {
  constructor(canvas, callbacks = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.callbacks = callbacks;

    this.media = null; // HTMLImageElement or HTMLVideoElement (drawn directly on canvas)
    this.mediaDims = null; // { width, height } used when external <video> sits behind canvas
    this.drawMediaOnCanvas = true;

    this.boxes = []; // [[x0, y0, x1, y1], ...]
    this.trackIds = []; // [0, 1, ...]
    this.peaks = []; // [[gx, gy], ...]
    this.inoutScores = null; // [0.95, ...] or null
    this.heatmapsB64 = []; // [base64, ...]
    this.gtGaze = []; // [[gx, gy], ...] optional ground-truth gaze targets

    this.options = {
      showHeatmap: true,
      showVectors: true,
      showGt: true,
      opacity: 0.65,
    };

    this.editable = true;
    this.drawMode = false;
    this.selectedIndex = -1;
    this.hoveredIndex = -1;
    this.pinnedSoloIndex = -1;

    this._drag = null; // { kind: "draw" | "move" | "resize", ... }
    this._previewBox = null;
    this._cachedHeatmapKey = "";
    this._cachedHeatmapCanvas = null;

    this._resizeObserver = new ResizeObserver(() => this._syncCanvasSize());
    this._resizeObserver.observe(this.canvas);
    this._syncCanvasSize();
    this._bindPointerEvents();
  }

  _syncCanvasSize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.render();
  }

  setMedia(media, { drawOnCanvas = true, width = 0, height = 0 } = {}) {
    this.media = media;
    this.drawMediaOnCanvas = drawOnCanvas;
    if (width > 0 && height > 0) {
      this.mediaDims = { width, height };
    } else if (media) {
      const mw = media.naturalWidth || media.videoWidth || media.width || 0;
      const mh = media.naturalHeight || media.videoHeight || media.height || 0;
      this.mediaDims = mw > 0 && mh > 0 ? { width: mw, height: mh } : null;
    } else {
      this.mediaDims = null;
    }
    this.render();
  }

  setPredictions({ boxes = [], trackIds = null, peaks = [], inoutScores = null, heatmapsB64 = [] }) {
    this.boxes = boxes.map((b) => [...b]);
    this.trackIds = trackIds && trackIds.length === boxes.length
      ? [...trackIds]
      : boxes.map((_, i) => i);
    this.peaks = peaks || [];
    this.inoutScores = inoutScores;
    this.heatmapsB64 = heatmapsB64 || [];
    if (this.selectedIndex >= this.boxes.length) this.selectedIndex = -1;
    if (this.pinnedSoloIndex >= this.boxes.length) this.pinnedSoloIndex = -1;
    if (this.hoveredIndex >= this.boxes.length) this.hoveredIndex = -1;
    this._cachedHeatmapKey = "";
    this.render();
  }

  setGroundTruth(gtGaze = []) {
    this.gtGaze = (gtGaze || []).map((g) => (Array.isArray(g) && g.length === 2 ? [g[0], g[1]] : null));
    this.render();
  }

  setOptions(partial) {
    Object.assign(this.options, partial);
    this._cachedHeatmapKey = "";
    this.render();
  }

  setEditable(editable) {
    this.editable = editable;
    if (!editable) {
      this.drawMode = false;
      this._drag = null;
      this._previewBox = null;
    }
    this._updateCursor(null);
    this.render();
  }

  setDrawMode(enabled) {
    this.drawMode = Boolean(enabled) && this.editable;
    this._updateCursor(null);
  }

  setExternalHover(index) {
    if (this.hoveredIndex !== index) {
      this.hoveredIndex = index;
      this._cachedHeatmapKey = "";
      this.render();
    }
  }

  togglePinnedSolo(index) {
    this.pinnedSoloIndex = this.pinnedSoloIndex === index ? -1 : index;
    this.selectedIndex = this.pinnedSoloIndex;
    this._cachedHeatmapKey = "";
    this.render();
    return this.pinnedSoloIndex;
  }

  activeSoloIndex() {
    if (this.hoveredIndex >= 0 && this.hoveredIndex < this.boxes.length) return this.hoveredIndex;
    if (this.pinnedSoloIndex >= 0 && this.pinnedSoloIndex < this.boxes.length) return this.pinnedSoloIndex;
    return -1;
  }

  getMediaRect() {
    const cw = this.canvas.width;
    const ch = this.canvas.height;
    if (!this.mediaDims || cw <= 0 || ch <= 0) return null;
    const mw = this.mediaDims.width;
    const mh = this.mediaDims.height;
    const scale = Math.min(cw / mw, ch / mh);
    const rw = mw * scale;
    const rh = mh * scale;
    return {
      x: (cw - rw) * 0.5,
      y: (ch - rh) * 0.5,
      w: rw,
      h: rh,
    };
  }

  _clientToCanvas(ev) {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.canvas.width / Math.max(1, rect.width);
    const scaleY = this.canvas.height / Math.max(1, rect.height);
    return {
      x: (ev.clientX - rect.left) * scaleX,
      y: (ev.clientY - rect.top) * scaleY,
    };
  }

  _canvasToNorm(pt, mrect) {
    return {
      nx: clamp((pt.x - mrect.x) / mrect.w, 0, 1),
      ny: clamp((pt.y - mrect.y) / mrect.h, 0, 1),
    };
  }

  _hitTestHandle(pt, mrect) {
    if (!this.editable || this.selectedIndex < 0 || this.selectedIndex >= this.boxes.length) {
      return null;
    }
    const b = this.boxes[this.selectedIndex];
    const corners = [
      { corner: "nw", x: mrect.x + b[0] * mrect.w, y: mrect.y + b[1] * mrect.h },
      { corner: "ne", x: mrect.x + b[2] * mrect.w, y: mrect.y + b[1] * mrect.h },
      { corner: "sw", x: mrect.x + b[0] * mrect.w, y: mrect.y + b[3] * mrect.h },
      { corner: "se", x: mrect.x + b[2] * mrect.w, y: mrect.y + b[3] * mrect.h },
    ];
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const hitR = HANDLE_RADIUS * dpr * 1.5;
    for (const c of corners) {
      if (Math.hypot(pt.x - c.x, pt.y - c.y) <= hitR) {
        return { index: this.selectedIndex, corner: c.corner };
      }
    }
    return null;
  }

  _hitTestBox(pt, mrect) {
    for (let i = this.boxes.length - 1; i >= 0; i--) {
      const b = this.boxes[i];
      const x0 = mrect.x + b[0] * mrect.w;
      const y0 = mrect.y + b[1] * mrect.h;
      const x1 = mrect.x + b[2] * mrect.w;
      const y1 = mrect.y + b[3] * mrect.h;
      if (pt.x >= x0 && pt.x <= x1 && pt.y >= y0 && pt.y <= y1) {
        return i;
      }
    }
    return -1;
  }

  _updateCursor(pt) {
    if (!this.mediaDims) {
      this.canvas.style.cursor = "default";
      return;
    }
    if (this.drawMode) {
      this.canvas.style.cursor = "crosshair";
      return;
    }
    if (!pt) {
      this.canvas.style.cursor = this.editable ? "crosshair" : "default";
      return;
    }
    const mrect = this.getMediaRect();
    if (!mrect) return;
    const handle = this._hitTestHandle(pt, mrect);
    if (handle) {
      this.canvas.style.cursor =
        handle.corner === "nw" || handle.corner === "se" ? "nwse-resize" : "nesw-resize";
      return;
    }
    const hit = this._hitTestBox(pt, mrect);
    if (hit >= 0) {
      this.canvas.style.cursor = this.editable ? "move" : "pointer";
      return;
    }
    this.canvas.style.cursor = this.editable ? "crosshair" : "default";
  }

  _bindPointerEvents() {
    this.canvas.addEventListener("pointerdown", (ev) => {
      if (ev.button !== 0) return;
      const mrect = this.getMediaRect();
      if (!mrect) return;
      const pt = this._clientToCanvas(ev);
      if (pt.x < mrect.x || pt.x > mrect.x + mrect.w || pt.y < mrect.y || pt.y > mrect.y + mrect.h) {
        return;
      }

      if (!this.editable) {
        const hit = this._hitTestBox(pt, mrect);
        if (hit >= 0) {
          this.togglePinnedSolo(hit);
          this.callbacks.onSoloChange?.(this.pinnedSoloIndex);
        }
        return;
      }

      this.canvas.setPointerCapture(ev.pointerId);

      if (!this.drawMode) {
        const handle = this._hitTestHandle(pt, mrect);
        if (handle) {
          this._drag = {
            kind: "resize",
            index: handle.index,
            corner: handle.corner,
            orig: [...this.boxes[handle.index]],
          };
          return;
        }
        const hit = this._hitTestBox(pt, mrect);
        if (hit >= 0) {
          this.selectedIndex = hit;
          const { nx, ny } = this._canvasToNorm(pt, mrect);
          this._drag = {
            kind: "move",
            index: hit,
            startNx: nx,
            startNy: ny,
            orig: [...this.boxes[hit]],
            moved: false,
          };
          this.render();
          this.callbacks.onSelectionChange?.(this.selectedIndex);
          return;
        }
      }

      // Draw a new head box
      const { nx, ny } = this._canvasToNorm(pt, mrect);
      this._drag = { kind: "draw", startNx: nx, startNy: ny, startPt: pt };
      this._previewBox = [nx, ny, nx, ny];
      this.selectedIndex = -1;
      this.render();
    });

    this.canvas.addEventListener("pointermove", (ev) => {
      const mrect = this.getMediaRect();
      if (!mrect) return;
      const pt = this._clientToCanvas(ev);

      if (!this._drag) {
        const hit = this._hitTestBox(pt, mrect);
        if (hit !== this.hoveredIndex) {
          this.hoveredIndex = hit;
          this._cachedHeatmapKey = "";
          this.render();
          this.callbacks.onHoverChange?.(hit);
        }
        this._updateCursor(pt);
        return;
      }

      const { nx, ny } = this._canvasToNorm(pt, mrect);
      if (this._drag.kind === "draw") {
        this._previewBox = [
          Math.min(this._drag.startNx, nx),
          Math.min(this._drag.startNy, ny),
          Math.max(this._drag.startNx, nx),
          Math.max(this._drag.startNy, ny),
        ];
        this.render();
      } else if (this._drag.kind === "move") {
        const dx = nx - this._drag.startNx;
        const dy = ny - this._drag.startNy;
        if (Math.abs(dx) > 0.002 || Math.abs(dy) > 0.002) this._drag.moved = true;
        const [ox0, oy0, ox1, oy1] = this._drag.orig;
        const bw = ox1 - ox0;
        const bh = oy1 - oy0;
        const x0 = clamp(ox0 + dx, 0, 1 - bw);
        const y0 = clamp(oy0 + dy, 0, 1 - bh);
        this.boxes[this._drag.index] = [x0, y0, x0 + bw, y0 + bh];
        this.render();
      } else if (this._drag.kind === "resize") {
        let [x0, y0, x1, y1] = this._drag.orig;
        const c = this._drag.corner;
        if (c.includes("w")) x0 = nx;
        if (c.includes("e")) x1 = nx;
        if (c.includes("n")) y0 = ny;
        if (c.includes("s")) y1 = ny;
        const nx0 = Math.min(x0, x1);
        const nx1 = Math.max(x0, x1);
        const ny0 = Math.min(y0, y1);
        const ny1 = Math.max(y0, y1);
        if ((nx1 - nx0) * mrect.w >= MIN_BOX_PX && (ny1 - ny0) * mrect.h >= MIN_BOX_PX) {
          this.boxes[this._drag.index] = [nx0, ny0, nx1, ny1];
          this.render();
        }
      }
    });

    const finishDrag = (ev) => {
      if (!this._drag) return;
      const drag = this._drag;
      this._drag = null;
      const mrect = this.getMediaRect();
      if (ev && this.canvas.hasPointerCapture(ev.pointerId)) {
        this.canvas.releasePointerCapture(ev.pointerId);
      }

      if (drag.kind === "draw") {
        const box = this._previewBox;
        this._previewBox = null;
        if (
          box &&
          mrect &&
          (box[2] - box[0]) * mrect.w >= MIN_BOX_PX &&
          (box[3] - box[1]) * mrect.h >= MIN_BOX_PX
        ) {
          this.boxes.push(box);
          this.selectedIndex = this.boxes.length - 1;
          this.drawMode = false;
          this.callbacks.onBoxesEdited?.(this.boxes, { exitDrawMode: true });
        }
        this.render();
      } else if (drag.kind === "move") {
        if (drag.moved) {
          this.callbacks.onBoxesEdited?.(this.boxes, {});
        } else {
          this.togglePinnedSolo(drag.index);
          this.callbacks.onSoloChange?.(this.pinnedSoloIndex);
        }
      } else if (drag.kind === "resize") {
        this.callbacks.onBoxesEdited?.(this.boxes, {});
      }
    };

    this.canvas.addEventListener("pointerup", finishDrag);
    this.canvas.addEventListener("pointercancel", finishDrag);
    this.canvas.addEventListener("pointerleave", () => {
      if (!this._drag && this.hoveredIndex !== -1) {
        this.hoveredIndex = -1;
        this._cachedHeatmapKey = "";
        this.render();
        this.callbacks.onHoverChange?.(-1);
      }
    });
  }

  _getHeatmapOverlay(indices) {
    const key = `${indices.join(",")}|${this.options.opacity.toFixed(2)}|${this.heatmapsB64.length}|${this.heatmapsB64[indices[0]]?.slice(0, 16) || ""}`;
    if (this._cachedHeatmapKey !== key) {
      this._cachedHeatmapCanvas = buildHeatmapCanvas(
        this.heatmapsB64,
        indices,
        this.options.opacity
      );
      this._cachedHeatmapKey = key;
    }
    return this._cachedHeatmapCanvas;
  }

  _drawScene(ctx, mrect, dpr, sourceMedia = null) {
    const solo = this.activeSoloIndex();
    const visibleIndices =
      solo >= 0 ? [solo] : this.boxes.map((_, i) => i);

    if (sourceMedia) {
      ctx.drawImage(sourceMedia, mrect.x, mrect.y, mrect.w, mrect.h);
    }

    // Heatmap overlay (shown when enabled OR whenever a person is hovered/pinned solo)
    const drawHeatmap = (this.options.showHeatmap || solo >= 0) && this.heatmapsB64.length > 0;
    if (drawHeatmap && visibleIndices.length > 0) {
      const hmCanvas = this._getHeatmapOverlay(visibleIndices);
      if (hmCanvas) {
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(hmCanvas, mrect.x, mrect.y, mrect.w, mrect.h);
        ctx.restore();
      }
    }

    // Draw reticles and gaze rays
    for (let i = 0; i < this.boxes.length; i++) {
      const dimmed = solo >= 0 && i !== solo;
      const b = this.boxes[i];
      const tid = this.trackIds[i] ?? i;
      const color = trackColor(tid);
      const x0 = mrect.x + b[0] * mrect.w;
      const y0 = mrect.y + b[1] * mrect.h;
      const x1 = mrect.x + b[2] * mrect.w;
      const y1 = mrect.y + b[3] * mrect.h;
      const ioScore = this.inoutScores ? this.inoutScores[i] : null;
      const isOut = ioScore !== null && ioScore < 0.5;

      ctx.save();
      if (dimmed) ctx.globalAlpha = 0.25;

      // Gaze vector ray
      if (this.options.showVectors && this.peaks[i]) {
        const cx = (x0 + x1) * 0.5;
        const cy = (y0 + y1) * 0.5;
        const gx = mrect.x + this.peaks[i][0] * mrect.w;
        const gy = mrect.y + this.peaks[i][1] * mrect.h;

        ctx.save();
        if (isOut) {
          ctx.setLineDash([6 * dpr, 5 * dpr]);
          ctx.globalAlpha *= 0.45;
        }
        // Subtle dark halo so ray reads against bright and dark regions alike
        ctx.strokeStyle = "rgba(15, 18, 22, 0.72)";
        ctx.lineWidth = 4.2 * dpr;
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(gx, gy);
        ctx.stroke();

        ctx.strokeStyle = color;
        ctx.lineWidth = 2.2 * dpr;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(gx, gy);
        ctx.stroke();

        // Peak fixation dot
        const dotR = (solo === i ? 6 : 4.8) * dpr;
        ctx.fillStyle = "rgba(15, 18, 22, 0.85)";
        ctx.beginPath();
        ctx.arc(gx, gy, dotR + 1.5 * dpr, 0, Math.PI * 2);
        ctx.fill();

        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(gx, gy, dotR, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }

      // Corner-bracket reticle around head box
      const leg = Math.min(14 * dpr, (x1 - x0) * 0.35, (y1 - y0) * 0.35);
      const drawBrackets = (stroke, lw) => {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = lw;
        ctx.lineCap = "square";
        ctx.beginPath();
        // Top-left
        ctx.moveTo(x0, y0 + leg);
        ctx.lineTo(x0, y0);
        ctx.lineTo(x0 + leg, y0);
        // Top-right
        ctx.moveTo(x1 - leg, y0);
        ctx.lineTo(x1, y0);
        ctx.lineTo(x1, y0 + leg);
        // Bottom-left
        ctx.moveTo(x0, y1 - leg);
        ctx.lineTo(x0, y1);
        ctx.lineTo(x0 + leg, y1);
        // Bottom-right
        ctx.moveTo(x1 - leg, y1);
        ctx.lineTo(x1, y1);
        ctx.lineTo(x1, y1 - leg);
        ctx.stroke();
      };
      drawBrackets("rgba(15, 18, 22, 0.78)", 4 * dpr);
      drawBrackets(color, 2 * dpr);

      // Selected edit handles
      if (this.editable && i === this.selectedIndex && !dimmed) {
        const hs = 4.5 * dpr;
        for (const [hx, hy] of [
          [x0, y0],
          [x1, y0],
          [x0, y1],
          [x1, y1],
        ]) {
          ctx.fillStyle = "#FFFFFF";
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.6 * dpr;
          ctx.fillRect(hx - hs, hy - hs, hs * 2, hs * 2);
          ctx.strokeRect(hx - hs, hy - hs, hs * 2, hs * 2);
        }
      }

      // Compact person label tag
      const tag = isOut ? `P${tid + 1} OUT` : `P${tid + 1}`;
      ctx.font = `500 ${11 * dpr}px "Cascadia Mono", Consolas, ui-monospace, monospace`;
      const tw = ctx.measureText(tag).width;
      const padX = 5 * dpr;
      const th = 16 * dpr;
      const ty = y0 - th - 3 * dpr >= mrect.y ? y0 - th - 3 * dpr : y0 + 3 * dpr;
      ctx.fillStyle = "rgba(21, 23, 26, 0.86)";
      ctx.fillRect(x0, ty, tw + padX * 2, th);
      ctx.fillStyle = isOut ? "#F87171" : color;
      ctx.fillText(tag, x0 + padX, ty + 12 * dpr);

      // Optional ground-truth target crosshair + dotted error segment to predicted peak
      if (this.options.showGt && this.gtGaze[i] && Array.isArray(this.gtGaze[i])) {
        const tx = mrect.x + this.gtGaze[i][0] * mrect.w;
        const ty = mrect.y + this.gtGaze[i][1] * mrect.h;
        ctx.save();
        if (this.peaks[i]) {
          const px = mrect.x + this.peaks[i][0] * mrect.w;
          const py = mrect.y + this.peaks[i][1] * mrect.h;
          ctx.strokeStyle = "rgba(16, 185, 129, 0.85)";
          ctx.lineWidth = 1.6 * dpr;
          ctx.setLineDash([4 * dpr, 3 * dpr]);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(tx, ty);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        const r = 7 * dpr;
        ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
        ctx.lineWidth = 4 * dpr;
        ctx.beginPath();
        ctx.arc(tx, ty, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = "#10B981";
        ctx.lineWidth = 2.2 * dpr;
        ctx.beginPath();
        ctx.arc(tx, ty, r, 0, Math.PI * 2);
        ctx.moveTo(tx - r - 3 * dpr, ty);
        ctx.lineTo(tx + r + 3 * dpr, ty);
        ctx.moveTo(tx, ty - r - 3 * dpr);
        ctx.lineTo(tx, ty + r + 3 * dpr);
        ctx.stroke();
        ctx.font = `600 ${10 * dpr}px "Cascadia Mono", Consolas, ui-monospace, monospace`;
        const gtTag = "GT";
        const gtw = ctx.measureText(gtTag).width;
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
        ctx.fillRect(tx + r + 4 * dpr, ty - 8 * dpr, gtw + 8 * dpr, 15 * dpr);
        ctx.fillStyle = "#34D399";
        ctx.fillText(gtTag, tx + r + 8 * dpr, ty + 3 * dpr);
        ctx.restore();
      }

      ctx.restore();
    }

    // Active drag-to-draw preview rectangle
    if (this._previewBox) {
      const [px0, py0, px1, py1] = this._previewBox;
      const rx = mrect.x + px0 * mrect.w;
      const ry = mrect.y + py0 * mrect.h;
      const rw = (px1 - px0) * mrect.w;
      const rh = (py1 - py0) * mrect.h;
      ctx.save();
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.8 * dpr;
      ctx.setLineDash([5 * dpr, 4 * dpr]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillStyle = "rgba(29, 92, 214, 0.18)";
      ctx.fillRect(rx, ry, rw, rh);
      // Optional ground-truth target crosshair + dotted error segment to predicted peak
      if (this.options.showGt && this.gtGaze[i] && Array.isArray(this.gtGaze[i])) {
        const tx = mrect.x + this.gtGaze[i][0] * mrect.w;
        const ty = mrect.y + this.gtGaze[i][1] * mrect.h;
        ctx.save();
        if (this.peaks[i]) {
          const px = mrect.x + this.peaks[i][0] * mrect.w;
          const py = mrect.y + this.peaks[i][1] * mrect.h;
          ctx.strokeStyle = "rgba(16, 185, 129, 0.85)";
          ctx.lineWidth = 1.6 * dpr;
          ctx.setLineDash([4 * dpr, 3 * dpr]);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(tx, ty);
          ctx.stroke();
          ctx.setLineDash([]);
        }
        const r = 7 * dpr;
        ctx.strokeStyle = "rgba(15, 23, 42, 0.85)";
        ctx.lineWidth = 4 * dpr;
        ctx.beginPath();
        ctx.arc(tx, ty, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.strokeStyle = "#10B981";
        ctx.lineWidth = 2.2 * dpr;
        ctx.beginPath();
        ctx.arc(tx, ty, r, 0, Math.PI * 2);
        ctx.moveTo(tx - r - 3 * dpr, ty);
        ctx.lineTo(tx + r + 3 * dpr, ty);
        ctx.moveTo(tx, ty - r - 3 * dpr);
        ctx.lineTo(tx, ty + r + 3 * dpr);
        ctx.stroke();
        ctx.font = `600 ${10 * dpr}px "Cascadia Mono", Consolas, ui-monospace, monospace`;
        const gtTag = "GT";
        const gtw = ctx.measureText(gtTag).width;
        ctx.fillStyle = "rgba(15, 23, 42, 0.86)";
        ctx.fillRect(tx + r + 4 * dpr, ty - 8 * dpr, gtw + 8 * dpr, 15 * dpr);
        ctx.fillStyle = "#34D399";
        ctx.fillText(gtTag, tx + r + 8 * dpr, ty + 3 * dpr);
        ctx.restore();
      }

      ctx.restore();
    }
  }

  render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
    const mrect = this.getMediaRect();
    if (!mrect) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const src = this.drawMediaOnCanvas ? this.media : null;
    this._drawScene(ctx, mrect, dpr, src);
  }

  exportPng(externalMedia = null) {
    const source = externalMedia || this.media;
    if (!source || !this.mediaDims) return null;
    const out = document.createElement("canvas");
    out.width = this.mediaDims.width;
    out.height = this.mediaDims.height;
    const ctx = out.getContext("2d");
    const scale = Math.max(1, out.width / 960);
    this._drawScene(ctx, { x: 0, y: 0, w: out.width, h: out.height }, scale, source);
    return out.toDataURL("image/png");
  }
}
