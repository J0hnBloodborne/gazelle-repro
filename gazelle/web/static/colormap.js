// Perceptually uniform inferno-style heatmap LUT and person track palette.

export const PERSON_COLORS = [
  "#F5A623", // amber
  "#EE6352", // coral
  "#2EC4B6", // teal
  "#7B8CDE", // periwinkle
  "#95C623", // olive
  "#D972A8", // rose
];

// Piecewise-linear control stops along an inferno-like thermal ramp.
const INFERNO_STOPS = [
  [0.0, 20, 11, 52],
  [0.2, 87, 16, 110],
  [0.4, 154, 40, 101],
  [0.6, 211, 72, 67],
  [0.8, 248, 148, 14],
  [1.0, 252, 255, 164],
];

const ALPHA_THRESHOLD = 0.08;

export function buildInfernoLut() {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = INFERNO_STOPS[0];
    let s1 = INFERNO_STOPS[INFERNO_STOPS.length - 1];
    for (let k = 0; k < INFERNO_STOPS.length - 1; k++) {
      if (t >= INFERNO_STOPS[k][0] && t <= INFERNO_STOPS[k + 1][0]) {
        s0 = INFERNO_STOPS[k];
        s1 = INFERNO_STOPS[k + 1];
        break;
      }
    }
    const span = Math.max(1e-6, s1[0] - s0[0]);
    const f = (t - s0[0]) / span;
    lut[i * 3 + 0] = Math.round(s0[1] + (s1[1] - s0[1]) * f);
    lut[i * 3 + 1] = Math.round(s0[2] + (s1[2] - s0[2]) * f);
    lut[i * 3 + 2] = Math.round(s0[3] + (s1[3] - s0[3]) * f);
  }
  return lut;
}

const INFERNO_LUT = buildInfernoLut();

export function decodeBase64Bytes(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    out[i] = bin.charCodeAt(i);
  }
  return out;
}

/**
 * Decode one or more 64x64 uint8 base64 heatmaps into a 64x64 offscreen canvas
 * using element-wise max fusion so overlapping targets stay crisp.
 */
export function buildHeatmapCanvas(heatmapsB64, indices, opacity = 0.65, size = 64) {
  if (!heatmapsB64 || !heatmapsB64.length || !indices.length || opacity <= 0) {
    return null;
  }
  const merged = new Uint8Array(size * size);
  for (const idx of indices) {
    const b64 = heatmapsB64[idx];
    if (!b64) continue;
    const raw = decodeBase64Bytes(b64);
    const n = Math.min(raw.length, merged.length);
    for (let i = 0; i < n; i++) {
      if (raw[i] > merged[i]) merged[i] = raw[i];
    }
  }

  const off = document.createElement("canvas");
  off.width = size;
  off.height = size;
  const ctx = off.getContext("2d");
  const imgData = ctx.createImageData(size, size);
  const dst = imgData.data;

  let peak = 0;
  for (let i = 0; i < merged.length; i++) {
    if (merged[i] > peak) peak = merged[i];
  }
  const scaleTop = Math.max(peak, 96);
  const threshByte = Math.round(ALPHA_THRESHOLD * scaleTop);
  const denom = Math.max(1, scaleTop - threshByte);

  for (let i = 0; i < merged.length; i++) {
    const v = merged[i];
    const o = i * 4;
    if (v < threshByte) {
      dst[o + 3] = 0;
      continue;
    }
    const norm = Math.min(1, (v - threshByte) / denom);
    const lutIdx = Math.min(255, Math.round(norm * 255));
    // Slight gamma lift makes mid-confidence gaze mass readable without tinting the scene.
    const alpha = Math.round(Math.pow(norm, 0.72) * opacity * 255);
    dst[o + 0] = INFERNO_LUT[lutIdx * 3 + 0];
    dst[o + 1] = INFERNO_LUT[lutIdx * 3 + 1];
    dst[o + 2] = INFERNO_LUT[lutIdx * 3 + 2];
    dst[o + 3] = Math.min(255, Math.max(0, alpha));
  }

  ctx.putImageData(imgData, 0, 0);
  return off;
}

export function trackColor(trackId) {
  const safe = Math.abs(Number(trackId) || 0);
  return PERSON_COLORS[safe % PERSON_COLORS.length];
}
