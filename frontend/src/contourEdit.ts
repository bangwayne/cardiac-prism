import { lassoSpans } from './lasso';

export type XY = [number, number];
export type Span = [number, number, number, number];
export type ContourPlane = { width: number; height: number; mask: Uint8Array; image: Float32Array;
  other: Uint8Array; protected: Uint8Array };
export type ContourSelection = { points: XY[]; anchor: number; distance: number };
export type ContourPreview = { points: XY[]; original: XY[]; spans: Span[];
  bounds: [number, number, number, number]; valid: boolean; reason: string; assisted: boolean };

/** Trace pixel-cell edges, retaining separate inner and outer loops. */
export function boundaries(mask: Uint8Array, width: number, height: number): XY[][] {
  type Edge = { a: number; b: number; direction: number; used: boolean };
  const stride = width + 1, edges: Edge[] = [], starts = new Map<number, number[]>();
  const add = (x: number, y: number, dx: number, dy: number, direction: number) => {
    const a = y * stride + x, b = (y + dy) * stride + x + dx;
    const list = starts.get(a) ?? []; list.push(edges.length); starts.set(a, list);
    edges.push({ a, b, direction, used: false });
  };
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const i = y * width + x; if (!mask[i]) continue;
    if (!y || !mask[i - width]) add(x, y, 1, 0, 0);
    if (x === width - 1 || !mask[i + 1]) add(x + 1, y, 0, 1, 1);
    if (y === height - 1 || !mask[i + width]) add(x + 1, y + 1, -1, 0, 2);
    if (!x || !mask[i - 1]) add(x, y + 1, 0, -1, 3);
  }
  const loops: XY[][] = [];
  for (const first of edges) {
    if (first.used) continue;
    let edge = first;
    const points: XY[] = [];
    do {
      edge.used = true; points.push([edge.a % stride - .5, Math.floor(edge.a / stride) - .5]);
      if (edge.b === first.a) break;
      const candidates = (starts.get(edge.b) ?? []).map(i => edges[i]).filter(e => !e.used);
      const rank = (e: Edge) => [1, 0, 3, 2].indexOf((e.direction - edge.direction + 4) % 4);
      candidates.sort((a, b) => rank(a) - rank(b));
      if (!candidates.length) break;
      edge = candidates[0];
    } while (points.length <= edges.length);
    if (edge.b === first.a && points.length >= 4) loops.push(points);
  }
  return loops;
}

export function selectBoundary(loops: XY[][], point: XY): ContourSelection | null {
  let selected: ContourSelection | null = null;
  for (const points of loops) for (let i = 0; i < points.length; i++) {
    const distance = Math.hypot(points[i][0] - point[0], points[i][1] - point[1]);
    if (!selected || distance < selected.distance) selected = { points, anchor: i, distance };
  }
  return selected;
}

function countRegions(mask: Uint8Array, width: number, height: number, foreground: boolean): number {
  const seen = new Uint8Array(mask.length), queue = new Int32Array(mask.length);
  let regions = 0;
  for (let index = 0; index < mask.length; index++) {
    if (seen[index] || !!mask[index] !== foreground) continue;
    let start = 0, end = 1, border = false; queue[0] = index; seen[index] = 1;
    while (start < end) {
      const i = queue[start++], x = i % width, y = Math.floor(i / width);
      if (!x || !y || x === width - 1 || y === height - 1) border = true;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        if ((!dx && !dy) || (foreground && dx && dy)) continue;
        if (x + dx < 0 || x + dx >= width || y + dy < 0 || y + dy >= height) continue;
        const n = i + dy * width + dx;
        if (!seen[n] && !!mask[n] === foreground) { seen[n] = 1; queue[end++] = n; }
      }
    }
    if (foreground || !border) regions++;
  }
  return regions;
}

export class ContourGesture {
  readonly original: XY[];
  private weights: number[];
  private gradient: Float32Array;
  private scale: number;
  private topology: string;
  private untouchedBoundary: number[];
  constructor(readonly plane: ContourPlane, readonly selection: ContourSelection, readonly radius: number) {
    const { mask, width: w, height: h, image } = plane;
    this.original = selection.points;
    const fixed = new Set<number>();
    for (const loop of boundaries(mask, w, h)) {
      if (loop.length === selection.points.length && loop.every((p, i) => p[0] === selection.points[i][0] && p[1] === selection.points[i][1])) continue;
      for (let i = 0; i < loop.length; i++) {
        const a = loop[i], b = loop[(i + 1) % loop.length], x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2;
        const cells = a[0] === b[0] ? [[Math.floor(x), y], [Math.ceil(x), y]] : [[x, Math.floor(y)], [x, Math.ceil(y)]];
        for (const [cx, cy] of cells) if (cx >= 0 && cy >= 0 && cx < w && cy < h) fixed.add(cy * w + cx);
      }
    }
    this.untouchedBoundary = [...fixed];
    const length = this.original.length;
    this.weights = this.original.map((_, i) => {
      const distance = Math.min((i - selection.anchor + length) % length, (selection.anchor - i + length) % length);
      const u = Math.min(1, distance / Math.max(2, radius));
      return (1 - u * u) ** 2;
    });
    this.gradient = new Float32Array(w * h);
    const samples: number[] = [];
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const g = Math.hypot(image[i + 1] - image[i - 1], image[i + w] - image[i - w]);
      this.gradient[i] = Number.isFinite(g) ? g : 0;
      if ((x + y * w) % 7 === 0) samples.push(this.gradient[i]);
    }
    samples.sort((a, b) => a - b);
    this.scale = Math.max(1e-6, samples[Math.floor(samples.length * .95)] ?? 1);
    this.topology = `${countRegions(mask, w, h, true)}:${countRegions(mask, w, h, false)}`;
  }

  move(delta: XY, smart: boolean): ContourPreview {
    const { width: w, height: h, mask, other, protected: locked } = this.plane;
    const distance = Math.hypot(...delta), limit = Math.max(3, this.radius / 2);
    const ratio = Math.min(1, limit / Math.max(distance, 1e-6));
    let assisted = false;
    const points = this.original.map((p, i): XY => {
      const weight = this.weights[i];
      let x = p[0] + delta[0] * ratio * weight, y = p[1] + delta[1] * ratio * weight;
      if (smart && weight > .15 && distance > 1.5) {
        const score = (px: number, py: number) => {
          const ix = Math.round(px), iy = Math.round(py);
          if (ix < 1 || ix >= w - 1 || iy < 1 || iy >= h - 1) return 0;
          const k = iy * w + ix;
          const edge = other[k] !== other[k - 1] || other[k] !== other[k + 1] || other[k] !== other[k - w] || other[k] !== other[k + w];
          const imageScore = Math.min(2, this.gradient[k] / this.scale);
          return Math.max(imageScore, edge ? 1.2 : 0);
        };
        let best = score(x, y) + .25, offset: XY = [0, 0];
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const value = score(x + dx, y + dy) - .25 * Math.hypot(dx, dy);
          if (value > best && value > .7) { best = value; offset = [dx, dy]; }
        }
        x += offset[0] * .65 * weight; y += offset[1] * .65 * weight;
        assisted ||= !!(offset[0] || offset[1]);
      }
      return [Math.max(-.5, Math.min(w - .5, x)), Math.max(-.5, Math.min(h - .5, y))];
    });
    // Smooth only the displacement, never an untouched original boundary.
    const smooth = points.map((p, i): XY => {
      if (!this.weights[i]) return p;
      const before = (i + points.length - 1) % points.length, after = (i + 1) % points.length;
      return [0, 1].map(axis => this.original[i][axis] + .6 * (p[axis] - this.original[i][axis]) +
        .2 * (points[before][axis] - this.original[before][axis]) + .2 * (points[after][axis] - this.original[after][axis])) as XY;
    });
    const oldFill = new Uint8Array(w * h), newFill = new Uint8Array(w * h);
    for (const [y, start, end] of lassoSpans(this.original, w, h)) oldFill.fill(1, y * w + start, y * w + end);
    for (const [y, start, end] of lassoSpans(smooth, w, h)) newFill.fill(1, y * w + start, y * w + end);
    const result = mask.slice();
    const spans: Span[] = [];
    let x0 = w, y0 = h, x1 = 0, y1 = 0;
    for (let y = 0; y < h; y++) {
      let start = -1, value = 0;
      for (let x = 0; x <= w; x++) {
        const i = y * w + x;
        if (x < w && oldFill[i] !== newFill[i]) result[i] = mask[i] ? 0 : locked[i] ? 0 : 1;
        const changed = x < w && result[i] !== mask[i];
        if (start >= 0 && (!changed || value !== result[i])) {
          spans.push([y, start, x, value]); x0 = Math.min(x0, start); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = y + 1; start = -1;
        }
        if (changed && start < 0) { start = x; value = result[i]; }
      }
    }
    const valid = this.untouchedBoundary.every(i => result[i] === mask[i]) &&
      `${countRegions(result, w, h, true)}:${countRegions(result, w, h, false)}` === this.topology;
    return { points: smooth, original: this.original, spans, bounds: [x0, y0, x1, y1], valid,
      reason: valid ? '' : 'Move less to keep the inner and outer boundaries separate.', assisted };
  }
}
