#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { hideBin } from 'yargs/helpers';
import yargs from 'yargs';
import sharp from 'sharp';
import pLimit from 'p-limit';
import { isoContours } from 'marchingsquares';

// Geometry types
type Point = [number, number];
type Ring = Point[];
type Rings = Ring[]; // outer + holes

// Utilities
function ensureDirSync(dir: string) {
  fs.mkdirSync(dir, { recursive: true });
}

function toHex(value: number): string {
  const v = Math.max(0, Math.min(255, Math.round(value)));
  return v.toString(16).padStart(2, '0');
}

function rgbToHex(r: number, g: number, b: number): string {
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

// Color conversions
function rgbToXyz(r: number, g: number, b: number): [number, number, number] {
  // sRGB to XYZ (D65)
  const srgb = [r, g, b].map(v => v / 255);
  const lin = srgb.map(v => (v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)));
  const [R, G, B] = lin;
  const X = R * 0.4124564 + G * 0.3575761 + B * 0.1804375;
  const Y = R * 0.2126729 + G * 0.7151522 + B * 0.0721750;
  const Z = R * 0.0193339 + G * 0.1191920 + B * 0.9503041;
  return [X, Y, Z];
}

function xyzToLab(x: number, y: number, z: number): [number, number, number] {
  // D65 reference white
  const Xn = 0.95047, Yn = 1.00000, Zn = 1.08883;
  const fx = (t: number) => (t > 0.008856 ? Math.cbrt(t) : (7.787037 * t) + 16 / 116);
  const xr = x / Xn, yr = y / Yn, zr = z / Zn;
  const fxr = fx(xr), fyr = fx(yr), fzr = fx(zr);
  const L = 116 * fyr - 16;
  const a = 500 * (fxr - fyr);
  const b = 200 * (fyr - fzr);
  return [L, a, b];
}

function rgbToLab(r: number, g: number, b: number): [number, number, number] {
  const [x, y, z] = rgbToXyz(r, g, b);
  return xyzToLab(x, y, z);
}

// Simple k-means in LAB or RGB
function kmeans(data: number[][], k: number, maxIter = 20, seed = 42): { centers: number[][]; labels: Uint16Array } {
  if (data.length === 0) {
    return { centers: [], labels: new Uint16Array() };
  }
  const rnd = mulberry32(seed);
  const centers = Array.from({ length: k }, () => data[Math.floor(rnd() * data.length)].slice());
  const labels = new Uint16Array(data.length);
  let moved = true;
  let iter = 0;
  const dist2 = (a: number[], b: number[]) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
    return s;
  };
  while (moved && iter++ < maxIter) {
    moved = false;
    // assign
    for (let i = 0; i < data.length; i++) {
      let best = 0;
      let bestD = Infinity;
      for (let c = 0; c < centers.length; c++) {
        const d = dist2(data[i], centers[c]);
        if (d < bestD) { bestD = d; best = c; }
      }
      if (labels[i] !== best) { labels[i] = best as unknown as number; moved = true; }
    }
    // update
    const sums = centers.map(c => new Array(c.length).fill(0));
    const counts = new Array(centers.length).fill(0);
    for (let i = 0; i < data.length; i++) {
      const c = labels[i];
      counts[c]++;
      for (let j = 0; j < centers[0].length; j++) sums[c][j] += data[i][j];
    }
    for (let c = 0; c < centers.length; c++) {
      if (counts[c] === 0) continue;
      for (let j = 0; j < centers[0].length; j++) centers[c][j] = sums[c][j] / counts[c];
    }
  }
  return { centers, labels };
}

function mulberry32(a: number) {
  return function() {
    let t = (a += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Gaussian blur (separable) for light smoothing
function gaussianBlurGrayscale(src: Uint8ClampedArray, w: number, h: number, sigma = 1.0): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(src.length);
  const radius = Math.max(1, Math.round(sigma * 3));
  const kernel: number[] = [];
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel.push(v);
    sum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;
  const tmp = new Float32Array(src.length);
  // horizontal
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.max(0, Math.min(w - 1, x + k));
        acc += src[y * w + xx] * kernel[k + radius];
      }
      tmp[y * w + x] = acc;
    }
  }
  // vertical
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.max(0, Math.min(h - 1, y + k));
        acc += tmp[yy * w + x] * kernel[k + radius];
      }
      dst[y * w + x] = Math.max(0, Math.min(255, Math.round(acc)));
    }
  }
  return dst;
}

// Morphological open/close on binary (0/255)
function morphOp(src: Uint8ClampedArray, w: number, h: number, op: 'erode'|'dilate'): Uint8ClampedArray {
  const dst = new Uint8ClampedArray(src.length);
  const isErode = op === 'erode';
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let extreme = isErode ? 255 : 0;
      for (let yy = -1; yy <= 1; yy++) {
        for (let xx = -1; xx <= 1; xx++) {
          const X = Math.max(0, Math.min(w - 1, x + xx));
          const Y = Math.max(0, Math.min(h - 1, y + yy));
          const v = src[Y * w + X];
          extreme = isErode ? Math.min(extreme, v) : Math.max(extreme, v);
        }
      }
      dst[y * w + x] = extreme;
    }
  }
  return dst;
}

// Trace contours using marching squares from binary mask
function traceContours(mask: Uint8ClampedArray, w: number, h: number): Rings[] {
  // marchingsquares expects numeric grid; we'll use 0..1 and threshold at 0.5
  const grid: number[][] = Array.from({ length: h }, (_, y) => (
    Array.from({ length: w }, (_, x) => (mask[y * w + x] > 127 ? 1 : 0))
  ));
  const result = isoContours(grid, 0.5); // returns list of contours with holes
  // Convert to list of rings: each polygon is an array of [x,y] floats
  const polygons: Rings[] = [];
  for (const poly of result as any) {
    // poly: { points: number[][], holes: number[][][] }
    const rings: Rings = [];
    rings.push((poly.points as Point[]) ?? []);
    if (poly.holes) {
      for (const hole of poly.holes as Point[][]) {
        rings.push(hole);
      }
    }
    polygons.push(rings);
  }
  return polygons;
}

// Build SVG path data from rings
function ringsToPath(rings: Rings): string {
  const segs: string[] = [];
  for (const ring of rings) {
    if (ring.length === 0) continue;
    segs.push(`M ${ring.map(([x, y]) => `${Math.round(x)} ${Math.round(y)}`).join(' ')} Z`);
  }
  return segs.join(' ');
}

async function vectorizeOne(
  inputPath: string,
  outputPath: string,
  opts: {
    colors: number;
    canny: boolean; // reserved for future (not used)
    epsilon: number; // reserved for future (not used)
    minArea: number;
    space: 'lab' | 'rgb';
    preBlur: boolean;
    bilateral: boolean; // reserved for future (not used)
    useHoles: boolean;
  }
): Promise<void> {
  const img = sharp(inputPath, { failOn: 'none' });
  const { width, height, channels } = await img.metadata();
  if (!width || !height) throw new Error('Failed to read image');

  // Read raw RGBA
  const raw = await img.ensureAlpha().raw().toBuffer();
  const w = width, h = height;

  // Build clustering features for non-transparent pixels
  const features: number[][] = [];
  const validIndices: number[] = [];
  const idxToAlpha = new Uint8Array(w * h);
  for (let i = 0; i < w * h; i++) {
    const r = raw[i * 4 + 0];
    const g = raw[i * 4 + 1];
    const b = raw[i * 4 + 2];
    const a = raw[i * 4 + 3];
    idxToAlpha[i] = a;
    if (a === 0) continue;
    if (opts.space === 'lab') {
      const [L, A, B] = rgbToLab(r, g, b);
      features.push([L, A, B]);
    } else {
      features.push([r, g, b]);
    }
    validIndices.push(i);
  }

  if (features.length === 0) {
    throw new Error('No opaque pixels');
  }

  // K-means on opaque pixels only
  const k = Math.max(1, Math.min(opts.colors, features.length));
  const { centers, labels: labelsValid } = kmeans(features, k, 20, 42);

  // Build full-size labels array, -1 for transparent
  const labels = new Int16Array(w * h).fill(-1);
  for (let vi = 0; vi < validIndices.length; vi++) {
    labels[validIndices[vi]] = labelsValid[vi] as unknown as number;
  }

  // Map centers back to RGB for fills
  const centerRgb = centers.map(() => [0, 0, 0]);
  const centerCount = new Array(centers.length).fill(0);
  for (let vi = 0; vi < validIndices.length; vi++) {
    const idx = validIndices[vi];
    const c = labelsValid[vi];
    centerRgb[c][0] += raw[idx * 4 + 0];
    centerRgb[c][1] += raw[idx * 4 + 1];
    centerRgb[c][2] += raw[idx * 4 + 2];
    centerCount[c]++;
  }
  for (let c = 0; c < centers.length; c++) {
    if (centerCount[c] > 0) {
      centerRgb[c][0] = Math.round(centerRgb[c][0] / centerCount[c]);
      centerRgb[c][1] = Math.round(centerRgb[c][1] / centerCount[c]);
      centerRgb[c][2] = Math.round(centerRgb[c][2] / centerCount[c]);
    } else {
      centerRgb[c] = [0, 0, 0];
    }
  }

  // For each center, build a mask and trace contours
  const groups: string[] = [];

  for (let c = 0; c < centers.length; c++) {
    // Build mask for cluster c
    const mask = new Uint8ClampedArray(w * h as number);
    for (let i = 0; i < w * h; i++) {
      if (idxToAlpha[i] === 0) { mask[i] = 0; continue; }
      mask[i] = labels[i] === c ? 255 : 0;
    }

    // Optional light smoothing and morphology
    let work: Uint8ClampedArray = mask;
    if (opts.preBlur) work = gaussianBlurGrayscale(work, w, h, 1.0);
    // open then close
    work = morphOp(work, w, h, 'erode');
    work = morphOp(work, w, h, 'dilate');
    work = morphOp(work, w, h, 'dilate');
    work = morphOp(work, w, h, 'erode');

    const polys = traceContours(work, w, h);

    // Filter by area and build path data
    const ringsList: Rings[] = [];
    for (const rings of polys) {
      // area estimation using polygon ring (outer ring only)
      const outer: Ring = rings[0] ?? [];
      let area = 0;
      for (let i = 0; i < outer.length; i++) {
        const [x1, y1] = outer[i] as Point;
        const [x2, y2] = outer[(i + 1) % outer.length] as Point;
        area += x1 * y2 - x2 * y1;
      }
      area = Math.abs(area) * 0.5;
      if (area < opts.minArea) continue;
      ringsList.push(rings);
    }

    // Fallback: if no contours, use mask bounding box to ensure a path exists
    if (ringsList.length === 0) {
      let minX = w, minY = h, maxX = -1, maxY = -1;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          if (work[y * w + x] > 127) {
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX >= minX && maxY >= minY) {
        const rect: Ring = [
          [minX, minY],
          [maxX, minY],
          [maxX, maxY],
          [minX, maxY],
        ];
        const area = (maxX - minX) * (maxY - minY);
        if (area >= opts.minArea) {
          ringsList.push([rect]);
        }
      }
    }

    if (ringsList.length === 0) continue;

    const fill = rgbToHex(centerRgb[c][0], centerRgb[c][1], centerRgb[c][2]);
    const fillRule = opts.useHoles ? 'evenodd' : 'nonzero';
    const parts: string[] = [];
    parts.push(`  <g fill="${fill}" fill-rule="${fillRule}">\n`);
    for (const rings of ringsList) {
      const d = ringsToPath(rings);
      parts.push(`    <path d="${d}" stroke="none"/>\n`);
    }
    parts.push('  </g>\n');
    groups.push(parts.join(''));
  }

  if (groups.length === 0) {
    throw new Error('No vector paths');
  }

  const svg = [
    `<?xml version="1.0" encoding="UTF-8"?>`,
    `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`,
    ...groups,
    `</svg>`
  ].join('\n');

  ensureDirSync(path.dirname(outputPath));
  await fs.promises.writeFile(outputPath, svg, 'utf8');
}

async function embedAsSvg(inputPath: string, outputPath: string): Promise<void> {
  const img = sharp(inputPath);
  const { width, height } = await img.metadata();
  if (!width || !height) throw new Error('Invalid PNG');
  const b64 = (await fs.promises.readFile(inputPath)).toString('base64');
  const svg = `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">\n  <image href="data:image/png;base64,${b64}" x="0" y="0" width="${width}" height="${height}"/>\n</svg>\n`;
  ensureDirSync(path.dirname(outputPath));
  await fs.promises.writeFile(outputPath, svg, 'utf8');
}

async function run() {
  const argv = await yargs(hideBin(process.argv))
    .scriptName('png-to-svg')
    .usage('$0 <input> [options]')
    .positional('input', { describe: 'PNG file or directory', type: 'string', demandOption: true })
    .option('output', { alias: 'o', type: 'string', default: path.join(process.cwd(), 'svgs'), describe: 'Output directory' })
    .option('colors', { alias: 'k', type: 'number', default: 8, describe: 'Number of palette colors' })
    .option('canny', { type: 'boolean', default: false, describe: 'Use Canny edges (reserved, not used)' })
    .option('epsilon', { type: 'number', default: 0.005, describe: 'Polygon simplification factor (reserved, not used)' })
    .option('min-area', { type: 'number', default: 25, describe: 'Minimum contour area to keep' })
    .option('space', { choices: ['lab', 'rgb'] as const, default: 'lab', describe: 'Color space for clustering' })
    .option('pre-blur', { type: 'boolean', default: false, describe: 'Apply light Gaussian blur before tracing' })
    .option('bilateral', { type: 'boolean', default: false, describe: 'Edge-preserving smoothing (reserved, not used)' })
    .option('no-holes', { type: 'boolean', default: false, describe: 'Do not detect/render holes' })
    .option('jobs', { alias: 'j', type: 'number', default: Math.max(1, os.cpus().length - 1), describe: 'Parallel workers' })
    .help()
    .parse();

  const inputPath = String(argv._[0] ?? argv.input);
  const outDir = argv.output as string;
  const useHoles = !(argv['no-holes'] as boolean);

  const opts = {
    colors: argv.colors as number,
    canny: argv.canny as boolean,
    epsilon: argv.epsilon as number,
    minArea: argv['min-area'] as number,
    space: argv.space as 'lab' | 'rgb',
    preBlur: argv['pre-blur'] as boolean,
    bilateral: argv.bilateral as boolean,
    useHoles,
  };

  const limit = pLimit(Math.max(1, argv.jobs as number));

  const inputs: string[] = [];
  const stat = await fs.promises.stat(inputPath).catch(() => null);
  if (stat && stat.isDirectory()) {
    const walk = async (dir: string) => {
      const entries = await fs.promises.readdir(dir, { withFileTypes: true });
      for (const e of entries) {
        const p = path.join(dir, e.name);
        if (e.isDirectory()) await walk(p);
        else if (e.isFile() && p.toLowerCase().endsWith('.png')) inputs.push(p);
      }
    };
    await walk(inputPath);
  } else if (stat && stat.isFile()) {
    inputs.push(inputPath);
  } else {
    throw new Error('Input not found');
  }

  if (inputs.length === 0) throw new Error('No PNG files found');

  ensureDirSync(outDir);

  const tasks = inputs.map(p => limit(async () => {
    const base = path.basename(p, path.extname(p));
    const out = path.join(outDir, base + '.svg');
    try {
      await vectorizeOne(p, out, opts);
    } catch (e) {
      // fallback: embed raster
      await embedAsSvg(p, out);
    }
    process.stdout.write(`Converted: ${p} -> ${out}\n`);
  }));

  await Promise.all(tasks);
}

run().catch(err => {
  console.error(err?.message || err);
  process.exit(1);
});
