import { describe, it, expect, beforeAll, afterAll } from 'vitest';
import fs from 'node:fs/promises';
import fss from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { spawn } from 'node:child_process';
import sharp from 'sharp';

function runCli(args: string[], cwd: string): Promise<{ code: number; stdout: string; stderr: string }>
{
  return new Promise((resolve) => {
    const proc = spawn('node', ['dist/index.js', ...args], { cwd });
    let stdout = '';
    let stderr = '';
    proc.stdout.on('data', d => (stdout += d.toString()));
    proc.stderr.on('data', d => (stderr += d.toString()));
    proc.on('close', code => resolve({ code: code ?? 0, stdout, stderr }));
  });
}

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix));
  return dir;
}

describe('png-to-svg CLI', () => {
  let tmpDir: string;
  let outDir: string;

  beforeAll(async () => {
    tmpDir = await makeTempDir('png2svg-');
    outDir = path.join(tmpDir, 'out');
    await fs.mkdir(outDir, { recursive: true });
  });

  afterAll(async () => {
    // Leave temp for debugging if tests fail
  });

  it('converts a generated PNG to SVG with default options', async () => {
    const input = path.join(tmpDir, 'test.png');
    // Create a simple PNG: red rectangle on transparent background
    const img = sharp({ create: { width: 64, height: 64, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } } })
      .png();
    const overlay = Buffer.alloc(64 * 64 * 4, 0);
    for (let y = 16; y < 48; y++) {
      for (let x = 16; x < 48; x++) {
        const i = (y * 64 + x) * 4;
        overlay[i + 0] = 255; // R
        overlay[i + 1] = 0;   // G
        overlay[i + 2] = 0;   // B
        overlay[i + 3] = 255; // A
      }
    }
    const composed = await img
      .composite([{ input: overlay, raw: { width: 64, height: 64, channels: 4 }, left: 0, top: 0 }])
      .toBuffer();
    await fs.writeFile(input, composed);

    const res = await runCli([input, '-o', outDir, '-k', '4', '--space', 'lab', '--pre-blur'], path.resolve(__dirname, '..'));
    expect(res.code).toBe(0);
    expect(res.stderr).toBe('');

    const outSvg = path.join(outDir, 'test.svg');
    expect(fss.existsSync(outSvg)).toBe(true);
    const svg = await fs.readFile(outSvg, 'utf8');
    expect(svg.startsWith('<?xml')) .toBe(true);
    expect(svg.includes('<svg')).toBe(true);
    expect(svg.includes('<path')).toBe(true);
  });

  it('falls back to embedding for tiny images when vectorization fails', async () => {
    const input = path.join(tmpDir, 'tiny.png');
    const buf = await sharp({ create: { width: 1, height: 1, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } } })
      .png()
      .toBuffer();
    await fs.writeFile(input, buf);

    const res = await runCli([input, '-o', outDir], path.resolve(__dirname, '..'));
    expect(res.code).toBe(0);
    const outSvg = path.join(outDir, 'tiny.svg');
    const svg = await fs.readFile(outSvg, 'utf8');
    expect(svg.includes('<image href="data:image/png;base64,')).toBe(true);
  });
});
