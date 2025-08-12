# png-to-svg

High-quality PNG to SVG vectorizer (TypeScript CLI) with perceptual color quantization, optional smoothing, morphology cleanup, hole-aware paths, and parallel batch processing.

## Install

```bash
npm install
npm run build
```

## CLI

```bash
node dist/index.js <input> [options]
```

- `input`: PNG file or directory
- `-o, --output <dir>`: Output directory (default: `svgs`)
- `-k, --colors <n>`: Number of palette colors (default: 8)
- `--space <lab|rgb>`: Color space for clustering (default: `lab`)
- `--pre-blur`: Light Gaussian blur pre-pass
- `--min-area <px>`: Minimum contour area to keep (default: 25)
- `--no-holes`: Disable hole detection (uses nonzero fill)
- `-j, --jobs <n>`: Parallel workers for batch conversion (default: CPU-1)

Reserved flags (not currently used): `--canny`, `--epsilon`, `--bilateral`.

## Examples

```bash
# Single file
node dist/index.js ./logo.png -o svgs -k 10 --space lab --pre-blur

# Directory, parallel workers
node dist/index.js ./pngs -o svgs -k 12 --pre-blur --jobs 8

# Disable holes
node dist/index.js ./logo.png -o svgs --no-holes
```

## Development

```bash
npm install
npm run build
npm test
```

## Why this approach

- Perceptual LAB k-means clusters colors closer to human vision
- Optional smoothing + morphology produces cleaner contours
- Marching Squares + even-odd fill renders holes correctly
- Parallelization speeds up large batches

## License

MIT
