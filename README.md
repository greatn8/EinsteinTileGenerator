# EinsteinTileGenerator

A CUDA-accelerated experimental search tool for finding interesting **polyiamond monotile candidates** on the triangular lattice.

This project searches for connected, hole-free triangular-cell tile shapes, tests them for small periodic tilings, grows finite patches, and saves promising candidate tiles and SVG visualisations.

> Important: this program is a **finite-search candidate generator**, not a mathematical proof engine.
> A saved candidate is not proof of an aperiodic monotile or “einstein” tile. It means the tile survived the program’s finite tests and may be worth deeper investigation.

---

## Overview

The program generates random connected polyiamond shapes on the GPU, ranks them using a heuristic score, then validates selected shapes on the CPU.

For each candidate shape, the program can:

* Generate connected triangular-lattice tile shapes.
* Reject shapes with internal holes.
* Test for periodic tilings on finite torus boards.
* Grow finite greedy patches.
* Save candidate metadata to text files.
* Save SVG images of the tile and generated patches.
* Record candidate results in a CSV file.

The search is designed to find shapes that:

1. Can grow large non-overlapping patches.
2. Do not show a small periodic tiling during finite torus testing.
3. Are connected and hole-free.
4. May be worth deeper exact validation.

---

## Requirements

This project requires:

* Linux environment
* NVIDIA GPU with CUDA support
* CUDA compiler `nvcc`
* C++17 compiler support
* `make`

The program was developed and tested for NVIDIA A100-style CUDA hardware using:

```bash
nvcc -O3 -std=c++17 -arch=sm_80
```

For other NVIDIA GPUs, you may need to change the CUDA architecture flag in the `Makefile`.

Examples:

```bash
# A100
-arch=sm_80

# RTX 30-series
-arch=sm_86

# RTX 40-series
-arch=sm_89
```

---

## Files

Typical repository files:

```text
einstein_hunter_v3_fixed.cu   Main CUDA/C++ source file
Makefile                      Build file
README.md                     Project documentation
```

Generated output folders are not required to be committed.

---

## Build

Compile using:

```bash
make
```

Or manually:

```bash
nvcc -O3 -std=c++17 -arch=sm_80 einstein_hunter_v3_fixed.cu -o einstein_hunter_v3_fixed
```

---

## Quick Test Run

Use a smaller run first to confirm the program works:

```bash
./einstein_hunter_v3_fixed \
  --min 8 \
  --max 14 \
  --batch 65536 \
  --gpu-iters 1 \
  --cpu-checks 1024 \
  --period 10 \
  --nodes 200000 \
  --patch-radius 42 \
  --patch-trials 80 \
  --candidate-tiles 40 \
  --strong-tiles 120 \
  --out records_test
```

---

## Larger Search Run

For a more serious search:

```bash
./einstein_hunter_v3_fixed \
  --min 18 \
  --max 24 \
  --batch 131072 \
  --gpu-iters 4 \
  --cpu-checks 4096 \
  --period 18 \
  --nodes 2000000 \
  --patch-radius 80 \
  --patch-trials 256 \
  --candidate-tiles 120 \
  --strong-tiles 500 \
  --out records_einstein_v3_fixed
```

---

## Running in tmux

Long searches should be run inside `tmux` so they keep running after disconnecting.

Start a new session:

```bash
tmux new -s einstein_search
```

Run the program:

```bash
./einstein_hunter_v3_fixed \
  --min 18 \
  --max 24 \
  --batch 131072 \
  --gpu-iters 4 \
  --cpu-checks 4096 \
  --period 18 \
  --nodes 2000000 \
  --patch-radius 80 \
  --patch-trials 256 \
  --candidate-tiles 120 \
  --strong-tiles 500 \
  --out records_einstein_v3_fixed
```

Detach from tmux:

```text
Ctrl-b
d
```

Reattach later:

```bash
tmux attach -t einstein_search
```

---

## Output

The output directory contains:

```text
records.csv
candidate_0000001.txt
candidate_0000001_tile.svg
candidate_0000001_patch.svg
candidate_0000002.txt
candidate_0000002_tile.svg
candidate_0000002_patch.svg
...
```

### Candidate text files

Each candidate text file includes information such as:

```text
status
seed
cells
orientations_tested
canonical_key
periodic_found
periodic_W
periodic_H
periodic_limit_hit
torus_nodes
patch_max_tiles
patch_max_cells
normalized_cells
```

### Status meanings

```text
periodic
```

A periodic tiling was found on a tested finite torus. This candidate should usually be rejected.

```text
non_tiler_like
```

The tile did not grow a large patch in the greedy patch-growth test.

```text
candidate
```

The tile grew a reasonable patch and no tested small periodic tiling was found.

```text
strong_candidate
```

The tile grew a large patch and no tested small periodic tiling was found.

---

## Important Interpretation

A `strong_candidate` result does **not** prove the tile is an aperiodic monotile.

It only means:

* The tile grew a large finite patch.
* The program did not find a periodic tiling within the tested torus limits.
* The result may be worth deeper testing.

A real aperiodic monotile claim would require much stronger evidence, such as:

* Exhaustive proof methods
* SAT/SMT-based validation
* Substitution rule discovery
* Formal mathematical proof
* Independent verification

---

## Internal Hole Rejection

This version rejects shapes with internal missing triangular cells.

Earlier versions only required tile cells to be connected. That allowed shapes with internal one-triangle holes, which could produce visually impressive patch SVGs while still leaving permanent uncovered white gaps.

This fixed version applies an internal-hole check before validating and saving candidates.

That means the program now searches for connected, hole-free polyiamond shapes rather than merely connected shapes.

---

## Command Line Options

Common options:

```text
--min N                  Minimum number of triangular cells
--max N                  Maximum number of triangular cells
--batch N                GPU winners returned per epoch
--gpu-iters N            Random shapes searched per GPU thread
--cpu-checks N           CPU validations per epoch, 0 = all
--period N               Maximum finite torus width/height to test
--nodes N                DFS node limit per torus
--patch-radius N         Greedy patch growth radius
--patch-trials N         Number of greedy patch trials
--candidate-tiles N      Patch threshold for candidate status
--strong-tiles N         Patch threshold for strong candidate status
--allow-reflections 0/1  Include reflected tile orientations
--seed N                 Random seed
--out DIR                Output directory
```

Show help:

```bash
./einstein_hunter_v3_fixed --help
```

---

## Example Research Workflow

1. Run the generator with moderate settings.
2. Inspect `records.csv` for high `patch_tiles`.
3. Open the `_tile.svg` and `_patch.svg` files.
4. Reject visually obvious bad candidates.
5. Re-test promising candidates with a deeper validator. I'll hopefully publish that too on my github.
6. Increase torus period and node limits.
7. Look for repeatable candidates that survive multiple runs.

---

## Limitations

This program uses finite tests and heuristic search. It may miss periodic tilings that require larger periods than tested. It may also reject or fail to discover interesting tiles due to search bias, limited patch-growth strategy, or insufficient validation depth.

Patch growth is useful for finding promising shapes, but it is not equivalent to proving that a tile can tile the infinite plane.

Similarly, failure to find a periodic tiling is not proof that no periodic tiling exists.

---

