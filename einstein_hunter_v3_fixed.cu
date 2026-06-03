// CUDA Aperiodic Monotile Candidate Hunter v2
// ------------------------------------------------------------
// This is a finite-search candidate hunter, NOT a mathematical proof engine.
// It searches connected polyiamond monotiles on the triangular lattice.
// It uses the GPU to generate and heuristically score huge numbers of candidate shapes,
// then the CPU runs exact finite torus tests and greedy patch-growth tests.
//
// Compile:
//   nvcc -O3 -std=c++17 -arch=sm_80 einstein_hunter.cu -o einstein_hunter
//
// Example run on an A100:
//   ./einstein_hunter --min 8 --max 14 --batch 131072 --period 10 --nodes 200000 --patch-radius 42 --patch-trials 80 --out records_einstein_v1
//
// Important interpretation:
//   periodic        = exact periodic tiling found on a finite torus, so discard.
//   non_tiler_like  = did not grow much in greedy patch tests.
//   candidate       = grew patches and no small periodic tiling found.
//   strong_candidate= grew large patches and no small periodic tiling found.
//
// A true "einstein" claim still requires a formal proof/substitution/SAT proof.
// ------------------------------------------------------------

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MAX_CELLS 32

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err__ = (call);                                                       \
        if (err__ != cudaSuccess) {                                                       \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " -> "       \
                      << cudaGetErrorString(err__) << std::endl;                         \
            std::exit(1);                                                                 \
        }                                                                                 \
    } while (0)

namespace fs = std::filesystem;

static std::atomic<bool> g_stop(false);

void signal_handler(int) {
    g_stop.store(true);
}

struct Cell {
    int x;
    int y;
    int o; // 0 = upward triangle in rhombus (x,y), 1 = downward triangle in rhombus (x,y)
};

struct GShape {
    int n;
    int x[MAX_CELLS];
    int y[MAX_CELLS];
    int o[MAX_CELLS];
    uint64_t seed;
};

static inline bool operator<(const Cell& a, const Cell& b) {
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    return a.o < b.o;
}

static inline bool operator==(const Cell& a, const Cell& b) {
    return a.x == b.x && a.y == b.y && a.o == b.o;
}

static inline uint64_t pack_cell(int x, int y, int o) {
    // Pack signed 32-bit x/y safely into a 64-bit key.
    return (static_cast<uint64_t>(static_cast<uint32_t>(x)) << 33) ^
           (static_cast<uint64_t>(static_cast<uint32_t>(y)) << 1) ^
           static_cast<uint64_t>(o & 1);
}

// Triangular lattice adjacency.
// Up(x,y) has down-neighbours D(x,y), D(x-1,y), D(x,y-1).
// Down(x,y) has up-neighbours U(x,y), U(x+1,y), U(x,y+1).
static inline Cell neighbour(const Cell& c, int dir) {
    dir %= 3;
    if (c.o == 0) {
        if (dir == 0) return {c.x, c.y, 1};
        if (dir == 1) return {c.x - 1, c.y, 1};
        return {c.x, c.y - 1, 1};
    } else {
        if (dir == 0) return {c.x, c.y, 0};
        if (dir == 1) return {c.x + 1, c.y, 0};
        return {c.x, c.y + 1, 0};
    }
}

__device__ static inline uint64_t splitmix64_dev(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

__device__ static inline uint32_t rng32(uint64_t& s) {
    return static_cast<uint32_t>(splitmix64_dev(s) >> 32);
}

__device__ static inline void d_neighbour(int x, int y, int o, int dir, int* nx, int* ny, int* no) {
    dir %= 3;
    if (o == 0) {
        if (dir == 0) { *nx = x;     *ny = y;     *no = 1; return; }
        if (dir == 1) { *nx = x - 1; *ny = y;     *no = 1; return; }
                    { *nx = x;     *ny = y - 1; *no = 1; return; }
    } else {
        if (dir == 0) { *nx = x;     *ny = y;     *no = 0; return; }
        if (dir == 1) { *nx = x + 1; *ny = y;     *no = 0; return; }
                    { *nx = x;     *ny = y + 1; *no = 0; return; }
    }
}

__device__ static inline bool d_exists(const GShape& s, int x, int y, int o) {
    for (int i = 0; i < s.n; ++i) {
        if (s.x[i] == x && s.y[i] == y && s.o[i] == o) return true;
    }
    return false;
}

__device__ static inline GShape d_make_random_shape(uint64_t& s, int min_cells, int max_cells) {
    int span = max_cells - min_cells + 1;
    int target = min_cells + static_cast<int>(rng32(s) % static_cast<uint32_t>(span));
    if (target > MAX_CELLS) target = MAX_CELLS;

    GShape sh;
    sh.n = 1;
    sh.x[0] = 0;
    sh.y[0] = 0;
    sh.o[0] = 0;
    sh.seed = s;

    int attempts = 0;
    while (sh.n < target && attempts < 4096) {
        ++attempts;
        int base = static_cast<int>(rng32(s) % static_cast<uint32_t>(sh.n));
        int dir = static_cast<int>(rng32(s) % 3U);
        int nx, ny, no;
        d_neighbour(sh.x[base], sh.y[base], sh.o[base], dir, &nx, &ny, &no);
        if (!d_exists(sh, nx, ny, no)) {
            int j = sh.n++;
            sh.x[j] = nx;
            sh.y[j] = ny;
            sh.o[j] = no;
        }
    }
    return sh;
}

__device__ static inline int d_shape_heuristic_score(const GShape& sh, uint64_t& s) {
    int minx = sh.x[0], maxx = sh.x[0], miny = sh.y[0], maxy = sh.y[0];
    int up = 0, down = 0;
    int perimeter = 0;
    int contacts = 0;

    for (int i = 0; i < sh.n; ++i) {
        minx = min(minx, sh.x[i]); maxx = max(maxx, sh.x[i]);
        miny = min(miny, sh.y[i]); maxy = max(maxy, sh.y[i]);
        if (sh.o[i] == 0) ++up; else ++down;
        int local_contacts = 0;
        for (int d = 0; d < 3; ++d) {
            int nx, ny, no;
            d_neighbour(sh.x[i], sh.y[i], sh.o[i], d, &nx, &ny, &no);
            if (d_exists(sh, nx, ny, no)) ++local_contacts;
            else ++perimeter;
        }
        contacts += local_contacts;
    }

    int width = maxx - minx + 1;
    int height = maxy - miny + 1;
    int bbox_area = width * height * 2;
    int holes_or_sprawl_penalty = max(0, bbox_area - sh.n * 3);
    int balance_penalty = abs(up - down);

    // This is only a prefilter. It tries to favour non-trivial, jagged, asymmetric-enough
    // connected polyiamonds that are neither tiny blobs nor ridiculous spaghetti.
    int score = 0;
    score += sh.n * 200;
    score += perimeter * 65;
    score += contacts * 15;
    score -= holes_or_sprawl_penalty * 18;
    score -= balance_penalty * 9;
    score -= abs(width - height) * 12;
    score += static_cast<int>(rng32(s) & 127U); // tie-breaking diversity
    return score;
}

__global__ void generate_shapes_kernel(GShape* out,
                                       int* scores,
                                       int batch,
                                       int min_cells,
                                       int max_cells,
                                       int gpu_iters,
                                       uint64_t global_seed,
                                       uint64_t epoch) {
    int tid = blockDim.x * blockIdx.x + threadIdx.x;
    if (tid >= batch) return;

    uint64_t s = global_seed ^ (0xD1B54A32D192ED03ULL * static_cast<uint64_t>(tid + 1)) ^
                 (0xABC98388FB8FAC03ULL * static_cast<uint64_t>(epoch + 1));

    int best_score = -2147483647;
    GShape best = d_make_random_shape(s, min_cells, max_cells);

    gpu_iters = max(1, gpu_iters);
    for (int it = 0; it < gpu_iters; ++it) {
        GShape sh = d_make_random_shape(s, min_cells, max_cells);
        int sc = d_shape_heuristic_score(sh, s);
        if (sc > best_score) {
            best_score = sc;
            best = sh;
        }
    }

    out[tid] = best;
    scores[tid] = best_score;
}

static std::vector<Cell> to_host_shape(const GShape& g) {
    std::vector<Cell> v;
    v.reserve(g.n);
    for (int i = 0; i < g.n; ++i) v.push_back({g.x[i], g.y[i], g.o[i]});
    return v;
}

static std::vector<Cell> normalize_cells(std::vector<Cell> v) {
    if (v.empty()) return v;
    int minx = v[0].x, miny = v[0].y;
    for (const auto& c : v) {
        minx = std::min(minx, c.x);
        miny = std::min(miny, c.y);
    }
    for (auto& c : v) {
        c.x -= minx;
        c.y -= miny;
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

static std::string key_of_cells(const std::vector<Cell>& v) {
    std::ostringstream oss;
    oss << v.size() << ":";
    for (const auto& c : v) oss << c.x << "," << c.y << "," << c.o << ";";
    return oss.str();
}

using V2 = std::pair<int,int>;

static std::array<V2,3> vertices_of_cell(const Cell& c) {
    if (c.o == 0) {
        return { V2{c.x, c.y}, V2{c.x + 1, c.y}, V2{c.x, c.y + 1} };
    }
    return { V2{c.x + 1, c.y + 1}, V2{c.x + 1, c.y}, V2{c.x, c.y + 1} };
}

static V2 rotate60_once(V2 p) {
    // Axial triangular-lattice coordinate rotation by +60 degrees.
    // e1 -> e2, e2 -> e2 - e1.
    int a = p.first;
    int b = p.second;
    return {-b, a + b};
}

static V2 transform_vertex(V2 p, int rot, bool reflect) {
    // Reflection across line x=y followed by rot*60 degrees.
    if (reflect) std::swap(p.first, p.second);
    for (int i = 0; i < rot; ++i) p = rotate60_once(p);
    return p;
}

static bool same_vertex_set(std::array<V2,3> a, std::array<V2,3> b) {
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return a == b;
}

static Cell cell_from_vertices(std::array<V2,3> vs) {
    int minx = vs[0].first, miny = vs[0].second;
    for (auto p : vs) {
        minx = std::min(minx, p.first);
        miny = std::min(miny, p.second);
    }
    Cell u{minx, miny, 0};
    if (same_vertex_set(vs, vertices_of_cell(u))) return u;
    Cell d{minx, miny, 1};
    if (same_vertex_set(vs, vertices_of_cell(d))) return d;

    // Should not happen for valid triangular-lattice symmetries.
    std::cerr << "Internal transform error: triangle did not map to a cell.\n";
    std::exit(2);
}

static std::vector<Cell> transform_shape(const std::vector<Cell>& shape, int rot, bool reflect) {
    std::vector<Cell> out;
    out.reserve(shape.size());
    for (const auto& c : shape) {
        auto vs = vertices_of_cell(c);
        for (auto& p : vs) p = transform_vertex(p, rot, reflect);
        out.push_back(cell_from_vertices(vs));
    }
    return normalize_cells(out);
}

static std::vector<std::vector<Cell>> all_orientations(const std::vector<Cell>& shape, bool allow_reflections) {
    std::vector<std::vector<Cell>> result;
    std::unordered_set<std::string> seen;
    for (int ref = 0; ref <= (allow_reflections ? 1 : 0); ++ref) {
        for (int rot = 0; rot < 6; ++rot) {
            auto t = transform_shape(shape, rot, ref != 0);
            std::string k = key_of_cells(t);
            if (seen.insert(k).second) result.push_back(std::move(t));
        }
    }
    return result;
}

static std::string canonical_key(const std::vector<Cell>& shape, bool allow_reflections) {
    std::string best;
    bool first = true;
    for (const auto& ori : all_orientations(shape, allow_reflections)) {
        std::string k = key_of_cells(ori);
        if (first || k < best) {
            best = k;
            first = false;
        }
    }
    return best;
}

static bool connected_shape(const std::vector<Cell>& shape) {
    if (shape.empty()) return false;
    std::unordered_set<uint64_t> S;
    for (const auto& c : shape) S.insert(pack_cell(c.x, c.y, c.o));
    std::vector<Cell> stack{shape[0]};
    std::unordered_set<uint64_t> seen;
    seen.insert(pack_cell(shape[0].x, shape[0].y, shape[0].o));
    while (!stack.empty()) {
        Cell c = stack.back();
        stack.pop_back();
        for (int d = 0; d < 3; ++d) {
            Cell n = neighbour(c, d);
            uint64_t k = pack_cell(n.x, n.y, n.o);
            if (S.count(k) && !seen.count(k)) {
                seen.insert(k);
                stack.push_back(n);
            }
        }
    }
    return seen.size() == shape.size();
}

static int mod_pos(int a, int m) {
    int r = a % m;
    return r < 0 ? r + m : r;
}

struct Placement {
    std::vector<uint64_t> bits;
    std::vector<int> cells;
};

static inline int torus_index(int x, int y, int o, int W, int H) {
    x = mod_pos(x, W);
    y = mod_pos(y, H);
    return ((y * W + x) << 1) | (o & 1);
}

static inline bool bit_is_set(const std::vector<uint64_t>& b, int idx) {
    return (b[static_cast<size_t>(idx) >> 6] >> (idx & 63)) & 1ULL;
}

static inline void set_bit(std::vector<uint64_t>& b, int idx) {
    b[static_cast<size_t>(idx) >> 6] |= (1ULL << (idx & 63));
}

static inline bool no_overlap(const std::vector<uint64_t>& a, const std::vector<uint64_t>& p) {
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] & p[i]) return false;
    }
    return true;
}

static int first_uncovered(const std::vector<uint64_t>& occ, int nbits) {
    int words = static_cast<int>(occ.size());
    for (int w = 0; w < words; ++w) {
        uint64_t full = ~occ[w];
        if (w == words - 1 && (nbits & 63)) {
            uint64_t mask = (1ULL << (nbits & 63)) - 1ULL;
            full &= mask;
        }
        if (full) {
            return w * 64 + __builtin_ctzll(full);
        }
    }
    return -1;
}

struct ExactStats {
    bool found = false;
    bool limit_hit = false;
    uint64_t nodes = 0;
};

static bool exact_cover_dfs(const std::vector<std::vector<int>>& cover,
                            const std::vector<Placement>& placements,
                            std::vector<uint64_t>& occ,
                            int nbits,
                            uint64_t max_nodes,
                            ExactStats& stats) {
    if (++stats.nodes > max_nodes) {
        stats.limit_hit = true;
        return false;
    }

    int u = first_uncovered(occ, nbits);
    if (u < 0) {
        stats.found = true;
        return true;
    }

    const auto& choices = cover[u];
    for (int pi : choices) {
        const Placement& p = placements[pi];
        if (!no_overlap(occ, p.bits)) continue;
        for (size_t w = 0; w < occ.size(); ++w) occ[w] |= p.bits[w];
        if (exact_cover_dfs(cover, placements, occ, nbits, max_nodes, stats)) return true;
        for (size_t w = 0; w < occ.size(); ++w) occ[w] &= ~p.bits[w];
        if (stats.limit_hit) return false;
    }
    return false;
}

static ExactStats torus_tiles_exact(const std::vector<std::vector<Cell>>& orientations,
                                    int W,
                                    int H,
                                    uint64_t max_nodes) {
    ExactStats stats;
    if (orientations.empty()) return stats;
    int n = static_cast<int>(orientations[0].size());
    int board_cells = 2 * W * H;
    if (board_cells % n != 0) return stats;

    int nwords = (board_cells + 63) / 64;
    std::vector<Placement> placements;
    placements.reserve(orientations.size() * W * H);
    std::vector<std::vector<int>> cover(static_cast<size_t>(board_cells));

    for (const auto& ori : orientations) {
        for (int tx = 0; tx < W; ++tx) {
            for (int ty = 0; ty < H; ++ty) {
                Placement p;
                p.bits.assign(static_cast<size_t>(nwords), 0ULL);
                p.cells.reserve(ori.size());
                bool ok = true;
                for (const auto& c : ori) {
                    int idx = torus_index(c.x + tx, c.y + ty, c.o, W, H);
                    if (bit_is_set(p.bits, idx)) { ok = false; break; } // self-overlap after wrap
                    set_bit(p.bits, idx);
                    p.cells.push_back(idx);
                }
                if (!ok) continue;
                int pi = static_cast<int>(placements.size());
                for (int idx : p.cells) cover[idx].push_back(pi);
                placements.push_back(std::move(p));
            }
        }
    }

    std::vector<uint64_t> occ(static_cast<size_t>(nwords), 0ULL);
    exact_cover_dfs(cover, placements, occ, board_cells, max_nodes, stats);
    return stats;
}

struct PeriodicResult {
    bool found = false;
    bool any_limit = false;
    int W = 0;
    int H = 0;
    uint64_t total_nodes = 0;
};

static PeriodicResult search_periodic_tori(const std::vector<std::vector<Cell>>& orientations,
                                           int max_period,
                                           uint64_t max_nodes_per_torus) {
    PeriodicResult r;
    for (int W = 2; W <= max_period; ++W) {
        for (int H = 2; H <= max_period; ++H) {
            int area = 2 * W * H;
            int n = static_cast<int>(orientations[0].size());
            if (area % n != 0) continue;
            ExactStats s = torus_tiles_exact(orientations, W, H, max_nodes_per_torus);
            r.total_nodes += s.nodes;
            if (s.limit_hit) r.any_limit = true;
            if (s.found) {
                r.found = true;
                r.W = W;
                r.H = H;
                return r;
            }
        }
    }
    return r;
}

struct PatchResult {
    int max_tiles = 1;
    int max_cells = 0;
    std::vector<Cell> best_occupied;
    std::vector<std::vector<Cell>> best_tiles;
};

static bool placement_fits(const std::vector<Cell>& ori,
                           int tx,
                           int ty,
                           int radius,
                           const std::unordered_set<uint64_t>& occupied) {
    for (const auto& c : ori) {
        int x = c.x + tx;
        int y = c.y + ty;
        if (std::abs(x) > radius || std::abs(y) > radius || std::abs(x + y) > radius * 2) return false;
        if (occupied.count(pack_cell(x, y, c.o))) return false;
    }
    return true;
}

static std::vector<Cell> translate_placement(const std::vector<Cell>& ori,
                                           int tx,
                                           int ty) {
    std::vector<Cell> placed;
    placed.reserve(ori.size());
    for (const auto& c : ori) placed.push_back(Cell{c.x + tx, c.y + ty, c.o});
    return placed;
}

static void add_placement(const std::vector<Cell>& ori,
                          int tx,
                          int ty,
                          std::unordered_set<uint64_t>& occupied,
                          std::vector<Cell>& occ_list) {
    for (const auto& c : ori) {
        Cell z{c.x + tx, c.y + ty, c.o};
        uint64_t k = pack_cell(z.x, z.y, z.o);
        if (occupied.insert(k).second) occ_list.push_back(z);
    }
}

static PatchResult greedy_patch_growth(const std::vector<std::vector<Cell>>& orientations,
                                        int radius,
                                        int trials,
                                        uint64_t seed) {
    PatchResult best;
    if (orientations.empty()) return best;
    std::mt19937_64 rng(seed);
    int n = static_cast<int>(orientations[0].size());
    best.max_cells = n;

    for (int t = 0; t < trials; ++t) {
        std::unordered_set<uint64_t> occupied;
        occupied.reserve(8192);
        std::vector<Cell> occ_list;
        occ_list.reserve(8192);
        std::vector<std::vector<Cell>> placed_tile_cells;
        placed_tile_cells.reserve(2048);

        int start_ori = static_cast<int>(rng() % orientations.size());
        add_placement(orientations[start_ori], 0, 0, occupied, occ_list);
        placed_tile_cells.push_back(translate_placement(orientations[start_ori], 0, 0));
        int placed_tiles = 1;

        int failed_streak = 0;
        int max_steps = radius * radius * 20;
        for (int step = 0; step < max_steps && failed_streak < 4000; ++step) {
            if (occ_list.empty()) break;
            const Cell base = occ_list[static_cast<size_t>(rng() % occ_list.size())];
            Cell target = neighbour(base, static_cast<int>(rng() % 3));
            if (occupied.count(pack_cell(target.x, target.y, target.o))) {
                ++failed_streak;
                continue;
            }

            bool placed = false;
            int ori_start = static_cast<int>(rng() % orientations.size());
            for (size_t oi0 = 0; oi0 < orientations.size() && !placed; ++oi0) {
                const auto& ori = orientations[(ori_start + oi0) % orientations.size()];
                int cell_start = static_cast<int>(rng() % ori.size());
                for (size_t ci0 = 0; ci0 < ori.size(); ++ci0) {
                    const Cell& anchor = ori[(cell_start + ci0) % ori.size()];
                    if (anchor.o != target.o) continue;
                    int tx = target.x - anchor.x;
                    int ty = target.y - anchor.y;
                    if (placement_fits(ori, tx, ty, radius, occupied)) {
                        add_placement(ori, tx, ty, occupied, occ_list);
                        placed_tile_cells.push_back(translate_placement(ori, tx, ty));
                        ++placed_tiles;
                        failed_streak = 0;
                        placed = true;
                        break;
                    }
                }
            }
            if (!placed) ++failed_streak;
        }

        if (placed_tiles > best.max_tiles) {
            best.max_tiles = placed_tiles;
            best.max_cells = static_cast<int>(occ_list.size());
            best.best_occupied = occ_list;
            best.best_tiles = placed_tile_cells;
        }
    }
    return best;
}

static std::pair<double,double> lattice_to_xy(int a, int b) {
    static const double SQ3 = std::sqrt(3.0);
    return {static_cast<double>(a) + 0.5 * static_cast<double>(b),
            (SQ3 * 0.5) * static_cast<double>(b)};
}

static void write_svg_cells(const std::vector<Cell>& cells, const fs::path& file, const std::string& title) {
    if (cells.empty()) return;
    double minx = 1e100, miny = 1e100, maxx = -1e100, maxy = -1e100;
    std::vector<std::array<std::pair<double,double>,3>> polys;
    polys.reserve(cells.size());
    for (const auto& c : cells) {
        auto vs = vertices_of_cell(c);
        std::array<std::pair<double,double>,3> poly;
        for (int i = 0; i < 3; ++i) {
            poly[i] = lattice_to_xy(vs[i].first, vs[i].second);
            minx = std::min(minx, poly[i].first);
            miny = std::min(miny, poly[i].second);
            maxx = std::max(maxx, poly[i].first);
            maxy = std::max(maxy, poly[i].second);
        }
        polys.push_back(poly);
    }

    double scale = 24.0;
    double pad = 20.0;
    double W = (maxx - minx) * scale + 2 * pad;
    double H = (maxy - miny) * scale + 2 * pad + 20;

    std::ofstream out(file);
    out << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W << "' height='" << H
        << "' viewBox='0 0 " << W << " " << H << "'>\n";
    out << "<rect width='100%' height='100%' fill='white'/>\n";
    out << "<text x='10' y='16' font-size='12' font-family='monospace'>" << title << "</text>\n";
    for (const auto& p : polys) {
        out << "<polygon points='";
        for (int i = 0; i < 3; ++i) {
            double x = (p[i].first - minx) * scale + pad;
            double y = (maxy - p[i].second) * scale + pad + 20;
            out << x << "," << y << " ";
        }
        out << "' fill='none' stroke='black' stroke-width='1.2'/>\n";
    }
    out << "</svg>\n";
}


static std::string palette_color(size_t idx) {
    static const std::array<std::string, 20> palette = {
        "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
        "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
        "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
        "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF"
    };
    return palette[idx % palette.size()];
}

static void write_svg_patch_tiles(const std::vector<std::vector<Cell>>& tiles,
                                  const fs::path& file,
                                  const std::string& title) {
    if (tiles.empty()) return;

    double minx = 1e100, miny = 1e100, maxx = -1e100, maxy = -1e100;
    std::vector<std::vector<std::array<std::pair<double,double>,3>>> tile_polys;
    tile_polys.reserve(tiles.size());

    for (const auto& tile : tiles) {
        std::vector<std::array<std::pair<double,double>,3>> polys;
        polys.reserve(tile.size());

        for (const auto& c : tile) {
            auto vs = vertices_of_cell(c);
            std::array<std::pair<double,double>,3> poly;

            for (int i = 0; i < 3; ++i) {
                poly[i] = lattice_to_xy(vs[i].first, vs[i].second);
                minx = std::min(minx, poly[i].first);
                miny = std::min(miny, poly[i].second);
                maxx = std::max(maxx, poly[i].first);
                maxy = std::max(maxy, poly[i].second);
            }

            polys.push_back(poly);
        }

        tile_polys.push_back(std::move(polys));
    }

    double scale = 24.0;
    double pad = 20.0;
    double W = (maxx - minx) * scale + 2 * pad;
    double H = (maxy - miny) * scale + 2 * pad + 20;

    std::ofstream out(file);
    out << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W << "' height='" << H
        << "' viewBox='0 0 " << W << " " << H << "'>\n";
    out << "<rect width='100%' height='100%' fill='white'/>\n";
    out << "<text x='10' y='16' font-size='12' font-family='monospace'>" << title << "</text>\n";

    for (size_t ti = 0; ti < tile_polys.size(); ++ti) {
        const std::string fill = palette_color(ti);

        for (const auto& p : tile_polys[ti]) {
            out << "<polygon points='";

            for (int i = 0; i < 3; ++i) {
                double x = (p[i].first - minx) * scale + pad;
                double y = (maxy - p[i].second) * scale + pad + 20;
                out << x << "," << y << " ";
            }

            out << "' fill='" << fill
                << "' fill-opacity='0.72' stroke='black' stroke-width='1.0'/>\n";
        }
    }

    out << "</svg>\n";
}


struct Config {
    int min_cells = 8;
    int max_cells = 14;
    int batch = 65536;
    int gpu_iters = 1;
    int cpu_checks = 0; // 0 = check all returned GPU candidates
    int period = 10;
    uint64_t nodes = 200000;
    int patch_radius = 36;
    int patch_trials = 64;
    int strong_tiles = 120;
    int candidate_tiles = 40;
    bool allow_reflections = true;
    uint64_t seed = 0x123456789abcdef0ULL;
    std::string out_dir = "records_einstein_v1";
};

static bool parse_int(const char* s, int& v) {
    char* end = nullptr;
    long x = std::strtol(s, &end, 10);
    if (!end || *end != '\0') return false;
    v = static_cast<int>(x);
    return true;
}

static bool parse_u64(const char* s, uint64_t& v) {
    char* end = nullptr;
    unsigned long long x = std::strtoull(s, &end, 10);
    if (!end || *end != '\0') return false;
    v = static_cast<uint64_t>(x);
    return true;
}

static Config parse_args(int argc, char** argv) {
    Config c;
    c.seed = static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count());
    for (int i = 1; i < argc; ++i) {
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };
        std::string a = argv[i];
        if (a == "--min") parse_int(need("--min"), c.min_cells);
        else if (a == "--max") parse_int(need("--max"), c.max_cells);
        else if (a == "--batch") parse_int(need("--batch"), c.batch);
        else if (a == "--gpu-iters") parse_int(need("--gpu-iters"), c.gpu_iters);
        else if (a == "--cpu-checks") parse_int(need("--cpu-checks"), c.cpu_checks);
        else if (a == "--period") parse_int(need("--period"), c.period);
        else if (a == "--nodes") parse_u64(need("--nodes"), c.nodes);
        else if (a == "--patch-radius") parse_int(need("--patch-radius"), c.patch_radius);
        else if (a == "--patch-trials") parse_int(need("--patch-trials"), c.patch_trials);
        else if (a == "--strong-tiles") parse_int(need("--strong-tiles"), c.strong_tiles);
        else if (a == "--candidate-tiles") parse_int(need("--candidate-tiles"), c.candidate_tiles);
        else if (a == "--allow-reflections") {
            int x = 1; parse_int(need("--allow-reflections"), x); c.allow_reflections = (x != 0);
        }
        else if (a == "--seed") parse_u64(need("--seed"), c.seed);
        else if (a == "--out") c.out_dir = need("--out");
        else if (a == "--help" || a == "-h") {
            std::cout << "CUDA Aperiodic Monotile Candidate Hunter v2\n"
                      << "Options:\n"
                      << "  --min N                  minimum triangular cells [8]\n"
                      << "  --max N                  maximum triangular cells [14], max 32\n"
                      << "  --batch N                GPU winners returned per epoch [65536]\n"
                      << "  --gpu-iters N            random shapes searched per GPU thread [1]\n"
                      << "  --cpu-checks N           CPU validations per epoch, 0=all [0]\n"
                      << "  --period N               max finite torus W/H to test [10]\n"
                      << "  --nodes N                DFS node limit per torus [200000]\n"
                      << "  --patch-radius N         greedy patch radius [36]\n"
                      << "  --patch-trials N         greedy patch trials [64]\n"
                      << "  --candidate-tiles N      weak candidate patch threshold [40]\n"
                      << "  --strong-tiles N         strong candidate patch threshold [120]\n"
                      << "  --allow-reflections 0/1  include reflected copies in tests [1]\n"
                      << "  --seed N                 random seed [time]\n"
                      << "  --out DIR                output directory [records_einstein_v1]\n";
            std::exit(0);
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            std::exit(1);
        }
    }
    if (c.min_cells < 1) c.min_cells = 1;
    if (c.max_cells > MAX_CELLS) c.max_cells = MAX_CELLS;
    if (c.max_cells < c.min_cells) std::swap(c.max_cells, c.min_cells);
    if (c.batch < 1) c.batch = 1;
    if (c.gpu_iters < 1) c.gpu_iters = 1;
    if (c.cpu_checks < 0) c.cpu_checks = 0;
    return c;
}

struct ValidationReport {
    std::string status;
    PeriodicResult periodic;
    PatchResult patch;
    int orientation_count = 0;
};

static ValidationReport validate_candidate(const std::vector<Cell>& shape,
                                           bool allow_reflections,
                                           int max_period,
                                           uint64_t nodes,
                                           int patch_radius,
                                           int patch_trials,
                                           int candidate_tiles,
                                           int strong_tiles,
                                           uint64_t seed) {
    ValidationReport rep;
    auto orientations = all_orientations(shape, allow_reflections);
    rep.orientation_count = static_cast<int>(orientations.size());

    rep.periodic = search_periodic_tori(orientations, max_period, nodes);
    if (rep.periodic.found) {
        rep.status = "periodic";
        return rep;
    }

    rep.patch = greedy_patch_growth(orientations, patch_radius, patch_trials, seed);
    if (rep.patch.max_tiles >= strong_tiles) rep.status = "strong_candidate";
    else if (rep.patch.max_tiles >= candidate_tiles) rep.status = "candidate";
    else rep.status = "non_tiler_like";
    return rep;
}

static std::string now_string() {
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::ostringstream oss;
    oss << std::put_time(&tm, "%Y-%m-%d_%H-%M-%S");
    return oss.str();
}

static void save_candidate(const fs::path& dir,
                           int id,
                           const std::vector<Cell>& shape,
                           const std::string& key,
                           const ValidationReport& rep,
                           uint64_t seed) {
    fs::create_directories(dir);
    std::ostringstream base;
    base << "candidate_" << std::setw(7) << std::setfill('0') << id;
    fs::path txt = dir / (base.str() + ".txt");
    fs::path tile_svg = dir / (base.str() + "_tile.svg");
    fs::path patch_svg = dir / (base.str() + "_patch.svg");

    std::ofstream out(txt);
    out << "status: " << rep.status << "\n";
    out << "note: finite tests only; this is not a proof of being an einstein tile.\n";
    out << "seed: " << seed << "\n";
    out << "cells: " << shape.size() << "\n";
    out << "orientations_tested: " << rep.orientation_count << "\n";
    out << "canonical_key: " << key << "\n";
    out << "periodic_found: " << (rep.periodic.found ? 1 : 0) << "\n";
    out << "periodic_W: " << rep.periodic.W << "\n";
    out << "periodic_H: " << rep.periodic.H << "\n";
    out << "periodic_limit_hit: " << (rep.periodic.any_limit ? 1 : 0) << "\n";
    out << "torus_nodes: " << rep.periodic.total_nodes << "\n";
    out << "patch_max_tiles: " << rep.patch.max_tiles << "\n";
    out << "patch_max_cells: " << rep.patch.max_cells << "\n";
    out << "\nnormalized_cells x y orientation:\n";
    for (const auto& c : shape) out << c.x << " " << c.y << " " << c.o << "\n";

    write_svg_cells(shape, tile_svg, rep.status + " tile cells=" + std::to_string(shape.size()));
    if (!rep.patch.best_tiles.empty()) {
        write_svg_patch_tiles(rep.patch.best_tiles, patch_svg,
                              rep.status + " greedy patch tiles=" + std::to_string(rep.patch.max_tiles));
    } else if (!rep.patch.best_occupied.empty()) {
        write_svg_cells(rep.patch.best_occupied, patch_svg,
                        rep.status + " greedy patch tiles=" + std::to_string(rep.patch.max_tiles));
    }
}

int main(int argc, char** argv) {
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    Config cfg = parse_args(argc, argv);
    fs::path out_dir(cfg.out_dir);
    fs::create_directories(out_dir);

    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    std::cout << "\nCUDA Aperiodic Monotile Candidate Hunter v2\n";
    std::cout << "Device             : " << prop.name << "\n";
    std::cout << "Shape family       : connected polyiamonds on triangular lattice\n";
    std::cout << "Cell range         : " << cfg.min_cells << ".." << cfg.max_cells << " triangles\n";
    std::cout << "Batch              : " << cfg.batch << " GPU winners/epoch\n";
    std::cout << "GPU iters/thread   : " << cfg.gpu_iters << " random shapes searched before returning one winner\n";
    std::cout << "CPU checks/epoch   : " << (cfg.cpu_checks == 0 ? std::string("all") : std::to_string(cfg.cpu_checks)) << "\n";
    std::cout << "Finite torus test  : periods up to " << cfg.period << "x" << cfg.period
              << ", node limit " << cfg.nodes << " per torus\n";
    std::cout << "Patch growth       : radius " << cfg.patch_radius << ", trials " << cfg.patch_trials << "\n";
    std::cout << "Reflections allowed: " << (cfg.allow_reflections ? "yes" : "no") << "\n";
    std::cout << "Output             : " << cfg.out_dir << "\n";
    std::cout << "Important          : finite candidate search only, not an einstein proof.\n\n";

    GShape* d_shapes = nullptr;
    int* d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_shapes, sizeof(GShape) * static_cast<size_t>(cfg.batch)));
    CUDA_CHECK(cudaMalloc(&d_scores, sizeof(int) * static_cast<size_t>(cfg.batch)));
    std::vector<GShape> h_shapes(static_cast<size_t>(cfg.batch));
    std::vector<int> h_scores(static_cast<size_t>(cfg.batch));
    std::vector<int> order(static_cast<size_t>(cfg.batch));

    fs::path csv_path = out_dir / "records.csv";
    bool csv_exists = fs::exists(csv_path);
    std::ofstream csv(csv_path, std::ios::app);
    if (!csv_exists) {
        csv << "time,epoch,candidate_id,status,n,orientations,periodic,W,H,limit_hit,torus_nodes,patch_tiles,patch_cells,key\n";
    }

    std::unordered_set<std::string> seen;
    seen.reserve(1 << 20);

    uint64_t epoch = 0;
    uint64_t generated_total = 0;
    uint64_t unique_total = 0;
    int saved_id = 0;
    int best_patch_tiles = 0;
    auto start = std::chrono::steady_clock::now();
    auto last_print = start;

    while (!g_stop.load()) {
        int threads = 256;
        int blocks = (cfg.batch + threads - 1) / threads;
        generate_shapes_kernel<<<blocks, threads>>>(d_shapes, d_scores, cfg.batch, cfg.min_cells, cfg.max_cells, cfg.gpu_iters, cfg.seed, epoch);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_shapes.data(), d_shapes, sizeof(GShape) * static_cast<size_t>(cfg.batch), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores, sizeof(int) * static_cast<size_t>(cfg.batch), cudaMemcpyDeviceToHost));

        generated_total += static_cast<uint64_t>(cfg.batch) * static_cast<uint64_t>(cfg.gpu_iters);
        for (int i = 0; i < cfg.batch; ++i) order[static_cast<size_t>(i)] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return h_scores[static_cast<size_t>(a)] > h_scores[static_cast<size_t>(b)]; });
        int unique_epoch = 0;
        int checked_epoch = 0;
        int saved_epoch = 0;

        int processed_epoch = 0;
        int loop_limit = (cfg.cpu_checks == 0) ? cfg.batch : std::min(cfg.cpu_checks, cfg.batch);
        for (int rank = 0; rank < loop_limit && !g_stop.load(); ++rank) {
            int i = order[static_cast<size_t>(rank)];
            ++processed_epoch;
            auto shape = normalize_cells(to_host_shape(h_shapes[static_cast<size_t>(i)]));
            if (shape.size() < static_cast<size_t>(cfg.min_cells)) continue;
            if (!connected_shape(shape)) continue;

            std::string key = canonical_key(shape, cfg.allow_reflections);
            if (!seen.insert(key).second) continue;
            ++unique_epoch;
            ++unique_total;

            // Only deeply validate new shapes. This is deliberately CPU-side and exact/finite.
            ++checked_epoch;
            uint64_t vseed = cfg.seed ^ h_shapes[static_cast<size_t>(i)].seed ^ (epoch * 0x9E3779B97F4A7C15ULL);
            ValidationReport rep = validate_candidate(shape,
                                                      cfg.allow_reflections,
                                                      cfg.period,
                                                      cfg.nodes,
                                                      cfg.patch_radius,
                                                      cfg.patch_trials,
                                                      cfg.candidate_tiles,
                                                      cfg.strong_tiles,
                                                      vseed);

            bool save = (rep.status == "candidate" || rep.status == "strong_candidate");
            if (rep.patch.max_tiles > best_patch_tiles && rep.status != "periodic") {
                best_patch_tiles = rep.patch.max_tiles;
                save = true;
            }

            if (save) {
                ++saved_epoch;
                ++saved_id;
                save_candidate(out_dir, saved_id, shape, key, rep, vseed);
                csv << now_string() << "," << epoch << "," << saved_id << ","
                    << rep.status << "," << shape.size() << "," << rep.orientation_count << ","
                    << (rep.periodic.found ? 1 : 0) << "," << rep.periodic.W << "," << rep.periodic.H << ","
                    << (rep.periodic.any_limit ? 1 : 0) << "," << rep.periodic.total_nodes << ","
                    << rep.patch.max_tiles << "," << rep.patch.max_cells << ",\"" << key << "\"\n";
                csv.flush();

                std::cout << "NEW " << rep.status
                          << " id=" << saved_id
                          << " n=" << shape.size()
                          << " patch_tiles=" << rep.patch.max_tiles
                          << " torus=" << (rep.periodic.found ? "periodic" : "none_found")
                          << " key=" << key.substr(0, std::min<size_t>(70, key.size())) << "...\n";
            }
        }

        ++epoch;
        auto now = std::chrono::steady_clock::now();
        double since_print = std::chrono::duration<double>(now - last_print).count();
        if (since_print >= 5.0) {
            double elapsed = std::chrono::duration<double>(now - start).count();
            double gen_per_sec = static_cast<double>(generated_total) / std::max(0.001, elapsed);
            std::cout << "epoch=" << epoch
                      << " generated=" << generated_total
                      << " unique=" << unique_total
                      << " seen=" << seen.size()
                      << " gpu_shapes=" << std::fixed << std::setprecision(1) << gen_per_sec << "/s"
                      << " best_patch_tiles=" << best_patch_tiles
                      << " last_unique=" << unique_epoch
                      << " last_checked=" << checked_epoch
                      << " last_saved=" << saved_epoch
                      << "\n";
            last_print = now;
        }
    }

    std::cout << "\nStopping cleanly. Generated " << generated_total << " shapes, unique " << unique_total << ".\n";
    CUDA_CHECK(cudaFree(d_shapes));
    CUDA_CHECK(cudaFree(d_scores));
    return 0;
}
