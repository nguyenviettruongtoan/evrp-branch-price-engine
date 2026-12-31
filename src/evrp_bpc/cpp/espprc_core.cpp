#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double kEps = 1e-9;
constexpr double kInf = 1e30;

// Deterministic SplitMix64 + Xoshiro256** PRNG for reproducible Monte Carlo replay.
struct Rng {
    uint64_t s[4];

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    explicit Rng(uint64_t seed) {
        uint64_t x = seed + 0x123456789abcdef0ULL;
        for (int i = 0; i < 4; ++i) {
            s[i] = splitmix64(x);
        }
    }

    static inline uint64_t rotl(uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    uint64_t next_u64() {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    bool has_spare = false;
    double spare = 0.0;

    double normal01() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        double u1 = std::max(uniform01(), 1e-12);
        double u2 = uniform01();
        double r = std::sqrt(-2.0 * std::log(u1));
        double theta = 6.28318530717958647692 * u2;
        spare = r * std::sin(theta);
        has_spare = true;
        return r * std::cos(theta);
    }
};

// Piecewise-linear concave CC-CV charging envelope:
// bps_kwh: breakpoints [0, b1, b2, ..., B_cap] (size K+1)
// rates_kw: constant charging power on [bps[k], bps[k+1]] (size K)
inline double cccv_time_from_zero(
    double q_kwh,
    const std::vector<double>& bps_kwh,
    const std::vector<double>& rates_kw,
    bool linear_mode
) {
    if (q_kwh <= 0.0) return 0.0;
    const double b_cap = bps_kwh.back();
    const double q = std::min(q_kwh, b_cap);
    if (linear_mode) {
        double total_t = 0.0;
        for (size_t k = 0; k < rates_kw.size(); ++k) {
            total_t += (bps_kwh[k + 1] - bps_kwh[k]) / rates_kw[k];
        }
        return total_t * (q / b_cap);
    }
    double t = 0.0;
    for (size_t k = 0; k < rates_kw.size(); ++k) {
        if (q <= bps_kwh[k + 1]) {
            t += (q - bps_kwh[k]) / rates_kw[k];
            return t;
        }
        t += (bps_kwh[k + 1] - bps_kwh[k]) / rates_kw[k];
    }
    return t;
}

inline double cccv_duration(
    double q_arr,
    double q_dep,
    const std::vector<double>& bps_kwh,
    const std::vector<double>& rates_kw,
    bool linear_mode
) {
    if (q_dep <= q_arr + kEps) return 0.0;
    return cccv_time_from_zero(q_dep, bps_kwh, rates_kw, linear_mode) -
           cccv_time_from_zero(q_arr, bps_kwh, rates_kw, linear_mode);
}

// Compute exact Time-of-Use (ToU) electricity cost using integral over charging interval
// [t_start, t_start + dt_chg] at average power delta_e / dt_chg (or exact piecewise power).
inline double tou_electricity_cost(
    double t_start,
    double q_arr,
    double q_dep,
    const std::vector<double>& bps_kwh,
    const std::vector<double>& rates_kw,
    const std::vector<double>& tou_breaks_h,
    const std::vector<double>& tou_prices,
    bool linear_mode
) {
    if (q_dep <= q_arr + kEps) return 0.0;
    const double dt_total = cccv_duration(q_arr, q_dep, bps_kwh, rates_kw, linear_mode);
    if (dt_total <= kEps) return 0.0;

    auto integrate_segment = [&](double seg_t0, double seg_t1, double power_kw) -> double {
        double cost = 0.0;
        const size_t n_b = tou_prices.size();
        for (size_t b = 0; b < n_b; ++b) {
            double lo = std::max(seg_t0, tou_breaks_h[b]);
            double hi = std::min(seg_t1, tou_breaks_h[b + 1]);
            if (hi > lo + kEps) {
                cost += (hi - lo) * power_kw * tou_prices[b];
            }
        }
        // Extend beyond last break using last price if needed.
        if (seg_t1 > tou_breaks_h.back() + kEps) {
            double lo = std::max(seg_t0, tou_breaks_h.back());
            cost += (seg_t1 - lo) * power_kw * tou_prices.back();
        }
        return cost;
    };

    if (linear_mode) {
        double p_avg = (q_dep - q_arr) / dt_total;
        return integrate_segment(t_start, t_start + dt_total, p_avg);
    }

    double cur_t = t_start;
    double total_cost = 0.0;
    for (size_t k = 0; k < rates_kw.size(); ++k) {
        double lo_q = std::max(q_arr, bps_kwh[k]);
        double hi_q = std::min(q_dep, bps_kwh[k + 1]);
        if (hi_q > lo_q + kEps) {
            double seg_dt = (hi_q - lo_q) / rates_kw[k];
            total_cost += integrate_segment(cur_t, cur_t + seg_dt, rates_kw[k]);
            cur_t += seg_dt;
        }
    }
    return total_cost;
}

// Battery cycle-degradation wear cost (convex in high-SoC tapering stress).
inline double degradation_cost(
    double q_arr,
    double q_dep,
    double b_cap,
    double c_deg_per_kwh,
    double kappa_soc
) {
    double de = q_dep - q_arr;
    if (de <= kEps || c_deg_per_kwh <= 0.0) return 0.0;
    double soc_avg = 0.5 * (q_arr + q_dep) / b_cap;
    double stress = 1.0 + kappa_soc * std::max(0.0, soc_avg - 0.5);
    return c_deg_per_kwh * de * stress;
}

// Best feasible plug-in start time in [t_arr, latest_start] minimizing ToU cost.
// Because waiting before charging incurs zero driver idle penalty inside shift,
// arriving earlier weakly dominates arriving later under arbitrary ToU tariffs.
inline std::pair<double, double> optimal_tou_charge_start(
    double t_arr,
    double latest_node,
    double q_arr,
    double q_dep,
    const std::vector<double>& bps_kwh,
    const std::vector<double>& rates_kw,
    const std::vector<double>& tou_breaks_h,
    const std::vector<double>& tou_prices,
    bool linear_mode,
    bool allow_tou_wait
) {
    double dt_chg = cccv_duration(q_arr, q_dep, bps_kwh, rates_kw, linear_mode);
    double best_t = t_arr;
    double best_c = tou_electricity_cost(
        t_arr, q_arr, q_dep, bps_kwh, rates_kw, tou_breaks_h, tou_prices, linear_mode
    );
    if (!allow_tou_wait) {
        return {best_t, best_c};
    }
    double max_start = latest_node - dt_chg;
    for (size_t b = 1; b < tou_breaks_h.size(); ++b) {
        double cand = tou_breaks_h[b];
        if (cand > t_arr + kEps && cand <= max_start + kEps) {
            double c = tou_electricity_cost(
                cand, q_arr, q_dep, bps_kwh, rates_kw, tou_breaks_h, tou_prices, linear_mode
            );
            if (c < best_c - kEps) {
                best_c = c;
                best_t = cand;
            }
        }
    }
    return {best_t, best_c};
}

struct InstanceView {
    int n_cust = 0;
    int n_stat = 0;
    int sink = 0;
    int n_nodes = 0;
    double capacity = 0.0;
    double b_cap = 0.0;
    double b_min = 0.0;
    double fixed_cost = 0.0;
    double c_dist = 0.0;
    double c_drv = 0.0;
    double c_deg = 0.0;
    double kappa_soc = 0.0;
    double dual_fleet = 0.0;
    bool linear_mode = false;
    bool allow_tou_wait = true;
    int max_charges = 2;
    int ng_size = 64;

    const double* dist = nullptr;
    const double* ttime = nullptr;
    const double* energy = nullptr;
    const uint8_t* forbidden = nullptr;
    const double* demand = nullptr;
    const double* service = nullptr;
    const double* earliest = nullptr;
    const double* latest = nullptr;
    const double* duals = nullptr;  // length n_cust (0-indexed for customer u-1)

    std::vector<double> bps_kwh;
    std::vector<double> rates_kw;
    std::vector<double> tou_breaks_h;
    std::vector<double> tou_prices;
    std::vector<double> charge_levels_kwh;
    std::vector<uint64_t> ng_mask;  // length n_nodes
    std::vector<double> min_time_fw;  // n_nodes * n_nodes Floyd-Warshall

    inline bool is_cust(int u) const { return u >= 1 && u <= n_cust; }
    inline bool is_stat(int u) const { return u > n_cust && u < sink; }
    inline double d_mat(int u, int v) const { return dist[u * n_nodes + v]; }
    inline double t_mat(int u, int v) const { return ttime[u * n_nodes + v]; }
    inline double e_mat(int u, int v) const { return energy[u * n_nodes + v]; }
    inline bool forb(int u, int v) const { return forbidden[u * n_nodes + v] != 0; }
    inline double fw_t(int u, int v) const { return min_time_fw[u * n_nodes + v]; }
};

struct Label {
    int node = 0;
    int parent = -1;
    int chg_visits = 0;
    double rc = 0.0;
    double time = 0.0;     // forward: arrival+service+charge completion; wait: arrival time ready to depart
    double load = 0.0;
    double energy = 0.0;   // forward: remaining SoC kWh; backward: minimum SoC required at node
    double charge_target = -1.0;  // if node is station, target SoC kWh charged to
    uint64_t ng_mem = 0ULL;
    uint64_t unreach = 0ULL;
    bool active = true;
    bool has_station = false;  // used for backward labels crossing a charging station
};

struct MinRcHeapItem {
    double key;
    int idx;
    bool operator>(const MinRcHeapItem& other) const {
        return key > other.key;
    }
};

struct PricingResult {
    std::vector<std::vector<int>> routes;
    std::vector<std::vector<double>> route_charge_targets;  // parallel to routes (-1 for non-station)
    std::vector<double> reduced_costs;
    std::vector<double> route_costs;
    double best_rc = 0.0;
    int64_t labels_generated = 0;
    int64_t labels_dominated = 0;
    bool exact_terminated = true;
    bool used_fallback_uni = false;
};

static void compute_floyd_warshall(InstanceView& iv) {
    const int n = iv.n_nodes;
    iv.min_time_fw.assign(static_cast<size_t>(n) * static_cast<size_t>(n), kInf);
    for (int u = 0; u < n; ++u) {
        iv.min_time_fw[u * n + u] = 0.0;
        for (int v = 0; v < n; ++v) {
            if (u == v || iv.forb(u, v)) continue;
            double wt = iv.t_mat(u, v) + (v < n ? iv.service[v] : 0.0);
            if (v == iv.sink) wt = iv.t_mat(u, v);
            // Keep service at u only? No: t_mat(u, v) + service[u] except at u=0.
            double edge_t = iv.t_mat(u, v) + (u == 0 ? 0.0 : iv.service[u]);
            // Store pure travel + source service for triangle inequality consistency.
            if (edge_t < iv.min_time_fw[u * n + v]) {
                iv.min_time_fw[u * n + v] = edge_t;
            }
            (void)wt;
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            double ik = iv.min_time_fw[i * n + k];
            if (ik >= kInf * 0.5) continue;
            for (int j = 0; j < n; ++j) {
                double kj = iv.min_time_fw[k * n + j];
                if (kj >= kInf * 0.5) continue;
                double cand = ik + kj;
                if (cand < iv.min_time_fw[i * n + j]) {
                    iv.min_time_fw[i * n + j] = cand;
                }
            }
        }
    }
}

static void compute_ng_masks(InstanceView& iv) {
    const int n = iv.n_nodes;
    const int nc = iv.n_cust;
    iv.ng_mask.assign(static_cast<size_t>(n), 0ULL);
    uint64_t all_mask = (nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL);
    if (iv.ng_size <= 0) {
        // Unrestricted (no memory).
        return;
    }
    if (iv.ng_size >= nc) {
        for (int u = 1; u <= nc; ++u) {
            iv.ng_mask[u] = all_mask;
        }
        for (int u = nc + 1; u < iv.sink; ++u) {
            iv.ng_mask[u] = all_mask;
        }
        return;
    }
    for (int u = 1; u <= nc; ++u) {
        std::vector<std::pair<double, int>> nbrs;
        nbrs.reserve(static_cast<size_t>(nc));
        for (int j = 1; j <= nc; ++j) {
            if (j == u) continue;
            nbrs.emplace_back(iv.d_mat(u, j), j);
        }
        std::sort(nbrs.begin(), nbrs.end());
        uint64_t mask = (1ULL << (u - 1));
        int take = std::min(iv.ng_size - 1, static_cast<int>(nbrs.size()));
        for (int k = 0; k < take; ++k) {
            mask |= (1ULL << (nbrs[k].second - 1));
        }
        iv.ng_mask[u] = mask;
    }
    for (int s = nc + 1; s < iv.sink; ++s) {
        // Keep full ng memory through charging stations (prevents trivial c->s->c loops).
        iv.ng_mask[s] = all_mask;
    }
}

inline uint64_t compute_unreach_fwd(
    const InstanceView& iv,
    int u,
    double t_dep,
    double load_u,
    uint64_t ng_mem,
    bool use_feillet
) {
    if (!use_feillet) return 0ULL;
    uint64_t mask = 0ULL;
    for (int j = 1; j <= iv.n_cust; ++j) {
        uint64_t bit = (1ULL << (j - 1));
        if (ng_mem & bit) continue;
        if (load_u + iv.demand[j] > iv.capacity + kEps) {
            mask |= bit;
            continue;
        }
        // Shortest time from u (ready to depart at t_dep) to j:
        double min_t_u_j = (u == 0) ? iv.t_mat(0, j) : iv.fw_t(u, j) - iv.service[u];
        if (t_dep + min_t_u_j > iv.latest[j] + kEps) {
            mask |= bit;
        }
    }
    return mask;
}

inline uint64_t compute_unreach_bwd(
    const InstanceView& iv,
    int v,
    double t_latest_arr,
    double load_v,
    uint64_t ng_mem,
    bool use_feillet
) {
    if (!use_feillet) return 0ULL;
    uint64_t mask = 0ULL;
    for (int j = 1; j <= iv.n_cust; ++j) {
        uint64_t bit = (1ULL << (j - 1));
        if (ng_mem & bit) continue;
        if (load_v + iv.demand[j] > iv.capacity + kEps) {
            mask |= bit;
            continue;
        }
        double min_t_j_v = iv.fw_t(j, v);
        if (iv.earliest[j] + min_t_j_v > t_latest_arr + kEps) {
            mask |= bit;
        }
    }
    return mask;
}

inline bool dominates_fwd(const Label& a, const Label& b, bool use_feillet) {
    if (!a.active || !b.active) return false;
    if (a.rc > b.rc + kEps) return false;
    if (a.time > b.time + kEps) return false;
    if (a.load > b.load + kEps) return false;
    if (a.energy < b.energy - kEps) return false;
    if (a.chg_visits > b.chg_visits) return false;
    uint64_t b_eff = use_feillet ? (b.ng_mem | b.unreach) : b.ng_mem;
    return (a.ng_mem & ~b_eff) == 0ULL;
}

inline bool dominates_bwd(const Label& a, const Label& b, bool use_feillet) {
    if (!a.active || !b.active) return false;
    if (a.has_station || b.has_station) return false;  // conservative exactness across stations
    if (a.rc > b.rc + kEps) return false;
    if (a.time < b.time - kEps) return false;  // later backward start time is better
    if (a.load > b.load + kEps) return false;
    if (a.energy > b.energy + kEps) return false;  // lower required energy is better
    if (a.chg_visits > b.chg_visits) return false;
    uint64_t b_eff = use_feillet ? (b.ng_mem | b.unreach) : b.ng_mem;
    return (a.ng_mem & ~b_eff) == 0ULL;
}

static bool insert_fwd_label(
    std::vector<Label>& pool,
    std::vector<std::vector<int>>& node_labels,
    const Label& cand,
    bool use_feillet,
    int64_t& dominated_count,
    int& out_idx
) {
    auto& bucket = node_labels[cand.node];
    for (int idx : bucket) {
        if (pool[idx].active && dominates_fwd(pool[idx], cand, use_feillet)) {
            ++dominated_count;
            return false;
        }
    }
    int write_pos = 0;
    for (int i = 0; i < static_cast<int>(bucket.size()); ++i) {
        int idx = bucket[i];
        if (pool[idx].active && !dominates_fwd(cand, pool[idx], use_feillet)) {
            bucket[write_pos++] = idx;
        } else {
            if (pool[idx].active) {
                pool[idx].active = false;
                ++dominated_count;
            }
        }
    }
    bucket.resize(write_pos);
    out_idx = static_cast<int>(pool.size());
    pool.push_back(cand);
    bucket.push_back(out_idx);
    return true;
}

static bool insert_bwd_label(
    std::vector<Label>& pool,
    std::vector<std::vector<int>>& node_labels,
    const Label& cand,
    bool use_feillet,
    int64_t& dominated_count,
    int& out_idx
) {
    auto& bucket = node_labels[cand.node];
    if (!cand.has_station) {
        for (int idx : bucket) {
            if (pool[idx].active && !pool[idx].has_station &&
                dominates_bwd(pool[idx], cand, use_feillet)) {
                ++dominated_count;
                return false;
            }
        }
        int write_pos = 0;
        for (int i = 0; i < static_cast<int>(bucket.size()); ++i) {
            int idx = bucket[i];
            if (!pool[idx].active) continue;
            if (!pool[idx].has_station && dominates_bwd(cand, pool[idx], use_feillet)) {
                pool[idx].active = false;
                ++dominated_count;
                continue;
            }
            bucket[write_pos++] = idx;
        }
        bucket.resize(write_pos);
    }
    out_idx = static_cast<int>(pool.size());
    pool.push_back(cand);
    bucket.push_back(out_idx);
    return true;
}

static std::pair<double, double> evaluate_route_cost_rc(
    const InstanceView& iv,
    const std::vector<int>& route,
    const std::vector<double>& charge_targets
) {
    double t = iv.earliest[0];
    double q = iv.b_cap;
    double w = 0.0;
    double cost = iv.fixed_cost;
    double rc = iv.fixed_cost - iv.dual_fleet;

    for (size_t idx = 0; idx + 1 < route.size(); ++idx) {
        int u = route[idx];
        int v = route[idx + 1];
        if (iv.forb(u, v)) return {kInf, kInf};
        double e_uv = iv.e_mat(u, v);
        if (q - e_uv < iv.b_min - kEps) return {kInf, kInf};
        double t_uv = iv.t_mat(u, v);
        double arr = t + t_uv;
        if (arr > iv.latest[v] + kEps) return {kInf, kInf};
        double start = std::max(arr, iv.earliest[v]);
        q -= e_uv;
        double leg_cost = iv.c_dist * iv.d_mat(u, v) + iv.c_drv * t_uv;
        cost += leg_cost;
        rc += leg_cost;

        if (iv.is_cust(v)) {
            w += iv.demand[v];
            if (w > iv.capacity + kEps) return {kInf, kInf};
            cost += iv.c_drv * iv.service[v];
            rc += iv.c_drv * iv.service[v] - iv.duals[v - 1];
            t = start + iv.service[v];
        } else if (iv.is_stat(v)) {
            double q_dep = charge_targets[idx + 1];
            if (q_dep > q + kEps) {
                double dt_chg = cccv_duration(q, q_dep, iv.bps_kwh, iv.rates_kw, iv.linear_mode);
                if (start + dt_chg > iv.latest[v] + kEps) return {kInf, kInf};
                double max_stat_latest = std::min(iv.latest[v], iv.latest[iv.sink] - iv.t_mat(v, iv.sink));
                auto [best_ts, elec_cost] = optimal_tou_charge_start(
                    start, max_stat_latest, q, q_dep,
                    iv.bps_kwh, iv.rates_kw, iv.tou_breaks_h, iv.tou_prices,
                    iv.linear_mode, iv.allow_tou_wait
                );
                double deg = degradation_cost(q, q_dep, iv.b_cap, iv.c_deg, iv.kappa_soc);
                double chg_cost = elec_cost + iv.c_drv * dt_chg + deg;
                cost += chg_cost;
                rc += chg_cost;
                t = best_ts + dt_chg;
                q = q_dep;
            } else {
                t = start;
            }
        } else {
            t = start;
        }
    }
    return {cost, rc};
}

static void record_candidate(
    PricingResult& res,
    const std::vector<int>& route,
    const std::vector<double>& chg_targets,
    double cost,
    double rc,
    int max_columns
) {
    if (rc < res.best_rc) {
        res.best_rc = rc;
    }
    if (rc >= -1e-6) return;
    // Deduplicate identical (route, charge_targets).
    for (size_t i = 0; i < res.routes.size(); ++i) {
        if (res.routes[i] == route) {
            bool same_t = true;
            for (size_t j = 0; j < chg_targets.size(); ++j) {
                if (std::abs(res.route_charge_targets[i][j] - chg_targets[j]) > 1e-4) {
                    same_t = false;
                    break;
                }
            }
            if (same_t) {
                if (rc < res.reduced_costs[i]) {
                    res.reduced_costs[i] = rc;
                    res.route_costs[i] = cost;
                }
                return;
            }
        }
    }
    if (static_cast<int>(res.routes.size()) < max_columns) {
        res.routes.push_back(route);
        res.route_charge_targets.push_back(chg_targets);
        res.reduced_costs.push_back(rc);
        res.route_costs.push_back(cost);
    } else {
        // Replace worst column if better.
        size_t worst = 0;
        for (size_t i = 1; i < res.reduced_costs.size(); ++i) {
            if (res.reduced_costs[i] > res.reduced_costs[worst]) worst = i;
        }
        if (rc < res.reduced_costs[worst] - kEps) {
            res.routes[worst] = route;
            res.route_charge_targets[worst] = chg_targets;
            res.reduced_costs[worst] = rc;
            res.route_costs[worst] = cost;
        }
    }
}

static PricingResult solve_espprc_uni_impl(
    const InstanceView& iv,
    bool use_feillet,
    int max_columns,
    int max_labels
) {
    PricingResult res;
    res.best_rc = kInf;

    std::vector<Label> pool;
    pool.reserve(4096);
    std::vector<std::vector<int>> node_labels(static_cast<size_t>(iv.n_nodes));
    std::priority_queue<MinRcHeapItem, std::vector<MinRcHeapItem>, std::greater<MinRcHeapItem>> pq;

    Label root;
    root.node = 0;
    root.parent = -1;
    root.rc = iv.fixed_cost - iv.dual_fleet;
    root.time = iv.earliest[0];
    root.load = 0.0;
    root.energy = iv.b_cap;
    root.ng_mem = 0ULL;
    root.unreach = compute_unreach_fwd(iv, 0, root.time, 0.0, 0ULL, use_feillet);
    int root_idx = 0;
    pool.push_back(root);
    node_labels[0].push_back(root_idx);
    pq.push({root.rc, root_idx});

    auto reconstruct = [&](int idx) -> std::pair<std::vector<int>, std::vector<double>> {
        std::vector<int> r;
        std::vector<double> chg;
        int cur = idx;
        while (cur != -1) {
            r.push_back(pool[cur].node);
            chg.push_back(pool[cur].charge_target);
            cur = pool[cur].parent;
        }
        std::reverse(r.begin(), r.end());
        std::reverse(chg.begin(), chg.end());
        return {r, chg};
    };

    while (!pq.empty()) {
        auto item = pq.top();
        pq.pop();
        int u_idx = item.idx;
        if (!pool[u_idx].active) continue;

        if (static_cast<int>(pool.size()) >= max_labels) {
            res.exact_terminated = false;
            break;
        }

        // Copy label fields because pushing to pool can reallocate vector!
        const Label cur = pool[u_idx];
        const int u = cur.node;

        for (int v = 1; v <= iv.sink; ++v) {
            if (v == u) continue;
            if (iv.forb(u, v)) continue;
            // Disallow consecutive station visits (s -> s').
            if (iv.is_stat(u) && iv.is_stat(v)) continue;
            // Disallow empty vehicle 0 -> sink.
            if (u == 0 && v == iv.sink) continue;
            // Disallow useless depot -> station immediately (starts at 100% SoC).
            if (u == 0 && iv.is_stat(v)) continue;
            // Disallow station -> sink right after charging unless needed (handled cleanly by energy check).

            double e_uv = iv.e_mat(u, v);
            if (cur.energy - e_uv < iv.b_min - kEps) continue;
            double t_uv = iv.t_mat(u, v);
            double arr = cur.time + t_uv;
            if (arr > iv.latest[v] + kEps) continue;
            double start = std::max(arr, iv.earliest[v]);
            double q_arr = cur.energy - e_uv;
            double edge_cost = iv.c_dist * iv.d_mat(u, v) + iv.c_drv * t_uv;

            if (v == iv.sink) {
                double final_rc = cur.rc + edge_cost;
                if (final_rc < res.best_rc) res.best_rc = final_rc;
                if (final_rc < -1e-6) {
                    auto [r, chg] = reconstruct(u_idx);
                    r.push_back(iv.sink);
                    chg.push_back(-1.0);
                    auto [exact_cost, exact_rc] = evaluate_route_cost_rc(iv, r, chg);
                    record_candidate(res, r, chg, exact_cost, exact_rc, max_columns);
                }
                continue;
            }

            if (iv.is_cust(v)) {
                uint64_t bit = (1ULL << (v - 1));
                if ((cur.ng_mem | cur.unreach) & bit) continue;
                double w_new = cur.load + iv.demand[v];
                if (w_new > iv.capacity + kEps) continue;
                double t_dep = start + iv.service[v];
                if (t_dep + iv.t_mat(v, iv.sink) > iv.latest[iv.sink] + kEps) continue;
                uint64_t ng_new = (cur.ng_mem & iv.ng_mask[v]) | bit;
                Label nxt;
                nxt.node = v;
                nxt.parent = u_idx;
                nxt.chg_visits = cur.chg_visits;
                nxt.rc = cur.rc + edge_cost + iv.c_drv * iv.service[v] - iv.duals[v - 1];
                nxt.time = t_dep;
                nxt.load = w_new;
                nxt.energy = q_arr;
                nxt.charge_target = -1.0;
                nxt.ng_mem = ng_new;
                nxt.unreach = compute_unreach_fwd(iv, v, t_dep, w_new, ng_new, use_feillet);
                ++res.labels_generated;
                int new_idx = -1;
                if (insert_fwd_label(pool, node_labels, nxt, use_feillet, res.labels_dominated, new_idx)) {
                    pq.push({nxt.rc, new_idx});
                }
            } else if (iv.is_stat(v)) {
                if (cur.chg_visits >= iv.max_charges) continue;
                // Expand each discrete partial/full target SoC strictly above q_arr.
                for (double q_dep : iv.charge_levels_kwh) {
                    if (q_dep <= q_arr + 1e-4) continue;
                    double dt_chg = cccv_duration(q_arr, q_dep, iv.bps_kwh, iv.rates_kw, iv.linear_mode);
                    if (start + dt_chg > iv.latest[v] + kEps) continue;
                    if (start + dt_chg + iv.t_mat(v, iv.sink) > iv.latest[iv.sink] + kEps) continue;
                    double max_stat_latest = std::min(iv.latest[v], iv.latest[iv.sink] - iv.t_mat(v, iv.sink));
                    auto [best_ts, elec_cost] = optimal_tou_charge_start(
                        start, max_stat_latest, q_arr, q_dep,
                        iv.bps_kwh, iv.rates_kw, iv.tou_breaks_h, iv.tou_prices,
                        iv.linear_mode, iv.allow_tou_wait
                    );
                    double deg = degradation_cost(q_arr, q_dep, iv.b_cap, iv.c_deg, iv.kappa_soc);
                    Label nxt;
                    nxt.node = v;
                    nxt.parent = u_idx;
                    nxt.chg_visits = cur.chg_visits + 1;
                    nxt.rc = cur.rc + edge_cost + elec_cost + iv.c_drv * dt_chg + deg;
                    nxt.time = best_ts + dt_chg;
                    nxt.load = cur.load;
                    nxt.energy = q_dep;
                    nxt.charge_target = q_dep;
                    nxt.ng_mem = cur.ng_mem & iv.ng_mask[v];
                    nxt.unreach = compute_unreach_fwd(iv, v, nxt.time, nxt.load, nxt.ng_mem, use_feillet);
                    ++res.labels_generated;
                    int new_idx = -1;
                    if (insert_fwd_label(pool, node_labels, nxt, use_feillet, res.labels_dominated, new_idx)) {
                        pq.push({nxt.rc, new_idx});
                    }
                }
            }
        }
    }

    // Sort returned columns by reduced cost ascending.
    std::vector<size_t> order(res.routes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return res.reduced_costs[a] < res.reduced_costs[b];
    });
    PricingResult sorted_res;
    sorted_res.best_rc = res.best_rc;
    sorted_res.labels_generated = res.labels_generated;
    sorted_res.labels_dominated = res.labels_dominated;
    sorted_res.exact_terminated = res.exact_terminated;
    for (size_t i : order) {
        sorted_res.routes.push_back(std::move(res.routes[i]));
        sorted_res.route_charge_targets.push_back(std::move(res.route_charge_targets[i]));
        sorted_res.reduced_costs.push_back(res.reduced_costs[i]);
        sorted_res.route_costs.push_back(res.route_costs[i]);
    }
    return sorted_res;
}

// Exact Righini-Salani (2006) Bidirectional Labeling with safe handling of charging stations.
// Forward labels expand while cur.time <= t_half.
// Backward labels expand while cur.time > t_half (strictly, ensuring unique split arc (u,v)
// with t_fwd(u) <= t_half < t_bwd_start(v) or sink).
// Backward labels traversing charging stations carry `has_station = true`, use conservative
// lower-bound time/cost/energy (no false dominance!), and are exactly re-evaluated at merge
// across every feasible partial charging level.
static PricingResult solve_espprc_bidi_impl(
    const InstanceView& iv,
    bool use_feillet,
    int max_columns,
    int max_labels
) {
    PricingResult res;
    res.best_rc = kInf;

    const double t_half = 0.5 * (iv.earliest[0] + iv.latest[iv.sink]);

    std::vector<Label> fwd_pool, bwd_pool;
    fwd_pool.reserve(2048);
    bwd_pool.reserve(2048);
    std::vector<std::vector<int>> fwd_node_labels(static_cast<size_t>(iv.n_nodes));
    std::vector<std::vector<int>> bwd_node_labels(static_cast<size_t>(iv.n_nodes));

    std::priority_queue<MinRcHeapItem, std::vector<MinRcHeapItem>, std::greater<MinRcHeapItem>> pq_f, pq_b;

    Label froot;
    froot.node = 0;
    froot.rc = iv.fixed_cost - iv.dual_fleet;
    froot.time = iv.earliest[0];
    froot.load = 0.0;
    froot.energy = iv.b_cap;
    froot.ng_mem = 0ULL;
    froot.unreach = compute_unreach_fwd(iv, 0, froot.time, 0.0, 0ULL, use_feillet);
    fwd_pool.push_back(froot);
    fwd_node_labels[0].push_back(0);
    pq_f.push({froot.rc, 0});

    Label broot;
    broot.node = iv.sink;
    broot.rc = 0.0;
    broot.time = iv.latest[iv.sink];
    broot.load = 0.0;
    broot.energy = iv.b_min;
    broot.ng_mem = 0ULL;
    broot.unreach = 0ULL;
    bwd_pool.push_back(broot);
    bwd_node_labels[iv.sink].push_back(0);
    pq_b.push({broot.rc, 0});

    bool hit_budget = false;

    // 1. Forward expansion up to t_half.
    while (!pq_f.empty()) {
        auto item = pq_f.top();
        pq_f.pop();
        int u_idx = item.idx;
        if (!fwd_pool[u_idx].active) continue;
        if (fwd_pool[u_idx].time > t_half + kEps) continue;
        if (static_cast<int>(fwd_pool.size()) >= max_labels / 2) {
            hit_budget = true;
            break;
        }
        const Label cur = fwd_pool[u_idx];
        const int u = cur.node;

        for (int v = 1; v < iv.sink; ++v) {
            if (v == u || iv.forb(u, v)) continue;
            if (iv.is_stat(u) && iv.is_stat(v)) continue;
            if (u == 0 && iv.is_stat(v)) continue;
            double e_uv = iv.e_mat(u, v);
            if (cur.energy - e_uv < iv.b_min - kEps) continue;
            double t_uv = iv.t_mat(u, v);
            double arr = cur.time + t_uv;
            if (arr > iv.latest[v] + kEps) continue;
            double start = std::max(arr, iv.earliest[v]);
            double q_arr = cur.energy - e_uv;
            double edge_cost = iv.c_dist * iv.d_mat(u, v) + iv.c_drv * t_uv;

            if (iv.is_cust(v)) {
                uint64_t bit = (1ULL << (v - 1));
                if ((cur.ng_mem | cur.unreach) & bit) continue;
                double w_new = cur.load + iv.demand[v];
                if (w_new > iv.capacity + kEps) continue;
                double t_dep = start + iv.service[v];
                if (t_dep > t_half + kEps) continue;  // cross-half handled by merge
                uint64_t ng_new = (cur.ng_mem & iv.ng_mask[v]) | bit;
                Label nxt;
                nxt.node = v;
                nxt.parent = u_idx;
                nxt.chg_visits = cur.chg_visits;
                nxt.rc = cur.rc + edge_cost + iv.c_drv * iv.service[v] - iv.duals[v - 1];
                nxt.time = t_dep;
                nxt.load = w_new;
                nxt.energy = q_arr;
                nxt.charge_target = -1.0;
                nxt.ng_mem = ng_new;
                nxt.unreach = compute_unreach_fwd(iv, v, t_dep, w_new, ng_new, use_feillet);
                ++res.labels_generated;
                int new_idx = -1;
                if (insert_fwd_label(fwd_pool, fwd_node_labels, nxt, use_feillet, res.labels_dominated, new_idx)) {
                    pq_f.push({nxt.rc, new_idx});
                }
            } else if (iv.is_stat(v)) {
                if (cur.chg_visits >= iv.max_charges) continue;
                for (double q_dep : iv.charge_levels_kwh) {
                    if (q_dep <= q_arr + 1e-4) continue;
                    double dt_chg = cccv_duration(q_arr, q_dep, iv.bps_kwh, iv.rates_kw, iv.linear_mode);
                    if (start + dt_chg > iv.latest[v] + kEps) continue;
                    if (start + dt_chg > t_half + kEps) continue;  // cross-half handled by merge
                    double max_stat_latest = std::min(iv.latest[v], iv.latest[iv.sink] - iv.t_mat(v, iv.sink));
                    auto [best_ts, elec_cost] = optimal_tou_charge_start(
                        start, max_stat_latest, q_arr, q_dep,
                        iv.bps_kwh, iv.rates_kw, iv.tou_breaks_h, iv.tou_prices,
                        iv.linear_mode, iv.allow_tou_wait
                    );
                    if (best_ts + dt_chg > t_half + kEps) {
                        continue;
                    }
                    double deg = degradation_cost(q_arr, q_dep, iv.b_cap, iv.c_deg, iv.kappa_soc);
                    Label nxt;
                    nxt.node = v;
                    nxt.parent = u_idx;
                    nxt.chg_visits = cur.chg_visits + 1;
                    nxt.rc = cur.rc + edge_cost + elec_cost + iv.c_drv * dt_chg + deg;
                    nxt.time = best_ts + dt_chg;
                    nxt.load = cur.load;
                    nxt.energy = q_dep;
                    nxt.charge_target = q_dep;
                    nxt.ng_mem = cur.ng_mem & iv.ng_mask[v];
                    nxt.unreach = compute_unreach_fwd(iv, v, nxt.time, nxt.load, nxt.ng_mem, use_feillet);
                    ++res.labels_generated;
                    int new_idx = -1;
                    if (insert_fwd_label(fwd_pool, fwd_node_labels, nxt, use_feillet, res.labels_dominated, new_idx)) {
                        pq_f.push({nxt.rc, new_idx});
                    }
                }
            }
        }
    }

    // 2. Backward expansion while departure-ready time at node > t_half.
    // Note: backward label at node v holds:
    //   time = latest feasible arrival time at v (before service/charging)
    //   load = total demand on (v .. sink)
    //   energy = minimum SoC required upon arriving at v (before charging)
    //   rc = reduced cost of (v .. sink), excluding incoming arc (u,v).
    while (!pq_b.empty() && !hit_budget) {
        auto item = pq_b.top();
        pq_b.pop();
        int v_idx = item.idx;
        if (!bwd_pool[v_idx].active) continue;
        if (static_cast<int>(bwd_pool.size()) >= max_labels / 2) {
            hit_budget = true;
            break;
        }
        const Label cur = bwd_pool[v_idx];
        const int v = cur.node;

        // If v is NOT sink and its latest start is <= t_half, do not extend backward further.
        if (v != iv.sink) {
            double ref_dep = cur.time + (iv.is_cust(v) ? iv.service[v] : 0.0);
            if (cur.time <= t_half + kEps && ref_dep <= t_half + kEps) {
                continue;
            }
        }

        for (int u = 1; u < iv.sink; ++u) {
            if (u == v || iv.forb(u, v)) continue;
            if (iv.is_stat(u) && iv.is_stat(v)) continue;
            double t_uv = iv.t_mat(u, v);
            double e_uv = iv.e_mat(u, v);
            double edge_cost = iv.c_dist * iv.d_mat(u, v) + iv.c_drv * t_uv;

            if (iv.is_cust(u)) {
                uint64_t bit = (1ULL << (u - 1));
                if ((cur.ng_mem | cur.unreach) & bit) continue;
                double w_new = cur.load + iv.demand[u];
                if (w_new > iv.capacity + kEps) continue;
                double latest_dep_u = cur.time - t_uv;
                double latest_arr_u = std::min(iv.latest[u], latest_dep_u - iv.service[u]);
                if (latest_arr_u < iv.earliest[u] - kEps) continue;
                double req_energy_u = cur.has_station ? iv.b_min : (cur.energy + e_uv);
                if (!cur.has_station && req_energy_u > iv.b_cap + kEps) continue;
                // Only keep backward labels that cross or live above t_half; stop extending once dep_u <= t_half.
                if (latest_arr_u + iv.service[u] <= t_half + kEps) continue;
                uint64_t ng_new = (cur.ng_mem & iv.ng_mask[u]) | bit;
                Label nxt;
                nxt.node = u;
                nxt.parent = v_idx;
                nxt.chg_visits = cur.chg_visits;
                nxt.has_station = cur.has_station;
                nxt.rc = cur.rc + edge_cost + iv.c_drv * iv.service[u] - iv.duals[u - 1];
                nxt.time = latest_arr_u;
                nxt.load = w_new;
                nxt.energy = req_energy_u;
                nxt.charge_target = -1.0;
                nxt.ng_mem = ng_new;
                nxt.unreach = cur.has_station ? 0ULL : compute_unreach_bwd(iv, u, latest_arr_u, w_new, ng_new, use_feillet);
                ++res.labels_generated;
                int new_idx = -1;
                if (insert_bwd_label(bwd_pool, bwd_node_labels, nxt, use_feillet, res.labels_dominated, new_idx)) {
                    pq_b.push({nxt.rc, new_idx});
                }
            } else if (iv.is_stat(u)) {
                if (cur.chg_visits >= iv.max_charges) continue;
                // Conservative lower bound: zero charging time & zero charging cost, target SoC checked at merge!
                double latest_arr_u = std::min(iv.latest[u], cur.time - t_uv);
                if (latest_arr_u < iv.earliest[u] - kEps) continue;
                if (latest_arr_u <= t_half + kEps) continue;
                // Keep exact station candidate ONLY if max charge level can satisfy cur.energy.
                if (!cur.has_station && iv.b_cap < cur.energy - kEps) continue;
                Label nxt;
                nxt.node = u;
                nxt.parent = v_idx;
                nxt.chg_visits = cur.chg_visits + 1;
                nxt.has_station = true;
                nxt.rc = cur.rc + edge_cost;  // lower bound (charge cost added at exact merge)
                nxt.time = latest_arr_u;
                nxt.load = cur.load;
                nxt.energy = iv.b_min;
                nxt.charge_target = -1.0;
                nxt.ng_mem = cur.ng_mem & iv.ng_mask[u];
                nxt.unreach = 0ULL;
                ++res.labels_generated;
                int new_idx = -1;
                if (insert_bwd_label(bwd_pool, bwd_node_labels, nxt, use_feillet, res.labels_dominated, new_idx)) {
                    pq_b.push({nxt.rc, new_idx});
                }
            }
        }
    }

    // If charging stations caused backward budget blowup, fall back cleanly to exact unidirectional!
    if (hit_budget) {
        PricingResult fb = solve_espprc_uni_impl(iv, use_feillet, max_columns, max_labels);
        fb.used_fallback_uni = true;
        return fb;
    }

    auto reconstruct_fwd = [&](int idx) -> std::pair<std::vector<int>, std::vector<double>> {
        std::vector<int> r;
        std::vector<double> chg;
        int cur = idx;
        while (cur != -1) {
            r.push_back(fwd_pool[cur].node);
            chg.push_back(fwd_pool[cur].charge_target);
            cur = fwd_pool[cur].parent;
        }
        std::reverse(r.begin(), r.end());
        std::reverse(chg.begin(), chg.end());
        return {r, chg};
    };

    auto reconstruct_bwd = [&](int idx) -> std::vector<int> {
        std::vector<int> r;
        int cur = idx;
        while (cur != -1) {
            r.push_back(bwd_pool[cur].node);
            cur = bwd_pool[cur].parent;
        }
        return r;  // already in forward order: v -> ... -> sink
    };

    // Exact DFS evaluation of charge-level combinations for backward suffixes containing >= 1 station.
    auto eval_station_suffix = [&](
        auto& self,
        const std::vector<int>& full_r,
        std::vector<double>& chg_targets,
        size_t pos,
        double t,
        double q,
        double rc_so_far
    ) -> void {
        if (pos + 1 >= full_r.size()) {
            double cost_tot = rc_so_far + iv.dual_fleet;
            for (int node : full_r) {
                if (iv.is_cust(node)) cost_tot += iv.duals[node - 1];
            }
            record_candidate(res, full_r, chg_targets, cost_tot, rc_so_far, max_columns);
            return;
        }
        int u = full_r[pos];
        int v = full_r[pos + 1];
        double e_uv = iv.e_mat(u, v);
        if (q - e_uv < iv.b_min - kEps) return;
        double t_uv = iv.t_mat(u, v);
        double arr = t + t_uv;
        if (arr > iv.latest[v] + kEps) return;
        double start = std::max(arr, iv.earliest[v]);
        double q_arr = q - e_uv;
        double leg_cost = iv.c_dist * iv.d_mat(u, v) + iv.c_drv * t_uv;

        if (v == iv.sink) {
            chg_targets[pos + 1] = -1.0;
            self(self, full_r, chg_targets, pos + 1, start, q_arr, rc_so_far + leg_cost);
        } else if (iv.is_cust(v)) {
            chg_targets[pos + 1] = -1.0;
            self(self, full_r, chg_targets, pos + 1, start + iv.service[v], q_arr,
                 rc_so_far + leg_cost + iv.c_drv * iv.service[v] - iv.duals[v - 1]);
        } else if (iv.is_stat(v)) {
            for (double q_dep : iv.charge_levels_kwh) {
                if (q_dep <= q_arr + 1e-4) continue;
                double dt_chg = cccv_duration(q_arr, q_dep, iv.bps_kwh, iv.rates_kw, iv.linear_mode);
                if (start + dt_chg > iv.latest[v] + kEps) continue;
                double max_stat_latest = std::min(iv.latest[v], iv.latest[iv.sink] - iv.t_mat(v, iv.sink));
                auto [best_ts, elec_cost] = optimal_tou_charge_start(
                    start, max_stat_latest, q_arr, q_dep,
                    iv.bps_kwh, iv.rates_kw, iv.tou_breaks_h, iv.tou_prices,
                    iv.linear_mode, iv.allow_tou_wait
                );
                double deg = degradation_cost(q_arr, q_dep, iv.b_cap, iv.c_deg, iv.kappa_soc);
                chg_targets[pos + 1] = q_dep;
                self(self, full_r, chg_targets, pos + 1, best_ts + dt_chg, q_dep,
                     rc_so_far + leg_cost + elec_cost + iv.c_drv * dt_chg + deg);
            }
        }
    };

    // 3. Exact Half-Way Forward-Backward Merge across every arc (u, v).
    for (int u = 0; u < iv.sink; ++u) {
        for (int f_idx : fwd_node_labels[u]) {
            const Label& F = fwd_pool[f_idx];
            if (!F.active || F.time > t_half + kEps) continue;

            for (int v = 1; v <= iv.sink; ++v) {
                if (v == u || iv.forb(u, v)) continue;
                if (u == 0 && v == iv.sink) continue;
                if (iv.is_stat(u) && iv.is_stat(v)) continue;
                double e_uv = iv.e_mat(u, v);
                if (F.energy - e_uv < iv.b_min - kEps) continue;
                double t_uv = iv.t_mat(u, v);
                double arr_v = F.time + t_uv;
                if (arr_v > iv.latest[v] + kEps) continue;
                double start_v = std::max(arr_v, iv.earliest[v]);
                double edge_cost = iv.c_dist * iv.d_mat(u, v) + iv.c_drv * t_uv;

                for (int b_idx : bwd_node_labels[v]) {
                    const Label& B = bwd_pool[b_idx];
                    if (!B.active) continue;
                    // Quick lower-bound reduced-cost filter (admissible!).
                    if (F.rc + edge_cost + B.rc >= std::min(res.best_rc, 0.0) - kEps &&
                        static_cast<int>(res.routes.size()) >= max_columns) {
                        continue;
                    }
                    if (F.load + B.load > iv.capacity + kEps) continue;
                    if (F.chg_visits + B.chg_visits > iv.max_charges) continue;
                    if (F.ng_mem & B.ng_mem) continue;
                    if (start_v > B.time + kEps) continue;

                    double total_rc_lb = F.rc + edge_cost + B.rc;
                    if (!B.has_station) {
                        if (F.energy - e_uv < B.energy - kEps) continue;
                        if (total_rc_lb < res.best_rc) res.best_rc = total_rc_lb;
                        if (total_rc_lb < -1e-6) {
                            auto [rf, cf] = reconstruct_fwd(f_idx);
                            auto rb = reconstruct_bwd(b_idx);
                            rf.insert(rf.end(), rb.begin(), rb.end());
                            cf.resize(rf.size(), -1.0);
                            auto [exact_cost, exact_rc] = evaluate_route_cost_rc(iv, rf, cf);
                            record_candidate(res, rf, cf, exact_cost, exact_rc, max_columns);
                        }
                    } else {
                        if (total_rc_lb < -1e-6) {
                            auto [rf, cf] = reconstruct_fwd(f_idx);
                            auto rb = reconstruct_bwd(b_idx);
                            size_t split_pos = rf.size() - 1;
                            rf.insert(rf.end(), rb.begin(), rb.end());
                            cf.resize(rf.size(), -1.0);
                            eval_station_suffix(eval_station_suffix, rf, cf, split_pos, F.time, F.energy, F.rc);
                        }
                    }
                }
            }
        }
    }

    // Sort returned columns by reduced cost ascending.
    std::vector<size_t> order(res.routes.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return res.reduced_costs[a] < res.reduced_costs[b];
    });
    PricingResult sorted_res;
    sorted_res.best_rc = res.best_rc;
    sorted_res.labels_generated = res.labels_generated;
    sorted_res.labels_dominated = res.labels_dominated;
    sorted_res.exact_terminated = res.exact_terminated;
    sorted_res.used_fallback_uni = res.used_fallback_uni;
    for (size_t i : order) {
        sorted_res.routes.push_back(std::move(res.routes[i]));
        sorted_res.route_charge_targets.push_back(std::move(res.route_charge_targets[i]));
        sorted_res.reduced_costs.push_back(res.reduced_costs[i]);
        sorted_res.route_costs.push_back(res.route_costs[i]);
    }
    return sorted_res;
}

static py::dict pack_result(const PricingResult& res) {
    py::dict d;
    d["routes"] = res.routes;
    d["charge_targets"] = res.route_charge_targets;
    d["reduced_costs"] = res.reduced_costs;
    d["route_costs"] = res.route_costs;
    d["best_rc"] = res.best_rc;
    d["labels_generated"] = res.labels_generated;
    d["labels_dominated"] = res.labels_dominated;
    d["exact_terminated"] = res.exact_terminated;
    d["used_fallback_uni"] = res.used_fallback_uni;
    return d;
}

static py::dict py_solve_espprc(
    int n_cust,
    int n_stat,
    py::array_t<double, py::array::c_style | py::array::forcecast> dist,
    py::array_t<double, py::array::c_style | py::array::forcecast> ttime,
    py::array_t<double, py::array::c_style | py::array::forcecast> energy,
    py::array_t<uint8_t, py::array::c_style | py::array::forcecast> forbidden,
    py::array_t<double, py::array::c_style | py::array::forcecast> demand,
    py::array_t<double, py::array::c_style | py::array::forcecast> service,
    py::array_t<double, py::array::c_style | py::array::forcecast> earliest,
    py::array_t<double, py::array::c_style | py::array::forcecast> latest,
    py::array_t<double, py::array::c_style | py::array::forcecast> duals,
    double dual_fleet,
    double capacity,
    double b_cap,
    double b_min,
    double fixed_cost,
    double c_dist,
    double c_drv,
    double c_deg,
    double kappa_soc,
    const std::vector<double>& bps_kwh,
    const std::vector<double>& rates_kw,
    const std::vector<double>& tou_breaks_h,
    const std::vector<double>& tou_prices,
    const std::vector<double>& charge_levels_kwh,
    bool linear_mode,
    bool allow_tou_wait,
    int max_charges,
    int ng_size,
    bool bidirectional,
    bool use_feillet,
    int max_columns,
    int max_labels
) {
    InstanceView iv;
    iv.n_cust = n_cust;
    iv.n_stat = n_stat;
    iv.sink = n_cust + n_stat + 1;
    iv.n_nodes = iv.sink + 1;
    iv.capacity = capacity;
    iv.b_cap = b_cap;
    iv.b_min = b_min;
    iv.fixed_cost = fixed_cost;
    iv.c_dist = c_dist;
    iv.c_drv = c_drv;
    iv.c_deg = c_deg;
    iv.kappa_soc = kappa_soc;
    iv.dual_fleet = dual_fleet;
    iv.linear_mode = linear_mode;
    iv.allow_tou_wait = allow_tou_wait;
    iv.max_charges = max_charges;
    iv.ng_size = ng_size;

    iv.dist = dist.data();
    iv.ttime = ttime.data();
    iv.energy = energy.data();
    iv.forbidden = forbidden.data();
    iv.demand = demand.data();
    iv.service = service.data();
    iv.earliest = earliest.data();
    iv.latest = latest.data();
    iv.duals = duals.data();

    iv.bps_kwh = bps_kwh;
    iv.rates_kw = rates_kw;
    iv.tou_breaks_h = tou_breaks_h;
    iv.tou_prices = tou_prices;
    iv.charge_levels_kwh = charge_levels_kwh;

    compute_floyd_warshall(iv);
    compute_ng_masks(iv);

    PricingResult res = bidirectional
        ? solve_espprc_bidi_impl(iv, use_feillet, max_columns, max_labels)
        : solve_espprc_uni_impl(iv, use_feillet, max_columns, max_labels);
    return pack_result(res);
}

// Fast C++17 Monte Carlo stochastic recourse evaluator for a set of routes.
// Evaluates correlated rush-hour/weather congestion + load-dependent & grade-aware
// true energy consumption + concave CC-CV charging + ToU electricity + DoD wear + SLA penalties.
static py::dict py_simulate_routes_mc(
    int n_cust,
    int n_stat,
    const std::vector<std::vector<int>>& routes,
    const std::vector<std::vector<double>>& charge_targets,
    py::array_t<double, py::array::c_style | py::array::forcecast> dist,
    py::array_t<double, py::array::c_style | py::array::forcecast> base_ttime,
    py::array_t<double, py::array::c_style | py::array::forcecast> base_energy,
    py::array_t<double, py::array::c_style | py::array::forcecast> grade_delta_m,
    py::array_t<double, py::array::c_style | py::array::forcecast> demand,
    py::array_t<double, py::array::c_style | py::array::forcecast> service,
    py::array_t<double, py::array::c_style | py::array::forcecast> earliest,
    py::array_t<double, py::array::c_style | py::array::forcecast> latest,
    py::array_t<double, py::array::c_style | py::array::forcecast> congestion_mult_std,
    double b_cap,
    double b_min,
    double fixed_cost,
    double c_dist,
    double c_drv,
    double c_overtime,
    double shift_limit_h,
    double c_deg,
    double kappa_soc,
    double c_late_per_h,
    double c_tow_penalty,
    double c_reserve_breach,
    double load_energy_coef,
    double grade_energy_coef,
    double ambient_temp_mult,
    double common_shock_corr,
    double sigma_scale,
    double capacity,
    const std::vector<double>& bps_kwh,
    const std::vector<double>& rates_kw,
    const std::vector<double>& tou_breaks_h,
    const std::vector<double>& tou_prices,
    bool allow_tou_wait,
    int n_scenarios,
    uint64_t seed
) {
    const int sink = n_cust + n_stat + 1;
    const int n_nodes = sink + 1;
    const double* d_ptr = dist.data();
    const double* t_ptr = base_ttime.data();
    const double* e_ptr = base_energy.data();
    const double* g_ptr = grade_delta_m.data();
    const double* dem_ptr = demand.data();
    const double* srv_ptr = service.data();
    const double* ear_ptr = earliest.data();
    const double* lat_ptr = latest.data();
    const double* sig_ptr = congestion_mult_std.data();

    Rng rng(seed);
    std::vector<double> scen_costs(static_cast<size_t>(n_scenarios), 0.0);
    int64_t total_cust_visits = 0;
    int64_t total_late_visits = 0;
    int64_t total_tow_events = 0;
    int64_t total_reserve_breaches = 0;
    double sum_late_h = 0.0;
    double sum_energy_kwh = 0.0;
    double sum_chg_cost = 0.0;
    double sum_deg_cost = 0.0;
    double sum_overtime_cost = 0.0;
    double sum_late_cost = 0.0;
    double sum_tow_cost = 0.0;

    const double rho_s = std::sqrt(std::clamp(common_shock_corr, 0.0, 1.0));
    const double rho_i = std::sqrt(std::max(0.0, 1.0 - common_shock_corr));

    for (int sc = 0; sc < n_scenarios; ++sc) {
        double common_z = rng.normal01();
        double total_cost = 0.0;
        bool sc_tow = false;
        bool sc_res = false;

        for (size_t ri = 0; ri < routes.size(); ++ri) {
            const auto& r = routes[ri];
            const auto& ct = charge_targets[ri];
            // Compute initial payload for true load-dependent physics!
            double payload = 0.0;
            for (int node : r) {
                if (node >= 1 && node <= n_cust) payload += dem_ptr[node];
            }
            double t = ear_ptr[0];
            double q = b_cap;
            double r_cost = fixed_cost;

            for (size_t idx = 0; idx + 1 < r.size(); ++idx) {
                int u = r[idx];
                int v = r[idx + 1];
                int flat = u * n_nodes + v;
                double sig = sig_ptr[flat] * sigma_scale;
                double z = rho_s * common_z + rho_i * rng.normal01();
                // Lognormal congestion multiplier with unit mean for clean variance scaling.
                double log_mult = std::exp(sig * z - 0.5 * sig * sig);
                double real_t = t_ptr[flat] * log_mult;

                // True energy: base * temp_mult * (1 + load_coef*(payload/cap - 0.5)) + grade term + congestion drag.
                double load_frac = (capacity > 0.0) ? (payload / capacity) : 0.5;
                double real_e = e_ptr[flat] * ambient_temp_mult *
                                (1.0 + load_energy_coef * (load_frac - 0.5)) *
                                (1.0 + 0.12 * std::max(0.0, log_mult - 1.0)) +
                                grade_energy_coef * (0.6 + 0.4 * load_frac) * g_ptr[flat];
                real_e = std::max(0.05 * e_ptr[flat], real_e);

                double arr = t + real_t;
                q -= real_e;
                sum_energy_kwh += real_e;

                if (q < 0.0) {
                    // Emergency tow/mobile-rescue brings battery back to 25% SoC.
                    sc_tow = true;
                    r_cost += c_tow_penalty;
                    sum_tow_cost += c_tow_penalty;
                    q = 0.25 * b_cap;
                } else if (q < b_min) {
                    sc_res = true;
                    r_cost += c_reserve_breach;
                }

                r_cost += c_dist * d_ptr[flat] + c_drv * real_t;
                double start = std::max(arr, ear_ptr[v]);

                if (v >= 1 && v <= n_cust) {
                    ++total_cust_visits;
                    if (arr > lat_ptr[v] + 1e-6) {
                        double late_h = arr - lat_ptr[v];
                        ++total_late_visits;
                        sum_late_h += late_h;
                        double lcost = c_late_per_h * late_h;
                        r_cost += lcost;
                        sum_late_cost += lcost;
                    }
                    r_cost += c_drv * srv_ptr[v];
                    t = start + srv_ptr[v];
                    payload = std::max(0.0, payload - dem_ptr[v]);
                } else if (v > n_cust && v < sink) {
                    double q_dep = ct[idx + 1];
                    if (q_dep > q + kEps) {
                        // Always obey TRUE CC-CV charging physics in ex-post replay!
                        double dt_chg = cccv_duration(q, q_dep, bps_kwh, rates_kw, false);
                        double max_stat_latest = std::min(lat_ptr[v], lat_ptr[sink] - t_ptr[v * n_nodes + sink]);
                        auto [best_ts, elec_cost] = optimal_tou_charge_start(
                            start, max_stat_latest, q, q_dep,
                            bps_kwh, rates_kw, tou_breaks_h, tou_prices,
                            false, allow_tou_wait
                        );
                        double deg = degradation_cost(q, q_dep, b_cap, c_deg, kappa_soc);
                        r_cost += elec_cost + c_drv * dt_chg + deg;
                        sum_chg_cost += elec_cost;
                        sum_deg_cost += deg;
                        t = best_ts + dt_chg;
                        q = q_dep;
                    } else {
                        t = start;
                    }
                } else {
                    if (arr > shift_limit_h) {
                        double ov = (arr - shift_limit_h) * c_overtime;
                        r_cost += ov;
                        sum_overtime_cost += ov;
                    }
                    t = start;
                }
            }
            total_cost += r_cost;
        }
        scen_costs[sc] = total_cost;
        if (sc_tow) ++total_tow_events;
        if (sc_res) ++total_reserve_breaches;
    }

    py::array_t<double> cost_arr(n_scenarios);
    std::copy(scen_costs.begin(), scen_costs.end(), cost_arr.mutable_data());

    py::dict out;
    out["scenario_costs"] = cost_arr;
    out["late_visit_rate"] = total_cust_visits > 0 ? static_cast<double>(total_late_visits) / total_cust_visits : 0.0;
    out["mean_late_h_per_scenario"] = sum_late_h / n_scenarios;
    out["tow_scenario_rate"] = static_cast<double>(total_tow_events) / n_scenarios;
    out["reserve_breach_rate"] = static_cast<double>(total_reserve_breaches) / n_scenarios;
    out["mean_energy_kwh"] = sum_energy_kwh / n_scenarios;
    out["mean_elec_cost"] = sum_chg_cost / n_scenarios;
    out["mean_deg_cost"] = sum_deg_cost / n_scenarios;
    out["mean_overtime_cost"] = sum_overtime_cost / n_scenarios;
    out["mean_late_cost"] = sum_late_cost / n_scenarios;
    out["mean_tow_cost"] = sum_tow_cost / n_scenarios;
    return out;
}

}  // namespace

PYBIND11_MODULE(_espprc_core, m) {
    m.doc() = "C++17 exact/ng-route bidirectional ESPPRC solver and stochastic EVRP-NL recourse simulator.";
    m.def(
        "solve_espprc",
        &py_solve_espprc,
        "Solve (ng-)ESPPRC with concave CC-CV charging, ToU pricing, Feillet pruning, and optional Righini-Salani bidirectional merge."
    );
    m.def(
        "simulate_routes_mc",
        &py_simulate_routes_mc,
        "Evaluate EVRP routes over correlated congestion & load/grade/temperature physics Monte Carlo scenarios."
    );
}
