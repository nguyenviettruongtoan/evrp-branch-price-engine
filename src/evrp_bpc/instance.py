"""Solomon-style C/R/RC Electric VRPTW instance generator with elevation, ToU tariffs, and CC-CV physics."""

from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class ChargingSpec:
    """3-segment piecewise-linear concave CC-CV fast-charger profile (Montoya et al. 2017)."""

    b_cap_kwh: float = 80.0
    b_min_kwh: float = 8.0  # 10% safety reserve SoC
    bps_frac: tuple[float, ...] = (0.0, 0.72, 0.90, 1.0)
    rates_kw: tuple[float, ...] = (80.0, 32.0, 12.0)  # CC fast -> CV taper 1 -> CV taper 2
    charge_levels_frac: tuple[float, ...] = (0.55, 0.72, 0.88, 1.0)
    tou_breaks_h: tuple[float, ...] = (0.0, 2.5, 5.0, 8.0, 11.0, 24.0)
    tou_prices_usd_kwh: tuple[float, ...] = (0.14, 0.24, 0.34, 0.44, 0.20)
    allow_tou_wait: bool = True

    @property
    def bps_kwh(self) -> list[float]:
        return [f * self.b_cap_kwh for f in self.bps_frac]

    @property
    def charge_levels_kwh(self) -> list[float]:
        return [f * self.b_cap_kwh for f in self.charge_levels_frac]


@dataclass(frozen=True)
class CostSpec:
    """Realistic urban electric commercial-van operating economics."""

    fixed_vehicle_usd: float = 135.0
    c_dist_usd_km: float = 0.22
    c_drv_usd_h: float = 28.0
    c_overtime_usd_h: float = 48.0
    shift_limit_h: float = 8.5
    c_deg_usd_kwh: float = 0.085
    kappa_soc: float = 1.45  # extra degradation multiplier at high avg SoC (> 50%)
    c_late_usd_h: float = 180.0  # strict B2B time-window SLA penalty
    c_tow_penalty_usd: float = 850.0  # emergency roadside mobile rescue/tow
    c_reserve_breach_usd: float = 45.0  # operational penalty for violating B_min reserve


@dataclass
class EVRPInstance:
    """Complete E-VRPTW-NL-ToU instance with node layout [0=depot, 1..N=cust, N+1..N+M=stat, sink]."""

    name: str
    topology: str  # "C" (clustered), "R" (random), "RC" (mixed)
    seed: int
    n_cust: int
    n_stat: int
    coords_km: np.ndarray  # (n_nodes, 2)
    elevation_m: np.ndarray  # (n_nodes,)
    demand_kg: np.ndarray  # (n_nodes,)
    service_h: np.ndarray  # (n_nodes,)
    earliest_h: np.ndarray  # (n_nodes,)
    latest_h: np.ndarray  # (n_nodes,)
    dist_km: np.ndarray  # (n_nodes, n_nodes)
    road_class: np.ndarray  # (n_nodes, n_nodes) in {0:hwy, 1:art, 2:downtown, 3:ind}
    base_ttime_h: np.ndarray  # (n_nodes, n_nodes)
    base_energy_kwh: np.ndarray  # (n_nodes, n_nodes)
    grade_delta_m: np.ndarray  # (n_nodes, n_nodes)
    congestion_std: np.ndarray  # (n_nodes, n_nodes) log-normal std per leg
    capacity_kg: float
    max_vehicles: int
    max_charges: int
    charging: ChargingSpec
    costs: CostSpec
    load_energy_coef: float = 0.24
    grade_energy_coef: float = 0.012  # kWh per meter climbed at mid-payload
    ambient_temp_mult: float = 1.0  # >1.0 in cold weather / HVAC load
    common_shock_corr: float = 0.45

    @property
    def sink(self) -> int:
        return self.n_cust + self.n_stat + 1

    @property
    def n_nodes(self) -> int:
        return self.n_cust + self.n_stat + 2

    def with_overrides(self, **kwargs) -> EVRPInstance:
        """Return a shallow copy with updated arrays or scalars (e.g. conformal buffers)."""
        d = dict(self.__dict__)
        d.update(kwargs)
        return EVRPInstance(**d)

    def with_battery_health(self, soh_frac: float) -> EVRPInstance:
        """Create stress-test instance with degraded State-of-Health battery capacity."""
        chg = replace(
            self.charging,
            b_cap_kwh=self.charging.b_cap_kwh * soh_frac,
            b_min_kwh=self.charging.b_min_kwh * soh_frac,
        )
        return self.with_overrides(charging=chg)


def generate_evrp_instance(
    n_cust: int = 16,
    n_stat: int = 3,
    topology: str = "RC",
    seed: int = 42,
    area_km: float = 68.0,
    b_cap_kwh: float = 72.0,
    horizon_h: float = 9.5,
    tw_width_scale: float = 1.0,
    demand_scale: float = 1.0,
) -> EVRPInstance:
    """Generate a physically grounded Solomon-style C/R/RC E-VRPTW-NL instance."""
    rng = np.random.default_rng(seed)
    sink = n_cust + n_stat + 1
    n_nodes = sink + 1

    depot_xy = np.array([area_km * 0.5, area_km * 0.5])
    cust_xy = np.zeros((n_cust, 2), dtype=np.float64)
    if topology == "C":
        n_clusters = max(2, min(4, n_cust // 4))
        angles = np.linspace(0.0, 2.0 * np.pi, n_clusters, endpoint=False) + rng.uniform(-0.3, 0.3)
        centers = depot_xy[None, :] + (0.33 * area_km) * np.column_stack([np.cos(angles), np.sin(angles)])
        for i in range(n_cust):
            cid = i % n_clusters
            cust_xy[i] = np.clip(centers[cid] + rng.normal(0.0, 0.065 * area_km, size=2), 2.0, area_km - 2.0)
    elif topology == "R":
        cust_xy = rng.uniform(3.0, area_km - 3.0, size=(n_cust, 2))
    elif topology == "RC":
        n_half = n_cust // 2
        n_clusters = max(2, min(3, max(1, n_half // 3)))
        angles = np.linspace(0.2, 2.0 * np.pi + 0.2, n_clusters, endpoint=False) + rng.uniform(-0.25, 0.25)
        centers = depot_xy[None, :] + (0.35 * area_km) * np.column_stack([np.cos(angles), np.sin(angles)])
        for i in range(n_half):
            cid = i % n_clusters
            cust_xy[i] = np.clip(centers[cid] + rng.normal(0.0, 0.06 * area_km, size=2), 2.0, area_km - 2.0)
        cust_xy[n_half:] = rng.uniform(3.0, area_km - 3.0, size=(n_cust - n_half, 2))
        rng.shuffle(cust_xy)
    else:
        raise ValueError(f"Unknown topology: {topology}")

    # Place fast-charging stations along radial corridor ring around depot.
    stat_xy = np.zeros((n_stat, 2), dtype=np.float64)
    if n_stat > 0:
        s_angles = np.linspace(0.4, 2.0 * np.pi + 0.4, n_stat, endpoint=False) + rng.uniform(-0.2, 0.2)
        radii = 0.24 * area_km + rng.uniform(-0.04, 0.05, size=n_stat) * area_km
        stat_xy = np.clip(
            depot_xy[None, :] + radii[:, None] * np.column_stack([np.cos(s_angles), np.sin(s_angles)]),
            4.0,
            area_km - 4.0,
        )

    coords = np.zeros((n_nodes, 2), dtype=np.float64)
    coords[0] = depot_xy
    coords[1 : n_cust + 1] = cust_xy
    if n_stat > 0:
        coords[n_cust + 1 : sink] = stat_xy
    coords[sink] = depot_xy

    # Smooth topographic elevation field (hills + valley ridge -> grade energy delta).
    x_norm = (coords[:, 0] - area_km * 0.5) / area_km
    y_norm = (coords[:, 1] - area_km * 0.5) / area_km
    elevation = 45.0 + 110.0 * np.sin(2.8 * x_norm) * np.cos(2.3 * y_norm) + 55.0 * x_norm + rng.normal(0.0, 6.0, n_nodes)
    elevation[sink] = elevation[0]

    # Urban road-network distance factor (~1.22x Euclidean, higher near downtown center).
    diff = coords[:, None, :] - coords[None, :, :]
    euclid = np.sqrt(np.sum(diff ** 2, axis=-1))
    mid_xy = 0.5 * (coords[:, None, :] + coords[None, :, :])
    mid_r = np.sqrt(np.sum((mid_xy - depot_xy[None, None, :]) ** 2, axis=-1)) / (0.5 * area_km)
    circuity = 1.18 + 0.14 * np.clip(1.0 - mid_r, 0.0, 1.0)
    dist_km = euclid * circuity
    np.fill_diagonal(dist_km, 0.0)
    # Keep depot-sink distance zero.
    dist_km[0, sink] = 0.0
    dist_km[sink, 0] = 0.0

    # Assign road classes deterministically from distance & centrality for correlation structure.
    road_class = np.zeros((n_nodes, n_nodes), dtype=np.int32)
    for i in range(n_nodes):
        for j in range(n_nodes):
            if i == j:
                continue
            if dist_km[i, j] >= 32.0:
                road_class[i, j] = 0  # highway
            elif mid_r[i, j] < 0.38:
                road_class[i, j] = 2  # downtown congested core
            elif (i + j) % 4 == 0:
                road_class[i, j] = 3  # industrial zone
            else:
                road_class[i, j] = 1  # urban arterial

    # Speed (km/h), base travel time (h), and congestion log-normal std per road class.
    class_speed = np.array([62.0, 38.0, 26.0, 34.0])
    class_std = np.array([0.16, 0.19, 0.27, 0.14])
    speed = class_speed[road_class]
    base_ttime = np.where(dist_km > 0.0, dist_km / speed, 0.0)
    congestion_std = class_std[road_class] * (dist_km > 0.0)

    # Physics base energy consumption (~0.34-0.44 kWh/km for 3.5t urban electric delivery van,
    # tuned so longer multi-stop routes genuinely require mid-shift CC-CV charging!).
    grade_delta = elevation[None, :] - elevation[:, None]
    eff_kwh_km = np.array([0.46, 0.42, 0.48, 0.40])[road_class]
    base_energy = eff_kwh_km * dist_km + 0.012 * np.maximum(grade_delta, 0.0) - 0.005 * np.maximum(-grade_delta, 0.0)
    base_energy = np.where(dist_km > 0.0, np.maximum(0.08 * dist_km, base_energy), 0.0)

    # Demand, service times, and reachable time windows centered around feasible tours.
    demand = np.zeros(n_nodes, dtype=np.float64)
    demand[1 : n_cust + 1] = np.round(rng.uniform(120.0, 420.0, size=n_cust) * demand_scale, 1)
    service = np.zeros(n_nodes, dtype=np.float64)
    service[1 : n_cust + 1] = np.round(rng.uniform(0.18, 0.35, size=n_cust), 3)

    earliest = np.zeros(n_nodes, dtype=np.float64)
    latest = np.full(n_nodes, horizon_h, dtype=np.float64)
    # Generate windows anchored around radial travel time so every customer is feasible from depot.
    for i in range(1, n_cust + 1):
        min_arr = base_ttime[0, i]
        max_arr = horizon_h - base_ttime[i, sink] - service[i] - 0.25
        span = max(0.3, max_arr - min_arr)
        if topology == "C":
            wave = (i % 3) / 3.0
            center = min_arr + span * np.clip(wave * 0.72 + rng.uniform(0.08, 0.26), 0.05, 0.90)
            half_w = rng.uniform(0.65, 1.15) * tw_width_scale
        elif topology == "R":
            center = min_arr + rng.uniform(0.10, 0.88) * span
            half_w = rng.uniform(0.85, 1.55) * tw_width_scale
        else:
            center = min_arr + rng.uniform(0.08, 0.88) * span
            half_w = rng.uniform(0.70, 1.35) * tw_width_scale
        e_i = max(min_arr + 0.05, center - half_w)
        l_i = min(max_arr, max(e_i + 0.65 * tw_width_scale, center + half_w))
        earliest[i] = round(e_i, 3)
        latest[i] = round(l_i, 3)

    capacity_kg = 1400.0
    max_vehicles = max(3, int(np.ceil(np.sum(demand) / (0.68 * capacity_kg))) + 2)
    charging = ChargingSpec(b_cap_kwh=b_cap_kwh, b_min_kwh=0.10 * b_cap_kwh)
    costs = CostSpec(shift_limit_h=horizon_h - 1.0)

    return EVRPInstance(
        name=f"{topology}_N{n_cust}_M{n_stat}_s{seed}",
        topology=topology,
        seed=seed,
        n_cust=n_cust,
        n_stat=n_stat,
        coords_km=coords,
        elevation_m=elevation,
        demand_kg=demand,
        service_h=service,
        earliest_h=earliest,
        latest_h=latest,
        dist_km=dist_km,
        road_class=road_class,
        base_ttime_h=base_ttime,
        base_energy_kwh=base_energy,
        grade_delta_m=grade_delta,
        congestion_std=congestion_std,
        capacity_kg=capacity_kg,
        max_vehicles=max_vehicles,
        max_charges=2,
        charging=charging,
        costs=costs,
    )
