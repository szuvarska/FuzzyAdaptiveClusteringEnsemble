"""
Full benchmark (v2) for ACE and Fuzzy-ACE, driven by notebooks/09_full_benchmark.ipynb.

Phase A - Fuzzy-ACE enhancement grid
    Every combination of the levels in ``FACTORS`` (2 x 4 x 2 x 2 x 2 = 64 configurations by default) is run on
    every dataset, k setting and seed. Work is shared between configurations: Stage 1 (the base partitions) runs
    once per Stage 1 level (fuzzifier strategy), Stage 2 once per combination of Stage 2 levels and Stage 3 once
    per alpha_2 rule. For a given seed every configuration therefore sees exactly the same base partitions (a
    paired comparison), and the grid costs far less than independent runs. Reported times are per configuration
    (Stage 1 + Stage 2 + Stage 3), i.e. what a standalone run of that configuration costs.

Phase B - final comparison
    K-Means, FCM, EAC, ACE and chosen Fuzzy-ACE variants, stored in the format of src.experiments
    (raw_results.csv, predicted_labels.csv, summary.csv, tables/), so src.stats_tests.run_statistical_tests applies.

Both phases write every finished task to disk at once and resume where they stopped.
Times: ``runtime_s`` is wall-clock time, ``cpu_time_s`` CPU time of the process (all threads).
"""
from __future__ import annotations

import copy
import itertools
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from functools import lru_cache, partial
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.baselines import EACClusterer, FCMClusterer, KMeansClusterer
from src.datasets import ALL_DATASETS, DATASET_SPECS, DEFAULT_DATA_DIR, load_dataset
from src.ensemble import AdaptiveClusteringEnsemble
from src.experiments import KEY_COLUMNS, RAW_COLUMNS, CsvAppender, _completed_keys, _parallel_map, write_config
from src.models import FCMMember, KMeansMember

# ----------------------------------------------------------------------------------------------
# Enhancement grid
# ----------------------------------------------------------------------------------------------
# factor -> level -> keyword arguments by destination:
#   "member":   FCMMember(...)                      (fuzzifier strategy, Stage 2 correlation)
#   "ensemble": AdaptiveClusteringEnsemble(...)     (Stage 2 scoring / thresholds)
#   "stage3":   attributes set before Stage 3       (alpha_2 rule)
FACTORS: Dict[str, Dict[str, dict]] = {
    "corr": {
        "set": {"member": {"correlation": "set"}},
        "pearson": {"member": {"correlation": "pearson"}},
    },
    "m": {
        "range_1.5_2.5": {"member": {"m_fuzz_range": (1.5, 2.5)}},
        "range_1.05_1.5": {"member": {"m_fuzz_range": (1.05, 1.5)}},
        "sj": {"member": {"m_strategy": "sj"}},
        "target_0.7": {"member": {"m_strategy": "target", "target_crispness": 0.7}},
    },
    "score": {
        "raw": {},
        "lcb": {"ensemble": {"score_mode": "lcb", "lcb_z": 1.96}},
    },
    "pair": {
        "none": {},
        "support_0.3": {"ensemble": {"pair_beta_support": 0.3}},
    },
    "alpha2": {
        "fixed_0.7": {"stage3": {"alpha_2_strategy": "fixed"}},
        "margin_0.8": {"stage3": {"alpha_2_strategy": "margin_quantile", "certain_fraction": 0.8}},
    },
}
# Stage at which each factor acts (1 = base partitions, 2 = consensus merging, 3 = crisp assignment)
FACTOR_STAGE: Dict[str, int] = {"corr": 2, "m": 1, "score": 2, "pair": 2, "alpha2": 3}
# Fuzzy-ACE as in the last commit before the enhancements
ORIGINAL: Dict[str, str] = {"corr": "set", "m": "range_1.5_2.5", "score": "raw", "pair": "none",
                            "alpha2": "fixed_0.7"}

GROUP_COLUMNS = ["setting", "dataset", "run"]


@dataclass
class BenchmarkConfig:
    name: str = "benchmark_v2"
    datasets: List[str] = field(default_factory=lambda: list(ALL_DATASETS))
    settings: List[str] = field(default_factory=lambda: ["fixed", "variable"])
    n_runs: int = 10
    base_seed: int = 0
    m_partitions: int = 10
    sampling_ratio: float = 0.7
    alpha_1: float = 0.8
    alpha_1_min: float = 0.6
    alpha_2: float = 0.7
    delta_alpha: float = 0.1
    max_instances: Optional[int] = 5000
    subsample_seed: int = 0
    data_dir: str = DEFAULT_DATA_DIR
    n_jobs: int = -1
    factors: Dict[str, Dict[str, dict]] = field(default_factory=lambda: copy.deepcopy(FACTORS))
    factor_stage: Dict[str, int] = field(default_factory=lambda: dict(FACTOR_STAGE))
    original: Dict[str, str] = field(default_factory=lambda: dict(ORIGINAL))


class _Timer:
    """Wall-clock and CPU time of a block."""

    def __enter__(self):
        self._wall, self._cpu = time.perf_counter(), time.process_time()
        return self

    def __exit__(self, *exc):
        self.wall = time.perf_counter() - self._wall
        self.cpu = time.process_time() - self._cpu
        return False


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def config_levels(factors: Dict[str, dict], only: Optional[List[str]] = None) -> List[Dict[str, str]]:
    """Every combination of levels (of the factors in ``only``, default all), as {factor: level} dicts."""
    names = [f for f in factors if only is None or f in only]
    return [dict(zip(names, combo)) for combo in itertools.product(*(list(factors[f]) for f in names))]


def config_name(levels: Dict[str, str]) -> str:
    return "|".join(f"{f}={lvl}" for f, lvl in levels.items())


def parse_config(name: str) -> Dict[str, str]:
    return dict(part.split("=", 1) for part in name.split("|"))


def merged_kwargs(levels: Dict[str, str], factors: Dict[str, dict], part: str) -> dict:
    out = {}
    for f, lvl in levels.items():
        out.update(factors[f][lvl].get(part, {}))
    return out


def reference_levels(cfg: BenchmarkConfig) -> Dict[str, str]:
    """cfg.original, with the first level for any factor it does not mention."""
    return {f: cfg.original.get(f, next(iter(cfg.factors[f]))) for f in cfg.factors}


def _check_factors(cfg: BenchmarkConfig) -> None:
    missing = [f for f in cfg.factors if f not in cfg.factor_stage]
    if missing:
        raise ValueError(f"factor_stage has no stage for factors {missing}")
    for f, lvl in reference_levels(cfg).items():
        if lvl not in cfg.factors[f]:
            raise ValueError(f"original level '{lvl}' is not a level of factor '{f}'")


def _ensemble_common(cfg: BenchmarkConfig, k: int, setting: str, seed: int) -> dict:
    return dict(m_partitions=cfg.m_partitions, k_clusters=k, variable_k=setting == "variable",
                sampling_ratio=cfg.sampling_ratio, alpha_1=cfg.alpha_1, alpha_1_min=cfg.alpha_1_min,
                alpha_2=cfg.alpha_2, delta_alpha=cfg.delta_alpha, random_state=seed)


def _stage3_defaults(cfg: BenchmarkConfig) -> dict:
    return {"alpha_2": cfg.alpha_2, "alpha_2_strategy": "fixed", "certain_fraction": 0.65}


@lru_cache(maxsize=64)
def load_data(dataset: str, data_dir: str, max_instances: Optional[int], subsample_seed: int):
    """(Dataset, preprocessed X); cached per process."""
    ds = load_dataset(dataset, data_dir).subsample(max_instances, subsample_seed)
    return ds, ds.preprocessed()


def _available(cfg: BenchmarkConfig) -> List[str]:
    found = []
    for d in cfg.datasets:
        try:
            load_data(d, cfg.data_dir, cfg.max_instances, cfg.subsample_seed)
            found.append(d)
        except FileNotFoundError as exc:
            print(f"SKIP {d}: {exc}")
    return found


def _cfg_dict(cfg: BenchmarkConfig) -> dict:
    return asdict(cfg)


def _scores(y_true, labels) -> dict:
    return {"ari": adjusted_rand_score(y_true, labels), "nmi": normalized_mutual_info_score(y_true, labels),
            "n_clusters_found": int(len(np.unique(labels)))}


# ----------------------------------------------------------------------------------------------
# Phase A: enhancement grid
# ----------------------------------------------------------------------------------------------
def grid_columns(factors: Dict[str, dict]) -> List[str]:
    return (["setting", "dataset", "run", "seed", "config", *factors, "k_true", "n_instances", "n_features",
             "ari", "nmi", "n_clusters_found", "uncertain_ratio", "n_eliminated", "final_alpha_1", "m_mean",
             "t_stage1_s", "t_stage2_s", "t_stage3_s", "runtime_s",
             "cpu_stage1_s", "cpu_stage2_s", "cpu_stage3_s", "cpu_time_s", "status", "error", "timestamp"])


def grid_job(cfg: BenchmarkConfig, setting: str, dataset: str, run: int) -> List[dict]:
    """All configurations for one (setting, dataset, run), sharing Stage 1 and Stage 2 where possible."""
    ds, X = load_data(dataset, cfg.data_dir, cfg.max_instances, cfg.subsample_seed)
    seed, n = cfg.base_seed + run, X.shape[0]
    factors, stage = cfg.factors, cfg.factor_stage
    by_stage = {s: [f for f in factors if stage[f] == s] for s in (1, 2, 3)}
    common = _ensemble_common(cfg, ds.k, setting, seed)
    base = {"setting": setting, "dataset": dataset, "run": run, "seed": seed, "k_true": ds.k,
            "n_instances": n, "n_features": X.shape[1]}
    rows = []

    for lv1 in config_levels(factors, by_stage[1]):
        member1 = FCMMember(**merged_kwargs(lv1, factors, "member"))
        generator = AdaptiveClusteringEnsemble(member1, **common)
        err1, theta = None, None
        try:
            with _Timer() as t1:
                theta = generator.stage1_transformation(X)
        except Exception as exc:
            err1 = f"Stage 1: {type(exc).__name__}: {exc}"
        m_mean = float(np.mean(member1.m_history_)) if member1.m_history_ else np.nan

        for lv2 in config_levels(factors, by_stage[2]):
            lv12 = {**lv1, **lv2}
            err2, ens = err1, None
            if err2 is None:
                try:
                    member = FCMMember(**merged_kwargs(lv12, factors, "member"))
                    ens = AdaptiveClusteringEnsemble(member, **{**common, **merged_kwargs(lv12, factors, "ensemble")})
                    ens.partition_ids_ = generator.partition_ids_
                    ens.column_k_, ens.column_m_ = generator.column_k_, generator.column_m_
                    with _Timer() as t2:
                        theta_1, theta_2 = ens.stage2_consensus_merging(theta, n)
                except Exception as exc:
                    err2 = f"Stage 2: {type(exc).__name__}: {exc}"

            for lv3 in config_levels(factors, by_stage[3]):
                all_levels = {**lv12, **lv3}
                levels = {f: all_levels[f] for f in factors}
                row = {**base, "config": config_name(levels), **levels, "m_mean": m_mean}
                if err2 is None:
                    try:
                        for key, val in {**_stage3_defaults(cfg), **merged_kwargs(levels, factors, "stage3")}.items():
                            setattr(ens, key, val)
                        with _Timer() as t3:
                            labels = ens.stage3_hard_clustering(theta_1, theta_2)
                        row.update(_scores(ds.y, labels))
                        row.update(uncertain_ratio=ens.uncertain_ratio_, n_eliminated=ens.n_eliminated_,
                                   final_alpha_1=ens.final_alpha_1_,
                                   t_stage1_s=t1.wall, t_stage2_s=t2.wall, t_stage3_s=t3.wall,
                                   runtime_s=t1.wall + t2.wall + t3.wall,
                                   cpu_stage1_s=t1.cpu, cpu_stage2_s=t2.cpu, cpu_stage3_s=t3.cpu,
                                   cpu_time_s=t1.cpu + t2.cpu + t3.cpu, status="ok", error="")
                    except Exception as exc:
                        row.update(status="failed", error=f"Stage 3: {type(exc).__name__}: {exc}")
                else:
                    row.update(status="failed", error=err2)
                row["timestamp"] = datetime.now().isoformat(timespec="seconds")
                rows.append(row)
    return rows


def _completed_grid(raw_path: str, n_configs: int) -> set:
    """(setting, dataset, run) groups that already have a row for every configuration."""
    if not os.path.exists(raw_path) or os.path.getsize(raw_path) == 0:
        return set()
    done = pd.read_csv(raw_path, usecols=GROUP_COLUMNS + ["config"])
    counts = done.groupby(GROUP_COLUMNS)["config"].nunique()
    return {(s, d, int(r)) for (s, d, r), c in counts.items() if c >= n_configs}


def load_grid(out_dir: str) -> pd.DataFrame:
    raw = pd.read_csv(os.path.join(out_dir, "raw_results.csv"))
    return raw.drop_duplicates(subset=GROUP_COLUMNS + ["config"], keep="last").reset_index(drop=True)


def run_grid(cfg: BenchmarkConfig, out_dir: str, resume: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Phase A. Writes raw_results.csv (one row per configuration and run) and config.json to out_dir."""
    _check_factors(cfg)
    os.makedirs(out_dir, exist_ok=True)
    configs = config_levels(cfg.factors)
    original = config_name(reference_levels(cfg))
    write_config(out_dir, _cfg_dict(cfg), extra={"n_configs": len(configs), "original_config": original})
    raw_path = os.path.join(out_dir, "raw_results.csv")
    if not resume and os.path.exists(raw_path):
        os.remove(raw_path)
    done = _completed_grid(raw_path, len(configs))
    datasets = _available(cfg)
    tasks = [(s, d, r) for s in cfg.settings for d in datasets for r in range(cfg.n_runs) if (s, d, r) not in done]
    if verbose:
        print(f"[{cfg.name}] {len(configs)} configurations; {len(tasks)} (setting, dataset, run) tasks to do "
              f"({len(done)} already stored) -> {out_dir}")

    writer = CsvAppender(raw_path, grid_columns(cfg.factors))
    start = time.perf_counter()
    for i, rows in enumerate(_parallel_map(partial(grid_job, cfg), tasks, cfg.n_jobs), 1):
        for row in rows:
            writer.append(row)
        if verbose:
            ok = [r for r in rows if r["status"] == "ok"]
            ref = next((r for r in ok if r["config"] == original), None)
            best = max(ok, key=lambda r: r["ari"]) if ok else None
            r0 = rows[0]
            print(f"  [{i}/{len(tasks)}] {r0['setting']:8s} {r0['dataset']:18s} run {r0['run']}: "
                  f"{len(ok)}/{len(rows)} ok | original ARI {ref['ari'] if ref else float('nan'):.3f} | "
                  f"best ARI {best['ari'] if best else float('nan'):.3f} | "
                  f"{(time.perf_counter() - start) / 60:.1f} min")
    return load_grid(out_dir)


def summarize_grid(raw: pd.DataFrame, factors: Dict[str, dict], out_dir: Optional[str] = None) -> pd.DataFrame:
    """Mean / std per (configuration, setting, dataset)."""
    ok = raw[raw["status"] == "ok"]
    summary = (ok.groupby(["config", *factors, "setting", "dataset"])
                 .agg(ari_mean=("ari", "mean"), ari_std=("ari", "std"),
                      nmi_mean=("nmi", "mean"), nmi_std=("nmi", "std"),
                      runtime_mean_s=("runtime_s", "mean"), cpu_time_mean_s=("cpu_time_s", "mean"),
                      uncertain_mean=("uncertain_ratio", "mean"), m_mean=("m_mean", "mean"),
                      n_runs=("run", "count"))
                 .reset_index())
    if out_dir:
        summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    return summary


# ----------------------------------------------------------------------------------------------
# Phase A analysis
# ----------------------------------------------------------------------------------------------
def score_table(summary: pd.DataFrame, metric: str = "ari", configs: Optional[List[str]] = None,
                column: str = "config") -> pd.DataFrame:
    """Blocks (dataset, setting) x configurations of mean scores; blocks with a missing value are dropped."""
    tab = summary.pivot_table(index=["dataset", "setting"], columns=column, values=f"{metric}_mean")
    if configs is not None:
        tab = tab[configs]
    dropped = tab.index[tab.isna().any(axis=1)]
    if len(dropped):
        print(f"WARNING [{metric}]: dropping blocks with missing scores: {list(dropped)}")
    return tab.dropna(axis=0, how="any")


def _avg_ranks(summary: pd.DataFrame, metric: str) -> pd.Series:
    tab = score_table(summary, metric)
    return tab.rank(axis=1, ascending=False, method="average").mean()


def rank_configs(summary: pd.DataFrame, metric: str = "ari", reference: Optional[str] = None,
                 factors: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Average rank of every configuration over the (dataset, setting) blocks (1 = best).
    metric: "ari", "nmi" or "both" (mean of the ARI and NMI ranks). Sorted best first.
    """
    r_ari, r_nmi = _avg_ranks(summary, "ari"), _avg_ranks(summary, "nmi")
    sel = {"ari": r_ari, "nmi": r_nmi, "both": (r_ari + r_nmi) / 2}[metric]
    ari_tab, nmi_tab = score_table(summary, "ari"), score_table(summary, "nmi")
    out = pd.DataFrame({"avg_rank": sel, "avg_rank_ari": r_ari, "avg_rank_nmi": r_nmi,
                        "ari_mean": ari_tab.mean(), "nmi_mean": nmi_tab.mean()})
    for setting in ari_tab.index.get_level_values("setting").unique():
        out[f"ari_{setting}"] = ari_tab.xs(setting, level="setting").mean()
    out["cpu_time_mean_s"] = summary.groupby("config")["cpu_time_mean_s"].mean()
    if reference is not None and reference in ari_tab.columns:
        diff = ari_tab.sub(ari_tab[reference], axis=0)
        out["ari_wins_vs_original"] = (diff > 0.005).sum()
        out["ari_losses_vs_original"] = (diff < -0.005).sum()
    out = out.sort_values(["avg_rank", "ari_mean"], ascending=[True, False])
    out.insert(0, "position", np.arange(1, len(out) + 1))
    if factors:
        levels = pd.DataFrame([parse_config(c) for c in out.index], index=out.index)
        out = pd.concat([levels[[f for f in factors if f in levels]], out], axis=1)
    return out


def holm(p_values) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN treated as 1)."""
    p = np.nan_to_num(np.asarray(p_values, dtype=float), nan=1.0)
    order, m = np.argsort(p), len(p)
    adj, running = np.empty(m), 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj


def wilcoxon_vs(table: pd.DataFrame, reference: str, alpha: float = 0.05, tol: float = 0.005) -> pd.DataFrame:
    """Wilcoxon signed-rank test of every column against ``reference`` over the rows (blocks), Holm-corrected."""
    rows = []
    for col in table.columns:
        if col == reference:
            continue
        d = (table[col] - table[reference]).dropna()
        nz = d[d.abs() > 1e-12]
        p = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 6 else (1.0 if len(nz) == 0 else np.nan)
        rows.append({"method": col, "mean_diff": d.mean(), "median_diff": d.median(),
                     "wins": int((d > tol).sum()), "losses": int((d < -tol).sum()),
                     "ties": int((d.abs() <= tol).sum()), "p_value": p})
    out = pd.DataFrame(rows).set_index("method")
    out["p_holm"] = holm(out["p_value"].values)
    out["significant"] = out["p_holm"] < alpha
    return out.sort_values("mean_diff", ascending=False)


def factor_effects(summary: pd.DataFrame, cfg: BenchmarkConfig, metric: str = "ari", tol: float = 0.005) -> pd.DataFrame:
    """
    Effect of each enhancement: for every factor level vs the factor's original level, the score difference
    between configurations identical in every other factor. Averaged over all other-factor combinations and
    blocks ("all"), and also with every other factor at its original level ("alone").
    """
    ref = reference_levels(cfg)
    factors = list(cfg.factors)
    rows = []
    for f in factors:
        others = [g for g in factors if g != f]
        piv = summary.pivot_table(index=["dataset", "setting", *others], columns=f, values=f"{metric}_mean")
        for lvl in cfg.factors[f]:
            if lvl == ref[f] or lvl not in piv or ref[f] not in piv:
                continue
            d = (piv[lvl] - piv[ref[f]]).dropna()
            mask = np.ones(len(d), dtype=bool)
            for g in others:
                mask &= d.index.get_level_values(g) == ref[g]
            alone = d[mask]
            rows.append({"factor": f, "level": lvl, "vs": ref[f], "mean_diff_all": d.mean(),
                         "share_better": (d > tol).mean(), "share_worse": (d < -tol).mean(),
                         "mean_diff_alone": alone.mean() if len(alone) else np.nan})
    return pd.DataFrame(rows)


def interaction_table(summary: pd.DataFrame, factor_a: str, factor_b: str, metric: str = "ari") -> pd.DataFrame:
    """Mean score for every (level of a, level of b), averaged over all other factors and blocks."""
    return summary.groupby([factor_a, factor_b])[f"{metric}_mean"].mean().unstack()


def lodo_selection(summary: pd.DataFrame, reference: str, metric: str = "ari") -> pd.DataFrame:
    """
    Leave-one-dataset-out check of the selection: for every dataset, pick the best configuration by average
    rank on the other datasets and score it on the held-out one (mean over settings). Its mean gain over the
    original is an estimate of the improvement that does not reuse the evaluation data for the choice.
    """
    score = "nmi" if metric == "nmi" else "ari"
    rows = []
    for d in summary["dataset"].unique():
        train, test = summary[summary["dataset"] != d], summary[summary["dataset"] == d]
        chosen = rank_configs(train, metric).index[0]
        held = test.groupby("config")[f"{score}_mean"].mean()
        rows.append({"dataset": d, "selected": chosen, "selected_score": held.get(chosen, np.nan),
                     "original_score": held.get(reference, np.nan), "oracle_config": held.idxmax(),
                     "oracle_score": held.max()})
    out = pd.DataFrame(rows).set_index("dataset")
    out["gain_vs_original"] = out["selected_score"] - out["original_score"]
    out["regret_vs_oracle"] = out["oracle_score"] - out["selected_score"]
    return out


# ----------------------------------------------------------------------------------------------
# Phase B: final comparison
# ----------------------------------------------------------------------------------------------
def tuned_fcm_m(levels: Dict[str, str], cfg: BenchmarkConfig, X: np.ndarray, k: int, seed: int) -> float:
    """Single-FCM fuzzifier matching a Fuzzy-ACE configuration's m strategy (midpoint of a range)."""
    member = FCMMember(**merged_kwargs(levels, cfg.factors, "member"))
    if member.m_strategy == "range":
        return float(np.mean(member.m_fuzz_range)) if member.m_fuzz_range is not None else float(member.m_fuzz)
    return float(member._choose_m(X, k, seed)[0])


def build_final_method(spec: dict, k: int, setting: str, seed: int, cfg: BenchmarkConfig, X: np.ndarray):
    """
    spec["type"]: "KMeans" | "FCM" | "EAC" | "ACE" | "Fuzzy-ACE".
    FCM: "m_fuzz" (default 2.0) or "m_from_levels" (a Fuzzy-ACE configuration whose m strategy it copies).
    Fuzzy-ACE: "levels" ({factor: level}).
    """
    kind, variable_k = spec["type"], setting == "variable"
    if kind == "KMeans":
        return KMeansClusterer(k, n_init=1, random_state=seed)
    if kind == "FCM":
        m = spec.get("m_fuzz", 2.0)
        if "m_from_levels" in spec:
            m = tuned_fcm_m(spec["m_from_levels"], cfg, X, k, seed)
        return FCMClusterer(k, m_fuzz=m, random_state=seed)
    if kind == "EAC":
        return EACClusterer(k, m_partitions=cfg.m_partitions, variable_k=variable_k,
                            sampling_ratio=cfg.sampling_ratio, random_state=seed)
    common = _ensemble_common(cfg, k, setting, seed)
    if kind == "ACE":
        return AdaptiveClusteringEnsemble(KMeansMember(), **common)
    if kind == "Fuzzy-ACE":
        levels = {**reference_levels(cfg), **spec["levels"]}
        member = FCMMember(**merged_kwargs(levels, cfg.factors, "member"))
        kwargs = {**common, **merged_kwargs(levels, cfg.factors, "ensemble"),
                  **_stage3_defaults(cfg), **merged_kwargs(levels, cfg.factors, "stage3")}
        return AdaptiveClusteringEnsemble(member, **kwargs)
    raise ValueError(f"Unknown method type '{kind}'")


def final_job(cfg: BenchmarkConfig, specs: Dict[str, dict], setting: str, dataset: str, method: str, run: int):
    ds, X = load_data(dataset, cfg.data_dir, cfg.max_instances, cfg.subsample_seed)
    seed = cfg.base_seed + run
    row = {"experiment": cfg.name, "setting": setting, "dataset": dataset, "method": method, "run": run,
           "seed": seed, "k_true": ds.k, "n_instances": X.shape[0], "n_features": X.shape[1],
           "ari": np.nan, "nmi": np.nan, "n_clusters_found": np.nan, "runtime_s": np.nan, "cpu_time_s": np.nan,
           "status": "ok", "error": "", "final_alpha_1": np.nan}
    labels = None
    timer = _Timer()
    try:
        with timer:
            model = build_final_method(specs[method], ds.k, setting, seed, cfg, X)
            labels = np.asarray(model.fit_predict(X))
        row.update(_scores(ds.y, labels))
        row["final_alpha_1"] = getattr(model, "final_alpha_1_", np.nan)
    except Exception as exc:
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        timer.wall = timer.cpu = np.nan
    row["runtime_s"], row["cpu_time_s"] = timer.wall, timer.cpu
    row["timestamp"] = datetime.now().isoformat(timespec="seconds")
    return row, labels


def load_final(out_dir: str) -> pd.DataFrame:
    raw = pd.read_csv(os.path.join(out_dir, "raw_results.csv"))
    return raw.drop_duplicates(subset=KEY_COLUMNS, keep="last").reset_index(drop=True)


def summarize_final(raw: pd.DataFrame, out_dir: str, method_order: List[str]) -> pd.DataFrame:
    """summary.csv (format of src.experiments, read by src.stats_tests) and dataset x method tables."""
    ok = raw[raw["status"] == "ok"]
    summary = (ok.groupby(["setting", "dataset", "method"])
                 .agg(ari_mean=("ari", "mean"), ari_std=("ari", "std"),
                      nmi_mean=("nmi", "mean"), nmi_std=("nmi", "std"),
                      runtime_mean_s=("runtime_s", "mean"), cpu_time_mean_s=("cpu_time_s", "mean"),
                      n_runs_ok=("run", "count"))
                 .reset_index())
    failed = raw[raw["status"] != "ok"].groupby(["setting", "dataset", "method"]).size()
    summary["n_runs_failed"] = [int(failed.get((r.setting, r.dataset, r.method), 0)) for r in summary.itertuples()]
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    tables_dir = os.path.join(out_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    for setting in summary["setting"].unique():
        sub = summary[summary["setting"] == setting]
        for metric in ("ari", "nmi"):
            means = sub.pivot(index="dataset", columns="method", values=f"{metric}_mean")
            stds = sub.pivot(index="dataset", columns="method", values=f"{metric}_std")
            cols = [m for m in method_order if m in means.columns]
            order = [d for d in DATASET_SPECS if d in means.index]
            means, stds = means.loc[order, cols], stds.loc[order, cols]
            pretty = means.round(4).astype(str) + " ± " + stds.round(4).astype(str)
            pretty.loc["Average"] = means.mean().round(4).astype(str)
            pretty.to_csv(os.path.join(tables_dir, f"{metric}_{setting}.csv"))
            means.to_csv(os.path.join(tables_dir, f"{metric}_{setting}_means.csv"))
    return summary


def run_final(cfg: BenchmarkConfig, specs: Dict[str, dict], out_dir: str, resume: bool = True,
              verbose: bool = True) -> pd.DataFrame:
    """Phase B. Every method in ``specs`` on every dataset, setting and run (same seed for all methods)."""
    os.makedirs(out_dir, exist_ok=True)
    write_config(out_dir, _cfg_dict(cfg), extra={"methods": specs})
    raw_path = os.path.join(out_dir, "raw_results.csv")
    labels_path = os.path.join(out_dir, "predicted_labels.csv")
    if not resume:
        for p in (raw_path, labels_path):
            if os.path.exists(p):
                os.remove(p)
    done = _completed_keys(raw_path)
    datasets = _available(cfg)
    tasks = [(s, d, m, r) for s in cfg.settings for d in datasets for m in specs for r in range(cfg.n_runs)
             if (s, d, m, r) not in done]
    if verbose:
        print(f"[{cfg.name}] {len(tasks)} runs to do ({len(done)} already stored) -> {out_dir}")

    raw_writer = CsvAppender(raw_path, RAW_COLUMNS)
    labels_writer = CsvAppender(labels_path, KEY_COLUMNS + ["seed", "labels"])
    start = time.perf_counter()
    for i, (row, labels) in enumerate(_parallel_map(partial(final_job, cfg, specs), tasks, cfg.n_jobs), 1):
        raw_writer.append(row)
        if labels is not None:
            labels_writer.append({**{k: row[k] for k in KEY_COLUMNS}, "seed": row["seed"],
                                  "labels": " ".join(map(str, labels.tolist()))})
        if verbose and (i % 25 == 0 or i == len(tasks) or row["status"] != "ok"):
            print(f"  [{i}/{len(tasks)}] {row['setting']:8s} {row['dataset']:18s} {row['method']:22s} "
                  f"run {row['run']}: ARI={row['ari']:.4f} ({row['runtime_s']:.1f}s, CPU {row['cpu_time_s']:.1f}s) "
                  f"{row['status']} | {(time.perf_counter() - start) / 60:.1f} min")
    raw = load_final(out_dir)
    summarize_final(raw, out_dir, list(specs))
    return raw
