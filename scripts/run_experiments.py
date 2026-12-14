"""Main experiment: 5 methods x 18 datasets x {fixed, variable} k x 10 runs.

Examples
    python scripts/run_experiments.py                         # full experiment (resumes if interrupted)
    python scripts/run_experiments.py --n-jobs -1             # use all CPU cores
    python scripts/run_experiments.py --datasets iris wine --n-runs 3 --name quick_test
    python scripts/run_experiments.py --alpha-2 0.8 --name main_alpha2_08
    python scripts/run_experiments.py --no-resume             # wipe stored runs and start over
"""
import argparse
import os

import _bootstrap  # noqa: F401

from src.datasets import ALL_DATASETS, DATASET_SPECS
from src.experiments import METHODS, SETTINGS, ExperimentConfig, run_experiment
from src.stats_tests import run_statistical_tests


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="main", help="experiment folder name under results/")
    p.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=list(DATASET_SPECS))
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--n-runs", type=int, default=10)
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--alpha-1", type=float, default=0.8)
    p.add_argument("--alpha-1-min", type=float, default=0.6, help="lowest alpha_1 used when relaxing")
    p.add_argument("--alpha-2", type=float, default=0.7)
    p.add_argument("--delta-alpha", type=float, default=0.1)
    p.add_argument("--alpha-1-strategy", default="step", choices=["step", "bisection"],
                   help="how ACE / Fuzzy-ACE adjust alpha_1 in Stage 2")
    p.add_argument("--score-mode", default="raw", choices=["raw", "lcb"],
                   help="Stage 2 merge score: raw correlation or its lower confidence bound")
    p.add_argument("--lcb-z", type=float, default=1.96, help="z of the confidence bound (score-mode lcb)")
    for term in ("support", "size", "k", "m"):
        p.add_argument(f"--pair-beta-{term}", type=float, default=0.0,
                       help=f"weight of the {term} term of the pair-specific alpha_1 threshold")
    p.add_argument("--alpha-2-strategy", default="fixed", choices=["fixed", "margin_quantile"],
                   help="Stage 3 certainty rule: fixed alpha_2 or top share of samples by best-vs-second margin")
    p.add_argument("--certain-fraction", type=float, default=0.65,
                   help="share of samples treated as certain with --alpha-2-strategy margin_quantile")
    p.add_argument("--fuzzy-m-strategy", default="range", choices=["range", "sj", "target"],
                   help="Fuzzy-ACE fuzzifier per member: random range, Schwaemmle-Jensen formula, or target crispness")
    p.add_argument("--fuzzy-target-crispness", type=float, default=0.5)
    p.add_argument("--fuzzy-correlation", default="pearson", choices=["pearson", "set"],
                   help="Fuzzy-ACE cluster similarity in Stage 2 (set = previous formula)")
    p.add_argument("--max-instances", type=int, default=5000,
                   help="stratified subsample size for larger datasets (0 = use all points)")
    p.add_argument("--n-jobs", type=int, default=1, help="parallel workers (-1 = all cores)")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--no-stats", action="store_true", help="skip the statistical tests at the end")
    p.add_argument("--stats-alpha", type=float, default=0.1)
    a = p.parse_args()

    cfg = ExperimentConfig(name=a.name, datasets=a.datasets, settings=a.settings, methods=a.methods,
                           n_runs=a.n_runs, base_seed=a.base_seed, alpha_1=a.alpha_1, alpha_1_min=a.alpha_1_min, alpha_2=a.alpha_2,
                           delta_alpha=a.delta_alpha, fuzzy_correlation=a.fuzzy_correlation, fuzzy_m_strategy=a.fuzzy_m_strategy,
                           fuzzy_target_crispness=a.fuzzy_target_crispness,
                           alpha_1_strategy=a.alpha_1_strategy, score_mode=a.score_mode, lcb_z=a.lcb_z,
                           pair_beta_support=a.pair_beta_support, pair_beta_size=a.pair_beta_size,
                           pair_beta_k=a.pair_beta_k, pair_beta_m=a.pair_beta_m,
                           alpha_2_strategy=a.alpha_2_strategy, certain_fraction=a.certain_fraction, n_jobs=a.n_jobs, max_instances=a.max_instances or None)
    run_experiment(cfg, resume=not a.no_resume)

    if not a.no_stats:
        run_statistical_tests(os.path.join(cfg.results_dir, cfg.name), alpha=a.stats_alpha)
    print(f"\nDone. Results in results/{cfg.name}/")


if __name__ == "__main__":
    main()
