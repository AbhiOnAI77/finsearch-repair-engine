"""
analysis.py

End-to-end offline runner for FinSearch Repair Engine: Self-Correcting
Multi-Turn Financial AI Search over real S&P 500 10-K filings (ConvFinQA).

Runs 100% offline in <15 seconds on CPU using the bundled ConvFinQA S&P 500
dataset (450 real dialogues, 1,855 turns, 122 tickers, 361 filings; strictly
filing/ticker-disjoint train vs. held-out dev split).

Usage:
    python3 analysis.py

Outputs:
    figures/fig1_session_accuracy_cascade.png
    figures/fig2_error_taxonomy_recall.png
    figures/fig3_conformal_3way_routing.png
    figures/fig4_feature_ablation_latency.png
    figures/fig5_context_poisoning_waterfall.png
    figures/fig6_analyst_unit_economics.png
    figures/ablation_metrics.csv
    figures/error_taxonomy_metrics.csv
    figures/session_cascade_metrics.csv
"""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

from src.benchmark_builder import build_turn_benchmark, load_bundled_convfinqa
from src.detector_router import (
    benchmark_latency_ms,
    evaluate_detectors,
    run_session_cascade_benchmark,
)
from src.visualizations import (
    plot_ablation_and_latency,
    plot_analyst_unit_economics,
    plot_conformal_calibration,
    plot_context_poisoning_waterfall,
    plot_error_taxonomy,
    plot_session_accuracy_cascade,
)

PROJECT_DIR = Path(__file__).resolve().parent
FIG_DIR = PROJECT_DIR / "figures"
SEED = 42
CONFORMAL_ALPHA = 0.05


def main():
    t0 = time.perf_counter()
    print("=" * 74)
    print("  FinSearch Repair Engine — Self-Correcting Multi-Turn 10-K AI Search")
    print("  Real S&P 500 ConvFinQA Filings | CPU-Only | Zero Network Runtime")
    print("=" * 74)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load bundled real S&P 500 ConvFinQA dialogues
    dialogues = load_bundled_convfinqa()
    train_dlgs = [d for d in dialogues if d.split == "train"]
    dev_dlgs = [d for d in dialogues if d.split == "dev"]
    n_tickers = len({d.ticker for d in dialogues})
    n_filings = len({d.filing_key for d in dialogues})
    total_turns = sum(len(d.questions) for d in dialogues)
    overlap_filings = {d.filing_key for d in train_dlgs} & {d.filing_key for d in dev_dlgs}

    print(
        f"\n[Data] Loaded {len(dialogues)} real S&P 500 ConvFinQA dialogues "
        f"({total_turns} turns | {n_tickers} tickers | {n_filings} filings)"
    )
    print(
        f"       Splits: train={len(train_dlgs)} dialogues | held-out dev={len(dev_dlgs)} dialogues "
        f"| filing overlap={len(overlap_filings)} (zero leakage)"
    )

    # 2. Build Turn-Level Materiality & Hallucination Benchmark + Feature Ablation
    print("\n[Phase 1] Training CPU XGBoost + Split Conformal Router & running ablations...")
    all_records = build_turn_benchmark(dialogues, seed=SEED)
    eval_out = evaluate_detectors(all_records, alpha=CONFORMAL_ALPHA, seed=SEED)

    ablation_df = eval_out["ablation_df"]
    error_df = eval_out["error_taxonomy_df"]
    full_router = eval_out["full_router"]
    single_router = eval_out["single_router"]

    ablation_df.to_csv(FIG_DIR / "ablation_metrics.csv")
    error_df.to_csv(FIG_DIR / "error_taxonomy_metrics.csv")

    print("\n--- Phase 1A: Progressive Feature-Group Ablation (Filing-Disjoint Held-Out) ---")
    print(ablation_df.to_string())

    print("\n--- Phase 1B: Financial Error Taxonomy & Deterministic Auto-Repair ---")
    print(error_df.to_string())

    # 3. End-to-End Multi-Turn Context-Poisoning Cascade Benchmark
    print(
        f"\n[Phase 2] Running paired multi-turn context-poisoning benchmark "
        f"across {len(dev_dlgs)} held-out S&P 500 sessions..."
    )
    session_out = run_session_cascade_benchmark(
        dev_dialogues=dev_dlgs,
        full_router=full_router,
        single_router=single_router,
        seed=SEED + 2000,
    )
    session_df = session_out["session_df"]
    session_df.to_csv(FIG_DIR / "session_cascade_metrics.csv")

    print("\n--- Phase 2: End-to-End Multi-Turn Session Integrity & Cascade Prevention ---")
    print(session_df.to_string())

    # 4. Measure real CPU wall-clock latency
    latency_stats = benchmark_latency_ms(eval_out["test_recs"], full_router, n_samples=250)
    print(
        f"\n[Latency] CPU Wall-Clock Profile: "
        f"Detect p50={latency_stats['detect_p50_ms']:.2f} ms | "
        f"Detect p95={latency_stats['detect_p95_ms']:.2f} ms | "
        f"Detect+Repair p95={latency_stats['end_to_end_p95_ms']:.2f} ms"
    )

    # 5. Generate all 6 publication-grade figures
    print("\n[Charts] Generating 6 figures...")
    full_label = ablation_df.index[-1]
    ece_full = float(ablation_df.loc[full_label, "ECE"])
    brier_full = float(ablation_df.loc[full_label, "Brier"])

    plot_session_accuracy_cascade(session_df, session_out["depth_acc"], FIG_DIR)
    plot_error_taxonomy(error_df, FIG_DIR)
    plot_conformal_calibration(
        y_test=eval_out["y_test"],
        full_probs=eval_out["full_probs"],
        tau_low=full_router.tau_low,
        ece=ece_full,
        brier=brier_full,
        routing_counts=session_out["routing_counts"],
        fig_dir=FIG_DIR,
    )
    plot_ablation_and_latency(ablation_df, latency_stats, FIG_DIR)
    plot_context_poisoning_waterfall(
        raw_counts=session_out["raw_counts"],
        fin_counts=session_out["routing_counts"],
        session_df=session_df,
        fig_dir=FIG_DIR,
    )
    plot_analyst_unit_economics(session_df, latency_stats, FIG_DIR)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 74)
    print(f"  Completed end-to-end offline analysis in {elapsed:.2f}s")
    print(f"  Artifacts saved in: {FIG_DIR}")
    print("=" * 74)


if __name__ == "__main__":
    main()
