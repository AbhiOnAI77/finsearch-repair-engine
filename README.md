# FinSearch Repair Engine
### Self-Correcting Multi-Turn Financial AI Search Over S&P 500 10-K Filings (`ConvFinQA`)

*Preventing multi-turn context poisoning and benign-filler alert fatigue via sub-millisecond CPU severity-filtered detection, Split Conformal 3-way routing, and deterministic 10-K table-cell auto-repair.*

---

## The Enterprise Problem: Multi-Turn Context Poisoning

Passive hallucination monitors don't fix enterprise financial search—if Turn 3 flashes a warning badge, the equity analyst still has to open a 200-page 10-K PDF and recalculate manually. Worse, in multi-turn S&P 500 10-K drill-downs (`Turn 1: Operating Income → Turn 2: Prior Year → Turn 3: Difference → Turn 4: YoY % Change`), a **single silent error on Turn 1** (wrong fiscal-year column, `$M` vs. `$B` scale slip, or sign flip on cash outflows) **poisons conversation memory and corrupts every downstream chained calculation**.

Meanwhile, standard single-turn hallucination detectors suffer **51–55% false-positive rates on benign conversational analyst framing** (*"Looking across both fiscal years..."*), destroying trust and search adoption.

---

## System Architecture (CPU-Only, ~1.0 ms p95, Zero LLM-as-a-Judge)

`FinSearch Repair Engine` sits **between each RAG turn and the conversation memory buffer**, combining calibrated ML with deterministic 10-K symbolic execution:

```text
Multi-Turn Analyst Query + 10-K Table + Assistant Draft
   │
   ▼
[1. 21-Feature CPU Grounding & Severity Extractor] (~0.6 ms, Zero Ground-Truth Leakage)
   • Surface & Severity Filter: strips harmless analyst framing tokens before claim scoring
   • 10-K Table Grounder: cell match, row/col semantic alignment, fiscal-year & scale/sign checks
   • Multi-Turn Chained Tracker: verifies 1-step & 2-year table/prior-turn financial formulas
   │
   ▼
[2. Calibrated XGBoost + Split Conformal 3-Way Router] (alpha = 5% FNR Control)
   ├──▶ PASS_CLEAN (72.5% of turns): Verified grounded / benign filler -> stream straight through
   ├──▶ AUTO_REPAIR (13.9% of turns): Draft-guided sign/scale repair, same-row fiscal-year column
   │        hop, or unambiguous chained formula recomputation -> emits Excel lineage (=B7-C7)
   │        and writes REPAIRED value to memory before Turn k+1 executes
   └──▶ ABSTAIN_WITH_EVIDENCE (13.6% of turns): Off-table speculation or ambiguous deep-turn
            operands -> refuses to hallucinate or poison memory; surfaces source 10-K rows
```

---

## Dataset & Leakage Discipline

* **Real Institutional Data (`data/convfinqa_sp500_bundle.json`):** 450 real S&P 500 10-K multi-turn dialogues (**1,855 turns**, **122 unique tickers**, **361 unique filings**) bundled from the official **`ConvFinQA`** benchmark (Chen et al., EMNLP 2022).
* **Strict Zero-Leakage Splits:** `300` train dialogues (further split by filing ID into train/conformal-calibration folds) vs. `150` held-out dev dialogues (**0 overlapping filings**).
* **Length-Balanced Evaluation:** Both clean and hallucinated drafts are balanced 50/50 across concise and multi-sentence conversational framing—eliminating trivial length shortcuts so Single-Turn Surface baselines are honestly tested.
* **Zero Ground-Truth Feature Leakage:** Verified by unit test; all 21 features and deterministic repairs consume strictly observable runtime context.

---

## Verified Benchmark Results (Filing-Disjoint Held-Out S&P 500 Turns)

### Phase 1A: Progressive Feature-Group Ablation

| Model | Features | ROC-AUC | 95% Bootstrap CI | F1 (`tau=0.5`) | Conformal Recall (`alpha=5%`) | Benign-Filler FP (%) | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Single-Turn Surface (Baseline) | 5 | 0.7448 | `[0.705, 0.782]` | 0.6480 | 0.9843 | 51.13% | 0.0698 | 0.1984 |
| 2. + Conversational Severity Filter | 9 | 0.7560 | `[0.718, 0.797]` | 0.6614 | 0.9749 | 61.65% | 0.0766 | 0.1954 |
| 3. + 10-K Table/Period/Scale Grounding | 15 | 0.9001 | `[0.876, 0.925]` | 0.8292 | 0.9906 | 35.34% | **0.0431** | 0.1290 |
| **4. Full FinSearch (+ Multi-Turn Chained)** | **21** | **0.9249** | **`[0.903, 0.943]`** | **0.8594** | **0.9812** | **20.30%** | 0.0536 | **0.1106** |

### Phase 1B: Financial Error Taxonomy & Deterministic Auto-Repair

| Error Class | Held-Out N | Single-Turn Recall | FinSearch Conformal Recall | Exact Auto-Repair Rate | Safe Abstain Rate | Total Safely Resolved |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `PERIOD_CARRYOVER_DRIFT` | 40 | 27.5% | **92.5%** | **60.0%** | 17.5% | **77.5%** |
| `SCALE_SIGN_FLIP` | 102 | 38.2% | **97.1%** | **59.8%** | 29.4% | **89.2%** |
| `CHAINED_ARITHMETIC_ERROR` | 105 | 81.9% | **100.0%** | 28.6% | **45.7%** | **74.3%** |
| `UNSUPPORTED_FABRICATION` | 72 | 84.7% | **100.0%** | 12.5% | **66.7%** | **79.2%** |

### Phase 2: End-to-End Multi-Turn Session Integrity (`150` Held-Out S&P 500 Sessions)

| System | End-to-End Session Accuracy | Turn-Level Accuracy | Benign-Filler FP Rate | Auto-Repair Rate | Safe Abstain Rate | Downstream Cascade Prevention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Multi-Turn RAG | 32.7% | 58.6% | 0.0% | 0.0% | 0.0% | 0.0% |
| Single-Turn Passive Monitor | 32.7% | 58.6% | 53.9% | 0.0% | 0.0% | 0.0% |
| **FinSearch Pre-Memory Repair** | **46.0% (+13.3 pp / +41% rel.)** | **74.0% (+15.4 pp)** | **21.5% (−60% vs. passive)** | **13.9%** | **13.6%** | **56.5%** |

* **Measured CPU Wall-Clock Latency:** Detect p50 = **`0.60 ms`**, Detect p95 = **`0.92 ms`**, End-to-End Detect + Deterministic Repair p95 = **`1.02 ms`** (vs. ~470 ms GPU 7B NLI / ~6,200 ms frontier LLM-as-a-judge).

---

## Visual Diagnostics

![Multi-Turn Session Accuracy and Cascade](figures/fig1_session_accuracy_cascade.png)

![Error Taxonomy Recall and Auto-Repair](figures/fig2_error_taxonomy_recall.png)

![Conformal Calibration and 3-Way Routing](figures/fig3_conformal_3way_routing.png)

![Feature Ablation and CPU Latency](figures/fig4_feature_ablation_latency.png)

![Context-Poisoning Prevention Waterfall](figures/fig5_context_poisoning_waterfall.png)

![Enterprise Research Desk Unit Economics](figures/fig6_analyst_unit_economics.png)

---

## Project Structure

```text
finsearch-repair-engine/
├── analysis.py                         # End-to-end offline runner (~4s on CPU, zero network)
├── requirements.txt
├── data/
│   └── convfinqa_sp500_bundle.json     # 450 real S&P 500 ConvFinQA dialogues (1,855 turns, 1.04 MB)
├── scripts/
│   └── fetch_convfinqa.py              # Optional script to re-fetch from official ConvFinQA repo
├── src/
│   ├── formula_compiler.py             # Typed 10-K table parser, Excel formula lineage & deterministic repair
│   ├── benchmark_builder.py            # Filing-disjoint length-balanced ConvFinQA multi-turn benchmark
│   ├── features.py                     # 21 CPU grounding & severity-filtering features (zero leakage)
│   ├── detector_router.py              # Calibrated XGBoost, Split Conformal 3-way router & cascade simulator
│   └── visualizations.py               # 6 publication-quality dark-theme charts
├── tests/
│   └── test_suite.py                   # Offline unit, leakage-hygiene & integration tests (5 tests)
└── figures/                            # Generated PNG charts + CSV metric tables
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full offline benchmark & chart generation (~4s on CPU, $0, zero network)
python3 analysis.py

# 3. Run offline unit & zero-leakage tests
python3 -m unittest discover -s tests -v

# 4. (Optional) Refresh bundled S&P 500 ConvFinQA dataset
python3 scripts/fetch_convfinqa.py
```
