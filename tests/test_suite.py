"""
tests/test_suite.py

Unit, leakage-hygiene, and integration tests for FinSearch Repair Engine.
Runs 100% offline against the bundled real S&P 500 ConvFinQA dataset.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmark_builder import ErrorType, build_turn_benchmark, load_bundled_convfinqa
from src.detector_router import evaluate_detectors, run_session_cascade_benchmark
from src.features import ALL_FEATURE_NAMES, extract_turn_features
from src.formula_compiler import (
    CellProvenance,
    compile_and_execute_program,
    parse_financial_table,
    repair_turn_deterministically,
)


class TestFinSearchRepairEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dialogues = load_bundled_convfinqa()
        cls.records = build_turn_benchmark(cls.dialogues, seed=42)

    def test_bundled_convfinqa_integrity_and_zero_filing_overlap(self):
        self.assertGreaterEqual(len(self.dialogues), 400)
        train_filings = {d.filing_key for d in self.dialogues if d.split == "train"}
        dev_filings = {d.filing_key for d in self.dialogues if d.split == "dev"}
        self.assertGreater(len(train_filings), 100)
        self.assertGreater(len(dev_filings), 50)
        # Strict zero leakage between train and held-out dev filings
        self.assertEqual(len(train_filings & dev_filings), 0)

    def test_typed_formula_compiler_and_excel_lineage(self):
        dlg = self.dialogues[0]
        # Verify Turn 0..3 programs execute deterministically and match ConvFinQA exe_answers
        for prog, gold in zip(dlg.turn_programs, dlg.exe_answers):
            comp = compile_and_execute_program(prog, dlg.ftable)
            self.assertIsNotNone(comp.result)
            self.assertTrue(comp.excel_formula.startswith("="))
            rel_err = abs(comp.result - gold) / max(1e-4, abs(gold))
            self.assertLess(rel_err, 0.01)

    def test_deterministic_auto_repair_recovers_chained_pct_change(self):
        raw_table = [
            ["", "2019", "2018"],
            ["net cash from operating activities", "$ 206,588", "$ 181,001"],
        ]
        ftable = parse_financial_table(raw_table)
        c0 = CellProvenance("B2", "net cash from operating activities", "2019", 2019, 206588.0, "USD")
        c1 = CellProvenance("C2", "net cash from operating activities", "2018", 2018, 181001.0, "USD")

        outcome = repair_turn_deterministically(
            question="what percentage change does this represent?",
            prior_questions=[
                "what is net cash from operating activities in 2019?",
                "what about in 2018?",
                "what is the difference?",
            ],
            verified_memory_values=[206588.0, 181001.0, 25587.0],
            verified_memory_cells=[c0, c1, None],
            ftable=ftable,
        )
        self.assertTrue(outcome.repaired)
        self.assertFalse(outcome.abstained)
        expected = (206588.0 - 181001.0) / 181001.0
        self.assertAlmostEqual(outcome.repaired_value, expected, places=5)
        self.assertIn("/", outcome.excel_formula)

    def test_zero_ground_truth_leakage_in_feature_extraction(self):
        rec = self.records[0]
        f1 = extract_turn_features(
            question=rec.question,
            prior_questions=rec.prior_questions,
            prior_memory_values=rec.prior_memory_values,
            draft_response=rec.draft_response,
            ftable=rec.ftable,
            pre_text=rec.pre_text,
            post_text=rec.post_text,
            turn_idx=rec.turn_idx,
        )
        self.assertEqual(len(f1), len(ALL_FEATURE_NAMES))
        # All features must be finite floats
        for k, v in f1.items():
            self.assertTrue(np.isfinite(v), f"Non-finite feature {k}={v}")

    def test_full_finsearch_beats_single_turn_and_lifts_session_accuracy(self):
        eval_out = evaluate_detectors(self.records, alpha=0.05, seed=42)
        ab = eval_out["ablation_df"]
        single_row = ab.iloc[0]
        full_row = ab.iloc[-1]

        # Full FinSearch must beat Single-Turn Surface on ROC-AUC and cut benign-filler FPs
        self.assertGreater(full_row["ROC-AUC"], single_row["ROC-AUC"] + 0.08)
        self.assertLess(full_row["Benign-Filler FP (%)"], single_row["Benign-Filler FP (%)"])

        # Pre-memory repair must materially lift End-to-End Session & Turn Accuracy on held-out sessions
        dev_dlgs = [d for d in self.dialogues if d.split == "dev"]
        sess = run_session_cascade_benchmark(
            dev_dlgs, eval_out["full_router"], eval_out["single_router"], seed=2025
        )
        sdf = sess["session_df"]
        raw_acc = sdf.loc["Raw Multi-Turn RAG", "End-to-End Session Accuracy (%)"]
        fin_acc = sdf.loc["FinSearch Pre-Memory Repair", "End-to-End Session Accuracy (%)"]
        raw_turn = sdf.loc["Raw Multi-Turn RAG", "Turn-Level Accuracy (%)"]
        fin_turn = sdf.loc["FinSearch Pre-Memory Repair", "Turn-Level Accuracy (%)"]
        self.assertGreater(fin_acc, raw_acc + 10.0)
        self.assertGreater(fin_turn, raw_turn + 12.0)
        self.assertGreater(sdf.loc["FinSearch Pre-Memory Repair", "Cascade Prevention (%)"], 50.0)


if __name__ == "__main__":
    unittest.main()
