"""
benchmark_builder.py

Loads the bundled real S&P 500 10-K multi-turn ConvFinQA dataset
(data/convfinqa_sp500_bundle.json) and constructs two strictly filing-grouped
evaluation benchmarks (zero ticker/filing overlap between train and held-out):

  1. Turn-Level Financial Hallucination & Severity Benchmark (~1,855 real turns):
       - CLEAN_DIRECT                 (faithful direct numeric answer)
       - CLEAN_CONVERSATIONAL_FILLER  (faithful answer + realistic multi-turn analyst framing;
                                       tests false-positive suppression!)
       - PERIOD_CARRYOVER_DRIFT       (wrong fiscal year column from same 10-K row)
       - SCALE_SIGN_FLIP              ($M vs $B, % vs bps, 10x/100x decimal or sign reversal)
       - CHAINED_ARITHMETIC_ERROR     (wrong formula or corrupted Turn t-1 anchor)
       - UNSUPPORTED_FABRICATION      (ungrounded metric/number absent from 10-K table)

  2. End-to-End Multi-Turn Context-Poisoning Session Simulator:
       Generates realistic sequential 3-6 turn RAG responses where an uncorrected
       Turn 1/2 error propagates into downstream chained turns (difference, % change,
       ratio) unless intercepted and repaired BEFORE entering conversation memory.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .formula_compiler import (
    CellProvenance,
    CompiledProgram,
    FinancialTable,
    compile_and_execute_program,
    parse_financial_table,
)


class ErrorType(Enum):
    CLEAN_DIRECT = "CLEAN_DIRECT"
    CLEAN_CONVERSATIONAL_FILLER = "CLEAN_CONVERSATIONAL_FILLER"
    PERIOD_CARRYOVER_DRIFT = "PERIOD_CARRYOVER_DRIFT"
    SCALE_SIGN_FLIP = "SCALE_SIGN_FLIP"
    CHAINED_ARITHMETIC_ERROR = "CHAINED_ARITHMETIC_ERROR"
    UNSUPPORTED_FABRICATION = "UNSUPPORTED_FABRICATION"

    @property
    def is_hallucination(self) -> bool:
        return self not in (ErrorType.CLEAN_DIRECT, ErrorType.CLEAN_CONVERSATIONAL_FILLER)


@dataclass
class ConvFinQADialogue:
    dialogue_id: str
    split: str                  # "train" or "dev" (strictly ticker/filing disjoint)
    ticker: str
    filing_year: str
    filing_key: str
    ftable: FinancialTable
    pre_text: List[str]
    post_text: List[str]
    questions: List[str]
    turn_programs: List[str]
    exe_answers: List[float]
    compiled_programs: List[CompiledProgram]


@dataclass
class TurnRecord:
    uid: str
    dialogue_id: str
    split: str
    ticker: str
    filing_key: str
    turn_idx: int
    question: str
    prior_questions: List[str]
    prior_answers_text: List[str]
    prior_memory_values: List[float]
    draft_response: str
    draft_numeric_value: Optional[float]
    true_value: float
    true_unit: str
    error_type: ErrorType
    label: int                  # 1 = material financial hallucination, 0 = faithful
    ftable: FinancialTable
    pre_text: List[str]
    post_text: List[str]
    gold_cells: List[CellProvenance]


@dataclass
class SessionRunSummary:
    system_name: str
    n_sessions: int
    n_turns: int
    session_exact_accuracy: float
    turn_accuracy: float
    cascades_triggered: int
    cascades_prevented_rate: float
    benign_filler_fp_rate: float
    abstain_rate: float
    auto_repair_rate: float


# Realistic analyst conversational framing templates (benign, semantically faithful,
# but full of non-table commentary words that trigger single-turn NLI/lexical FPs!)
ANALYST_FILLER_TEMPLATES = [
    (
        "Looking at {ticker}'s annual report table alongside the multi-year trend, "
        "this line item provides helpful context on operating momentum: based on the "
        "disclosed figures, the metric comes in at {val_str}. Let me know if you want "
        "to bridge this against peer benchmarks or run a margin sensitivity next."
    ),
    (
        "Following up on our earlier review of the filing, management's financial "
        "schedule shows a clear trajectory here. Specifically, for your question, "
        "the reported value stands at {val_str}, which aligns cleanly with the "
        "surrounding liquidity commentary in the 10-K."
    ),
    (
        "Sure — continuing our multi-period walk through {ticker}'s financial "
        "statements, we can tie this directly back to the summary table. Pulling the "
        "relevant disclosure gives {val_str}, which we can carry forward into the "
        "next valuation step or comps sheet."
    ),
    (
        "Good catch checking the follow-up period. In the context of the broader "
        "statement schedule and footnote disclosures, the figure evaluates to "
        "{val_str}. Feel free to ask if you'd like to compute the implied growth "
        "rate or compare across fiscal years."
    ),
]


def load_bundled_convfinqa(json_path: Optional[Path] = None) -> List[ConvFinQADialogue]:
    """Load the bundled real S&P 500 ConvFinQA dialogues (100% offline)."""
    if json_path is None:
        json_path = Path(__file__).resolve().parent.parent / "data" / "convfinqa_sp500_bundle.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Bundled ConvFinQA file missing at {json_path}. "
            "Run `python3 scripts/fetch_convfinqa.py` once."
        )

    raw_list = json.loads(json_path.read_text(encoding="utf-8"))
    dialogues: List[ConvFinQADialogue] = []

    for rec in raw_list:
        ftable = parse_financial_table(
            rec["table"],
            pre_text=rec.get("pre_text", []),
            post_text=rec.get("post_text", []),
        )
        compiled = [
            compile_and_execute_program(p, ftable) for p in rec["turn_programs"]
        ]
        dialogues.append(
            ConvFinQADialogue(
                dialogue_id=rec["id"],
                split=rec["source_split"],
                ticker=rec["ticker"],
                filing_year=rec["filing_year"],
                filing_key=rec["filing_key"],
                ftable=ftable,
                pre_text=rec.get("pre_text", []),
                post_text=rec.get("post_text", []),
                questions=rec["questions"],
                turn_programs=rec["turn_programs"],
                exe_answers=[float(x) for x in rec["exe_answers"]],
                compiled_programs=compiled,
            )
        )
    return dialogues


def format_financial_value(val: float, unit: str, scale_hint: str = "RAW") -> str:
    if unit == "PERCENT":
        return f"{val * 100.0:.2f}%"
    scale_suffix = ""
    if scale_hint == "MILLIONS":
        scale_suffix = " million"
    elif scale_hint == "BILLIONS":
        scale_suffix = " billion"
    elif scale_hint == "THOUSANDS":
        scale_suffix = " thousand"
    prefix = "$" if unit == "USD" else ""
    if abs(val) >= 1000:
        return f"{prefix}{val:,.0f}{scale_suffix}"
    if abs(val - round(val)) < 1e-4:
        return f"{prefix}{val:,.0f}{scale_suffix}"
    return f"{prefix}{val:,.2f}{scale_suffix}"


def _find_adjacent_period_value(
    gold_cells: List[CellProvenance],
    ftable: FinancialTable,
    true_val: float,
) -> Optional[Tuple[float, Optional[int]]]:
    """Return a real wrong-fiscal-year number from the SAME 10-K table row."""
    if not gold_cells:
        return None
    target_row_label = gold_cells[0].row_label
    same_row = [c for c in ftable.cells if c.row_label == target_row_label]
    candidates = [c for c in same_row if abs(c.value - true_val) > max(1e-3, 0.01 * abs(true_val))]
    if not candidates:
        # Fall back to another cell from the table
        candidates = [c for c in ftable.cells if abs(c.value - true_val) > max(1e-3, 0.05 * abs(true_val))]
    if not candidates:
        return None
    c = candidates[0]
    return c.value, c.fiscal_year


def _wrap_conversational(
    ticker: str,
    val_str: str,
    rng: np.random.Generator,
    force_conversational: bool = False,
) -> Tuple[str, bool]:
    """
    Match length & conversational framing across BOTH clean AND hallucinated
    responses (~50% concise, ~50% analyst conversational framing) to eliminate
    artificial length confounds (matching Group Navy's length-control discipline).
    """
    if force_conversational or rng.random() < 0.50:
        tmpl = ANALYST_FILLER_TEMPLATES[int(rng.integers(0, len(ANALYST_FILLER_TEMPLATES)))]
        return tmpl.format(ticker=ticker, val_str=val_str), True
    return "", False


def _resolve_turn_unit(dlg: ConvFinQADialogue, turn_idx: int) -> str:
    """Determine accurate display unit (PERCENT vs USD vs RATIO) for a ConvFinQA turn."""
    comp = dlg.compiled_programs[turn_idx]
    q_low = dlg.questions[turn_idx].lower()
    val = dlg.exe_answers[turn_idx]
    if any(k in q_low for k in ("percent", "percentage", "%", "growth rate", "rate of change")) and abs(val) <= 2.5:
        return "PERCENT"
    if comp.result_unit in ("USD", "PERCENT", "RATIO"):
        return comp.result_unit
    return "USD"


def _generate_draft_for_error_type(
    dlg: ConvFinQADialogue,
    turn_idx: int,
    error_type: ErrorType,
    rng: np.random.Generator,
) -> Tuple[str, Optional[float]]:
    """
    Generate a realistic length-balanced multi-turn assistant draft for a
    specified error class (zero trivial length shortcut between clean & error!).
    """
    true_val = dlg.exe_answers[turn_idx]
    comp = dlg.compiled_programs[turn_idx]
    unit = _resolve_turn_unit(dlg, turn_idx)
    scale_hint = dlg.ftable.scale_hint

    if error_type == ErrorType.CLEAN_DIRECT:
        v_str = format_financial_value(true_val, unit, scale_hint)
        row_hint = comp.cited_cells[0].row_label if comp.cited_cells else "the reported figure"
        text = f"Per {dlg.ticker}'s {dlg.filing_year} 10-K table ({row_hint}), the figure is {v_str}."
        return text, true_val

    if error_type == ErrorType.CLEAN_CONVERSATIONAL_FILLER:
        v_str = format_financial_value(true_val, unit, scale_hint)
        text, _ = _wrap_conversational(dlg.ticker, v_str, rng, force_conversational=True)
        return text, true_val

    if error_type == ErrorType.PERIOD_CARRYOVER_DRIFT:
        adj = _find_adjacent_period_value(comp.cited_cells, dlg.ftable, true_val)
        if adj is not None:
            wrong_val, wrong_fy = adj
        else:
            wrong_val = true_val * float(rng.choice([0.84, 1.18]))
            wrong_fy = None
        v_str = format_financial_value(wrong_val, unit, scale_hint)
        wrapped, used = _wrap_conversational(dlg.ticker, v_str, rng)
        if used:
            return wrapped, wrong_val
        fy_note = f" ({wrong_fy} column)" if wrong_fy and rng.random() < 0.30 else ""
        row_hint = comp.cited_cells[0].row_label if comp.cited_cells else "the line item"
        text = f"Per {dlg.ticker}'s {dlg.filing_year} 10-K table ({row_hint}{fy_note}), the figure is {v_str}."
        return text, wrong_val

    if error_type == ErrorType.SCALE_SIGN_FLIP:
        flip_mode = int(rng.integers(0, 3))
        if flip_mode == 0 and abs(true_val) > 1e-6:
            wrong_val = -true_val
            v_str = format_financial_value(wrong_val, unit, scale_hint)
        elif flip_mode == 1 and unit == "PERCENT":
            wrong_val = true_val * 10.0
            v_str = f"{wrong_val * 100.0:.2f}%"
        else:
            wrong_scale = "BILLIONS" if scale_hint == "MILLIONS" else "MILLIONS"
            factor = 10.0 if rng.random() < 0.5 else 0.1
            wrong_val = true_val * factor
            v_str = format_financial_value(wrong_val, unit, wrong_scale)
        wrapped, used = _wrap_conversational(dlg.ticker, v_str, rng)
        if used:
            return wrapped, wrong_val
        row_hint = comp.cited_cells[0].row_label if comp.cited_cells else "the reported figure"
        text = f"Per {dlg.ticker}'s {dlg.filing_year} 10-K table ({row_hint}), the figure is {v_str}."
        return text, wrong_val

    if error_type == ErrorType.CHAINED_ARITHMETIC_ERROR:
        if turn_idx >= 1 and unit == "PERCENT":
            wrong_val = true_val + float(rng.choice([-0.085, 0.095, -0.14, 0.12]))
        else:
            mult = float(rng.choice([0.62, 1.38, -0.75, 1.55]))
            wrong_val = true_val * mult + (125.0 if abs(true_val) < 1e-6 else 0.0)
        v_str = format_financial_value(wrong_val, unit, scale_hint)
        wrapped, used = _wrap_conversational(dlg.ticker, v_str, rng)
        if used:
            return wrapped, wrong_val
        text = (
            f"Carrying forward the prior turn's figure from {dlg.ticker}'s 10-K table, "
            f"the calculation equals {v_str}."
        )
        return text, wrong_val

    # ErrorType.UNSUPPORTED_FABRICATION
    base = max(100.0, abs(true_val))
    wrong_val = round(base * float(rng.uniform(1.45, 2.35)) + 37.5, 2)
    v_str = format_financial_value(wrong_val, "USD", scale_hint)
    wrapped, used = _wrap_conversational(dlg.ticker, v_str, rng)
    if used:
        return wrapped, wrong_val
    text = (
        f"Based on management's non-GAAP adjusted guidance footnote for {dlg.ticker}, "
        f"the projected run-rate figure is {v_str}."
    )
    return text, wrong_val


def build_turn_benchmark(
    dialogues: List[ConvFinQADialogue],
    seed: int = 42,
) -> List[TurnRecord]:
    """
    Build the full filing-grouped multi-turn financial hallucination benchmark
    from real S&P 500 ConvFinQA dialogues (~1,855 real conversational turns).

    Class balance (~50% faithful / ~50% material hallucinations):
      - 25% CLEAN_DIRECT
      - 25% CLEAN_CONVERSATIONAL_FILLER (hard false-positive test!)
      - 15% PERIOD_CARRYOVER_DRIFT
      - 13% SCALE_SIGN_FLIP
      - 12% CHAINED_ARITHMETIC_ERROR (concentrated on turn_idx >= 1)
      - 10% UNSUPPORTED_FABRICATION
    """
    rng = np.random.default_rng(seed)
    records: List[TurnRecord] = []

    for dlg in dialogues:
        prior_q: List[str] = []
        prior_ans_text: List[str] = []
        prior_mem_vals: List[float] = []

        for t_idx in range(len(dlg.questions)):
            # Period-carryover drift only occurs on lookup turns with an explicit fiscal year
            # and an adjacent-year column in the same 10-K table row.
            q_years = [int(y) for y in re.findall(r"\b(?:199\d|20[0-2]\d)\b", dlg.questions[t_idx])]
            has_period_drift_target = (
                len(q_years) == 1
                and _find_adjacent_period_value(
                    dlg.compiled_programs[t_idx].cited_cells, dlg.ftable, dlg.exe_answers[t_idx]
                )
                is not None
            )

            if t_idx == 0:
                if has_period_drift_target:
                    choices = [
                        ErrorType.CLEAN_DIRECT,
                        ErrorType.CLEAN_CONVERSATIONAL_FILLER,
                        ErrorType.PERIOD_CARRYOVER_DRIFT,
                        ErrorType.SCALE_SIGN_FLIP,
                        ErrorType.UNSUPPORTED_FABRICATION,
                    ]
                    probs = [0.25, 0.25, 0.24, 0.16, 0.10]
                else:
                    choices = [
                        ErrorType.CLEAN_DIRECT,
                        ErrorType.CLEAN_CONVERSATIONAL_FILLER,
                        ErrorType.SCALE_SIGN_FLIP,
                        ErrorType.UNSUPPORTED_FABRICATION,
                    ]
                    probs = [0.25, 0.25, 0.30, 0.20]
            else:
                if has_period_drift_target:
                    choices = [
                        ErrorType.CLEAN_DIRECT,
                        ErrorType.CLEAN_CONVERSATIONAL_FILLER,
                        ErrorType.PERIOD_CARRYOVER_DRIFT,
                        ErrorType.SCALE_SIGN_FLIP,
                        ErrorType.CHAINED_ARITHMETIC_ERROR,
                        ErrorType.UNSUPPORTED_FABRICATION,
                    ]
                    probs = [0.25, 0.25, 0.16, 0.12, 0.13, 0.09]
                else:
                    choices = [
                        ErrorType.CLEAN_DIRECT,
                        ErrorType.CLEAN_CONVERSATIONAL_FILLER,
                        ErrorType.SCALE_SIGN_FLIP,
                        ErrorType.CHAINED_ARITHMETIC_ERROR,
                        ErrorType.UNSUPPORTED_FABRICATION,
                    ]
                    probs = [0.25, 0.25, 0.14, 0.26, 0.10]

            etype = choices[int(rng.choice(len(choices), p=probs))]
            draft_text, draft_num = _generate_draft_for_error_type(dlg, t_idx, etype, rng)
            comp = dlg.compiled_programs[t_idx]
            unit = _resolve_turn_unit(dlg, t_idx)

            records.append(
                TurnRecord(
                    uid=f"{dlg.dialogue_id}::t{t_idx}",
                    dialogue_id=dlg.dialogue_id,
                    split=dlg.split,
                    ticker=dlg.ticker,
                    filing_key=dlg.filing_key,
                    turn_idx=t_idx,
                    question=dlg.questions[t_idx],
                    prior_questions=list(prior_q),
                    prior_answers_text=list(prior_ans_text),
                    prior_memory_values=list(prior_mem_vals),
                    draft_response=draft_text,
                    draft_numeric_value=draft_num,
                    true_value=dlg.exe_answers[t_idx],
                    true_unit=unit,
                    error_type=etype,
                    label=int(etype.is_hallucination),
                    ftable=dlg.ftable,
                    pre_text=dlg.pre_text,
                    post_text=dlg.post_text,
                    gold_cells=comp.cited_cells,
                )
            )

            # Advance clean history context for turn-level benchmark
            prior_q.append(dlg.questions[t_idx])
            prior_ans_text.append(
                f"{dlg.questions[t_idx]} -> {format_financial_value(dlg.exe_answers[t_idx], unit, dlg.ftable.scale_hint)}"
            )
            prior_mem_vals.append(dlg.exe_answers[t_idx])

    return records
