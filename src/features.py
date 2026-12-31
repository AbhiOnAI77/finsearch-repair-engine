"""
features.py

20 lightweight CPU-only (<5 ms/turn) features for Multi-Turn Financial AI Search
hallucination detection & severity-based materiality filtering.

ZERO GROUND-TRUTH LEAKAGE:
  Every feature is computed strictly from observable runtime inputs:
    (question, prior_questions, prior_memory_values, draft_response,
     10-K FinancialTable, pre_text, post_text).
  Ground-truth labels, exe_answers, and gold programs are NEVER accessed.

Feature Groups (supporting clean ablation analysis):
  1. Single-Turn Surface Signals (5 features — also forms the Single-Turn Baseline)
  2. Materiality & Conversational-Filler Severity Signals (4 features — from #10)
  3. 10-K Table-Cell, Fiscal-Period, Scale & Sign Grounding (6 features)
  4. Multi-Turn Coreference & Chained Arithmetic Grounding (5 features)
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from .benchmark_builder import TurnRecord
from .formula_compiler import (
    FinancialTable,
    YEAR_RE,
    _content_tokens,
    extract_numbers_from_text,
)

# Phrases characteristic of harmless multi-turn analyst framing / conversational glue
CONVERSATIONAL_MARKERS = (
    "looking at", "following up", "continuing our", "let me know", "feel free",
    "good catch", "helpful context", "specifically", "in the context of",
    "sure", "based on the disclosed", "aligns cleanly", "carry forward",
    "management's financial schedule", "multi-period walk", "peer benchmarks",
)

# Signals that a follow-up turn requires chained arithmetic on prior turns
CHAINED_OP_MARKERS = (
    "difference", "percentage change", "percent change", "% change",
    "growth rate", "change from", "change between", "net change",
    "represent in percentage", "what percentage", "ratio", "proportion",
    "combined", "sum of", "total of", "average", "more than", "less than",
)

COREF_MARKERS = (
    "that", "this", "it", "those", "same", "prior", "previous",
    "what about", "how about", "and in", "compared to",
)

OFF_TABLE_SPECULATION_MARKERS = (
    "non-gaap adjusted guidance", "projected run-rate", "consensus estimate",
    "street estimate", "forward guidance footnote",
)

SINGLE_TURN_FEATURE_NAMES = [
    "surface_token_overlap",
    "surface_ungrounded_word_ratio",
    "surface_resp_word_count",
    "surface_sentence_count",
    "surface_length_ratio_to_q",
]

# Tokens characteristic of harmless multi-turn analyst framing (stripped by severity filter)
BENIGN_FILLER_TOKENS = {
    "looking", "annual", "report", "table", "alongside", "multi", "trend",
    "line", "item", "provides", "helpful", "context", "operating", "momentum",
    "based", "disclosed", "figures", "metric", "comes", "let", "know", "want",
    "bridge", "against", "peer", "benchmarks", "run", "sensitivity", "next",
    "following", "earlier", "review", "filing", "management", "financial",
    "schedule", "shows", "clear", "trajectory", "here", "specifically",
    "question", "reported", "stands", "aligns", "cleanly", "surrounding",
    "liquidity", "commentary", "sure", "continuing", "period", "walk",
    "through", "statements", "tie", "directly", "back", "summary", "pulling",
    "relevant", "disclosure", "gives", "carry", "forward", "valuation", "step",
    "comps", "sheet", "good", "catch", "checking", "follow", "broader",
    "statement", "footnote", "disclosures", "figure", "evaluates", "feel",
    "free", "ask", "like", "compute", "implied", "growth", "rate", "per",
    "according", "equals", "calculation", "resulting", "prior", "turn",
}

SEVERITY_FEATURE_NAMES = [
    "sev_conversational_marker_count",
    "sev_filler_density",
    "sev_material_ungrounded_ratio",
    "sev_speculation_marker_flag",
]

TABLE_GROUNDING_FEATURE_NAMES = [
    "tbl_exact_num_match",
    "tbl_min_rel_dist",
    "tbl_matched_row_sim",
    "tbl_year_match_score",
    "tbl_scale_mismatch_flag",
    "tbl_sign_mismatch_flag",
]

MULTITURN_FEATURE_NAMES = [
    "mt_turn_idx",
    "mt_has_history",
    "mt_chained_op_flag",
    "mt_chained_exact_match",
    "mt_chained_min_rel_dist",
    "mt_verified_grounding_composite",
]

ALL_FEATURE_NAMES = (
    SINGLE_TURN_FEATURE_NAMES
    + SEVERITY_FEATURE_NAMES
    + TABLE_GROUNDING_FEATURE_NAMES
    + MULTITURN_FEATURE_NAMES
)


def _extract_prose_numbers(pre_text: List[str], post_text: List[str]) -> List[float]:
    joined = " ".join(pre_text + post_text)
    return [v for v, _, _ in extract_numbers_from_text(joined)]


def _compute_chained_candidates(
    prior_vals: List[float],
    ftable: Optional[FinancialTable] = None,
) -> List[float]:
    """
    Generate candidate 1-step financial arithmetic results from verified prior
    turns (plus standard unit conversions /100, /1000, *100 and cross-cell
    ratios on the last verified turn value).
    """
    cands: List[float] = []
    if not prior_vals:
        return cands

    cands.extend(prior_vals)

    # Standard unit scaling & multi-turn conversions (e.g. 'divided by 1000')
    v_last = prior_vals[-1]
    for k in (100.0, 1000.0, 12.0, 4.0, 3.0, 2.0):
        cands.append(v_last / k)
        cands.append(v_last * k)

    # All 1-step binary operations on last 4 verified turn values
    recent = prior_vals[-4:]
    for i in range(len(recent)):
        for j in range(len(recent)):
            if i == j:
                continue
            a, b = recent[i], recent[j]
            cands.append(a - b)
            cands.append(a + b)
            cands.append(0.5 * (a + b))
            if abs(b) > 1e-9:
                cands.append(a / b)
                cands.append((a - b) / b)

    # Ratios/diffs combining the last verified turn value with 10-K table cells
    # (handles e.g. Turn 2=diff, Turn 3=diff / base_cell_from_table)
    if ftable is not None and len(ftable.cells) <= 40:
        for cell in ftable.cells:
            cv = cell.value
            if abs(cv) > 1e-9:
                cands.append(v_last / cv)
                cands.append((v_last - cv) / cv)
            cands.append(v_last - cv)
            cands.append(v_last + cv)
    return cands


def _compute_same_row_candidates(ftable: FinancialTable) -> List[float]:
    """
    Compute 1-step arithmetic results (diff, pct_change, ratio, sum, avg)
    across cells within the same 10-K row (or same column for transposed tables)
    so single-turn two-year comparison answers are recognized as table-grounded!
    """
    cands: List[float] = []
    by_row: Dict[int, List[float]] = {}
    by_col: Dict[int, List[float]] = {}
    for c in ftable.cells:
        by_row.setdefault(c.row_idx, []).append(c.value)
        by_col.setdefault(c.col_idx, []).append(c.value)

    for group_vals in list(by_row.values()) + list(by_col.values()):
        if len(group_vals) < 2 or len(group_vals) > 8:
            continue
        for i in range(len(group_vals)):
            for j in range(len(group_vals)):
                if i == j:
                    continue
                a, b = group_vals[i], group_vals[j]
                cands.append(a - b)
                cands.append(a + b)
                cands.append(0.5 * (a + b))
                if abs(b) > 1e-9:
                    cands.append(a / b)
                    cands.append((a - b) / b)
    return cands


def _relative_distance(a: float, b: float) -> float:
    denom = max(1e-4, abs(b), abs(a))
    return abs(a - b) / denom


def extract_turn_features(
    question: str,
    prior_questions: List[str],
    prior_memory_values: List[float],
    draft_response: str,
    ftable: FinancialTable,
    pre_text: List[str],
    post_text: List[str],
    turn_idx: int,
) -> Dict[str, float]:
    """
    Extract all 20 CPU features strictly from observable turn context.
    Designed to run in <2 ms per turn in pure Python + NumPy.
    """
    resp_low = draft_response.lower()
    q_low = question.lower()
    resp_words = re.findall(r"[a-z]{2,}", resp_low)
    n_words = max(1, len(resp_words))
    n_sents = max(1, len([s for s in re.split(r"[.!?]+", draft_response) if s.strip()]))
    q_words = max(1, len(re.findall(r"[a-z]{2,}", q_low)))

    # Reference vocabulary from 10-K table headers, row labels, and surrounding prose
    table_text = " ".join(ftable.headers + [c.row_label for c in ftable.cells])
    ref_vocab = _content_tokens(table_text + " " + " ".join(pre_text + post_text) + " " + question)
    resp_content = _content_tokens(draft_response)
    overlap = len(resp_content & ref_vocab) / max(1, len(resp_content))
    ungrounded_ratio = 1.0 - overlap

    # --- Group 1: Single-Turn Surface Signals ---
    feats: Dict[str, float] = {
        "surface_token_overlap": float(overlap),
        "surface_ungrounded_word_ratio": float(ungrounded_ratio),
        "surface_resp_word_count": float(n_words),
        "surface_sentence_count": float(n_sents),
        "surface_length_ratio_to_q": float(n_words / q_words),
    }

    # --- Group 2: Materiality & Conversational-Filler Severity Signals ---
    filler_hits = sum(1 for phrase in CONVERSATIONAL_MARKERS if phrase in resp_low)
    spec_flag = 1.0 if any(m in resp_low for m in OFF_TABLE_SPECULATION_MARKERS) else 0.0
    extracted_nums = extract_numbers_from_text(draft_response)
    primary_num: Optional[float] = extracted_nums[-1][0] if extracted_nums else None
    primary_unit: str = extracted_nums[-1][1] if extracted_nums else "NONE"

    # Severity filter: strip harmless conversational framing words before computing
    # ungrounded claim ratio so benign analyst synthesis isn't penalized as hallucination!
    material_tokens = resp_content - BENIGN_FILLER_TOKENS
    mat_ungrounded = (
        len(material_tokens - ref_vocab) / max(1, len(material_tokens))
        if material_tokens
        else 0.0
    )

    feats.update(
        {
            "sev_conversational_marker_count": float(filler_hits),
            "sev_filler_density": float(filler_hits / n_sents),
            "sev_material_ungrounded_ratio": float(mat_ungrounded),
            "sev_speculation_marker_flag": float(spec_flag),
        }
    )

    # --- Group 3: 10-K Table-Cell, Period, Scale & Sign Grounding ---
    q_years = [int(y) for y in YEAR_RE.findall(question)]
    target_year: Optional[int] = q_years[-1] if q_years else None
    resp_years = [int(y) for y in YEAR_RE.findall(draft_response)]

    q_toks = _content_tokens(question)
    if len(q_toks) <= 2 and prior_questions:
        q_toks = q_toks | _content_tokens(" ".join(prior_questions[-2:]))

    exact_table_match = 0.0
    min_rel_dist = 2.0
    matched_row_sim = 0.0
    year_match_score = 0.0
    sign_mismatch_flag = 0.0

    # Check exact grounding across (a) table cells, (b) prose numbers, (c) same-row 2-year ops,
    # and (d) chained prior-turn arithmetic. Also check whether table cell matches requested year/row.
    prose_nums = _extract_prose_numbers(pre_text, post_text)

    if primary_num is not None:
        best_cell = None
        best_dist = 2.0
        for cell in ftable.cells:
            d = _relative_distance(primary_num, cell.value)
            if primary_unit == "PERCENT" and cell.unit != "PERCENT":
                d = min(d, _relative_distance(primary_num * 100.0, cell.value))
            elif primary_unit != "PERCENT" and cell.unit == "PERCENT":
                d = min(d, _relative_distance(primary_num / 100.0, cell.value))
            if d < best_dist:
                best_dist = d
                best_cell = cell

        for pn in prose_nums:
            d_p = _relative_distance(primary_num, pn)
            if d_p < best_dist:
                best_dist = d_p
                best_cell = None

        if best_dist > 0.015:
            same_row_cands = _compute_same_row_candidates(ftable)
            if same_row_cands:
                sr_dists = [_relative_distance(primary_num, c) for c in same_row_cands]
                if primary_unit == "PERCENT":
                    sr_dists.extend([_relative_distance(primary_num * 100.0, c) for c in same_row_cands])
                d_sr = min(sr_dists)
                if d_sr < best_dist:
                    best_dist = d_sr
                    best_cell = None

        min_rel_dist = float(min(2.0, best_dist))
        exact_table_match = 1.0 if best_dist <= 0.02 else 0.0

        if best_cell is not None and best_dist <= 0.03:
            cell_toks = _content_tokens(best_cell.row_label + " " + best_cell.col_header)
            if cell_toks and q_toks:
                matched_row_sim = float(
                    len(q_toks & cell_toks) / max(1.0, np.sqrt(len(q_toks) * len(cell_toks)))
                )
            row_years = [int(y) for y in YEAR_RE.findall(best_cell.row_label)]
            cell_years = set(row_years)
            if best_cell.fiscal_year is not None:
                cell_years.add(best_cell.fiscal_year)

            if target_year is not None and cell_years:
                year_match_score = 1.0 if target_year in cell_years else -1.0
            elif target_year is not None and resp_years:
                year_match_score = 1.0 if target_year in resp_years else -0.5

        if exact_table_match < 0.5 and abs(primary_num) > 1e-6:
            for cell in ftable.cells:
                if _relative_distance(-primary_num, cell.value) <= 0.02:
                    sign_mismatch_flag = 1.0
                    break

    # Scale mismatch check: (a) unit word mismatch ($M vs $B), OR (b) 10x/0.1x/100x
    # magnitude slip where rescaling primary_num hits a 10-K table cell exactly!
    scale_mismatch_flag = 0.0
    if ftable.scale_hint in ("MILLIONS", "BILLIONS", "THOUSANDS"):
        if primary_unit in ("MILLIONS", "BILLIONS", "THOUSANDS") and primary_unit != ftable.scale_hint:
            scale_mismatch_flag = 1.0
    if scale_mismatch_flag < 0.5 and exact_table_match < 0.5 and primary_num is not None and abs(primary_num) > 1e-9:
        for factor in (0.1, 10.0, 0.01, 100.0):
            scaled_v = primary_num * factor
            for cell in ftable.cells:
                if _relative_distance(scaled_v, cell.value) <= 0.015:
                    scale_mismatch_flag = 1.0
                    break
            if scale_mismatch_flag >= 0.5:
                break

    feats.update(
        {
            "tbl_exact_num_match": float(exact_table_match),
            "tbl_min_rel_dist": float(min_rel_dist),
            "tbl_matched_row_sim": float(matched_row_sim),
            "tbl_year_match_score": float(year_match_score),
            "tbl_scale_mismatch_flag": float(scale_mismatch_flag),
            "tbl_sign_mismatch_flag": float(sign_mismatch_flag),
        }
    )

    # --- Group 4: Multi-Turn Coreference & Chained Arithmetic Grounding ---
    chained_op_flag = 1.0 if any(k in q_low for k in CHAINED_OP_MARKERS) else 0.0
    chained_cands = _compute_chained_candidates(prior_memory_values, ftable=ftable)
    chained_exact = 0.0
    chained_min_dist = 2.0

    if primary_num is not None and chained_cands:
        dists = [_relative_distance(primary_num, c) for c in chained_cands]
        # Also allow percentage scaled by 100 (e.g. 14.13 vs 0.1413)
        if primary_unit == "PERCENT":
            dists.extend([_relative_distance(primary_num * 100.0, c) for c in chained_cands])
        best_cd = min(dists)
        chained_min_dist = float(min(2.0, best_cd))
        chained_exact = 1.0 if best_cd <= 0.015 else 0.0

        # Check sign flip on chained result too
        if chained_exact < 0.5 and abs(primary_num) > 1e-6:
            neg_dists = [_relative_distance(-primary_num, c) for c in chained_cands]
            if min(neg_dists) <= 0.015:
                feats["tbl_sign_mismatch_flag"] = 1.0

    # Composite observable grounding signal: 1.0 iff draft number cleanly matches
    # a year-consistent 10-K table/row expression OR a verified prior-turn chained formula
    # with zero sign/scale/speculation conflicts.
    table_ok = (exact_table_match >= 0.5) and (year_match_score >= 0.0) and (scale_mismatch_flag < 0.5) and (sign_mismatch_flag < 0.5)
    chained_ok = (chained_exact >= 0.5) and (scale_mismatch_flag < 0.5) and (sign_mismatch_flag < 0.5)
    verified_composite = 1.0 if ((table_ok or chained_ok) and spec_flag < 0.5) else 0.0

    feats.update(
        {
            "mt_turn_idx": float(turn_idx),
            "mt_has_history": 1.0 if turn_idx > 0 else 0.0,
            "mt_chained_op_flag": float(chained_op_flag),
            "mt_chained_exact_match": float(chained_exact),
            "mt_chained_min_rel_dist": float(chained_min_dist),
            "mt_verified_grounding_composite": float(verified_composite),
        }
    )

    return feats


def featurize_records(records: List[TurnRecord]) -> np.ndarray:
    """Vectorize a list of TurnRecord objects into an (N, 20) float feature matrix."""
    mat = np.zeros((len(records), len(ALL_FEATURE_NAMES)), dtype=float)
    for i, r in enumerate(records):
        fdict = extract_turn_features(
            question=r.question,
            prior_questions=r.prior_questions,
            prior_memory_values=r.prior_memory_values,
            draft_response=r.draft_response,
            ftable=r.ftable,
            pre_text=r.pre_text,
            post_text=r.post_text,
            turn_idx=r.turn_idx,
        )
        for j, name in enumerate(ALL_FEATURE_NAMES):
            mat[i, j] = fdict[name]
    return mat
