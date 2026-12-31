"""
formula_compiler.py

Typed Financial 10-K Table Parser, Symbolic Program Compiler, Excel Lineage
Generator, and Deterministic Pre-Memory Auto-Repair Engine for ConvFinQA.

Capabilities:
  1. Parses raw S&P 500 10-K tables into typed TableCell objects carrying
     (row_label, col_header, fiscal_year, numeric value, unit scale, sign).
  2. Compiles ConvFinQA financial programs (add/subtract/multiply/divide/exp)
     into an auditable expression tree with unit-type checking and Excel
     formula lineage (e.g., '=(B7-C7)/C7').
  3. Deterministically repairs flagged multi-turn responses WITHOUT seeing
     ground-truth labels: localizes the target 10-K table cell from the
     question + active fiscal year or recomputes chained arithmetic from
     verified prior-turn memory values, or cleanly abstains if ambiguous.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


YEAR_RE = re.compile(r"\b(199\d|20[0-2]\d)\b")
NUM_TOKEN_RE = re.compile(
    r"(?P<sign>-)?\s*(?P<curr>\$)?\s*(?P<paren_open>\()?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)\s*(?P<paren_close>\))?\s*"
    r"(?P<unit>%|(?:\b(?:percent|bps|basis points|billion|million|thousand|bn|mn|b|m|k)\b))?",
    re.IGNORECASE,
)

STOPWORDS = {
    "what", "was", "were", "is", "are", "the", "of", "in", "for", "from", "to",
    "and", "a", "an", "by", "on", "at", "as", "that", "this", "it", "its",
    "how", "much", "many", "did", "do", "does", "between", "during", "ended",
    "year", "years", "fiscal", "amount", "value", "about", "there",
    "represent", "change", "percentage", "percent", "difference",
    "ratio", "average", "sum", "compare", "compared", "than", "with",
}


@dataclass(frozen=True)
class TableCell:
    row_idx: int
    col_idx: int
    row_label: str
    col_header: str
    fiscal_year: Optional[int]
    raw_text: str
    value: float
    unit: str            # "USD", "PERCENT", "COUNT"
    is_negative: bool

    @property
    def excel_ref(self) -> str:
        col_letter = chr(ord("A") + min(25, self.col_idx))
        return f"{col_letter}{self.row_idx + 1}"


@dataclass
class FinancialTable:
    raw_table: List[List[str]]
    headers: List[str]
    col_years: List[Optional[int]]
    cells: List[TableCell]
    scale_hint: str      # "MILLIONS", "THOUSANDS", "BILLIONS", "RAW"

    def cells_by_row(self, row_idx: int) -> List[TableCell]:
        return [c for c in self.cells if c.row_idx == row_idx]

    def all_values(self) -> np.ndarray:
        if not self.cells:
            return np.array([], dtype=float)
        return np.array([c.value for c in self.cells], dtype=float)

    def unique_years(self) -> List[int]:
        yrs = sorted({y for y in self.col_years if y is not None})
        return yrs


@dataclass
class CellProvenance:
    excel_ref: str
    row_label: str
    col_header: str
    fiscal_year: Optional[int]
    value: float
    unit: str


@dataclass
class CompiledProgram:
    program_str: str
    result: Optional[float]
    result_unit: str     # "USD", "PERCENT", "RATIO", "UNKNOWN"
    excel_formula: str
    cited_cells: List[CellProvenance] = field(default_factory=list)
    type_warnings: List[str] = field(default_factory=list)


@dataclass
class RepairOutcome:
    repaired: bool
    abstained: bool
    repaired_value: Optional[float]
    repaired_unit: str
    repaired_text: str
    excel_formula: str
    cited_cells: List[CellProvenance]
    reason: str


def _parse_cell_number(text: str) -> Optional[Tuple[float, str, bool]]:
    """Parse numeric value, unit type, and negativity from a 10-K table cell."""
    s = str(text).strip()
    if not s or s in ("-", "--", "—", "n/a", "nm", ""):
        return None
    # ConvFinQA frequently formats negatives as '-2913 ( 2913 )'
    s_clean = re.sub(r"\(\s*\d[\d,\.]*\s*\)", "", s).strip() if "-" in s else s
    is_pct = "%" in s_clean
    is_usd = "$" in s_clean

    neg = False
    if "(" in s_clean and ")" in s_clean:
        neg = True
    s_num = s_clean.replace("$", "").replace(",", "").replace("%", "").replace("(", "").replace(")", "").strip()
    # Extract first numeric token
    m = re.search(r"-?\d+(?:\.\d+)?", s_num)
    if not m:
        return None
    try:
        val = float(m.group(0))
    except ValueError:
        return None
    if neg and val > 0:
        val = -val
    if is_pct:
        return val / 100.0, "PERCENT", val < 0
    unit = "USD" if is_usd else "COUNT"
    return val, unit, val < 0


def _detect_scale_hint(pre_text: List[str], post_text: List[str], headers: List[str]) -> str:
    joined = " ".join(pre_text + post_text + headers).lower()
    if "in billions" in joined or "$ in billions" in joined:
        return "BILLIONS"
    if "in millions" in joined or "$ in millions" in joined or "( millions )" in joined:
        return "MILLIONS"
    if "in thousands" in joined or "$ in thousands" in joined or "( thousands )" in joined:
        return "THOUSANDS"
    return "RAW"


def _extract_col_years(headers: List[str], pre_text: List[str]) -> List[Optional[int]]:
    """
    Extract canonical fiscal year for each column header.
    Handles messy ConvFinQA headers like 'year ended june 30 2009 2008' by
    falling back to year lists in pre_text when duplicate headers appear.
    """
    years: List[Optional[int]] = []
    for h in headers:
        found = [int(y) for y in YEAR_RE.findall(str(h))]
        years.append(found[-1] if found else None)

    # Check if column headers had duplicate years (a known ConvFinQA PDF extraction artifact)
    non_null = [y for y in years[1:] if y is not None]
    if len(non_null) >= 2 and len(set(non_null)) < len(non_null):
        # Try to recover ordered column years from the last pre_text sentence
        pre_joined = " ".join(pre_text[-2:])
        pre_years = [int(y) for y in YEAR_RE.findall(pre_joined)]
        # Deduplicate while preserving order
        ordered_unique: List[int] = []
        for y in pre_years:
            if y not in ordered_unique:
                ordered_unique.append(y)
        n_data_cols = len(headers) - 1
        if len(ordered_unique) >= n_data_cols:
            recovered = ordered_unique[-n_data_cols:]
            years = [None] + recovered
    return years


def parse_financial_table(
    raw_table: List[List[str]],
    pre_text: Optional[List[str]] = None,
    post_text: Optional[List[str]] = None,
) -> FinancialTable:
    """Parse a raw 2D ConvFinQA 10-K table into typed TableCell objects."""
    pre_text = pre_text or []
    post_text = post_text or []
    headers = [str(h).strip() for h in raw_table[0]] if raw_table else []
    col_years = _extract_col_years(headers, pre_text)
    scale_hint = _detect_scale_hint(pre_text, post_text, headers)

    cells: List[TableCell] = []
    for r_idx in range(1, len(raw_table)):
        row = raw_table[r_idx]
        if not row:
            continue
        row_label = str(row[0]).strip()
        for c_idx in range(1, len(row)):
            parsed = _parse_cell_number(row[c_idx])
            if parsed is None:
                continue
            val, unit, is_neg = parsed
            col_h = headers[c_idx] if c_idx < len(headers) else f"col_{c_idx}"
            fy = col_years[c_idx] if c_idx < len(col_years) else None
            cells.append(
                TableCell(
                    row_idx=r_idx,
                    col_idx=c_idx,
                    row_label=row_label,
                    col_header=col_h,
                    fiscal_year=fy,
                    raw_text=str(row[c_idx]).strip(),
                    value=val,
                    unit=unit,
                    is_negative=is_neg,
                )
            )
    return FinancialTable(
        raw_table=raw_table,
        headers=headers,
        col_years=col_years,
        cells=cells,
        scale_hint=scale_hint,
    )


def _match_operand_to_cell(val: float, ftable: FinancialTable) -> Optional[TableCell]:
    """Find the closest matching 10-K table cell for a numeric operand."""
    best_cell: Optional[TableCell] = None
    best_rel = 1e-3
    for cell in ftable.cells:
        denom = max(1.0, abs(cell.value))
        rel = abs(cell.value - val) / denom
        if rel < best_rel:
            best_rel = rel
            best_cell = cell
        # Also allow percentage stored as 14.5 vs 0.145
        if cell.unit == "PERCENT":
            rel_pct = abs(cell.value * 100.0 - val) / max(1.0, abs(val))
            if rel_pct < best_rel:
                best_rel = rel_pct
                best_cell = cell
    return best_cell


def _resolve_token(tok: str, mem: List[float], expr_mem: List[str], ftable: FinancialTable, cited: List[CellProvenance]) -> Tuple[float, str, str]:
    """Resolve one ConvFinQA program token -> (value, excel_expr, unit_type)."""
    t = tok.strip()
    if t.startswith("#"):
        idx = int(t[1:])
        return mem[idx], f"({expr_mem[idx]})", "USD"
    if t.startswith("const_"):
        c_str = t.replace("const_", "").replace("m1", "-1")
        val = float(c_str)
        return val, f"{val:g}", "CONST"
    is_pct = t.endswith("%")
    val = float(t[:-1]) / 100.0 if is_pct else float(t)
    cell = _match_operand_to_cell(val, ftable)
    if cell is not None:
        cited.append(
            CellProvenance(
                excel_ref=cell.excel_ref,
                row_label=cell.row_label,
                col_header=cell.col_header,
                fiscal_year=cell.fiscal_year,
                value=cell.value,
                unit=cell.unit,
            )
        )
        return val, cell.excel_ref, cell.unit
    return val, f"{val:g}", "PERCENT" if is_pct else "USD"


def compile_and_execute_program(program_str: str, ftable: FinancialTable) -> CompiledProgram:
    """
    Compile a ConvFinQA financial program into an executable typed AST,
    check unit compatibility, and emit an auditable Excel formula + cell citations.
    """
    prog = program_str.strip()
    cited: List[CellProvenance] = []
    warnings: List[str] = []

    # Direct single numeric lookup (e.g. '206588')
    if "(" not in prog:
        try:
            val, expr, unit = _resolve_token(prog, [], [], ftable, cited)
            return CompiledProgram(
                program_str=prog,
                result=val,
                result_unit=unit,
                excel_formula=f"={expr}",
                cited_cells=cited,
                type_warnings=warnings,
            )
        except Exception:
            return CompiledProgram(prog, None, "UNKNOWN", "", cited, ["PARSE_ERROR"])

    steps = [s.strip() for s in re.split(r"\),\s*", prog) if s.strip()]
    mem: List[float] = []
    expr_mem: List[str] = []
    unit_mem: List[str] = []

    op_symbols = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}

    for step in steps:
        if not step.endswith(")"):
            step = step + ")"
        m = re.match(r"^([a-z_]+)\((.*)\)$", step)
        if not m:
            return CompiledProgram(prog, None, "UNKNOWN", "", cited, [f"UNSUPPORTED_OP:{step}"])
        op, arg_str = m.group(1), m.group(2)
        args = [a.strip() for a in arg_str.split(",") if a.strip()]
        if len(args) != 2 or op not in ("add", "subtract", "multiply", "divide", "exp", "greater"):
            return CompiledProgram(prog, None, "UNKNOWN", "", cited, [f"UNSUPPORTED_OP:{op}"])

        try:
            v1, e1, u1 = _resolve_token(args[0], mem, expr_mem, ftable, cited)
            v2, e2, u2 = _resolve_token(args[1], mem, expr_mem, ftable, cited)
        except Exception:
            return CompiledProgram(prog, None, "UNKNOWN", "", cited, ["OPERAND_ERROR"])

        # Dimensional type checking
        if op in ("add", "subtract") and u1 != u2 and "CONST" not in (u1, u2):
            warnings.append(f"UNIT_MISMATCH:{u1}_vs_{u2}")

        if op == "add":
            res, ex, ru = v1 + v2, f"{e1}+{e2}", u1
        elif op == "subtract":
            res, ex, ru = v1 - v2, f"{e1}-{e2}", u1
        elif op == "multiply":
            res, ex, ru = v1 * v2, f"{e1}*{e2}", u1
        elif op == "divide":
            if abs(v2) < 1e-12:
                return CompiledProgram(prog, None, "UNKNOWN", "", cited, ["DIV_BY_ZERO"])
            res, ex = v1 / v2, f"{e1}/{e2}"
            ru = "PERCENT" if (u1 == u2 and abs(res) <= 2.5) else "RATIO"
        elif op == "exp":
            res, ex, ru = v1 ** v2, f"POWER({e1},{e2})", "RATIO"
        else:  # greater
            res, ex, ru = float(v1 > v2), f"IF({e1}>{e2},1,0)", "RATIO"

        mem.append(res)
        expr_mem.append(ex)
        unit_mem.append(ru)

    return CompiledProgram(
        program_str=prog,
        result=mem[-1] if mem else None,
        result_unit=unit_mem[-1] if unit_mem else "UNKNOWN",
        excel_formula=f"={expr_mem[-1]}" if expr_mem else "",
        cited_cells=cited,
        type_warnings=warnings,
    )


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z]{2,}", text.lower())
    return {t for t in toks if t not in STOPWORDS}


def extract_numbers_from_text(text: str) -> List[Tuple[float, str, str]]:
    """
    Extract (normalized_value, unit_tag, raw_match) from free-form assistant text.
    Filters out standalone 4-digit calendar years (1990-2029) and SEC form codes
    (10-K, 10-Q, 8-K, 6-K) so filing identifiers are never mistaken for metrics.
    """
    # Strip SEC form designators and index names ('10-K', '10-Q', '8-K', 'S&P 500')
    cleaned = re.sub(r"\b(?:10-[kKqQ]|8-[kK]|6-[kK]|20-[fF])\b", " SEC_FORM ", text)
    cleaned = re.sub(r"\b[sS]&[pP]\s*500\b", " SP_INDEX ", cleaned)

    out: List[Tuple[float, str, str]] = []
    for m in NUM_TOKEN_RE.finditer(cleaned):
        raw_num = m.group("num").replace(",", "")
        unit_raw = (m.group("unit") or "").lower()
        curr = m.group("curr") or ""
        try:
            val = float(raw_num)
        except ValueError:
            continue

        # Skip bare calendar years like '2018' or '2009' (no $, no %, no decimal, no unit)
        if not curr and not unit_raw and "." not in raw_num and 1990 <= val <= 2029:
            continue

        neg = bool(m.group("sign")) or (bool(m.group("paren_open")) and bool(m.group("paren_close")))
        if neg:
            val = -abs(val)

        if unit_raw in ("%", "percent"):
            out.append((val / 100.0, "PERCENT", m.group(0).strip()))
        elif unit_raw in ("bps", "basis points"):
            out.append((val / 10_000.0, "BPS", m.group(0).strip()))
        elif unit_raw in ("billion", "bn", "b"):
            out.append((val, "BILLIONS", m.group(0).strip()))
        elif unit_raw in ("million", "mn", "m"):
            out.append((val, "MILLIONS", m.group(0).strip()))
        elif unit_raw in ("thousand", "k"):
            out.append((val, "THOUSANDS", m.group(0).strip()))
        else:
            out.append((val, "USD" if curr else "RAW", m.group(0).strip()))
    return out


def _localize_table_cell(
    question: str,
    prior_questions: List[str],
    ftable: FinancialTable,
    prior_cited_rows: List[str],
) -> Tuple[Optional[TableCell], float]:
    """
    Localize the most probable 10-K table cell for a lookup turn using ONLY
    observable inputs (current question, prior turns, table row & column headers).
    Handles BOTH standard (years as columns) and transposed (years as rows) 10-K tables.
    """
    if not ftable.cells:
        return None, 0.0

    q_years = [int(y) for y in YEAR_RE.findall(question)]
    target_year: Optional[int] = q_years[-1] if q_years else None

    q_toks = _content_tokens(question)
    # Short follow-ups ("what about in 2008?") inherit metric tokens from prior turns
    inherited_toks: set[str] = set()
    if len(q_toks) <= 3:
        for pq in prior_questions[-2:]:
            inherited_toks |= _content_tokens(pq)
        for pr in prior_cited_rows[-1:]:
            inherited_toks |= _content_tokens(pr)

    query_toks = q_toks | inherited_toks

    best_cell: Optional[TableCell] = None
    best_score = -1.0
    second_score = -1.0

    for cell in ftable.cells:
        # Match query tokens against BOTH row_label and col_header (handles transposed 10-K tables!)
        cell_toks = _content_tokens(cell.row_label + " " + cell.col_header)
        if not cell_toks or not query_toks:
            label_sim = 0.0
        else:
            inter = len(query_toks & cell_toks)
            label_sim = inter / max(1.0, np.sqrt(len(query_toks) * len(cell_toks)))

        if len(q_toks) <= 3 and prior_cited_rows and cell.row_label == prior_cited_rows[-1]:
            label_sim = max(label_sim, 0.90)

        # Check fiscal year in BOTH column header and row label
        row_years = [int(y) for y in YEAR_RE.findall(cell.row_label)]
        cell_years = set()
        if cell.fiscal_year is not None:
            cell_years.add(cell.fiscal_year)
        cell_years.update(row_years)

        year_score = 0.0
        if target_year is not None:
            if target_year in cell_years:
                year_score = 1.0
            elif cell_years:
                year_score = -0.80
        else:
            year_score = 0.15 if cell.col_idx == 1 else 0.0

        score = 0.56 * label_sim + 0.44 * year_score
        if score > best_score:
            second_score = best_score
            best_score = score
            best_cell = cell
        elif score > second_score:
            second_score = score

    margin = max(0.0, best_score - max(0.0, second_score))
    conf = float(np.clip(best_score + 0.25 * margin, 0.0, 1.0))
    return best_cell, conf


def _localize_two_year_cells(
    question: str,
    y_old: int,
    y_new: int,
    ftable: FinancialTable,
) -> Tuple[Optional[TableCell], Optional[TableCell], float]:
    """
    Localize a matched pair of 10-K cells (old_year, new_year) on the same metric
    row/column for single-turn two-year comparison questions (e.g. 'difference
    between 2010 and 2011').
    """
    c_old, conf_old = _localize_table_cell(
        re.sub(str(y_new), "", question), [], ftable, []
    )
    c_new, conf_new = _localize_table_cell(
        re.sub(str(y_old), "", question), [], ftable, []
    )
    if c_old is None or c_new is None:
        return None, None, 0.0
    if c_old.excel_ref == c_new.excel_ref:
        return None, None, 0.0
    return c_old, c_new, float(0.5 * (conf_old + conf_new))


def repair_turn_deterministically(
    question: str,
    prior_questions: List[str],
    verified_memory_values: List[float],
    verified_memory_cells: List[Optional[CellProvenance]],
    ftable: FinancialTable,
    draft_response: str = "",
    min_localization_conf: float = 0.65,
) -> RepairOutcome:
    """
    Deterministic Pre-Memory Auto-Repair Engine (ZERO access to ground truth!).

    Combines LLM draft row-grounding with symbolic 10-K verification & repair:
      1. Draft-Guided Sign-Flip Repair: -draft_num matches a 10-K cell or chained formula.
      2. Draft-Guided Scale-Flip Repair: 10x/0.1x/100x/0.01x scaled draft_num matches a 10-K cell.
      3. Draft-Guided Same-Row Period Hop: draft_num matches row R at wrong fiscal year ->
         hop horizontally on the SAME row R to the question's requested fiscal year!
      4. Two-Year Same-Turn & Chained Multi-Turn Formula Execution over verified memory.
      5. High-Confidence Table-Cell Localization, else safe ABSTAIN_WITH_EVIDENCE.
    """
    q_low = question.lower()
    prior_rows = [c.row_label for c in verified_memory_cells if c is not None]
    draft_nums = extract_numbers_from_text(draft_response) if draft_response else []
    draft_num: Optional[float] = draft_nums[-1][0] if draft_nums else None

    q_years_unique: List[int] = []
    for y_str in YEAR_RE.findall(question):
        yi = int(y_str)
        if yi not in q_years_unique:
            q_years_unique.append(yi)
    target_year: Optional[int] = q_years_unique[-1] if len(q_years_unique) == 1 else None

    # --- Step 1: Draft-Guided Sign-Flip & Scale-Flip Symbolic Repair ---
    # Check both 10-K table cells AND verified chained formulas on prior-turn memory!
    if draft_num is not None and abs(draft_num) > 1e-9:
        # 1a) Check exact sign flip against 10-K table cells
        direct_cell = _match_operand_to_cell(draft_num, ftable)
        if direct_cell is None:
            neg_cell = _match_operand_to_cell(-draft_num, ftable)
            if neg_cell is not None:
                prov = CellProvenance(
                    neg_cell.excel_ref, neg_cell.row_label, neg_cell.col_header,
                    neg_cell.fiscal_year, neg_cell.value, neg_cell.unit,
                )
                return RepairOutcome(
                    True, False, neg_cell.value, neg_cell.unit,
                    f"Sign-flip repaired from 10-K cell {neg_cell.excel_ref} ({neg_cell.row_label}): {neg_cell.value:,.2f}.",
                    f"={neg_cell.excel_ref}", [prov], "SIGN_FLIP_REPAIRED",
                )

            # 1b) Check 10x / 0.1x / 100x / 0.01x scale flip against 10-K table cells
            for factor in (0.1, 10.0, 0.01, 100.0, 0.001, 1000.0):
                scaled_cell = _match_operand_to_cell(draft_num * factor, ftable)
                if scaled_cell is not None:
                    prov = CellProvenance(
                        scaled_cell.excel_ref, scaled_cell.row_label, scaled_cell.col_header,
                        scaled_cell.fiscal_year, scaled_cell.value, scaled_cell.unit,
                    )
                    return RepairOutcome(
                        True, False, scaled_cell.value, scaled_cell.unit,
                        f"Scale-flip repaired from 10-K cell {scaled_cell.excel_ref} ({scaled_cell.row_label}): {scaled_cell.value:,.2f}.",
                        f"={scaled_cell.excel_ref}", [prov], "SCALE_FLIP_REPAIRED",
                    )

            # 1c) Check sign flip or 10x/0.1x scale flip against verified chained prior-turn formulas
            if len(verified_memory_values) >= 2:
                va, vb = verified_memory_values[-2], verified_memory_values[-1]
                chained_pool = [va - vb, vb - va, va + vb, 0.5 * (va + vb)]
                if abs(vb) > 1e-9:
                    chained_pool.extend([va / vb, (va - vb) / vb])
                if abs(va) > 1e-9:
                    chained_pool.extend([vb / va, (vb - va) / va])
                if len(verified_memory_values) >= 3:
                    v0 = verified_memory_values[-3]
                    if abs(va) > 1e-9:
                        chained_pool.append(vb / va)
                    if abs(v0) > 1e-9:
                        chained_pool.append(vb / v0)

                for cand in chained_pool:
                    if abs(cand) < 1e-9:
                        continue
                    # Sign flip on chained value
                    if abs(-draft_num - cand) / max(1e-4, abs(cand)) <= 0.02:
                        return RepairOutcome(
                            True, False, cand, "PERCENT" if abs(cand) <= 2.0 else "USD",
                            f"Chained sign-flip repaired from verified prior-turn anchors: {cand:,.4f}.",
                            "=CHAINED_VERIFIED", [c for c in verified_memory_cells[-2:] if c is not None],
                            "CHAINED_SIGN_FLIP_REPAIRED",
                        )
                    # Scale flip (10x / 0.1x) on chained value
                    for factor in (0.1, 10.0, 0.01, 100.0):
                        if abs(draft_num * factor - cand) / max(1e-4, abs(cand)) <= 0.02:
                            return RepairOutcome(
                                True, False, cand, "PERCENT" if abs(cand) <= 2.0 else "USD",
                                f"Chained scale-flip repaired from verified prior-turn anchors: {cand:,.4f}.",
                                "=CHAINED_VERIFIED", [c for c in verified_memory_cells[-2:] if c is not None],
                                "CHAINED_SCALE_FLIP_REPAIRED",
                            )

        # --- Step 2: Draft-Guided Same-Row Fiscal-Period Column Hop ---
        # If draft_num matched a cell on row R at the WRONG fiscal year, stay on row R
        # and hop directly to the column matching `target_year`!
        if direct_cell is not None and target_year is not None:
            row_years_c = [int(y) for y in YEAR_RE.findall(direct_cell.row_label)]
            cell_yrs = set(row_years_c)
            if direct_cell.fiscal_year is not None:
                cell_yrs.add(direct_cell.fiscal_year)

            if cell_yrs and target_year not in cell_yrs:
                # Standard table: same row_idx, target fiscal_year column
                same_row_target = [
                    c for c in ftable.cells
                    if c.row_idx == direct_cell.row_idx and c.fiscal_year == target_year
                ]
                # Transposed table: same col_idx, row_label contains target_year
                if not same_row_target:
                    same_row_target = [
                        c for c in ftable.cells
                        if c.col_idx == direct_cell.col_idx
                        and str(target_year) in c.row_label
                    ]
                if same_row_target:
                    fixed = same_row_target[0]
                    prov = CellProvenance(
                        fixed.excel_ref, fixed.row_label, fixed.col_header,
                        fixed.fiscal_year, fixed.value, fixed.unit,
                    )
                    return RepairOutcome(
                        True, False, fixed.value, fixed.unit,
                        f"Fiscal-period drift repaired on row '{fixed.row_label}' -> FY{target_year} cell {fixed.excel_ref}: {fixed.value:,.2f}.",
                        f"={fixed.excel_ref}", [prov], "PERIOD_HOP_REPAIRED",
                    )

    is_pct_change = any(
        k in q_low
        for k in (
            "percentage change", "percent change", "% change", "growth rate",
            "percent increase", "percent decrease", "percentage increase",
            "percentage decrease", "represent in percentage", "what percentage",
            "rate of change", "change as a percentage", "percentage growth",
        )
    )
    is_diff = any(
        k in q_low
        for k in (
            "difference", "net change", "change from", "change between",
            "change over", "the change", "how much did", "increase from",
            "decrease from", "change in", "more than", "less than",
            "minus", "subtract", "total change",
        )
    )
    is_sum = any(k in q_low for k in ("total of", "sum of", "combined", "altogether", "added together"))
    # Exclude accounting metric names like 'weighted average' from arithmetic average ops
    is_avg = (
        any(k in q_low for k in ("average of", "mean of", "the average"))
        and "weighted average" not in q_low
    )
    is_ratio = any(
        k in q_low
        for k in ("ratio", "proportion", "percentage of", "percent of", "portion of", "share of", "in relation to")
    )

    # --- Step 2b: Explicit in-question arithmetic ('what is 100000 divided by 100?') ---
    q_explicit_nums = extract_numbers_from_text(question)
    if len(q_explicit_nums) == 2 and any(k in q_low for k in ("divided by", "multiplied by", "times")):
        a_q, b_q = q_explicit_nums[0][0], q_explicit_nums[1][0]
        if "divided by" in q_low and abs(b_q) > 1e-9:
            val = a_q / b_q
            return RepairOutcome(True, False, val, "USD", f"Verified arithmetic: {val:,.4f}.", f"={a_q}/{b_q}", [], "EXPLICIT_ARITH_REPAIRED")
        if ("multiplied by" in q_low or "times" in q_low):
            val = a_q * b_q
            return RepairOutcome(True, False, val, "USD", f"Verified arithmetic: {val:,.4f}.", f"={a_q}*{b_q}", [], "EXPLICIT_ARITH_REPAIRED")

    # --- Step 2c: Recall of a previously queried fiscal year ('and the value for 2012 again?') ---
    if target_year is not None and any(k in q_low for k in ("again", "earlier", "previously")) and prior_questions:
        for p_idx, pq in enumerate(prior_questions):
            if str(target_year) in pq and p_idx < len(verified_memory_values):
                val = verified_memory_values[p_idx]
                c_ref = verified_memory_cells[p_idx] if p_idx < len(verified_memory_cells) else None
                ref = c_ref.excel_ref if c_ref else f"T{p_idx + 1}"
                return RepairOutcome(
                    True, False, val, "USD",
                    f"Verified recall from prior turn ({target_year}): {val:,.2f} [{ref}].",
                    f"={ref}", [c_ref] if c_ref else [], "PRIOR_TURN_RECALL_REPAIRED",
                )

    # --- Step 3: Question explicitly names TWO distinct fiscal years ---
    if len(q_years_unique) >= 2 and (is_diff or is_pct_change or is_ratio or is_sum or is_avg):
        y_old, y_new = min(q_years_unique[:2]), max(q_years_unique[:2])
        c_old, c_new, pair_conf = _localize_two_year_cells(question, y_old, y_new, ftable)
        if c_old is not None and c_new is not None and pair_conf >= min_localization_conf:
            p_old = CellProvenance(c_old.excel_ref, c_old.row_label, c_old.col_header, c_old.fiscal_year, c_old.value, c_old.unit)
            p_new = CellProvenance(c_new.excel_ref, c_new.row_label, c_new.col_header, c_new.fiscal_year, c_new.value, c_new.unit)
            if is_pct_change and abs(c_old.value) > 1e-9:
                val = (c_new.value - c_old.value) / c_old.value
                return RepairOutcome(
                    True, False, val, "PERCENT",
                    f"Verified {y_old}->{y_new} % change: {val * 100:.2f}% [=({c_new.excel_ref}-{c_old.excel_ref})/{c_old.excel_ref}].",
                    f"=({c_new.excel_ref}-{c_old.excel_ref})/{c_old.excel_ref}", [p_new, p_old], "TWO_YEAR_PCT_REPAIRED"
                )
            if is_diff and not is_pct_change:
                val = c_new.value - c_old.value
                return RepairOutcome(
                    True, False, val, "USD",
                    f"Verified {y_old}->{y_new} change: {val:,.2f} [={c_new.excel_ref}-{c_old.excel_ref}].",
                    f"={c_new.excel_ref}-{c_old.excel_ref}", [p_new, p_old], "TWO_YEAR_DIFF_REPAIRED"
                )
            if is_ratio and abs(c_old.value) > 1e-9:
                val = c_new.value / c_old.value
                return RepairOutcome(
                    True, False, val, "RATIO",
                    f"Verified {y_new}/{y_old} ratio: {val:.4f} [={c_new.excel_ref}/{c_old.excel_ref}].",
                    f"={c_new.excel_ref}/{c_old.excel_ref}", [p_new, p_old], "TWO_YEAR_RATIO_REPAIRED"
                )
            if is_sum:
                val = c_new.value + c_old.value
                return RepairOutcome(
                    True, False, val, "USD",
                    f"Verified {y_old}+{y_new} total: {val:,.2f} [={c_new.excel_ref}+{c_old.excel_ref}].",
                    f"={c_new.excel_ref}+{c_old.excel_ref}", [p_new, p_old], "TWO_YEAR_SUM_REPAIRED"
                )
            if is_avg:
                val = 0.5 * (c_new.value + c_old.value)
                return RepairOutcome(
                    True, False, val, "USD",
                    f"Verified {y_old}-{y_new} average: {val:,.2f} [=AVERAGE({c_new.excel_ref},{c_old.excel_ref})].",
                    f"=AVERAGE({c_new.excel_ref},{c_old.excel_ref})", [p_new, p_old], "TWO_YEAR_AVG_REPAIRED"
                )

    # Collect distinct anchor cells/values from verified prior turns
    if len(verified_memory_values) >= 2:
        v_prev = verified_memory_values[-1]
        v_prev2 = verified_memory_values[-2]

        # Extract years mentioned in the two preceding questions for chronological ordering
        def _q_year(idx: int) -> Optional[int]:
            if 0 <= idx < len(prior_questions):
                ys = [int(y) for y in YEAR_RE.findall(prior_questions[idx])]
                return ys[-1] if ys else None
            return None

        y_prev2 = _q_year(len(prior_questions) - 2)
        y_prev = _q_year(len(prior_questions) - 1)
        c0 = verified_memory_cells[-2]
        c1 = verified_memory_cells[-1]
        if y_prev2 is None and c0 and c0.fiscal_year:
            y_prev2 = c0.fiscal_year
        if y_prev is None and c1 and c1.fiscal_year:
            y_prev = c1.fiscal_year

        # Only run generic 2-operand chained repairs when the operand pair is
        # unambiguous (exactly 2 prior turns, or both preceding turns carry explicit
        # distinct fiscal years). Otherwise abstain cleanly instead of guessing!
        unambiguous_pair = (
            len(verified_memory_values) == 2
            or (y_prev2 is not None and y_prev is not None and y_prev2 != y_prev)
        )

        if is_pct_change:
            # Unambiguous 3-turn YoY pattern: Turn k-3 = yr_new, Turn k-2 = yr_old, Turn k-1 = diff
            if len(verified_memory_values) >= 3:
                va, vb = verified_memory_values[-3], verified_memory_values[-2]
                if abs((va - vb) - v_prev) <= max(1e-2, 0.01 * abs(v_prev)):
                    ya = _q_year(len(prior_questions) - 3)
                    yb = _q_year(len(prior_questions) - 2)
                    base = vb if (ya is None or yb is None or ya >= yb) else va
                    if abs(base) > 1e-9:
                        pct = v_prev / base
                        c_new = verified_memory_cells[-3]
                        c_old = verified_memory_cells[-2]
                        ref_new = c_new.excel_ref if c_new else "T1"
                        ref_old = c_old.excel_ref if c_old else "T2"
                        return RepairOutcome(
                            repaired=True,
                            abstained=False,
                            repaired_value=pct,
                            repaired_unit="PERCENT",
                            repaired_text=(
                                f"Verified YoY percentage change: {pct * 100:.2f}% "
                                f"(recomputed deterministically as ({ref_new}-{ref_old})/{ref_old})."
                            ),
                            excel_formula=f"=({ref_new}-{ref_old})/{ref_old}",
                            cited_cells=[c for c in (c_new, c_old) if c is not None],
                            reason="CHAINED_PCT_CHANGE_REPAIRED",
                        )
                elif abs((vb - va) - v_prev) <= max(1e-2, 0.01 * abs(v_prev)):
                    base = va
                    if abs(base) > 1e-9:
                        pct = v_prev / base
                        c_old = verified_memory_cells[-3]
                        c_new = verified_memory_cells[-2]
                        ref_new = c_new.excel_ref if c_new else "T2"
                        ref_old = c_old.excel_ref if c_old else "T1"
                        return RepairOutcome(
                            repaired=True,
                            abstained=False,
                            repaired_value=pct,
                            repaired_unit="PERCENT",
                            repaired_text=(
                                f"Verified YoY percentage change: {pct * 100:.2f}% "
                                f"(recomputed deterministically as ({ref_new}-{ref_old})/{ref_old})."
                            ),
                            excel_formula=f"=({ref_new}-{ref_old})/{ref_old}",
                            cited_cells=[c for c in (c_new, c_old) if c is not None],
                            reason="CHAINED_PCT_CHANGE_REPAIRED",
                        )

            if unambiguous_pair:
                if y_prev2 is not None and y_prev is not None and y_prev > y_prev2:
                    v_new, v_old, c_new, c_old = v_prev, v_prev2, c1, c0
                else:
                    v_new, v_old, c_new, c_old = v_prev2, v_prev, c0, c1
                if abs(v_old) > 1e-9:
                    pct = (v_new - v_old) / v_old
                    ref_new = c_new.excel_ref if c_new else "T1"
                    ref_old = c_old.excel_ref if c_old else "T2"
                    return RepairOutcome(
                        repaired=True,
                        abstained=False,
                        repaired_value=pct,
                        repaired_unit="PERCENT",
                        repaired_text=(
                            f"Verified percentage change: {pct * 100:.2f}% "
                            f"(recomputed from 10-K cells {ref_new} and {ref_old})."
                        ),
                        excel_formula=f"=({ref_new}-{ref_old})/{ref_old}",
                        cited_cells=[c for c in (c_new, c_old) if c is not None],
                        reason="CHAINED_PCT_CHANGE_REPAIRED",
                    )

        if is_diff and not is_pct_change and unambiguous_pair:
            if y_prev2 is not None and y_prev is not None and y_prev > y_prev2:
                diff = v_prev - v_prev2
                ref_a = c1.excel_ref if c1 else "T2"
                ref_b = c0.excel_ref if c0 else "T1"
            else:
                diff = v_prev2 - v_prev
                ref_a = c0.excel_ref if c0 else "T1"
                ref_b = c1.excel_ref if c1 else "T2"
            return RepairOutcome(
                repaired=True,
                abstained=False,
                repaired_value=diff,
                repaired_unit="USD",
                repaired_text=(
                    f"Verified period difference: {diff:,.2f} "
                    f"(recomputed deterministically as {ref_a} - {ref_b})."
                ),
                excel_formula=f"={ref_a}-{ref_b}",
                cited_cells=[c for c in (c0, c1) if c is not None],
                reason="CHAINED_DIFF_REPAIRED",
            )

        if is_sum and unambiguous_pair:
            tot = v_prev2 + v_prev
            ref_a = c0.excel_ref if c0 else "T1"
            ref_b = c1.excel_ref if c1 else "T2"
            return RepairOutcome(
                repaired=True,
                abstained=False,
                repaired_value=tot,
                repaired_unit="USD",
                repaired_text=f"Verified combined total: {tot:,.2f} (recomputed as {ref_a} + {ref_b}).",
                excel_formula=f"={ref_a}+{ref_b}",
                cited_cells=[c for c in (c0, c1) if c is not None],
                reason="CHAINED_SUM_REPAIRED",
            )

        if is_avg and unambiguous_pair:
            avg = 0.5 * (v_prev2 + v_prev)
            ref_a = c0.excel_ref if c0 else "T1"
            ref_b = c1.excel_ref if c1 else "T2"
            return RepairOutcome(
                repaired=True,
                abstained=False,
                repaired_value=avg,
                repaired_unit="USD",
                repaired_text=f"Verified two-period average: {avg:,.2f} (recomputed as AVERAGE({ref_a},{ref_b})).",
                excel_formula=f"=AVERAGE({ref_a},{ref_b})",
                cited_cells=[c for c in (c0, c1) if c is not None],
                reason="CHAINED_AVG_REPAIRED",
            )

        if is_ratio and unambiguous_pair and abs(v_prev) > 1e-9:
            ratio = v_prev2 / v_prev
            ref_a = c0.excel_ref if c0 else "T1"
            ref_b = c1.excel_ref if c1 else "T2"
            return RepairOutcome(
                repaired=True,
                abstained=False,
                repaired_value=ratio,
                repaired_unit="PERCENT",
                repaired_text=f"Verified ratio: {ratio * 100:.2f}% (recomputed as {ref_a}/{ref_b}).",
                excel_formula=f"={ref_a}/{ref_b}",
                cited_cells=[c for c in (c0, c1) if c is not None],
                reason="CHAINED_RATIO_REPAIRED",
            )

    # --- Step 5: High-confidence direct 10-K table-cell lookup localization ---
    # Do NOT guess a random table cell when the draft contains off-table speculation cues
    resp_low = draft_response.lower()
    is_speculative = any(
        k in resp_low for k in ("non-gaap adjusted guidance", "projected run-rate", "consensus estimate")
    )
    if not is_speculative:
        cell, conf = _localize_table_cell(question, prior_questions, ftable, prior_rows)
        if cell is not None and conf >= 0.86:
            prov = CellProvenance(
                excel_ref=cell.excel_ref,
                row_label=cell.row_label,
                col_header=cell.col_header,
                fiscal_year=cell.fiscal_year,
                value=cell.value,
                unit=cell.unit,
            )
            fy_str = f"FY{cell.fiscal_year}" if cell.fiscal_year else cell.col_header
            val_fmt = f"{cell.value * 100:.2f}%" if cell.unit == "PERCENT" else f"{cell.value:,.2f}"
            return RepairOutcome(
                repaired=True,
                abstained=False,
                repaired_value=cell.value,
                repaired_unit=cell.unit,
                repaired_text=(
                    f"Verified 10-K figure for {cell.row_label} ({fy_str}): {val_fmt} "
                    f"[Cell {cell.excel_ref}]."
                ),
                excel_formula=f"={cell.excel_ref}",
                cited_cells=[prov],
                reason="TABLE_CELL_REPAIRED",
            )

    # --- Case C: Cannot unambiguously ground in 10-K table -> Abstain safely ---
    return RepairOutcome(
        repaired=False,
        abstained=True,
        repaired_value=None,
        repaired_unit="UNKNOWN",
        repaired_text=(
            "ABSTAIN_WITH_EVIDENCE: Unable to unambiguously ground requested metric "
            "in the retrieved 10-K table; escalated with source table rows for analyst review."
        ),
        excel_formula="",
        cited_cells=[],
        reason="NO_UNAMBIGUOUS_TABLE_SUPPORT",
    )
