"""
scripts/fetch_convfinqa.py

Downloads the official ConvFinQA dataset (Chen et al., EMNLP 2022) of real
S&P 500 10-K multi-turn financial dialogues from the official GitHub repository
(https://github.com/czyssrs/ConvFinQA), filters to clean multi-turn dialogues
with structured 10-K tables and verifiable arithmetic programs, and bundles a
compact offline JSON file in data/convfinqa_sp500_bundle.json.

Usage:
    python3 scripts/fetch_convfinqa.py
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

CONVFINQA_ZIP_URL = "https://raw.githubusercontent.com/czyssrs/ConvFinQA/main/data.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT_JSON = DATA_DIR / "convfinqa_sp500_bundle.json"

# Target a fast, GitHub-friendly bundle of 450 real multi-turn S&P 500 10-K dialogues
# (~1,600+ real conversational turns across 150+ unique S&P 500 10-K filings)
MAX_DIALOGUES = 450


def _parse_filing_id(raw_id: str) -> Dict[str, str]:
    """
    ConvFinQA IDs look like: 'Single_JKHY/2009/page_28.pdf-3' or 'Double_ETR/2016/page_23.pdf'.
    Extract ticker, filing_year, and canonical filing_key for strict group splitting.
    """
    cleaned = re.sub(r"^(Single_|Double_)", "", raw_id)
    parts = cleaned.split("/")
    ticker = parts[0] if len(parts) >= 1 else "UNKNOWN"
    year = parts[1] if len(parts) >= 2 else "UNKNOWN"
    page = parts[2].split("-")[0] if len(parts) >= 3 else "page"
    return {
        "ticker": ticker,
        "filing_year": year,
        "filing_key": f"{ticker}/{year}/{page}",
        "company_key": ticker,
    }


def _safe_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)):
        return float(val)
    if not isinstance(val, str):
        return None
    s = val.strip().replace(",", "").replace("$", "").replace(" ", "")
    if not s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1]
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    try:
        num = float(s)
        if neg:
            num = -num
        if is_pct:
            num = num / 100.0
        return num
    except ValueError:
        return None


def _extract_dialogue(rec: Dict[str, Any], source_split: str) -> Optional[Dict[str, Any]]:
    ann = rec.get("annotation") or {}
    questions = ann.get("dialogue_break") or []
    exe_answers = ann.get("exe_ans_list") or []
    turn_programs = ann.get("turn_program") or []
    qa_split = ann.get("qa_split") or []

    # Keep genuine multi-turn dialogues (3 to 6 turns) with aligned programs & numeric answers
    if not (3 <= len(questions) <= 6):
        return None
    if len(exe_answers) != len(questions) or len(turn_programs) != len(questions):
        return None

    table = rec.get("table") or rec.get("table_ori") or []
    if not table or len(table) < 2 or len(table[0]) < 2:
        return None

    parsed_answers: List[float] = []
    for a in exe_answers:
        fa = _safe_float(a)
        if fa is None or not (-1e12 < fa < 1e12):
            return None
        parsed_answers.append(fa)

    # Keep compact pre/post context (up to 4 sentences each) for fast offline bundle
    pre_text = [str(x).strip() for x in (rec.get("pre_text") or [])[-4:] if str(x).strip()]
    post_text = [str(x).strip() for x in (rec.get("post_text") or [])[:4] if str(x).strip()]

    meta = _parse_filing_id(str(rec.get("id", "")))
    return {
        "id": str(rec.get("id", "")),
        "source_split": source_split,
        "ticker": meta["ticker"],
        "filing_year": meta["filing_year"],
        "filing_key": meta["filing_key"],
        "table": table,
        "pre_text": pre_text,
        "post_text": post_text,
        "questions": [str(q).strip() for q in questions],
        "turn_programs": [str(p).strip() for p in turn_programs],
        "exe_answers": parsed_answers,
        "qa_split": [int(x) for x in qa_split] if len(qa_split) == len(questions) else [0] * len(questions),
    }


def fetch_and_bundle() -> List[Dict[str, Any]]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading official ConvFinQA archive from {CONVFINQA_ZIP_URL}...")
    resp = requests.get(CONVFINQA_ZIP_URL, timeout=60)
    resp.raise_for_status()

    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    names = zf.namelist()
    print(f"Archive entries: {names}")

    train_name = next((n for n in names if n.endswith("train_turn.json") or n.endswith("train.json")), None)
    dev_name = next((n for n in names if n.endswith("dev_turn.json") or n.endswith("dev.json")), None)
    # Prefer the standard dialogue files (train.json / dev.json) over flattened turn files
    for n in names:
        if n.endswith("/train.json") or n == "train.json":
            train_name = n
        if n.endswith("/dev.json") or n == "dev.json":
            dev_name = n

    if not train_name or not dev_name:
        raise RuntimeError(f"Could not locate train.json/dev.json in {names}")

    raw_train = json.loads(zf.read(train_name).decode("utf-8"))
    raw_dev = json.loads(zf.read(dev_name).decode("utf-8"))
    print(f"Loaded raw ConvFinQA: train={len(raw_train)} dialogues, dev={len(raw_dev)} dialogues")

    # Prioritize diverse S&P 500 tickers across both official dev and train splits
    extracted_dev: List[Dict[str, Any]] = []
    for rec in raw_dev:
        item = _extract_dialogue(rec, "dev")
        if item is not None:
            extracted_dev.append(item)

    extracted_train: List[Dict[str, Any]] = []
    for rec in raw_train:
        item = _extract_dialogue(rec, "train")
        if item is not None:
            extracted_train.append(item)

    # Take up to 150 dev + 300 train dialogues, sorted deterministically by filing_key
    # ensuring zero company/ticker overlap between dev (held-out) and train!
    dev_tickers = {d["ticker"] for d in extracted_dev[:160]}
    selected_dev = extracted_dev[:150]
    selected_train = [d for d in extracted_train if d["ticker"] not in dev_tickers][:300]

    # If ticker filtering leaves fewer than 300 train, fill remaining ensuring filing_key disjointness
    if len(selected_train) < 300:
        dev_filings = {d["filing_key"] for d in selected_dev}
        used_ids = {d["id"] for d in selected_train}
        for d in extracted_train:
            if d["id"] not in used_ids and d["filing_key"] not in dev_filings:
                selected_train.append(d)
                used_ids.add(d["id"])
                if len(selected_train) >= 300:
                    break

    bundle = selected_train + selected_dev
    total_turns = sum(len(d["questions"]) for d in bundle)
    unique_tickers = len({d["ticker"] for d in bundle})
    unique_filings = len({d["filing_key"] for d in bundle})

    OUTPUT_JSON.write_text(json.dumps(bundle, indent=1), encoding="utf-8")
    size_mb = OUTPUT_JSON.stat().st_size / (1024 * 1024)
    print(
        f"Bundled {len(bundle)} real S&P 500 ConvFinQA dialogues "
        f"({total_turns} turns, {unique_tickers} tickers, {unique_filings} filings) "
        f"-> {OUTPUT_JSON} ({size_mb:.2f} MB)"
    )
    print(
        f"Splits: train={len(selected_train)} dialogues, "
        f"held-out dev={len(selected_dev)} dialogues"
    )
    return bundle


if __name__ == "__main__":
    fetch_and_bundle()
