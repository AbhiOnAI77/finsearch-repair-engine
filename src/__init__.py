"""FinSearch Repair Engine — Self-Correcting Multi-Turn Financial AI Search."""

from .formula_compiler import (
    CellProvenance,
    CompiledProgram,
    FinancialTable,
    RepairOutcome,
    TableCell,
    compile_and_execute_program,
    parse_financial_table,
    repair_turn_deterministically,
)
from .benchmark_builder import (
    ConvFinQADialogue,
    ErrorType,
    SessionRunSummary,
    TurnRecord,
    build_turn_benchmark,
    load_bundled_convfinqa,
)
from .features import (
    ALL_FEATURE_NAMES,
    SINGLE_TURN_FEATURE_NAMES,
    extract_turn_features,
    featurize_records,
)
from .detector_router import (
    ConformalRouter,
    RoutingDecision,
    benchmark_latency_ms,
    bootstrap_ci,
    compute_ece,
    evaluate_detectors,
    run_session_cascade_benchmark,
)

__all__ = [
    "CellProvenance",
    "CompiledProgram",
    "FinancialTable",
    "RepairOutcome",
    "TableCell",
    "compile_and_execute_program",
    "parse_financial_table",
    "repair_turn_deterministically",
    "ConvFinQADialogue",
    "ErrorType",
    "SessionRunSummary",
    "TurnRecord",
    "build_turn_benchmark",
    "load_bundled_convfinqa",
    "ALL_FEATURE_NAMES",
    "SINGLE_TURN_FEATURE_NAMES",
    "extract_turn_features",
    "featurize_records",
    "ConformalRouter",
    "RoutingDecision",
    "benchmark_latency_ms",
    "bootstrap_ci",
    "compute_ece",
    "evaluate_detectors",
    "run_session_cascade_benchmark",
]
