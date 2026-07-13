"""Failure taxonomy, ported from cuad-rag-eval's eval/taxonomy.py.

Every (task) lands in exactly one bucket:
  present -> SUCCESS | WRONG_RETRIEVAL | WRONG_EXTRACTION | FALSE_ABSTENTION
  absent  -> TRUE_NEGATIVE | HALLUCINATION

SUCCESS and TRUE_NEGATIVE are represented as ``category=None`` (success=True in the
report); ``gold_present`` distinguishes them. Branch order matches the original
``classify`` exactly. See PORTING_NOTES.md for the name mapping.
"""

from enum import Enum


class FailureCategory(str, Enum):
    WRONG_RETRIEVAL = "wrong_retrieval"  # relevant source never retrieved (was WRONG_RETRIEVED)
    WRONG_EXTRACTION = "wrong_extraction"  # right retrieval, wrong extraction
    HALLUCINATION = "hallucination"  # asserted content on absent task (was HALLUCINATED)
    FALSE_ABSTENTION = "false_abstention"  # said absent when present (was MISSED_BUT_PRESENT)


def classify(
    gold_present: bool,
    agent_found: bool,
    retrieval_hit: bool,
    citation_hit: bool,
    match_type: str,
    citation_iou: float,
) -> tuple[FailureCategory | None, str]:
    """Return (failure_category, sub_note). category is None for SUCCESS / TRUE_NEGATIVE.

    sub_note gives a one-line detail used in the report's breakdown table.
    """
    # --- Absent tasks ---
    if not gold_present:
        if not agent_found:
            return None, "correctly abstained"
        return FailureCategory.HALLUCINATION, "claimed present"

    # --- Present tasks ---
    if citation_hit:
        return None, f"IoU>=threshold ({match_type})"

    if not agent_found:
        if not retrieval_hit:
            return FailureCategory.FALSE_ABSTENTION, "retrieval also missed"
        return FailureCategory.FALSE_ABSTENTION, "right source retrieved; agent abstained"

    # Agent gave an answer, but citation failed
    if not retrieval_hit:
        if match_type == "exact":
            return FailureCategory.WRONG_RETRIEVAL, "cited real text from wrong location (IoU=0)"
        return FailureCategory.WRONG_RETRIEVAL, "relevant source not retrieved; no usable citation"

    # Retrieval hit but citation didn't pass
    if match_type == "n/a":
        return FailureCategory.WRONG_EXTRACTION, "right source retrieved; no verbatim citation provided"
    return (
        FailureCategory.WRONG_EXTRACTION,
        f"right source retrieved; citation sub-threshold IoU ({citation_iou:.3f})",
    )