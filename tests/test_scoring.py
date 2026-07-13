"""Tests for ported scoring semantics (parity-critical behaviors)."""

import pytest

from arh.adapters.base import AgentAnswer, Citation, RetrievedSegment
from arh.harness.scoring import (
    aggregate_headline,
    locate_citation,
    max_iou_vs_truth,
    retrieval_hit,
    score_task,
    span_iou,
)
from arh.reports.schema import TaskResult
from arh.tasks.taskset import GroundTruth, Span, Task

SRC = "doc1"


def make_task(present: bool, spans: list[tuple[int, int]] = ()) -> Task:
    gt = GroundTruth(
        present=present,
        answers=["x"] if present else [],
        spans=[Span(source_id=SRC, start=s, end=e) for s, e in spans],
    )
    return Task(id="t", input="q", source_ids=[SRC], ground_truth=gt)


# --- span_iou ---

def test_span_iou_identical():
    assert span_iou((0, 10), (0, 10)) == 1.0


def test_span_iou_disjoint():
    assert span_iou((0, 5), (5, 10)) == 0.0


def test_span_iou_half_overlap():
    # (0,10) vs (5,15): intersection 5, union 15
    assert span_iou((0, 10), (5, 15)) == pytest.approx(5 / 15)


# --- locate_citation ---

def test_locate_exact():
    span, mt = locate_citation("brown fox", "the quick brown fox jumps", None, None)
    assert span == (10, 19) and mt == "exact"


def test_locate_whitespace_rescued():
    ctx = "the quick\n  brown\tfox jumps"
    span, mt = locate_citation("quick brown fox", ctx, None, None)
    assert mt == "whitespace_rescued"
    assert ctx[span[0]:span[1]].split() == ["quick", "brown", "fox"]


def test_locate_not_found():
    span, mt = locate_citation("zebra", "the quick brown fox", None, None)
    assert span is None and mt == "not_found"


def test_locate_empty_text():
    span, mt = locate_citation("", "anything", None, None)
    assert span is None and mt == "not_found"


def test_locate_tiebreak_by_hint():
    ctx = "cat dog cat"
    # two occurrences of "cat" at (0,3) and (8,11); hint overlaps the second
    span, mt = locate_citation("cat", ctx, 7, 11)
    assert span == (8, 11) and mt == "exact"


def test_locate_tiebreak_no_hint_takes_first():
    span, _ = locate_citation("cat", "cat dog cat", None, None)
    assert span == (0, 3)


# --- max_iou_vs_truth source filtering ---

def test_max_iou_ignores_other_sources():
    spans = [Span(source_id="other", start=0, end=10)]
    assert max_iou_vs_truth((0, 10), SRC, spans) == 0.0


# --- retrieval_hit ---

def test_retrieval_hit_strict_overlap():
    spans = [Span(source_id=SRC, start=10, end=20)]
    touching = AgentAnswer(found=True, retrieved=[RetrievedSegment(source_id=SRC, start=0, end=10)])
    overlapping = AgentAnswer(found=True, retrieved=[RetrievedSegment(source_id=SRC, start=0, end=11)])
    assert retrieval_hit(touching, spans) is False  # boundary touch is not overlap
    assert retrieval_hit(overlapping, spans) is True


def test_retrieval_hit_id_fallback():
    spans = [Span(source_id=SRC, start=10, end=20)]
    ans = AgentAnswer(found=True, retrieved=[RetrievedSegment(source_id=SRC)])
    assert retrieval_hit(ans, spans) is True


# --- score_task ---

SOURCES = {SRC: "aaaa TARGET CLAUSE TEXT bbbb"}
TARGET = (5, 23)  # "TARGET CLAUSE TEXT"


def test_score_present_success():
    task = make_task(True, [TARGET])
    ans = AgentAnswer(
        found=True,
        answer="yes",
        citations=[Citation(source_id=SRC, text="TARGET CLAUSE TEXT")],
        retrieved=[RetrievedSegment(source_id=SRC, start=0, end=28)],
    )
    s = score_task(task, ans, SOURCES)
    assert s.success and s.citation_hit and s.citation_iou == 1.0
    assert s.match_type == "exact" and s.retrieval_hit is True


def test_score_hit_computed_before_rounding():
    # IoU just below threshold that ROUNDS to the threshold must not be a hit.
    # pred (0,49997) vs gold (0,100000): IoU = 0.49997 -> stored round(.,4) = 0.5,
    # but hit (>= 0.5) must be decided on the unrounded value: False.
    task = make_task(True, [(0, 100000)])
    src = {"d": "x" * 100000}
    ans = AgentAnswer(found=True, citations=[Citation(source_id="d", start=0, end=49997)])
    task.ground_truth.spans[0] = Span(source_id="d", start=0, end=100000)
    s = score_task(task, ans, src, iou_threshold=0.5)
    assert s.citation_iou == 0.5  # stored rounded to 4 decimals
    assert s.citation_hit is False  # decided pre-rounding


def test_score_absent_true_negative():
    task = make_task(False)
    s = score_task(task, AgentAnswer(found=False), SOURCES)
    assert s.success and s.failure_category is None
    assert s.match_type == "n/a" and s.retrieval_hit is None


def test_score_absent_hallucination():
    task = make_task(False)
    ans = AgentAnswer(found=True, answer="made up", citations=[Citation(source_id=SRC, text="aaaa")])
    s = score_task(task, ans, SOURCES)
    assert not s.success and s.failure_category.value == "hallucination"
    assert s.match_type == "n/a"  # absent tasks never get grounding scores


def test_score_present_false_abstention():
    task = make_task(True, [TARGET])
    s = score_task(task, AgentAnswer(found=False), SOURCES)
    assert s.failure_category.value == "false_abstention"


def test_score_wrong_retrieval_vs_wrong_extraction():
    task = make_task(True, [TARGET])
    # cited real text from the wrong location, retrieval missed -> wrong_retrieval
    ans_miss = AgentAnswer(
        found=True,
        citations=[Citation(source_id=SRC, text="aaaa")],
        retrieved=[RetrievedSegment(source_id=SRC, start=24, end=28)],
    )
    assert score_task(task, ans_miss, SOURCES).failure_category.value == "wrong_retrieval"
    # retrieval hit but citation sub-threshold -> wrong_extraction
    ans_hit = AgentAnswer(
        found=True,
        citations=[Citation(source_id=SRC, text="aaaa")],
        retrieved=[RetrievedSegment(source_id=SRC, start=0, end=28)],
    )
    assert score_task(task, ans_hit, SOURCES).failure_category.value == "wrong_extraction"


# --- aggregate_headline unmeasured semantics ---

def _result(gold_present: bool, found: bool, hit: bool = False) -> TaskResult:
    return TaskResult(
        task_id="t",
        gold_present=gold_present,
        success=(gold_present and hit) or (not gold_present and not found),
        grounding_hit=hit,
        retrieval_hit=hit if gold_present else None,
        latency_ms=100.0,
        answer=AgentAnswer(found=found),
    )


def test_fp_rate_formula():
    results = [_result(False, True), _result(False, False), _result(False, False), _result(False, True)]
    metrics, unmeasured = aggregate_headline(results, 0.5)
    assert metrics.fp_on_absent_rate == 0.5
    assert "fp_on_absent_rate" not in unmeasured


def test_by_category_breakdown():
    from arh.harness.scoring import aggregate_by_category

    results = [
        _result(True, True, hit=True).model_copy(update={"category": "A", "task_id": "1"}),
        _result(True, True, hit=False).model_copy(update={"category": "A", "task_id": "2"}),
        _result(False, True).model_copy(update={"category": "A", "task_id": "3"}),
        _result(False, False).model_copy(update={"category": "B", "task_id": "4"}),
        _result(True, True, hit=True).model_copy(update={"category": None, "task_id": "5"}),
    ]
    by_cat = aggregate_by_category(results, judge_scores={"1": 1.0, "2": 0.0})
    assert set(by_cat) == {"A", "B"}  # uncategorized tasks excluded
    a = by_cat["A"]
    assert (a.n_present, a.n_absent) == (2, 1)
    assert a.grounding_rate == 0.5 and a.fp_on_absent_rate == 1.0 and a.judge_rate == 0.5
    b = by_cat["B"]
    assert b.n_present == 0 and b.grounding_rate is None  # unmeasured, not zero
    assert b.fp_on_absent_rate == 0.0 and b.judge_rate is None


def test_fp_rate_unmeasured_not_zero():
    results = [_result(True, True, hit=True)]
    metrics, unmeasured = aggregate_headline(results, 0.5)
    assert metrics.fp_on_absent_rate is None  # never 0.0 when unmeasured
    assert "fp_on_absent_rate" in unmeasured