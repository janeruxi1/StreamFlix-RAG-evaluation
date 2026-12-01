"""The second-author set is evidence only if its process is what the
write-up says: a fixed brief that shows the author no golden question,
a review that can keep or drop but not edit, and a kept set whose form
is sound. These tests pin the process; whether each label is right is
the reviewer's job."""
import json

import pytest

from src.corpus import second_author as sa
from src.corpus.build import load_corpus, load_golden_set

ARTICLES = load_corpus()
KNOWN = {a.article_id for a in ARTICLES}


def _q(qid, category, gt, question="How do I change the card I pay with?"):
    return {"question_id": qid, "question": question, "category": category,
            "gt_article_ids": gt, "reference_answer": "Go to Billing.", "notes": ""}


def test_batches_mirror_the_golden_mix_and_cover_every_article():
    batches = sa.plan_batches(sorted(KNOWN))
    per_category = {}
    for b in batches:
        per_category[b.category] = per_category.get(b.category, 0) + b.n
    assert per_category == sa.CATEGORY_COUNTS
    golden_mix = {}
    for q in load_golden_set():
        golden_mix[q["category"]] = golden_mix.get(q["category"], 0) + 1
    assert per_category == golden_mix
    single = [b for b in batches if b.category == "single_hop"]
    assert {a for b in single for a in b.article_ids} == KNOWN
    assert all(b.n >= 1 for b in single)


def test_the_brief_shows_the_articles_and_no_golden_question():
    golden = [q["question"] for q in load_golden_set()]
    for b in sa.plan_batches(sorted(KNOWN)):
        brief = sa.render_brief(b, ARTICLES)
        assert all(f"[{a}]" in brief for a in KNOWN)
        assert not [g for g in golden if g in brief]
        assert f"exactly {b.n} questions" in brief


def test_brief_hash_is_stable_and_changes_with_the_corpus():
    assert sa.brief_hash(ARTICLES) == sa.brief_hash(ARTICLES)
    assert sa.brief_hash(ARTICLES) != sa.brief_hash(ARTICLES[:-1])


def test_parse_reply_tolerates_a_code_fence_and_rejects_prose():
    rows = sa.parse_reply('Here you go:\n```json\n[{"question": "a b c"}]\n```')
    assert rows == [{"question": "a b c"}]
    with pytest.raises(ValueError):
        sa.parse_reply("I cannot do that.")


def test_clean_rows_and_ids():
    batch = sa.Batch("single_hop", 2, ("bill-001",))
    rows = sa.clean_rows([{"question": "  When am I\n charged? ", "gt_article_ids": "[bill-001]",
                           "reference_answer": "Monthly.", "notes": None},
                          {"question": "Can I pay yearly?", "gt_article_ids": ["bill-001"],
                           "reference_answer": "No."}], batch, KNOWN)
    assert rows[0]["question"] == "When am I charged?"
    assert rows[0]["gt_article_ids"] == ["bill-001"]
    assert rows[1]["notes"] == ""
    ids = [q["question_id"] for q in sa.assign_ids(rows + [
        {**rows[0], "category": "out_of_scope"}])]
    assert ids == ["b-sh-001", "b-sh-002", "b-oos-001"]


def test_form_problems_catches_each_kind():
    bad = [
        _q("b-sh-001", "single_hop", ["bill-001", "bill-002"]),
        _q("b-mh-001", "multi_hop", ["bill-001"], "Why was I billed twice this month?"),
        _q("b-oos-001", "out_of_scope", ["bill-001"], "Do you sell gift cards anywhere?"),
        _q("b-sh-002", "single_hop", ["nope-999"], "Where is my receipt kept?"),
        _q("b-sh-003", "single_hop", ["bill-001"], "Where is my receipt kept?"),
    ]
    problems = " | ".join(sa.form_problems(bad, KNOWN))
    for needle in ("exactly one source", "two or more sources",
                   "unanswerable but lists a source", "unknown article", "same text as"):
        assert needle in problems
    assert sa.form_problems([_q("b-sh-001", "single_hop", ["bill-001"])], KNOWN) == []


def test_review_round_trip_keeps_drops_and_refuses_unmarked_rows(tmp_path):
    draft = [_q("b-sh-001", "single_hop", ["bill-001"]),
             _q("b-sh-002", "single_hop", ["bill-002"], "When does my trial end exactly?"),
             _q("b-oos-001", "out_of_scope", [], "Is there a student discount?")]
    sheet = tmp_path / "sheet.csv"
    sa.write_review_sheet(draft, ["b-sh-002: something odd"], sheet)
    text = sheet.read_text(encoding="utf-8-sig")
    assert "something odd" in text

    # Unmarked: every row is an error and nothing is kept by default.
    kept, dropped, errors = sa.apply_review(draft, sa.read_review_sheet(sheet))
    assert not kept and not dropped and len(errors) == 3

    lines = text.strip().split("\n")
    assert all(original.endswith(",,,") for original in lines[1:])
    marked = [lines[0]] + [original[:-2] + tail for original, tail in zip(
        lines[1:], ["y,,", "n,wrong_reference,misquotes it", "n,because,"])]
    sheet.write_text("\n".join(marked) + "\n", encoding="cp1252")   # as a spreadsheet may re-save it

    kept, dropped, errors = sa.apply_review(draft, sa.read_review_sheet(sheet))
    assert [q["question_id"] for q in kept] == ["b-sh-001"]
    assert dropped == [{"question_id": "b-sh-002", "category": "single_hop",
                        "reason": "wrong_reference", "note": "misquotes it"}]
    assert len(errors) == 1 and "b-oos-001" in errors[0] and "drop_reason" in errors[0]

    out = tmp_path / "questions.json"
    sa.write_questions(kept, dropped, {"author_model": "m", "brief_sha256_16": "h",
                                       "drafted_on": "2026-01-01", "n": 3}, out)
    record = sa.load_second_set(out)
    assert (record["n_drafted"], record["n_kept"], record["n_dropped"]) == (3, 1, 1)
    assert record["dropped_by_reason"] == {"wrong_reference": 1}
    assert record["questions"] == kept            # kept exactly as drafted
    assert sa.load_second_set(tmp_path / "absent.json") is None


def test_the_committed_set_if_present_is_what_the_draft_and_review_produce():
    """Once the set exists, it must be the draft filtered by the review,
    unedited, and sound in form."""
    record = sa.load_second_set()
    if record is None:
        pytest.skip("second-author set not drafted yet")
    draft = sa.load_draft()
    by_id = {q["question_id"]: q for q in draft["questions"]}
    assert all(q == by_id[q["question_id"]] for q in record["questions"])
    assert record["n_kept"] + record["n_dropped"] == record["n_drafted"] == draft["n"]
    assert sa.form_problems(record["questions"], KNOWN) == []
    golden = {q["question"].strip().lower() for q in load_golden_set()}
    assert not golden & {q["question"].strip().lower() for q in record["questions"]}
    # A different model re-asks the questions. Anthropic billing was not available,
    # so the author (gpt-4.1) shares a vendor with the generator (gpt-4o-mini) and
    # judge (gpt-4o) — a weaker check than a different-vendor author, and disclosed as
    # a limitation in the README. What must hold is that it is a *different model*.
    assert record["author_model"] not in {"gpt-4o-mini", "gpt-4o"}
    kept, dropped, errors = sa.apply_review(draft["questions"], sa.read_review_sheet())
    assert not errors and kept == record["questions"]
    assert json.dumps(dropped, sort_keys=True) == json.dumps(record["dropped"], sort_keys=True)
