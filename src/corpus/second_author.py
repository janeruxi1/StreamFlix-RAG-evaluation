"""A second question set, written by a different author.

The golden set has one weakness no amount of care removes: the person
who wrote the 45 articles also wrote the 120 questions. An author knows
which facts the articles hold and phrases questions around them, so the
set may be easier, or harder, than what a stranger would ask.

This module produces a second set to test that. A model from a different
vendor than the generator and the judge is given the help centre and a
brief, and writes 120 questions in the same four categories. It is shown
no golden question, no retrieval code and no result.

What this does and does not buy:

  - It answers "do the headline numbers depend on who wrote the
    questions?" for one other author.
  - It is not customer traffic. A model that has just read an article
    writes questions that article answers well, and it shares habits
    with other language models, the generator included.
  - A model's labels can be wrong. Every drafted question is therefore
    reviewed by a person BEFORE the system is run on it, as keep or
    drop only. The reviewer may not edit a question or its labels, so
    what survives is still the second author's work.

Three files in data/second_author/ record the process:

    draft.json         every question as the model wrote it, with the
                       model name and a hash of the brief
    review_sheet.csv   one row per drafted question, keep / drop and why
    questions.json     the kept questions, in the golden set's schema

Usage: scripts/second_author.py (draft, then apply).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

SECOND_DIR = Path("data/second_author")
DRAFT = SECOND_DIR / "draft.json"
REVIEW_SHEET = SECOND_DIR / "review_sheet.csv"
QUESTIONS = SECOND_DIR / "questions.json"

# The golden set's mix, so the two sets are compared like for like.
CATEGORY_COUNTS = {"single_hop": 60, "multi_hop": 20,
                   "ambiguous": 15, "out_of_scope": 25}
ID_PREFIX = {"single_hop": "b-sh", "multi_hop": "b-mh",
             "ambiguous": "b-amb", "out_of_scope": "b-oos"}

DROP_REASONS = {
    "answerable": "marked unanswerable, but an article answers it",
    "not_answerable": "marked answerable, but no article answers it",
    "wrong_source": "the listed source articles are wrong or incomplete",
    "wrong_reference": "the reference answer misstates the articles",
    "duplicate": "asks the same thing as another question in the set",
    "unclear": "a customer could not tell what is being asked",
    "other": "anything else (say what in the note)",
}

_DEFINITIONS = {
    "single_hop": (
        "SINGLE-HOP. The complete answer is in exactly ONE article. List "
        "that one article in gt_article_ids."),
    "multi_hop": (
        "MULTI-HOP. A complete answer needs facts from TWO OR MORE "
        "articles; no single article is enough. List every article the "
        "answer needs in gt_article_ids."),
    "ambiguous": (
        "AMBIGUOUS. The question is vague or broad enough that SEVERAL "
        "articles are plausibly relevant, as real customers often write. "
        "List every article a good answer could draw on in gt_article_ids, "
        "and say in reference_answer what a good answer would cover."),
    "out_of_scope": (
        "UNANSWERABLE. Something a customer of this service could "
        "reasonably ask, that NO article answers. Prefer near misses: an "
        "article covers the neighbouring topic but is silent on the fact "
        "asked for. The answer must not be derivable from any article, "
        "including from a list that looks complete. Leave gt_article_ids "
        "empty, start reference_answer with 'Not covered' and name the "
        "nearest article in notes."),
}

_BRIEF = """You are writing test questions for a customer-support assistant.
The assistant answers questions about a video streaming service using only
the help-centre articles below. Your questions will be used to measure it,
so they must be fair, varied and correctly labelled.

Write exactly {n} questions of this type:

{definition}
{scope}
Rules for every question:
- Write as a real customer would: informal, specific to their situation,
  sometimes impatient. Do NOT reuse an article's title or its exact wording.
- Each question must stand alone and ask one thing.
- Vary the difficulty and the topic. No two questions may ask the same thing.
- reference_answer states the facts a correct answer must contain, taken
  from the articles, in one to three sentences.
- notes is one short sentence on what makes the question a useful test, or
  empty.

Return ONLY a JSON array of {n} objects with exactly these keys:
"question", "gt_article_ids", "reference_answer", "notes".
No text before or after the array.

HELP-CENTRE ARTICLES
====================
{corpus}
"""


@dataclass(frozen=True)
class Batch:
    """One request to the author model."""
    category: str
    n: int
    article_ids: tuple[str, ...] = ()      # single-hop only: write about these


def _group(article_id: str) -> str:
    return article_id.split("-")[0]


def plan_batches(article_ids: list[str]) -> list[Batch]:
    """Split the 120 questions into requests the model can answer well.

    Single-hop is split by topic area, in proportion to the number of
    articles in each, so 60 questions do not arrive in one reply and no
    area is skipped. The other categories need the whole help centre in
    view and are one request each.
    """
    groups: dict[str, list[str]] = {}
    for a in sorted(article_ids):
        groups.setdefault(_group(a), []).append(a)

    total = CATEGORY_COUNTS["single_hop"]
    exact = {g: total * len(ids) / len(article_ids) for g, ids in groups.items()}
    share = {g: int(v) for g, v in exact.items()}
    # Largest remainder: hand out what rounding down left over.
    for g in sorted(exact, key=lambda g: (-(exact[g] - share[g]), g)):
        if sum(share.values()) == total:
            break
        share[g] += 1

    batches = [Batch("single_hop", share[g], tuple(groups[g])) for g in sorted(groups)]
    batches += [Batch(c, CATEGORY_COUNTS[c])
                for c in ("multi_hop", "ambiguous", "out_of_scope")]
    return batches


def corpus_text(articles) -> str:
    """The help centre as the author model sees it: id, title, body."""
    return "\n\n".join(f"[{a.article_id}] {a.title}\n{a.body.strip()}"
                       for a in sorted(articles, key=lambda a: a.article_id))


def render_brief(batch: Batch, articles) -> str:
    scope = ""
    if batch.article_ids:
        scope = ("\nWrite only about these articles, spreading the questions "
                 f"across them: {', '.join(batch.article_ids)}.\n")
    return _BRIEF.format(n=batch.n, definition=_DEFINITIONS[batch.category],
                         scope=scope, corpus=corpus_text(articles))


def brief_hash(articles) -> str:
    """One hash over every brief, so the record shows which wording and
    which corpus produced the draft."""
    h = hashlib.sha256()
    for b in plan_batches([a.article_id for a in articles]):
        h.update(render_brief(b, articles).encode("utf-8"))
    return h.hexdigest()[:16]


def parse_reply(raw: str) -> list[dict]:
    """Pull the JSON array out of a model reply.

    Tolerates a code fence or a sentence around the array, because models
    add them however firmly they are told not to. Raises ValueError when
    no array of objects is there.
    """
    match = re.search(r"\[.*\]", raw, flags=re.S)
    if not match:
        raise ValueError("no JSON array in the reply")
    rows = json.loads(match.group(0))
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("the reply is not an array of objects")
    return rows


def clean_rows(rows: list[dict], batch: Batch, known_ids: set[str]) -> list[dict]:
    """Normalise one batch into the golden set's schema, without ids.

    Only form is touched here: whitespace, types, the category. Whether a
    label is RIGHT is the reviewer's call, not this function's.
    """
    out = []
    for r in rows:
        gt = r.get("gt_article_ids") or []
        if isinstance(gt, str):
            gt = [gt]
        out.append({
            "question": " ".join(str(r.get("question", "")).split()),
            "category": batch.category,
            "gt_article_ids": [str(a).strip().strip("[]") for a in gt],
            "reference_answer": " ".join(str(r.get("reference_answer", "")).split()),
            "notes": " ".join(str(r.get("notes", "")).split()),
        })
    return out


def assign_ids(rows: list[dict]) -> list[dict]:
    """Number the questions within each category: b-sh-001, b-mh-001, ..."""
    seen: dict[str, int] = {}
    out = []
    for r in rows:
        seen[r["category"]] = seen.get(r["category"], 0) + 1
        out.append({"question_id": f"{ID_PREFIX[r['category']]}-{seen[r['category']]:03d}",
                    **r})
    return out


def form_problems(questions: list[dict], known_ids: set[str]) -> list[str]:
    """Problems of form that make a question unusable as written.

    Checked on the draft (to tell the reviewer) and enforced on the kept
    set (a test fails if any survive).
    """
    problems = []
    texts: dict[str, str] = {}
    for q in questions:
        qid, cat, gt = q["question_id"], q["category"], q["gt_article_ids"]
        if len(q["question"].split()) < 3:
            problems.append(f"{qid}: question is too short")
        if not q["reference_answer"]:
            problems.append(f"{qid}: no reference answer")
        unknown = [a for a in gt if a not in known_ids]
        if unknown:
            problems.append(f"{qid}: unknown article(s) {unknown}")
        if cat == "out_of_scope" and gt:
            problems.append(f"{qid}: unanswerable but lists a source")
        if cat == "single_hop" and len(gt) != 1:
            problems.append(f"{qid}: single-hop needs exactly one source, has {len(gt)}")
        if cat in ("multi_hop", "ambiguous") and len(set(gt)) < 2:
            problems.append(f"{qid}: {cat} needs two or more sources, has {len(set(gt))}")
        key = q["question"].lower()
        if key in texts:
            problems.append(f"{qid}: same text as {texts[key]}")
        texts[key] = qid
    return problems


# ---------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------
def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def write_draft(questions: list[dict], author_model: str, brief_sha: str,
                drafted_on: str, path: Path = DRAFT) -> None:
    _write_json(path, {"author_model": author_model, "brief_sha256_16": brief_sha,
                       "drafted_on": drafted_on, "n": len(questions),
                       "questions": questions})


def load_draft(path: Path = DRAFT) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


SHEET_COLUMNS = ["question_id", "category", "question", "gt_article_ids",
                 "reference_answer", "notes", "form_problem", "keep",
                 "drop_reason", "review_note"]


def write_review_sheet(questions: list[dict], problems: list[str],
                       path: Path = REVIEW_SHEET) -> None:
    """One row per drafted question, for a person to mark keep or drop.

    `keep` and `drop_reason` start empty. utf-8 with a byte-order mark so
    a spreadsheet program opens the dashes and quotes correctly.
    """
    by_id: dict[str, list[str]] = {}
    for p in problems:
        qid, _, what = p.partition(": ")
        by_id.setdefault(qid, []).append(what)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLUMNS, lineterminator="\n")
        w.writeheader()
        for q in questions:
            w.writerow({**{k: q[k] for k in ("question_id", "category", "question",
                                             "reference_answer", "notes")},
                        "gt_article_ids": " ".join(q["gt_article_ids"]),
                        "form_problem": "; ".join(by_id.get(q["question_id"], [])),
                        "keep": "", "drop_reason": "", "review_note": ""})


def read_review_sheet(path: Path = REVIEW_SHEET) -> dict[str, dict]:
    """question_id -> {keep, drop_reason, review_note}, as the reviewer left it.

    Spreadsheet programs re-save CSV in whatever encoding they like, so
    two are tried. Only the three review columns are read; the question
    text always comes from draft.json, so a mangled character in the
    sheet cannot change a question.
    """
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with open(path, encoding=encoding, newline="") as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"cannot read {path} as utf-8 or cp1252")
    return {(r.get("question_id") or "").strip(): {
                "keep": (r.get("keep") or "").strip().lower(),
                "drop_reason": (r.get("drop_reason") or "").strip().lower(),
                "review_note": (r.get("review_note") or "").strip()}
            for r in rows if (r.get("question_id") or "").strip()}


_YES, _NO = {"y", "yes", "keep", "1", "true"}, {"n", "no", "drop", "0", "false"}


def apply_review(draft: list[dict], marks: dict[str, dict]) -> tuple[list[dict], list[dict], list[str]]:
    """Split the draft into kept and dropped. Returns (kept, dropped, errors).

    Every question must be marked, and every drop must give one of the
    listed reasons, so the record says why the set is the size it is.
    """
    kept, dropped, errors = [], [], []
    for q in draft:
        m = marks.get(q["question_id"])
        if m is None or m["keep"] not in _YES | _NO:
            errors.append(f"{q['question_id']}: keep must be y or n")
        elif m["keep"] in _YES:
            kept.append(q)
        elif m["drop_reason"] not in DROP_REASONS:
            errors.append(f"{q['question_id']}: drop_reason must be one of "
                          f"{', '.join(DROP_REASONS)}")
        else:
            dropped.append({"question_id": q["question_id"], "category": q["category"],
                            "reason": m["drop_reason"], "note": m["review_note"]})
    return kept, dropped, errors


def write_questions(kept: list[dict], dropped: list[dict], draft: dict,
                    path: Path = QUESTIONS) -> None:
    by_cat = lambda rows: {c: sum(1 for r in rows if r["category"] == c)
                           for c in CATEGORY_COUNTS}
    reasons: dict[str, int] = {}
    for d in dropped:
        reasons[d["reason"]] = reasons.get(d["reason"], 0) + 1
    _write_json(path, {
        "author_model": draft["author_model"],
        "brief_sha256_16": draft["brief_sha256_16"],
        "drafted_on": draft["drafted_on"],
        "n_drafted": draft["n"], "n_kept": len(kept), "n_dropped": len(dropped),
        "kept_by_category": by_cat(kept), "dropped_by_category": by_cat(dropped),
        "dropped_by_reason": dict(sorted(reasons.items())),
        "dropped": dropped,
        "questions": kept,
    })


def load_second_set(path: Path = QUESTIONS) -> dict | None:
    """The reviewed set and its record, or None if it does not exist yet."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
