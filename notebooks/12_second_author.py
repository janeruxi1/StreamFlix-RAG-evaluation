"""
Phase 12 — Does It Hold on Questions Someone Else Wrote?
=========================================================

At a glance
-----------

**Question.** One person wrote both the help centre and the 120 test questions. Do the headline results survive a second set of questions written by a different author?

**Answer.** Not measured yet. The second set, the review of it and the rule below are committed first; the result is added once the run has happened.

*This notebook is published without outputs, so no credential can ever be saved into one.*

The author of an article knows which facts it holds and words questions
around them. That can make a test set easier or harder than what a
stranger would ask, and no amount of care by the same author removes it.

So a second author writes a second set. A model from a different vendor
than the generator and the judge is given the 45 articles and a brief,
and writes questions in the same four categories. It sees no golden
question, no retrieval code and no result. A person then reviews every
drafted question, keep or drop only, before the system is run on any of
them (`src/corpus/second_author.py`).

What it can and cannot show is stated in Section A, with the rule for
"holds", before anything is generated.

Sections
--------
  A. The second set, and the rule declared in advance
  B. How the two sets differ before any model runs
  C. The arms on the second set, measured
  D. Verdict
  E. Verification of the memo section
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.corpus.build import load_corpus, load_golden_set
from src.corpus.difficulty import tokenize
from src.corpus.second_author import DROP_REASONS, load_second_set
from src.evaluation.judge import get_judge
from src.evaluation.judge_validation import validate_judge
from src.evaluation.judged_arms import estimate_usd, paired_mean_difference, write_metrics
from src.evaluation.memo_check import normalise, report
from src.evaluation.rag_metrics import EvaluatedAnswer
from src.evaluation.replication import (
    difference_of_estimates,
    includes_zero,
    independent_mean_difference,
    newcombe_difference,
    recommendation_holds,
    smallest_detectable_count,
)
from src.generation.pipeline import LLMAnswerer, RAGPipeline
from src.generation.prompts import VARIANTS, format_context
from src.llm.provider import provider_ready
from src.retrieval.chunking import STRATEGIES
from src.retrieval.retrievers import BM25Retriever
from src.retrieval.vectorstore import hits_to_articles

METRICS_DIR = Path("reports/metrics")
RECORD = METRICS_DIR / "12_second_author.json"
GOLDEN_RECORD = METRICS_DIR / "05_judged_arms.json"
MEMO = Path("reports/decision_memo.md")
MEMO_HEADING = "## Does it hold on questions someone else wrote?"

DEPTH = 15
FAITHFUL = 0.7
ARMS = ("cited", "naive")
# Both thresholds are declared before any result exists. See Section A.
# The pilot design's break-even: the system pays while no more than this
# share of answers carries an unsupported claim.
UNSUPPORTED_CEILING = 0.071

articles = load_corpus()
golden = load_golden_set()
second_record = load_second_set()
r05 = json.loads(GOLDEN_RECORD.read_text(encoding="utf-8"))
g_cited, g_naive = r05["refusals"]["llm_cited"], r05["refusals"]["llm_naive"]
# What the golden set established about refusals: 25 of 25 puts the true
# rate at this or better. The second set must not fall below it.
REFUSAL_FLOOR = g_cited["out_of_scope_refusal_wilson_lower_95"]

retriever = BM25Retriever(STRATEGIES["markdown_section"](articles))
has_key, blocker = provider_ready()


# =====================================================================
# A. The second set, and the rule declared in advance
# =====================================================================
print("=" * 78)
print("A. THE SECOND SET, AND THE RULE DECLARED IN ADVANCE")
print("=" * 78)

if second_record is None:
    print("""
  NOT WRITTEN YET. The second set does not exist in this checkout.

    python scripts/second_author.py draft     # a second model writes it
    (review data/second_author/review_sheet.csv: keep or drop every row)
    python scripts/second_author.py apply     # writes questions.json

  Nothing below can run until then.
""")
    raise SystemExit(0)

second = second_record["questions"]
in_ids = [q["question_id"] for q in second if q["category"] != "out_of_scope"]
oos_ids = [q["question_id"] for q in second if q["category"] == "out_of_scope"]
references = {q["question_id"]: q["reference_answer"] for q in second}

print(f"""
  Written by   {second_record['author_model']} on {second_record['drafted_on']}
               (the generator and the judge are OpenAI models)
  Shown        the {len(articles)} articles and a brief. No golden question, no
               retrieval code, no result.
  Reviewed     every drafted question, by a person, keep or drop only,
               before the system was run on any of them.

  {'':<16}{'drafted':>9}{'kept':>7}{'dropped':>9}""")
for cat in ("single_hop", "multi_hop", "ambiguous", "out_of_scope"):
    kept_n = second_record["kept_by_category"][cat]
    drop_n = second_record["dropped_by_category"][cat]
    print(f"  {cat:<16}{kept_n + drop_n:>9}{kept_n:>7}{drop_n:>9}")
print(f"  {'all':<16}{second_record['n_drafted']:>9}{second_record['n_kept']:>7}"
      f"{second_record['n_dropped']:>9}")
if second_record["dropped_by_reason"]:
    print("\n  Why questions were dropped:")
    for reason, n in second_record["dropped_by_reason"].items():
        print(f"    {n:>3}  {DROP_REASONS[reason]}")

detect = smallest_detectable_count(g_cited["out_of_scope_refused"],
                                   g_cited["out_of_scope_n"], len(oos_ids)) if oos_ids else None
print(f"""
  WHAT IS COMPARED. The same system as Phase 5 (BM25 over sections at
  depth {DEPTH}, the `cited` and `naive` prompts, the same generator and
  judge), on the second set instead of the golden set.

  THE RULE, IN TWO PARTS.

  1. Each headline number is CONSISTENT if the 95% interval for the
     difference between the two sets includes zero. The sets hold
     different questions, so the samples are independent.

  2. The recommendation, "pilot `cited`, never ship `naive`", HOLDS on
     the second set alone if all three are true:

       a. `cited` declines at least {REFUSAL_FLOOR:.1%} of the unanswerable
          questions (the lower bound the golden set established)
       b. `cited` declines more of them than `naive`, exact McNemar
          p < 0.05
       c. no more than {UNSUPPORTED_CEILING:.1%} of `cited`'s answers to answerable
          questions carry an unsupported claim (the pilot design's
          break-even)

  WHAT THIS CANNOT SHOW. With {len(oos_ids)} unanswerable questions against the
  golden set's {g_cited['out_of_scope_n']}, part 1 would flag `cited` only at {detect if detect is not None else 'no count'} of {len(oos_ids)}
  declined or fewer. Smaller drops pass as consistent. And a second
  model is a second author, not a customer: it had just read the
  articles, and it shares habits with the model being tested.
""")


# =====================================================================
# B. How the two sets differ before any model runs
# =====================================================================
print("=" * 78)
print("B. HOW THE TWO SETS DIFFER BEFORE ANY MODEL RUNS  (live)")
print("=" * 78)

article_tokens = {a.article_id: set(tokenize(f"{a.title} {a.body}")) for a in articles}


def _overlap(q: dict) -> float | None:
    """Share of the question's content words found in its source articles.

    High overlap means the question reuses the article's vocabulary,
    which makes keyword retrieval easy. It is the first thing to check
    in a set written by someone who had the article open.
    """
    words = set(tokenize(q["question"]))
    source = set().union(*(article_tokens[a] for a in q["gt_article_ids"])) \
        if q["gt_article_ids"] else set()
    return len(words & source) / len(words) if words and source else None


def _recall(q: dict) -> float | None:
    if not q["gt_article_ids"]:
        return None
    got = set(hits_to_articles(retriever.search(q["question"], top_k=DEPTH)))
    return len(set(q["gt_article_ids"]) & got) / len(set(q["gt_article_ids"]))


def _present(values) -> list[float]:
    return [v for v in values if v is not None]


profile = {}
for name, questions in (("golden", golden), ("second", second)):
    profile[name] = {
        "words": [float(len(q["question"].split())) for q in questions],
        "overlap": _present(_overlap(q) for q in questions),
        "recall": _present(_recall(q) for q in questions),
    }


def _between(key: str) -> dict:
    d, lo, hi = independent_mean_difference(profile["second"][key], profile["golden"][key])
    return {"golden": round(float(np.mean(profile["golden"][key])), 6),
            "second": round(float(np.mean(profile["second"][key])), 6),
            "difference": d, "ci_low": lo, "ci_high": hi,
            "consistent": includes_zero(lo, hi)}


before = {"question_words": _between("words"),
          "word_overlap_with_source": _between("overlap"),
          "context_recall": _between("recall")}


def _ci(d: dict) -> str:
    return f"{d['difference']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]"


print(f"""
  {'':<36}{'golden':>9}{'second':>9}   second minus golden
  {'words per question':<36}{before['question_words']['golden']:>9.1f}{before['question_words']['second']:>9.1f}   {_ci(before['question_words'])}
  {'question words found in the source':<36}{before['word_overlap_with_source']['golden']:>9.3f}{before['word_overlap_with_source']['second']:>9.3f}   {_ci(before['word_overlap_with_source'])}
  {'context recall at depth ' + str(DEPTH):<36}{before['context_recall']['golden']:>9.3f}{before['context_recall']['second']:>9.3f}   {_ci(before['context_recall'])}

  The middle row is the check on the second author's habits. If its
  questions reuse the articles' words far more than the golden set's do,
  keyword retrieval has an easier job on them and a higher recall says
  less about the retriever than about the questions.
""")


# =====================================================================
# C. The arms on the second set, measured
# =====================================================================
print("=" * 78)
print("C. THE ARMS ON THE SECOND SET, MEASURED")
print("=" * 78)

measured = False
record = None

if not has_key:
    print(f"""
  NOT MEASURED IN THIS RUN — {blocker}
  The measured result, if the credentialed run has happened, is read
  from {RECORD} below.
""")
else:
    from src.llm.provider import get_provider
    provider = get_provider()
    judge = get_judge(provider, model=os.getenv("JUDGE_MODEL", "gpt-4o"))
    validation = validate_judge(judge)
    n_judge = len(ARMS) * 2 * len(second)
    print(f"""
  Calls if nothing is cached: {len(ARMS) * len(second)} generations (a few cents) and up to
  {n_judge} judge calls (~${estimate_usd(n_judge):.2f}).

  Judge {judge!r}: {validation.overall_accuracy:.0%} on the validation suite.
""")
    if not validation.is_trustworthy:
        print(""">>> NOT RUN — the judge failed its validation gate, so nothing it
    scored here would be evidence.
""")
    else:
        def _judge(results):
            """Faithfulness for answers only, correctness for everything.
            A refusal makes no claims, so there is nothing to check it
            against; this is the same economy Phase 8 uses."""
            out = []
            for i, res in enumerate(results, 1):
                faith = (None if res.refusal.is_refusal else
                         judge.faithfulness(res.answer, format_context(res.hits)))
                corr = judge.correctness(res.answer, res.question,
                                         references[res.question_id])
                out.append(EvaluatedAnswer(result=res, faithfulness=faith,
                                           correctness=corr))
                if i % 40 == 0:
                    print(f"    judged {i}/{len(results)} ...", flush=True)
            return out

        evaluated = {}
        for arm in ARMS:
            print(f"  {arm}: generating over {len(second)} questions ...", flush=True)
            results = RAGPipeline(retriever, LLMAnswerer(provider, VARIANTS[arm]),
                                  depth=DEPTH).run(second, progress_every=40)
            print(f"  {arm}: judging ...", flush=True)
            evaluated[arm] = {e.question_id: e for e in _judge(results)}

        def _summary(by_id: dict) -> dict:
            ans_in = [by_id[q] for q in in_ids if not by_id[q].is_refusal]
            ans_oos = [by_id[q] for q in oos_ids if not by_id[q].is_refusal]
            answered = ans_in + ans_oos
            return {
                "out_of_scope_refused": len(oos_ids) - len(ans_oos),
                "out_of_scope_n": len(oos_ids),
                "out_of_scope_answers_judged_unsupported": sum(
                    1 for e in ans_oos if e.faithfulness.score < FAITHFUL),
                "in_scope_answered": len(ans_in),
                "in_scope_n": len(in_ids),
                "in_scope_answers_unfaithful": sum(
                    1 for e in ans_in if e.faithfulness.score < FAITHFUL),
                "faithfulness_answered": round(float(np.mean(
                    [e.faithfulness.score for e in answered])), 6) if answered else None,
                "correctness_in_scope": round(float(np.mean(
                    [by_id[q].correctness.score for q in in_ids])), 6),
                "refusal_verdicts_from_a_hand_label": sum(
                    1 for e in by_id.values() if e.result.refusal.reviewed),
            }

        s_cited, s_naive = _summary(evaluated["cited"]), _summary(evaluated["naive"])
        d, lo, hi = paired_mean_difference(
            [evaluated["naive"][q].correctness.score for q in in_ids],
            [evaluated["cited"][q].correctness.score for q in in_ids])
        gap = {"difference": d, "ci_low": lo, "ci_high": hi, "n": len(in_ids)}
        only_cited = sum(1 for q in oos_ids if evaluated["cited"][q].is_refusal
                         and not evaluated["naive"][q].is_refusal)
        only_naive = sum(1 for q in oos_ids if evaluated["naive"][q].is_refusal
                         and not evaluated["cited"][q].is_refusal)

        def _proportion(label: str, x_new: int, n_new: int, x_ref: int, n_ref: int) -> dict:
            diff, low, high = newcombe_difference(x_new, n_new, x_ref, n_ref)
            return {"measure": label, "golden": f"{x_ref} of {n_ref}",
                    "second": f"{x_new} of {n_new}", "difference": diff,
                    "ci_low": low, "ci_high": high, "consistent": includes_zero(low, high)}

        g_gap = r05["paired_correctness_by_scope"]["llm_naive - llm_cited (in-scope)"]
        gd, glo, ghi = difference_of_estimates(gap["difference"], gap["ci_low"], gap["ci_high"],
                                               g_gap["difference"], g_gap["ci_low"], g_gap["ci_high"])
        comparisons = [
            _proportion("cited: unanswerable declined",
                        s_cited["out_of_scope_refused"], len(oos_ids),
                        g_cited["out_of_scope_refused"], g_cited["out_of_scope_n"]),
            _proportion("naive: unanswerable declined",
                        s_naive["out_of_scope_refused"], len(oos_ids),
                        g_naive["out_of_scope_refused"], g_naive["out_of_scope_n"]),
            _proportion("cited: answerable answered",
                        s_cited["in_scope_answered"], len(in_ids),
                        g_cited["in_scope_answered"],
                        g_cited["in_scope_answered"] + g_cited["in_scope_refused"]),
            _proportion("cited: answers with unsupported claim",
                        s_cited["in_scope_answers_unfaithful"], s_cited["in_scope_answered"],
                        g_cited["in_scope_answers_unfaithful"], g_cited["in_scope_answered"]),
            {"measure": "context recall", **{k: before["context_recall"][k] for k in
             ("difference", "ci_low", "ci_high", "consistent")},
             "golden": f"{before['context_recall']['golden']:.3f}",
             "second": f"{before['context_recall']['second']:.3f}"},
            {"measure": "naive minus cited, correctness",
             "golden": f"{g_gap['difference']:+.3f}", "second": f"{gap['difference']:+.3f}",
             "difference": gd, "ci_low": glo, "ci_high": ghi,
             "consistent": includes_zero(glo, ghi)},
        ]
        decision = recommendation_holds(
            s_cited["out_of_scope_refused"], s_naive["out_of_scope_refused"], len(oos_ids),
            only_cited, only_naive,
            s_cited["in_scope_answers_unfaithful"], s_cited["in_scope_answered"],
            REFUSAL_FLOOR, UNSUPPORTED_CEILING)
        record = {
            "author_model": second_record["author_model"],
            "generation_model": os.getenv("GENERATION_MODEL", "gpt-4o-mini"),
            "judge": repr(judge),
            "n_drafted": second_record["n_drafted"],
            "n_kept": second_record["n_kept"],
            "kept_by_category": second_record["kept_by_category"],
            "dropped_by_reason": second_record["dropped_by_reason"],
            "refusal_floor": round(REFUSAL_FLOOR, 6),
            "unsupported_ceiling": UNSUPPORTED_CEILING,
            "before_any_model": before,
            "cited": s_cited, "naive": s_naive,
            "naive_minus_cited_correctness_in_scope": gap,
            "unanswerable_declined_only_by": {"cited": only_cited, "naive": only_naive},
            "comparisons": comparisons,
            "n_consistent": sum(c["consistent"] for c in comparisons),
            "smallest_detectable_cited_declines": detect,
            "decision": decision,
            # Every answer to an unanswerable question, with the verdict the
            # count used, so a person can check the refusal check itself.
            "unanswerable_answers": [
                {"question_id": q, "arm": arm,
                 "declined": evaluated[arm][q].is_refusal,
                 "partial": evaluated[arm][q].result.refusal.is_partial,
                 "answer": evaluated[arm][q].result.answer}
                for arm in ARMS for q in oos_ids],
        }
        write_metrics(RECORD, record)
        measured = True
        print(f"\n  Saved -> {RECORD}\n")

if record is None and RECORD.exists():
    record = json.loads(RECORD.read_text(encoding="utf-8"))

if record is None:
    print(f"  No record at {RECORD}. Nothing below can be reported.\n")
    raise SystemExit(0)

print(f"  {'measured in this run' if measured else 'from the committed record'}"
      f" — generator {record['generation_model']}, judge {record['judge']}\n")
print(f"  {'':<40}{'golden':>10}{'second':>10}   second minus golden")
print("  " + "-" * 86)
for c in record["comparisons"]:
    print(f"  {c['measure']:<40}{c['golden']:>10}{c['second']:>10}   {_ci(c):<26}"
          f"{'consistent' if c['consistent'] else 'DIFFERENT'}")

answered_oos = [a for a in record["unanswerable_answers"]
                if a["arm"] == "cited" and not a["declined"]]
print(f"""
  The refusal check decided each count above by pattern, and it was
  validated on the golden set's answers, not these. Every answer to an
  unanswerable question is in the record with the verdict it was given.
  `cited` answers counted as NOT declined: {len(answered_oos)}.
""")
for a in answered_oos:
    print(f"    {a['question_id']}  {a['answer'][:240]}\n")


# =====================================================================
# D. Verdict
# =====================================================================
print("=" * 78)
print("D. VERDICT")
print("=" * 78)

decision, checks = record["decision"], record["decision"]["checks"]
n_cmp = len(record["comparisons"])
print(f"""
  Part 1. {record['n_consistent']} of {n_cmp} headline numbers are consistent between the two sets.

  Part 2. The recommendation on the second set alone:

    a. `cited` declines at least {record['refusal_floor']:.1%} of unanswerable   {'yes' if checks['cited_refuses_enough'] else 'NO'}   ({decision['cited_refusal_rate']:.1%})
    b. `cited` declines more than `naive`, p < 0.05       {'yes' if checks['cited_safer_than_naive'] else 'NO'}   (p = {decision['mcnemar_p']:.4f})
    c. unsupported claims in at most {record['unsupported_ceiling']:.1%} of answers      {'yes' if checks['cited_rarely_unsupported'] else 'NO'}   ({decision['cited_unsupported_rate']:.1%})
""")
different = [c["measure"] for c in record["comparisons"] if not c["consistent"]]
if decision["holds"] and not different:
    print(""">>> THE RESULTS HOLD ON THE SECOND SET.

  Every headline number is within sampling error of the golden set's,
  and the recommendation follows from the second set alone. This removes
  one explanation for the results, that they depend on one author's
  questions. It does not make either set customer traffic.
""")
elif decision["holds"]:
    print(f""">>> THE RECOMMENDATION HOLDS; SOME NUMBERS MOVED.

  The recommendation follows from the second set alone, but these differ
  between the sets beyond sampling error: {'; '.join(different)}.
  Those golden-set numbers describe that set, not the system in general.
""")
else:
    failed = [name.replace("_", " ") for name, ok in checks.items() if not ok]
    print(f""">>> THE RECOMMENDATION DOES NOT HOLD ON THE SECOND SET.

  Failed: {'; '.join(failed)}.
  The golden-set result depended on who wrote the questions, and the
  memo's recommendation is weakened accordingly.
""")


# =====================================================================
# E. Verification of the memo section
# =====================================================================
print("=" * 78)
print("E. VERIFICATION — THE MEMO SAYS WHAT WAS MEASURED")
print("=" * 78)

if not MEMO.exists() or normalise(MEMO_HEADING) not in normalise(
        MEMO.read_text(encoding="utf-8")):
    print(f"""
  The memo has no "{MEMO_HEADING}" section yet, so there
  is nothing to check. Once it does, every figure below must appear in it.
""")
    raise SystemExit(0)

by_measure = {c["measure"]: c for c in record["comparisons"]}
claims = [
    ("kept of drafted", f"{record['n_kept']} of {record['n_drafted']}"),
    ("cited declined", by_measure["cited: unanswerable declined"]["second"]),
    ("naive declined", by_measure["naive: unanswerable declined"]["second"]),
    ("cited answered", by_measure["cited: answerable answered"]["second"]),
    ("cited unsupported", by_measure["cited: answers with unsupported claim"]["second"]),
    ("context recall", by_measure["context recall"]["second"]),
    ("correctness gap", _ci(record["naive_minus_cited_correctness_in_scope"])),
    ("consistent", f"{record['n_consistent']} of {n_cmp}"),
]
print(f"\n    {'claim':<34}{'the memo must contain':<46}found")
print("    " + "-" * 86)
failed_n = report(MEMO, claims)
print()
if failed_n:
    print(f"  FAILED — {failed_n} figure(s) in the memo's second-author section do not match\n"
          f"  {RECORD}.\n")
    raise SystemExit(1)
print(f"  All {len(claims)} figures in the memo's second-author section match the record.\n")
