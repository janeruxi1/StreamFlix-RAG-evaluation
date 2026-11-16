"""Draft and review the second-author question set.

    python scripts/second_author.py draft --dry-run    # plan only, spends nothing
    python scripts/second_author.py draft              # ask the author model
    python scripts/second_author.py apply              # after the review sheet is filled in

`draft` sends the help centre and a brief to a second author model and
writes data/second_author/draft.json and review_sheet.csv. By default the
author is an Anthropic model (set ANTHROPIC_API_KEY in .env), a different
vendor from the generator and the judge. With no Anthropic credit, pass
`--provider openai --model <name>`: the author is then a different model
at the same vendor, which the record and the memo must say. Either way
the author model may not be the generator or the judge.

Then a person opens review_sheet.csv, and for every row sets `keep` to
y or n and, for an n, `drop_reason` to one of the listed codes. Nothing
else in the sheet is read.

`apply` reads the sheet and writes data/second_author/questions.json.
Commit the three files BEFORE running the system on them
(notebooks/12_second_author.py), so the questions are fixed first.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from src.corpus import second_author as sa  # noqa: E402
from src.corpus.build import load_corpus  # noqa: E402

DEFAULT_MODEL = {"anthropic": "claude-sonnet-4-5", "openai": "gpt-4.1"}
MAX_TOKENS = 8000


def _in_use() -> dict[str, str]:
    """The models whose work the second set will measure."""
    return {"generator": os.getenv("GENERATION_MODEL", "gpt-4o-mini"),
            "judge": os.getenv("JUDGE_MODEL", "gpt-4o")}


def _available_models(provider_name: str) -> list[str]:
    """Model ids this key can use, for the error message when the default
    name has been retired. Never prints the key."""
    try:
        from src.llm.provider import _require_env
        if provider_name == "anthropic":
            import anthropic
            client = anthropic.Anthropic(api_key=_require_env("ANTHROPIC_API_KEY", ""))
            return [m.id for m in client.models.list(limit=50)]
        import openai
        client = openai.OpenAI(api_key=_require_env("OPENAI_API_KEY", ""))
        return sorted(m.id for m in client.models.list()
                      if m.id.startswith(("gpt", "o")))
    except Exception:
        return []


def draft(provider_name: str, model: str, dry_run: bool, yes: bool) -> int:
    model = model or DEFAULT_MODEL[provider_name]
    in_use = _in_use()
    if model in in_use.values():
        used_as = ", ".join(k for k, v in in_use.items() if v == model)
        print(f"{model} is already this project's {used_as}. The second "
              f"author must be a model whose work it does not measure; "
              f"pass a different --model.")
        return 1
    articles = load_corpus()
    known = {a.article_id for a in articles}
    batches = sa.plan_batches(sorted(known))
    briefs = [sa.render_brief(b, articles) for b in batches]
    words_in = sum(len(b.split()) for b in briefs)

    if provider_name == "anthropic":
        vendor_note = "a different vendor from the generator and the judge"
    else:
        vendor_note = ("the generator's and judge's vendor: a weaker check, "
                       "which the memo must say")
    print(f"Author model: {model}  ({vendor_note})")
    print(f"{len(batches)} requests for {sum(b.n for b in batches)} questions:")
    for b in batches:
        about = f" about {b.article_ids[0].split('-')[0]}-*" if b.article_ids else ""
        print(f"  {b.n:>3} {b.category}{about}")
    print(f"About {words_in * 1.3 / 1000:.0f}k tokens in and 25k out: "
          f"well under $1 at list prices for a mid-size model.")
    if dry_run:
        print("Dry run: nothing sent.")
        return 0
    if sa.DRAFT.exists() and not yes:
        print(f"{sa.DRAFT} already exists. Re-drafting replaces the questions "
              f"and any review of them; pass --yes to do that.")
        return 1

    from src.llm.provider import MissingCredentialError, get_provider
    try:
        provider = get_provider(provider_name, model=model)
    except MissingCredentialError as e:
        print(f"Not run: {e}")
        return 1

    rows: list[dict] = []
    for b, brief in zip(batches, briefs):
        print(f"  asking for {b.n} {b.category} ...", flush=True)
        try:
            raw = provider.complete(brief, max_tokens=MAX_TOKENS, temperature=0.0)
        except Exception as e:                       # a retired model name, usually
            print(f"Request failed: {type(e).__name__}: {str(e)[:200]}")
            models = _available_models(provider_name)
            if models:
                print("Models this key can use (pass one with --model):")
                for m in models:
                    print(f"  {m}")
            return 1
        got = sa.clean_rows(sa.parse_reply(raw), b, known)
        if len(got) != b.n:
            print(f"    note: asked for {b.n}, received {len(got)}")
        rows += got

    questions = sa.assign_ids(rows)
    problems = sa.form_problems(questions, known)
    sa.write_draft(questions, model, sa.brief_hash(articles), date.today().isoformat())
    sa.write_review_sheet(questions, problems)
    print(f"\nWrote {len(questions)} questions to {sa.DRAFT}")
    print(f"Review sheet: {sa.REVIEW_SHEET}")
    if problems:
        print(f"{len(problems)} problem(s) of form are flagged in the sheet's "
              f"form_problem column; those rows cannot be kept as written.")
    print("\nNext: open the sheet, mark every row keep = y or n (with a "
          "drop_reason for each n), save it as CSV, then run:\n"
          "    python scripts/second_author.py apply")
    return 0


def apply() -> int:
    if not sa.DRAFT.exists() or not sa.REVIEW_SHEET.exists():
        print("Nothing to apply: run `draft` first.")
        return 1
    record = sa.load_draft()
    kept, dropped, errors = sa.apply_review(record["questions"],
                                            sa.read_review_sheet())
    known = {a.article_id for a in load_corpus()}
    errors += [f"{p} (kept, but cannot be used as written: drop it)"
               for p in sa.form_problems(kept, known)]
    if errors:
        print(f"{len(errors)} row(s) need attention; nothing was written:")
        for e in errors[:40]:
            print(f"  {e}")
        print("\nDrop reasons:")
        for code, meaning in sa.DROP_REASONS.items():
            print(f"  {code:<16}{meaning}")
        return 1
    sa.write_questions(kept, dropped, record)
    print(f"Kept {len(kept)} of {record['n']} drafted questions; dropped {len(dropped)}.")
    for c, n in sa.CATEGORY_COUNTS.items():
        k = sum(1 for q in kept if q["category"] == c)
        print(f"  {c:<14}{k:>3} of {sum(1 for q in record['questions'] if q['category'] == c)}")
    print(f"\nWrote {sa.QUESTIONS}. Commit data/second_author/ before running "
          f"notebooks/12_second_author.py.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft")
    d.add_argument("--provider", choices=("anthropic", "openai"),
                   default=os.getenv("SECOND_AUTHOR_PROVIDER", "anthropic"))
    d.add_argument("--model", default=os.getenv("SECOND_AUTHOR_MODEL", ""))
    d.add_argument("--dry-run", action="store_true")
    d.add_argument("--yes", action="store_true")
    sub.add_parser("apply")
    args = parser.parse_args(argv)
    if args.command == "draft":
        return draft(args.provider, args.model, args.dry_run, args.yes)
    return apply()


if __name__ == "__main__":
    sys.exit(main())
