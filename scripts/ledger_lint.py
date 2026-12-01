"""The ledger lint (plan S0.6). Fails when a figure in a knowledge-base chunk, in FIXED_LEAD or in
CORE POSITIONING has no row in the fact ledger. Free: it reads files only, no model or API call.

    python scripts/ledger_lint.py                          # knowledge-base/ and knowledge-base/facts.yaml
    python scripts/ledger_lint.py --kb DIR --ledger FILE   # a copy, for a seeded-fault test

Chunks come from scripts/embed_knowledge_faiss.build_chunks, the indexer's own chunker, so the lint
reads what the next reindex would embed, before the reindex runs. The knowledge-base post-commit hook
(scripts/kb-hooks/post-commit) runs it first and skips the reindex when it fails.

Figures are run_eval.figure_values(text, claims_only=True): numbers with a unit, and bare numbers of
two digits or more that are not shaped like a year. Numbers written as words are not read.

A chunk figure is covered when one of these holds:
  - it is the chunk id's own number, from the indexer's "[category] [title] [chunk_id]" header line;
  - the ledger's not_a_claim list names that chunk and figure;
  - a row that is not struck lists the chunk as a source, one of that source's quotes holds the
    same number and unit, and that figure is the row's value (or the source's as_written).
The last rule is stricter than the local nimbalyst-local/scripts/ledger_report.py, which also counts
a figure as covered when it only sits in a sentence a row quotes for another fact. Under that looser
rule, deleting the regimen-aov-40 row left 11 of its 12 chunks covered by regimen-conversion-35's
quote of "35% conversion ... 40% higher AOV". Under this rule 7 of the 12 were caught; the other 5
stayed covered by tickets-40pct, a different fact whose value is also 40% and which quotes the same
sentences. The lint matches number and unit, so it cannot tell two same-valued facts in one sentence
apart.
A figure in FIXED_LEAD or CORE POSITIONING is covered when a row that is not struck has that value
and its engine.fixed_lead / engine.core_positioning field starts "states it".

Scope words ("her team's", "the brand's") are not checked here; they are left to the judge (S1).

Exit 0 when every figure is covered, 1 when any is not (each printed with file, chunk id and
sentence), 2 when the knowledge base or ledger cannot be read.
"""

import argparse
import contextlib
import importlib.util
import io
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from run_eval import FIGURE_TOKEN_RE, figure_values

ENGINE_FIELDS = {"FIXED_LEAD": "fixed_lead", "CORE POSITIONING": "core_positioning"}


def norm(s):
    """Whitespace collapsed and markdown bold removed."""
    return re.sub(r"\s+", " ", str(s).replace("**", "")).strip()


def keys(text):
    return set(figure_values(str(text), claims_only=False)) if text else set()


def as_list(q):
    return q if isinstance(q, list) else [q]


def sentence_at(text, start, end):
    left = max(text.rfind(c, 0, start) for c in (". ", "\n", "! ", "? "))
    right = [i for i in (text.find(c, end) for c in (". ", "\n", "! ", "? ")) if i != -1]
    return norm(text[left + 1:(min(right) if right else len(text)) + 1])


def figure_spans(text):
    """{(number, unit): (token as written, sentence)} for each claims-only figure, first occurrence."""
    wanted = figure_values(text, claims_only=True)
    out = {}
    for m in FIGURE_TOKEN_RE.finditer(text):
        for k in figure_values(m.group(0), claims_only=False):
            if k in wanted and k not in out:
                out[k] = (m.group(0).strip(), sentence_at(text, m.start(), m.end()))
    for k, tok in wanted.items():
        out.setdefault(k, (tok, "(sentence not located)"))
    return out


def is_struck(row):
    return str(row.get("verified", "")).strip().lower() == "struck"


def core_positioning(system_prompt):
    m = re.search(r"# CORE POSITIONING(.*?)\nFive themes", system_prompt, re.DOTALL)
    return m.group(1) if m else None


def load_chunks(kb):
    """[(chunk_id, filename, text)] in index order, from the indexer's own chunker. Its progress
    lines go to a buffer, not to the lint's output."""
    spec = importlib.util.spec_from_file_location("embed_knowledge_faiss",
                                                  ROOT / "scripts" / "embed_knowledge_faiss.py")
    ek = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ek)
    with contextlib.redirect_stdout(io.StringIO()):
        built = ek.build_chunks(Path(kb))
    return [(meta["chunk_id"], meta["filename"], text) for text, meta, _file in built]


def engine_texts():
    """{name: text} for FIXED_LEAD and CORE POSITIONING, read from engine/ in this checkout."""
    from engine.fixed import FIXED_LEAD
    from engine.prompt import SYSTEM_PROMPT
    cp = core_positioning(SYSTEM_PROMPT)
    if cp is None:
        raise ValueError("CORE POSITIONING section not found in engine.prompt.SYSTEM_PROMPT")
    return {"FIXED_LEAD": FIXED_LEAD, "CORE POSITIONING": cp}


def lint(chunks, ledger, engine):
    """Every figure with no ledger row. chunks: [(chunk_id, filename, text)]. ledger: the parsed
    facts.yaml. engine: {name: text}. Returns (findings, counts). Each finding is a dict with where,
    chunk, figure, sentence and why."""
    rows = ledger.get("rows") or []
    live = [r for r in rows if not is_struck(r)]
    # chunk -> figure key -> row ids. owned: the row quotes the figure from this chunk AND it is the
    # row's own value (or that source's as_written). quoted: the row only quotes a sentence that holds it.
    owned = defaultdict(lambda: defaultdict(set))
    quoted = defaultdict(lambda: defaultdict(set))
    struck_quoted = defaultdict(lambda: defaultdict(set))
    for r in rows:
        for s in r.get("sources") or []:
            if "chunk" not in s:
                continue
            own_keys = keys(r.get("value")) | keys(s.get("as_written"))
            for q in as_list(s.get("quote")):
                for k in figure_values(norm(q), claims_only=True):
                    if is_struck(r):
                        struck_quoted[s["chunk"]][k].add(r["id"])
                    elif k in own_keys:
                        owned[s["chunk"]][k].add(r["id"])
                    else:
                        quoted[s["chunk"]][k].add(r["id"])
    nac = defaultdict(set)
    for e in ledger.get("not_a_claim") or []:
        for k in figure_values(str(e["figure"]), claims_only=False):
            nac[e["chunk"]].add(k)

    findings = []
    counts = defaultdict(int)
    for cid, fname, text in chunks:
        own = re.search(r"(\d+)$", re.sub(r"_part\d+$", "", cid))
        for k, (tok, sent) in figure_spans(text).items():
            counts["figures"] += 1
            if own and k == (own.group(1), ""):
                counts["own id"] += 1
            elif k in nac.get(cid, ()):
                counts["not a claim"] += 1
            elif owned.get(cid, {}).get(k):
                counts["row"] += 1
            else:
                struck = sorted(struck_quoted.get(cid, {}).get(k, ()))
                other = sorted(r["id"] for r in live if k in keys(r.get("value")))
                bystander = sorted(quoted.get(cid, {}).get(k, ()))
                if struck:
                    why = f"only struck rows quote it here: {', '.join(struck)}"
                elif bystander:
                    why = (f"quoted in a sentence by {', '.join(bystander)}, but no row's value is this "
                           "figure")
                elif other:
                    why = f"no row lists this chunk with it; rows with this value: {', '.join(other)}"
                else:
                    why = "no ledger row"
                findings.append({"where": fname, "chunk": cid, "figure": tok, "sentence": sent, "why": why})

    for name, text in engine.items():
        field = ENGINE_FIELDS[name]
        for k, (tok, sent) in figure_spans(text).items():
            counts["figures"] += 1
            hits = [r["id"] for r in live if k in keys(r.get("value"))
                    and str((r.get("engine") or {}).get(field, "")).startswith("states it")]
            if hits:
                counts["row"] += 1
                continue
            near = sorted(r["id"] for r in live if k in keys(r.get("value")))
            why = (f"rows with this value do not say {field} states it: {', '.join(near)}" if near
                   else "no ledger row")
            findings.append({"where": "engine", "chunk": name, "figure": tok, "sentence": sent, "why": why})
    return findings, dict(counts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kb", default=str(ROOT / "knowledge-base"))
    ap.add_argument("--ledger", default=None, help="default: <kb>/facts.yaml")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # chunk sentences hold non-ASCII; a StringIO has no reconfigure
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    kb = Path(args.kb)
    ledger_path = Path(args.ledger) if args.ledger else kb / "facts.yaml"
    try:
        ledger = yaml.safe_load(ledger_path.read_text(encoding="utf-8"))
        chunks = load_chunks(kb)
        engine = engine_texts()
    except (OSError, yaml.YAMLError, ValueError) as e:
        print(f"[ledger-lint] cannot run: {e}")
        return 2
    if not chunks:
        print(f"[ledger-lint] cannot run: no chunks under {kb}")
        return 2

    findings, c = lint(chunks, ledger, engine)
    print(f"[ledger-lint] {len(chunks)} chunks, {len(ledger.get('rows') or [])} rows, ledger {ledger_path}")
    print(f"[ledger-lint] {c.get('figures', 0)} figures: {c.get('row', 0)} on a row, "
          f"{c.get('not a claim', 0)} not a claim, {c.get('own id', 0)} chunk-id numbers, "
          f"{len(findings)} with no row")
    for f in findings:
        print(f"  NO ROW  {f['where']}  {f['chunk']}  `{f['figure']}`  ({f['why']})")
        print(f"          {f['sentence']}")
    if findings:
        print("[ledger-lint] FAILED. Add a row, or a not_a_claim entry, to the ledger for each line above.")
        return 1
    print("[ledger-lint] clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
