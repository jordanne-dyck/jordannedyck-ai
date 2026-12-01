"""Context arms for the context test (plan S2.1; the paid run is S2.2).

Harness only. The site runs arm B: 5 chunks from /search, unclipped. The other
arms change what the answering model reads and nothing else: same prompt, same
model, same checks.

    C  10 chunks from /search
    D  20 chunks from /search (/search caps n_results at 20)
    E  the whole record: every chunk, read from the index files, in index order
    F  5 chunks, then the verified fact sheet from the fact ledger
    G  5 chunks, each project chunk with a scope line from the ledger's header rows

C and D need nothing new: their n_results is in eval_set.json. E reads
documents.pkl and metadatas.pkl directly, because /search cannot return more
than 20. F and G read the fact ledger, knowledge-base/facts.yaml (task S0.5).

What F and G take from the ledger, and what they leave out:
  - F lists the `statement` of every row Jord marked yes or corrected, verbatim,
    one line each, numbered fact-001 on in ledger order. Struck rows are left
    out, and so is any row with a `flag` (a ruling still open). Each line gets an
    id in the chunk-id shape so the prompt's citation rule can cite it; the
    result records which ledger row each id is.
  - G adds one line under the Title of each chunk whose file has a header row
    (the 13 project files): company, role, dates and status as the ledger
    records them. Chunks from other files get no line: the ledger records no
    company, role, dates or status per file for them, and none is guessed.

The labelled source layout only. route.ts sends that layout; the document
layout is a comparison format kept for old runs.

No API calls in this module. Selftest runs it on synthetic files in CI.
"""
import hashlib
import pickle
import re
from pathlib import Path

import yaml

from engine import knowledge

HERE = Path(__file__).resolve().parent
LEDGER = HERE / "knowledge-base" / "facts.yaml"

# What each arm's spec in eval_set.json may say beyond n_results and truncate.
# "context": "index" is arm E. "facts": "sheet" is F, "scope" is G.
CONTEXT_KINDS = ("index",)
FACTS_KINDS = ("sheet", "scope")

FACT_SHEET_HEADING = "### Verified facts"
FACT_SHEET_TITLE = "Facts about Jordanne's record, each checked by her"
FACT_ID = "fact-{:03d}"


def fingerprint(path):
    """First 8 hex chars of the file's sha256, as index and prompt versions are."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def _key(filename):
    """One spelling for a file path: forward slashes, lower case."""
    return str(filename or "").replace("\\", "/").lower()


# ── arm E: the whole record ───────────────────────────────────────────────────

def load_index(folder):
    """Every chunk in the index files as /search-shaped results, in index order,
    and the index_version api_server.py would report for that folder.
    similarity and score are None: nothing was ranked."""
    import retrieval
    folder = Path(folder)
    docs = pickle.loads((folder / "documents.pkl").read_bytes())
    metas = pickle.loads((folder / "metadatas.pkl").read_bytes())
    if len(docs) != len(metas):
        raise ValueError(f"{folder}: {len(docs)} documents but {len(metas)} metadatas")
    results = [{"content": d, "metadata": m, "similarity": None, "score": None} for d, m in zip(docs, metas)]
    return results, retrieval.index_fingerprint(folder)


# ── arms F and G: the fact ledger ─────────────────────────────────────────────

def load_ledger(path=LEDGER):
    """The ledger's rows and its fingerprint."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return data["rows"], fingerprint(path)


def usable(row):
    """A row the arms may use: Jord marked it yes or corrected, and no ruling is open."""
    return row.get("verified") in (True, "corrected") and not row.get("flag")


def fact_sheet(rows):
    """(text, ids): the sheet block appended to the context, and
    {fact id: ledger row id} for every line in it."""
    lines, ids = [], {}
    for row in (r for r in rows if usable(r)):
        fid = FACT_ID.format(len(ids) + 1)
        ids[fid] = row["id"]
        lines.append(f"{fid}: {' '.join(str(row['statement']).split())}")
    text = f"{FACT_SHEET_HEADING}\n**Title**: {FACT_SHEET_TITLE}\n\n" + "\n".join(lines) + "\n\n---"
    return text, ids


SCOPE_FIELDS = (("company", "employer"), ("role", "role"), ("dates", "period"), ("status", "status"))


def scope_lines(rows):
    """{file key: (scope line, ledger row id)} from the header rows. A header row
    names its project file among its sources. Only usable rows count."""
    out = {}
    for row in rows:
        if not row["id"].startswith("header-") or not usable(row):
            continue
        parts = [f"{label} {' '.join(str(row[field]).split())}"
                 for label, field in SCOPE_FIELDS if row.get(field) not in (None, "")]
        line = "**Scope**: " + "; ".join(parts)
        for src in row.get("sources") or []:
            f = src.get("file") or ""
            if f.endswith(".md"):
                out[_key(f)] = (line, row["id"])
    return out


def add_scope(context, results, scopes):
    """The context with a scope line under the Title of each chunk whose file has
    one, and the chunk ids that got one: {chunk id: ledger row id}."""
    scoped = {}
    for r in results:
        hit = scopes.get(_key(r["metadata"].get("filename")))
        if not hit:
            continue
        cid = r["metadata"].get("chunk_id")
        head = re.compile(rf"(\*\*Id\*\*: {re.escape(str(cid))}\n\*\*Title\*\*: [^\n]*\n)")
        context, n = head.subn(lambda m, line=hit[0]: m.group(1) + line + "\n", context, count=1)
        if n != 1:
            raise ValueError(f"no labelled header for {cid} in the context")
        scoped[cid] = hit[1]
    return context, scoped


# ── one arm's context ─────────────────────────────────────────────────────────

def check_spec(arm_id, arm, source_format):
    """Refuses a spec this module cannot build, before anything is called."""
    if arm.get("context") not in (None, *CONTEXT_KINDS):
        raise ValueError(f"arm {arm_id}: unknown context {arm['context']!r}")
    if arm.get("facts") not in (None, *FACTS_KINDS):
        raise ValueError(f"arm {arm_id}: unknown facts {arm['facts']!r}")
    if (arm.get("context") or arm.get("facts")) and source_format != "labelled":
        raise ValueError(f"arm {arm_id} builds the labelled layout only, not --source-format {source_format}")


class Sources:
    """What the arms read besides /search, loaded once, only when an arm needs it."""

    def __init__(self, faiss_dir=None, ledger=LEDGER):
        self.faiss_dir, self.ledger_path = faiss_dir, ledger
        self._index = self._ledger = None

    def index(self):
        if self._index is None:
            self._index = load_index(self.faiss_dir)
        return self._index

    def ledger(self):
        if self._ledger is None:
            rows, version = load_ledger(self.ledger_path)
            sheet, ids = fact_sheet(rows)
            self._ledger = {"rows": rows, "version": version, "sheet": sheet, "ids": ids,
                            "scopes": scope_lines(rows)}
        return self._ledger


def build(arm, query, fetch, sources, source_format="labelled"):
    """(context, retrieved, extra) for one arm. `fetch(query, n)` returns /search
    results (run_eval.fetch_results on a real run, a stub in selftest). `extra`
    goes on the result row, so a reader can tell what the arm added."""
    if arm.get("context") == "index":
        results, version = sources.index()
        context, retrieved = knowledge.format_context(results, arm.get("truncate"), source_format)
        return context, retrieved, {"context_arm": "index", "index_files_version": version}
    results = fetch(query, arm["n_results"])
    context, retrieved = knowledge.format_context(results, arm.get("truncate"), source_format)
    extra = {}
    if arm.get("facts") == "sheet":
        led = sources.ledger()
        context = f"{context}\n\n{led['sheet']}"
        extra = {"context_arm": "fact_sheet", "facts_version": led["version"], "fact_ids": led["ids"]}
    elif arm.get("facts") == "scope":
        led = sources.ledger()
        context, scoped = add_scope(context, results, led["scopes"])
        extra = {"context_arm": "scope", "facts_version": led["version"], "scoped": scoped}
    return context, retrieved, extra


# ── the estimate ──────────────────────────────────────────────────────────────

CHARS_PER_TOKEN = 4  # rough; the plan's own figures use the same


def extra_chars(arm, sources, base_n=5):
    """Context characters this arm sends beyond arm B's 5 chunks, from the files
    on disk: the mean chunk length for added chunks, the whole record for E, the
    sheet for F, the mean scope line over all chunks for G. Rough by design."""
    results, _ = sources.index()
    mean = sum(len(r["content"]) for r in results) / len(results)
    if arm.get("context") == "index":
        return sum(len(r["content"]) for r in results) - base_n * mean
    added = (arm["n_results"] - base_n) * mean
    if arm.get("facts") == "sheet":
        added += len(sources.ledger()["sheet"])
    elif arm.get("facts") == "scope":
        scopes = sources.ledger()["scopes"]
        per = sum(len(scopes[_key(r["metadata"].get("filename"))][0]) + 1
                  for r in results if _key(r["metadata"].get("filename")) in scopes) / len(results)
        added += base_n * per
    return added
