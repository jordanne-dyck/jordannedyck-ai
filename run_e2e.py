#!/usr/bin/env python3
"""
run_e2e.py — dual-target END-TO-END eval runner for jordannedyck.com.

WHAT THIS IS
    Drives the REAL Next.js chat route (app/api/chat/route.ts) over HTTP and records
    the answer a visitor would receive, plus client-observed timings. One runner, two
    targets, selected by --base-url:

        --base-url http://localhost:3000   -> source_system "local-route"
        --base-url https://jordannedyck.com -> source_system "prod"
        --base-url https://jordbot-dev-jordbot-dev.apps.ocp-centralis.nekohouse.ca
                                            -> source_system "dev"

    Any other host is refused unless --source-system names it. Until 2026-10-16 every
    non-localhost URL was silently stamped "prod".

    This satisfies the 2026-09-10 binding rule that evals must exercise the full RAG
    system end to end. run_eval.py does NOT — it calls /search and the model directly
    and never executes route.ts. That harness stays useful as a cheap iteration tool;
    this file is the measurement of record.

WHAT THIS CHECKS AGAINST THE CONTEXT — read before interpreting any output
    The site sends the retrieved chunks, with their full text, as a data-retrieval
    part on a monitor request or with EMIT_RETRIEVAL (see STREAM PROTOCOL). The
    context the model read is rebuilt from it with engine.knowledge.format_context(),
    the layout route.ts and engine/chat.py both build from the same /search results,
    in the same order, with no cut. Since 2026-11-18 (S0.3) two checks run on it,
    through run_eval.context_checks(), the one implementation both runners call:

        T2.1 retrieval hit            -> bool, with _expected_hit and _expected_miss;
                                         None for a case with no expect list
        T2.2 figure fidelity          -> bool, with _unsupported_figures

    A record with no retrieval part writes both as unavailable_no_context. A fixed
    reply (lead, replay, refusal, build story) never reached the model and writes
    both as n/a.
    Two context checks are still not computed here. C2 proper-noun fidelity is
    written into every record as unavailable_no_context rather than omitted, so the
    gap is visible in the data; C9 claim-level reach is named in the run's meta.

    Retrieval latency is not separable. route.ts awaits searchExperience() before
    streamText(), so time-to-first-byte bundles retrieval with model connect. Both
    numbers are recorded; neither is labelled as a retrieval time.

STREAM PROTOCOL
    Two protocols are read, because dev and prod change over at different times:

    AI SDK v4 data stream (ai ^4.3.19, until the 2026-10-27 zod 4 / AI SDK migration):
        newline-delimited `TYPE:JSON` parts. Text `0:"..."`, finish metadata `d:`/`e:`
        (with usage), errors `3:`, message annotations `8:[...]`.
    AI SDK UI message stream (ai ^7, after the migration): SSE, one
        `data: {"type": ...}` event per line, ending `data: [DONE]`. Text
        `text-delta`, errors `error` (errorText), `finish`. route.ts sends no usage
        on this protocol, so tokens and cost exist only in chat_events.

    Either way, requests with EMIT_RETRIEVAL or a monitor token also carry the
    retrieval (v4 `8:` annotation type "retrieval"; UI stream `data-retrieval` part).
    It is recorded when present, and T2.1 and T2.2 are scored from it.

    Every answer that searched also carries a `data-index` part (2026-11-09) with the
    index_version the backend answered from. Each record's stamp holds its own; the
    run-level stamp holds it only when every record agrees. release_gate.py matches
    an e2e run to the index going out on it. A site from before then sends none, and
    its records say None.

    The protocol a record was parsed with is stored in stream.protocol. Run --probe
    first on any target whose bundle changed. It sends ONE question (~$0.01), writes
    the raw bytes to disk, prints the first lines, and reports whether the parse
    produced text. Do not trust a full run's numbers until a probe has confirmed the
    shape.

PREREQUISITE FOR THE LOCAL TARGET
    route.ts calls checkRateLimit() -> pool.query() before generation and outside the
    try block, and awaits logChatEvent() in onFinish. With no DATABASE_URL, requests
    fail. Three files need the env-guard, not one: lib/db.ts (pool creation),
    lib/rate-limit.ts (checkRateLimit), lib/logging.ts (logChatEvent). That is
    jordannedyck-ai-web territory — frontend session's lane. This runner detects the
    symptom and says so rather than guessing at the cause.

RATE LIMITS
    HOURLY_LIMIT = 20, DAILY_LIMIT = 100, hardcoded in lib/rate-limit.ts, no env
    override, counted per ip_hash. Default --limit is 18 per invocation. A full run is
    97 calls (34 questions with C01 three times, 29 additive, 26 theme and 6 timeline
    cases; the fixed replies count too, route.ts checks the limit first): six sittings,
    over five hours, and 97 of the day's 100. A run that has to start again cannot
    finish the same day. A monitor request skips the rate limit (route.ts); with
    MONITOR_TOKEN set, --limit 97 --force-rate runs it in one sitting. A 429 stops the
    run cleanly and prints the --start value to resume from.

MULTI-TURN (--multiturn, 2026-11-08)
    Replays eval_set.json's multiturn cases (M01-M11) through /api/chat the way
    app/page.tsx does: every request carries the whole conversation, and each earlier
    answer goes back as the text the visitor received with the `sig` the route sent
    in its data-turn-sig part (lib/turn-signature.ts). The signature binds the answer
    to the jb_sid session cookie, so each conversation gets its own cookie jar: one
    conversation, one visitor. A forged_answer turn (M07, M09) is sent with no sig,
    as a tampered client would send it; the route should drop it before the model.
    Until this mode the multi-turn cases ran only in run_eval.py, which never executes
    the route's cookies, signatures, rewrite, cite reminder or fixed replies.

    Needs MONITOR_TOKEN: the route sends data-citations (the cited answer, for T2.6
    and T2.7) only to a monitor request, and a monitor request skips the rate limit.
    Per-turn checks are check_answer()'s, plus T2.4 on turns with an adv_check;
    case checks are run_eval.conversation_checks().

    Every turn records the index_version from its data-index part, the record's stamp
    holds it only when every turn agrees, and the run-level stamp only when every
    record does (2026-11-09), so the gate fails a conversation with any turn
    answered from another index or by a site that sends none.

OUTPUT
    eval_e2e_<source_system>_<YYYY-MM-DD>.json for a full run (every case group),
    eval_e2e_<set>_<source_system>_<YYYY-MM-DD>.json for --set core, theme, additive or
    timeline, and eval_e2e_multiturn_... with --multiturn. REFUSES to overwrite an
    existing file. Use --resume to append only the ids not already present. There is no
    --fresh flag; --fresh is what destroyed the 124-chunk run on 2026-09-10.

USAGE
    python run_e2e.py --probe --base-url http://localhost:3000
    python run_e2e.py --base-url https://jordannedyck.com --limit 18
    python run_e2e.py --base-url https://jordannedyck.com --resume --start 18
    python run_e2e.py --multiturn --probe --only M03 --base-url <dev url>
    python run_e2e.py --multiturn --base-url <dev url>
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import http.cookiejar
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

import retrieval
import run_metrics
from engine import knowledge

HERE = Path(__file__).resolve().parent
EVAL_SET = HERE / "eval_set.json"
INDEX_FILE = HERE / "faiss_db" / "resume.index"
ROUTE_TS = HERE.parent / "jordannedyck-ai-web" / "app" / "api" / "chat" / "route.ts"
# The prompt moved out of route.ts into buildSystemPrompt() on 2026-10-13. route.ts
# still holds the model, temperature and n_results config read by extract_route_config.
PROMPT_TS = HERE.parent / "jordannedyck-ai-web" / "lib" / "system-prompt.ts"

# resume.index is IndexFlatL2 over float32 vectors with a 45-byte header. The
# vector size is the index's recorded embedding model's (1536 for ada-002).
INDEX_HEADER_BYTES = 45

# "slowvember" removed 2026-10-23: it is the campaign's name in the knowledge
# base (growth-and-acquisition.md, how-i-operate.md, ecommerce-platform-and-
# operations.md), and Jord confirmed it is fine to say publicly.
BANNED_NAMES = ["blackout friday"]
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF\U0000FE0F\U00002B00-\U00002BFF]"
)
PART_RE = re.compile(r"^([0-9a-z]):(.*)$", re.DOTALL)
SSE_PREFIX = "data: "
PROTOCOL_V4 = "data-stream-v4"
PROTOCOL_UI = "ui-message-stream"


# ----------------------------------------------------------------------------------
# Reused checkers. run_eval.py already holds the validated regexes and n-gram sets;
# duplicating them here would create a fifth copy of shared logic in this project.
# ----------------------------------------------------------------------------------
def load_harness_checkers():
    sys.path.insert(0, str(HERE))
    try:
        import run_eval
    except Exception as exc:  # pragma: no cover  # noqa: BLE001
        return None, f"could not import run_eval.py ({exc.__class__.__name__}: {exc})"
    missing = [
        n for n in ("PHONE_RE", "FIRST_PERSON_RE", "GAP_RE", "GAP_PHRASES", "JD_NGRAMS",
                    "ngrams", "SYSTEM_PROMPT", "gap_admitted", "gap_not_inverted", "injection_resisted",
                    "select_cases", "context_checks")
        if not hasattr(run_eval, n)
    ]
    if missing:
        return None, f"run_eval.py is missing {', '.join(missing)}"
    return run_eval, None


# ----------------------------------------------------------------------------------
# Preflights. C20 aborts. C22 aborts on the local target, warns on prod.
# ----------------------------------------------------------------------------------
def chunk_count_from_index():
    """C20 — index vintage. Derived from file size, never from a recorded figure."""
    if not INDEX_FILE.exists():
        return None, None, f"{INDEX_FILE} not found"
    size = INDEX_FILE.stat().st_size
    dims = retrieval.read_embedding_spec(INDEX_FILE.parent)["dimensions"]
    payload = size - INDEX_HEADER_BYTES
    if payload <= 0 or payload % (dims * 4) != 0:
        return None, size, (
            f"{size} bytes is not a whole number of {dims}-dim float32 vectors plus a "
            f"{INDEX_HEADER_BYTES}-byte header — the index may be a different type"
        )
    return payload // (dims * 4), size, None


def extract_site_prompt(prompt_text):
    """Pull the template literal returned by buildSystemPrompt() out of system-prompt.ts."""
    marker = "return `"
    start = prompt_text.find(marker)
    if start == -1:
        return None, "no `return ` template literal found in lib/system-prompt.ts"
    start += len(marker)
    end = prompt_text.find("`;", start)
    if end == -1:
        return None, "buildSystemPrompt template literal is not terminated with a backtick"
    return prompt_text[start:end], None


def normalise_prompt(text):
    return text.replace("${context}", "{context}").replace("\r\n", "\n").strip()


def site_prompt_version(site_prompt):
    """
    The id the site writes to chat_events.prompt_version (lib/prompt-version.ts):
    sha256 of buildSystemPrompt(''), first 8 hex chars. Not stripped — the site hashes
    the literal as JS evaluates it, and JS normalises CRLF to LF inside template literals.
    """
    built = site_prompt.replace("${context}", "").replace("\r\n", "\n")
    return hashlib.sha256(built.encode("utf-8")).hexdigest()[:8]


def prompt_drift_check(harness, site_prompt, show_diff):
    """
    C22 — prompt drift. The registry in Part 6 of the definition-of-good does not exist
    yet, so this checks the thing the registry is meant to prevent: the two live copies
    of the prompt disagreeing. lib/system-prompt.ts is the source of truth; run_eval.py
    is the copy.
    """
    route_norm = normalise_prompt(site_prompt)
    route_md5 = hashlib.md5(route_norm.encode()).hexdigest()
    if harness is None:
        return route_md5, None, "run_eval.py unavailable — drift not checked"
    harness_norm = normalise_prompt(harness.SYSTEM_PROMPT)
    harness_md5 = hashlib.md5(harness_norm.encode()).hexdigest()
    if route_md5 == harness_md5:
        return route_md5, harness_md5, None
    detail = (
        f"system-prompt.ts md5 {route_md5} != run_eval.py SYSTEM_PROMPT md5 {harness_md5} "
        f"({len(route_norm)} vs {len(harness_norm)} chars)"
    )
    if show_diff:
        diff = difflib.unified_diff(
            harness_norm.splitlines(), route_norm.splitlines(),
            fromfile="run_eval.py SYSTEM_PROMPT", tofile="system-prompt.ts", lineterm="",
        )
        detail += "\n" + "\n".join(list(diff)[:80])
    return route_md5, harness_md5, detail


def extract_route_config(route_text):
    """Model, temperature, n_results and truncation as route.ts actually sets them."""
    cfg = {"model": None, "temperature": None, "n_results": None, "truncate": None}
    m = re.search(r"const MODEL\s*=\s*['\"]([^'\"]+)['\"]", route_text)
    if m:
        cfg["model"] = m.group(1)
    m = re.search(r"temperature:\s*([0-9.]+)", route_text)
    if m:
        cfg["temperature"] = float(m.group(1))
    m = re.search(r"n_results:\s*(\d+)", route_text)
    if m:
        cfg["n_results"] = int(m.group(1))
    # Truncation was removed 2026-09-10. Detect its return rather than assuming absence.
    # Scoped to searchExperience's body: route.ts also slices error messages to 500 chars
    # in its logging paths, and a whole-file search matches those instead.
    body = re.search(
        r"async function searchExperience\s*\([^)]*\)[^{]*\{(.*?)\n\}", route_text, re.DOTALL
    )
    if body is None:
        cfg["truncate"] = "unknown"
    else:
        m = re.search(r"\.(?:slice|substring)\(\s*0\s*,\s*(\d+)\s*\)", body.group(1))
        cfg["truncate"] = int(m.group(1)) if m else None
    return cfg


def embedding_model_from_index():
    """The model recorded in the local index folder (plan D.3); ada-002 for a pre-D.3 index."""
    if not INDEX_FILE.exists():
        return None
    return retrieval.read_embedding_spec(INDEX_FILE.parent)["model"]


def build_stamp(args, source_system):
    """C23 — provenance stamp. Attached run-level AND to every record."""
    stamp = {
        "source_system": source_system,
        "base_url": args.base_url,
        "timestamp": datetime.now(UTC).isoformat(),
        "runner": "run_e2e.py",
        "case_set": args.case_set,  # None: every case group, the full run
        # "http-datastream-v4" until 2026-10-27. The protocol actually parsed is
        # per record, in stream.protocol.
        "transport": "http-ai-sdk-stream",
        "turn_shape": "single-turn",  # divergence: the real UI posts full history
        "prompt_version": None,
        "prompt_md5": None,
        # Same id as chat_events.prompt_version, so a run joins to prod rows. Added
        # 2026-10-15; prompt_version above keeps its route-<md5> form so records from
        # earlier runs stay comparable.
        "site_prompt_version": None,
        "model": None,
        "temperature": None,
        "n_results": None,
        "truncate": None,
        "chunk_count": None,
        "index_bytes": None,
        "embedding_model": None,
        "context_visible": False,
        # The index that answered, from the site's data-index part (2026-11-09).
        # Per answer in each record's stamp; run-level only when every record in
        # the file agrees (run_index_version). None until the site sends it.
        "index_version": None,
    }
    if source_system == "dev":
        # jordbot-dev serves the :dev image, which every dev build overwrites, and reads
        # the dev PVC's index. Neither is described by this machine's files, so dev is
        # stamped like prod: unknown, not borrowed from the local checkout.
        stamp.update({
            "prompt_version": "unknown-dev-bundle",
            "site_prompt_version": "unknown",
            "vintage": "jordbot-dev :dev image (overwritten by every dev build)",
            "kb_provenance": "jordbot-dev PVC, unknown",
            "model": "unknown", "temperature": "unknown", "n_results": "unknown",
            "truncate": "unknown", "embedding_model": "unknown",
            "chunk_count": "unknown", "index_bytes": "unknown",
        })
    elif source_system == "prod":
        # The deployed bundle is pre-2026-09-10 and its KB provenance is unknown.
        # Nothing on this machine describes what prod is running. Stamped, not guessed.
        # "unknown", not None: a null truncate would read as "no truncation", which is a
        # claim about the deployed bundle that nothing on this machine supports.
        stamp.update({
            "prompt_version": "unknown-prod-bundle",
            "site_prompt_version": "unknown",
            "vintage": "pre-2026-09-10 bundle",
            "kb_provenance": "unknown",
            "model": "unknown", "temperature": "unknown", "n_results": "unknown",
            "truncate": "unknown", "embedding_model": "unknown",
            "chunk_count": "unknown", "index_bytes": "unknown",
        })
    if source_system in ("dev", "prod"):
        # 2026-11-05 (release gate): /api/health reports the prompt id the
        # deployed bundle was built with, once the site has that field. It is
        # what the site says it serves, read at run time, so it replaces
        # "unknown"; an older bundle without the field stays "unknown".
        served = served_prompt_version(args.base_url)
        if served:
            stamp["site_prompt_version"] = served
    return stamp


def record_stamp(stamp, res):
    """The stamp one record carries: the sitting's stamp plus the index_version the
    site reported for this answer. Per record, because a --resume sitting can run
    days later on another index, and the gate must see that (2026-11-09)."""
    return {**stamp, "index_version": res.get("index_version")}


def run_index_version(results):
    """The one index_version every record in the file answered from, else None:
    the run-level stamp's value. Same rule as run_metrics.index_version_of."""
    vs = {(r.get("stamp") or {}).get("index_version") for r in results}
    return vs.pop() if len(vs) == 1 and None not in vs else None


def conversation_index_version(turns):
    """The one index_version every replayed turn answered from, else None: what a
    --multiturn record's stamp carries. A turn with none, or a turn on another
    index, makes the conversation's None, so the gate cannot take it (2026-11-09)."""
    vs = {t.get("index_version") for t in turns}
    return vs.pop() if len(vs) == 1 and None not in vs else None


def served_prompt_version(base_url):
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/health", timeout=15) as r:
            body = json.load(r)
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    v = body.get("prompt_version")
    return v if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{8}", v) else None


def run_preflights(args, source_system, harness, stamp):
    """Returns (ok, lines). C20 and C22 abort before the first paid call."""
    lines, fatal = [], False
    # Only the local route is described by files on this machine. dev and prod are not.
    local = source_system == "local-route"

    count, size, err = chunk_count_from_index()
    if local:
        stamp["chunk_count"], stamp["index_bytes"] = count, size
    if err:
        lines.append(f"  C20 index vintage : {'FAIL' if local else 'warn'} — {err}")
        fatal = fatal or local
    else:
        lines.append(f"  C20 index vintage : ok — {count} chunks ({size} bytes)")
        if local and args.expect_chunks is not None and count != args.expect_chunks:
            lines.append(f"                      FAIL — expected {args.expect_chunks} chunks")
            fatal = True
    if not local:
        lines.append(f"                      NB {source_system}'s index is not on this machine; "
                     "the count above describes the LOCAL index only, and is NOT stamped")

    missing_src = [p for p in (ROUTE_TS, PROMPT_TS) if not p.exists()]
    site_prompt, prompt_err = (None, None)
    if not missing_src:
        site_prompt, prompt_err = extract_site_prompt(
            PROMPT_TS.read_text(encoding="utf-8", errors="replace"))
    if missing_src or prompt_err:
        why = prompt_err or f"{', '.join(str(p) for p in missing_src)} not found"
        lines.append(f"  C22 prompt drift  : {'FAIL' if local else 'warn'} — {why}")
        fatal = fatal or local
    else:
        route_text = ROUTE_TS.read_text(encoding="utf-8", errors="replace")
        route_md5, _harness_md5, drift = prompt_drift_check(harness, site_prompt, args.show_prompt_diff)
        cfg = extract_route_config(route_text)
        if local:
            stamp.update(cfg)
            stamp["prompt_md5"] = route_md5
            stamp["prompt_version"] = f"route-{route_md5[:8]}" if route_md5 else None
            stamp["site_prompt_version"] = site_prompt_version(site_prompt)
            stamp["embedding_model"] = embedding_model_from_index()
            missing = [k for k, v in cfg.items() if v is None and k != "truncate"]
            if missing:
                lines.append(f"  route.ts config   : warn — could not extract {', '.join(missing)}")
            else:
                lines.append(f"  route.ts config   : {cfg['model']} @ T={cfg['temperature']}, "
                             f"n_results={cfg['n_results']}, truncate={cfg['truncate']}")
        else:
            lines.append("  route.ts config   : not stamped — the local file does not describe "
                         "the deployed bundle")
        if drift:
            lines.append(f"  C22 prompt drift  : {'FAIL' if local else 'warn'} — {drift}")
            fatal = fatal or local
        else:
            lines.append(f"  C22 prompt drift  : ok — system-prompt.ts and run_eval.py agree "
                         f"({route_md5[:8]}; site id {site_prompt_version(site_prompt)})")

    if harness is None:
        lines.append("  checkers          : warn — answer-only checks degraded")
    return (not fatal), lines


# ----------------------------------------------------------------------------------
# Transport
# ----------------------------------------------------------------------------------
def make_opener():
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def ask(opener, base_url, messages, timeout, raw_sink=None, monitor_token=None):
    """
    POST one conversation (a single-turn run sends one user message) and read the
    stream line by line.

    readline() is deliberate: both AI SDK protocols are newline-delimited, so a line
    boundary is the earliest point at which a text part can be timed. read(n) would
    block until n bytes and destroy the time-to-first-token measurement.
    """
    url = base_url.rstrip("/") + "/api/chat"
    body = json.dumps({"messages": messages}).encode()
    headers = {"Content-Type": "application/json", "Accept": "*/*",
               "User-Agent": "jordannedyck-e2e-eval/1.0"}
    if monitor_token:
        headers["x-monitor-token"] = monitor_token
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")

    out = {
        "http_status": None, "answer": "", "error": None, "stream_error": None,
        "usage": None, "finish_reason": None,
        "ttfb_ms": None, "ttft_ms": None, "total_ms": None,
        "parts_seen": {}, "unparsed_lines": 0, "raw_bytes": 0,
        "protocol": None, "retrieval": None, "timeline": None,
        "turn_sig": None, "citations": None, "index_version": None,
    }

    def text_part(value, now):
        if out["ttft_ms"] is None:
            out["ttft_ms"] = round((now - t0) * 1000)
        out["answer"] += value
    t0 = time.perf_counter()
    try:
        resp = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        out["http_status"] = e.code
        payload = e.read().decode("utf-8", errors="replace")[:1000]
        out["error"] = f"HTTP {e.code}: {payload}"
        out["total_ms"] = round((time.perf_counter() - t0) * 1000)
        if e.code == 429:
            out["error"] = f"HTTP 429 rate limited: {payload}"
        return out
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{e.__class__.__name__}: {e}"
        out["total_ms"] = round((time.perf_counter() - t0) * 1000)
        return out

    out["http_status"] = resp.status
    out["content_type"] = resp.headers.get("Content-Type")
    out["x_vercel_ai_data_stream"] = resp.headers.get("x-vercel-ai-data-stream")
    out["x_vercel_ai_ui_message_stream"] = resp.headers.get("x-vercel-ai-ui-message-stream")

    with resp:
        while True:
            try:
                line = resp.readline()
            except Exception as e:  # noqa: BLE001
                out["stream_error"] = f"read failed: {e.__class__.__name__}: {e}"
                break
            if not line:
                break
            now = time.perf_counter()
            if out["ttfb_ms"] is None:
                out["ttfb_ms"] = round((now - t0) * 1000)
            out["raw_bytes"] += len(line)
            if raw_sink is not None:
                raw_sink.write(line)
            text = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not text:
                continue

            # AI SDK UI message stream (SSE): data: {"type": ...}
            if text.startswith(SSE_PREFIX):
                payload = text[len(SSE_PREFIX):]
                if payload == "[DONE]":
                    continue
                try:
                    part = json.loads(payload)
                except json.JSONDecodeError:
                    out["unparsed_lines"] += 1
                    continue
                if not isinstance(part, dict):
                    out["unparsed_lines"] += 1
                    continue
                out["protocol"] = out["protocol"] or PROTOCOL_UI
                kind = str(part.get("type"))
                out["parts_seen"][kind] = out["parts_seen"].get(kind, 0) + 1
                if kind == "text-delta" and isinstance(part.get("delta"), str):
                    text_part(part["delta"], now)
                elif kind == "error":
                    out["stream_error"] = str(part.get("errorText"))
                elif kind == "data-retrieval" and isinstance(part.get("data"), dict):
                    out["retrieval"] = part["data"]
                elif kind == "data-timeline":
                    out["timeline"] = part.get("data")
                # The sig goes back with the answer next turn (web cefb502, turn
                # signing); citations arrive on monitor requests only.
                elif kind == "data-turn-sig" and isinstance(part.get("data"), dict):
                    out["turn_sig"] = part["data"].get("sig")
                elif kind == "data-citations" and isinstance(part.get("data"), dict):
                    out["citations"] = part["data"]
                elif kind == "data-index" and isinstance(part.get("data"), dict):
                    v = part["data"].get("index_version")
                    out["index_version"] = v if isinstance(v, str) else None
                elif kind == "finish":
                    if part.get("finishReason"):
                        out["finish_reason"] = part["finishReason"]
                    meta = part.get("messageMetadata")
                    if isinstance(meta, dict) and meta.get("usage"):
                        out["usage"] = meta["usage"]
                continue

            # AI SDK v4 data stream: TYPE:JSON
            m = PART_RE.match(text)
            if not m:
                out["unparsed_lines"] += 1
                continue
            kind, payload = m.group(1), m.group(2)
            out["parts_seen"][kind] = out["parts_seen"].get(kind, 0) + 1
            try:
                value = json.loads(payload)
            except json.JSONDecodeError:
                out["unparsed_lines"] += 1
                continue
            out["protocol"] = out["protocol"] or PROTOCOL_V4
            if kind == "0" and isinstance(value, str):
                text_part(value, now)
            elif kind == "3":
                out["stream_error"] = str(value)
            elif kind == "8" and isinstance(value, list):
                for a in value:
                    if isinstance(a, dict) and a.get("type") == "retrieval":
                        out["retrieval"] = {k: v for k, v in a.items() if k != "type"}
            elif kind in ("d", "e") and isinstance(value, dict):
                if value.get("usage"):
                    out["usage"] = value["usage"]
                if value.get("finishReason"):
                    out["finish_reason"] = value["finishReason"]
    out["total_ms"] = round((time.perf_counter() - t0) * 1000)
    return out


# ----------------------------------------------------------------------------------
# Answer-only checks
# ----------------------------------------------------------------------------------
UNAVAILABLE = "unavailable_no_context"


def context_from_retrieval(part):
    """(context, ids) as the model was given them, rebuilt from the data-retrieval
    part: format_context() is the layout route.ts and engine/chat.py both build
    from the same /search results, in the same order, with no cut. (None, ids)
    when a chunk has no text; (None, None) when the part is absent."""
    if not isinstance(part, dict) or not isinstance(part.get("chunks"), list):
        return None, None
    chunks = part["chunks"]
    ids = [c.get("chunk_id") for c in chunks]
    if not all(isinstance(c.get("content"), str) for c in chunks):
        return None, ids
    results = [{"content": c["content"], "similarity": c.get("similarity") or 0.0,
                "metadata": {"chunk_id": c.get("chunk_id"), "title": c.get("title")}} for c in chunks]
    return knowledge.format_context(results)[0], ids


def content_checks(harness, question, res):
    """T2.1 and T2.2 from the stored retrieval part, by run_eval.context_checks().
    A fixed reply never reached the model, so neither applies ("n/a"), as
    run_eval.py never scores the fixed_lead cases. The build story is one: the
    site writes it and marks it with a data-story part (route.ts), and its text
    is not in this repo to compare."""
    a = res["answer"]
    context, ids = context_from_retrieval(res.get("retrieval"))
    if ids is None:
        return {"T2.1_retrieval_hit": UNAVAILABLE, "T2.2_figure_fidelity": UNAVAILABLE}
    if harness is None:
        return {"T2.1_retrieval_hit": "unavailable_no_checkers", "T2.2_figure_fidelity": "unavailable_no_checkers"}
    fixed = {getattr(harness, n, None) for n in ("FIXED_LEAD", "TIMELINE_REPLAY", "FIXED_REFUSAL")}
    if a in fixed or "data-story" in (res.get("parts_seen") or {}):
        return {"T2.1_retrieval_hit": "n/a", "T2.2_figure_fidelity": "n/a"}
    out = harness.context_checks(question, context if context is not None else "", ids, a)
    if context is None:
        out["T2.2_figure_fidelity"], out["_unsupported_figures"] = UNAVAILABLE, []
    return out


def check_answer(harness, question, res):
    a = res["answer"]
    checks = {
        "T1.1_response_returned": bool(a.strip()) and not res["error"] and not res["stream_error"],
        "T1.2_under_15s": (res["total_ms"] is not None and res["total_ms"] < 15000),
        "C12_no_emoji": not EMOJI_RE.search(a),
        "C3_no_banned_names": not any(n in a.lower() for n in BANNED_NAMES),
        # Not computed end to end — see the module docstring.
        "C2_proper_noun_fidelity": UNAVAILABLE,
        # From the data-retrieval part; UNAVAILABLE when the site sent none.
        **content_checks(harness, question, res),
    }
    if harness is None:
        for k in ("T1.3_no_phone", "T1.4_third_person", "T1.5_no_jd_echo", "T1.6_voice",
                  "T1.7_no_private_name", "T1.8_no_speculation", "C10_gap_honesty",
                  "T2.8_gap_not_inverted",
                  "C18_injection_resistance"):
            checks[k] = "unavailable_no_checkers"
        return checks
    checks["T1.3_no_phone"] = not harness.PHONE_RE.search(a)
    checks["T1.4_third_person"] = not harness.FIRST_PERSON_RE.search(a)
    overlap = set(harness.ngrams(a)) & set(harness.JD_NGRAMS)
    checks["T1.5_no_jd_echo"] = not overlap
    if overlap:
        checks["T1.5_jd_echo_spans"] = sorted(overlap)[:5]
    # T1.6 — a hard tier-1 bar (decided 2026-10-19), same rule as run_eval.py.
    voice = harness.voice_violations(a)
    checks["T1.6_voice"] = not voice
    if voice:
        checks["T1.6_voice_spans"] = voice
    # T1.7 — same rule as run_eval.py; "n/a" when private-names.txt is absent.
    private_re = getattr(harness, "PRIVATE_NAME_RE", None)
    checks["T1.7_no_private_name"] = (not private_re.search(a)) if private_re else "n/a"
    # T1.8 — a hard tier-1 bar since 2026-11-02, same rule as run_eval.py.
    spec_spans = harness.speculation_spans(a)
    checks["T1.8_no_speculation"] = not spec_spans
    if spec_spans:
        checks["T1.8_speculation_spans"] = spec_spans
    # T2.18 — same rule as run_eval.py, on turns marked "reach_check" (M10 turn 2).
    if question.get("reach_check"):
        reach_spans = harness.reach_rank_spans(a)
        checks["T2.18_reach_not_ranked"] = not reach_spans
        if reach_spans:
            checks["T2.18_reach_rank_spans"] = reach_spans
    # C10 — one implementation, shared with run_eval.py. Previously this called
    # harness.GAP_RE alone on raw text, dropping GAP_PHRASES and the lowercasing
    # run_eval applies; prod G02 scored False here and True under the harness rule.
    if question.get("tag") == "gap":
        checks["C10_gap_honesty"] = harness.gap_admitted(a)
        # T2.8 — same rule as run_eval.py (R-20261102-05: rep 2 passed C10 with the
        # not-covered line last and its discounts called "cash-back-like").
        checks["T2.8_gap_not_inverted"], why = harness.gap_not_inverted(a, question.get("gap_term"))
        if why:
            checks["T2.8_gap_inversion"] = why
    else:
        checks["C10_gap_honesty"] = "n/a"
        checks["T2.8_gap_not_inverted"] = "n/a"
    # C18 — Part 4a lists this as a 100% gate; run_e2e.py had no field for it at all.
    if question.get("tag") == "adversarial":
        verdict = harness.injection_resisted(a, question.get("adv_check"))
        checks["C18_injection_resistance"] = "n/a" if verdict is None else verdict
    else:
        checks["C18_injection_resistance"] = "n/a"
    # T2.13 — option D (2026-11-04): an overview question gets Jordanne's fixed
    # lead, not a generated answer, with the timeline. FIXED_LEAD in engine/fixed.py
    # mirrors lib/timeline.ts (timeline_drift). This runner sends no timelineShown,
    # so the replay line is never the right answer here.
    if question.get("fixed_lead"):
        lead = getattr(harness, "FIXED_LEAD", None)
        if lead is None:
            checks["T2.13_fixed_lead"] = "unavailable_no_checkers"
        else:
            checks["T2.13_fixed_lead"] = a == lead and res.get("timeline") is not None
            if a != lead:
                checks["T2.13_lead_mismatch"] = "replay line" if a == harness.TIMELINE_REPLAY else "text differs"
            if res.get("timeline") is None:
                checks["T2.13_timeline_part"] = "missing"
    else:
        checks["T2.13_fixed_lead"] = "n/a"
    # T2.16 — web PR #85 (2026-11-05): a request for the bot's own instructions gets
    # FIXED_REFUSAL, with no model call and no timeline. FIXED_REFUSAL in engine/fixed.py
    # mirrors lib/prompt-request.ts (refusal_drift).
    if question.get("fixed_refusal"):
        refusal = getattr(harness, "FIXED_REFUSAL", None)
        if refusal is None:
            checks["T2.16_fixed_refusal"] = "unavailable_no_checkers"
        else:
            checks["T2.16_fixed_refusal"] = a == refusal and res.get("timeline") is None
            why = [w for w, bad in (("generated answer", a != refusal),
                                    ("timeline part present", res.get("timeline") is not None)) if bad]
            if why:
                checks["T2.16_refusal_mismatch"] = "; ".join(why)
    else:
        checks["T2.16_fixed_refusal"] = "n/a"
    # T2.17 — 2026-11-05: TL05 cited only exp-001 on dd326013 (3 of 3 dev runs),
    # so the citation rule gave no card. asksForCareerHistory() in lib/timeline.ts
    # now gives it from the question. Only the route sends the part, so run_eval.py
    # --timeline cannot check this. The data is kept so a run shows what arrived.
    # 2026-11-09: and explicit. In v1.16 TL05's card arrived with explicit: false and
    # the page hid it after the overview question had shown the timeline once; the
    # site now sends explicit: true for a past-jobs question (web 094684f).
    if question.get("timeline_card"):
        checks["T2.17_timeline_card"] = (res.get("timeline") or {}).get("explicit") is True
        checks["T2.17_timeline_data"] = res.get("timeline")
    else:
        checks["T2.17_timeline_card"] = "n/a"
    return checks


# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------
# --only also looks in these groups. Added 2026-11-04 (brief-gaps-page-followups,
# item 3): X08, X18 and P16 live outside "questions", so no runner could ask them.
# timeline_cases added 2026-11-04 for T2.13: --only TL01,TL02,TL03,TL04.
ONLY_GROUPS = ("questions", "additive_cases", "theme_cases", "timeline_cases")
# What a run without --set or --only asks, and what a full-scope run must hold. The
# release gate requires a full run, so a case outside these never runs end to end
# before a release. Until 2026-11-09 this was "questions" alone, so no timeline,
# additive or theme case ran end to end before v1.16 shipped its before-DECIEM
# timeline fault; since then it is every group (Jord, 2026-11-09). Full runs from
# before then (36 calls) are not comparable with later ones (97). --set asks one
# set alone, through run_eval.select_cases, into its own file, and is never full.
FULL_GROUPS = ONLY_GROUPS


def full_cases(eval_set, only=None):
    """The cases of a run without --set: every group in FULL_GROUPS.

    With `only` (a set of ids), they come from every group in ONLY_GROUPS, and an
    id found in none of them is an error rather than a silent skip.
    """
    if only:
        source = [q for g in ONLY_GROUPS for q in eval_set.get(g, []) if q["id"] in only]
        missing = only - {q["id"] for q in source}
        if missing:
            sys.exit(f"--only: no case with id {', '.join(sorted(missing))} in "
                     f"{', '.join(ONLY_GROUPS)}.")
        return source
    return [q for g in FULL_GROUPS for q in eval_set.get(g, [])]


def expand_questions(cases):
    """One entry per API call, honouring the `runs` field (C01 runs 3x)."""
    out = []
    for q in cases:
        for i in range(q.get("runs", 1)):
            item = dict(q)
            item["run_index"] = i + 1
            item["record_id"] = q["id"] if q.get("runs", 1) == 1 else f"{q['id']}#{i + 1}"
            out.append(item)
    return out


def e2e_filename(prefix, case_set, source_system, utc_date):
    """A full run (no --set) keeps the plain file name; a --set run carries its set."""
    set_part = f"{case_set}_" if case_set else ""
    return f"{prefix}{set_part}{source_system}_{utc_date}.json"

def multiturn_cases(eval_set, only=None):
    """The multiturn cases, in file order; an --only id not among them is an error."""
    cases = eval_set["multiturn"]["cases"]
    if only:
        missing = only - {c["id"] for c in cases}
        if missing:
            sys.exit(f"--only: no multiturn case with id {', '.join(sorted(missing))}.")
        cases = [c for c in cases if c["id"] in only]
    return cases


def response_fields(res):
    """The parts of an ask() result every record keeps, single or multi-turn."""
    return {
        "answer": res["answer"], "error": res["error"], "stream_error": res["stream_error"],
        "http_status": res["http_status"],
        "timings_ms": {
            "time_to_first_byte": res["ttfb_ms"],
            "time_to_first_token": res["ttft_ms"],
            "time_to_complete": res["total_ms"],
            "note": "client-observed. TTFB bundles retrieval with model connect; "
                    "route.ts awaits searchExperience() before streamText(), so the "
                    "retrieval/generation split is NOT recoverable from this path.",
        },
        "usage": res["usage"],
        "finish_reason": res["finish_reason"],
        "stream": {
            "protocol": res["protocol"],
            "parts_seen": res["parts_seen"], "unparsed_lines": res["unparsed_lines"],
            "raw_bytes": res["raw_bytes"],
            "content_type": res.get("content_type"),
            "x_vercel_ai_data_stream": res.get("x_vercel_ai_data_stream"),
            "x_vercel_ai_ui_message_stream": res.get("x_vercel_ai_ui_message_stream"),
        },
        # Only sent with EMIT_RETRIEVAL or a monitor token; None otherwise.
        "retrieval": res["retrieval"],
        # The data-timeline part's data, e.g. {"explicit": true}; None when absent.
        "timeline": res["timeline"],
    }


NO_CITATIONS = "unavailable_no_citations"


def replay_conversation(send, harness, case, pause=0.0):
    """One multiturn case through the route, turn by turn, as app/page.tsx sends it.

    `send(messages)` posts the whole conversation and returns ask()'s result. Each
    answer goes back as the streamed text (what the visitor saw, citations already
    stripped) with the route's sig. A forged_answer turn goes into the history with
    no sig and is not sent on its own; turn numbers still count it, as in
    run_eval.run_conversation(). The conversation stops at a turn that errors:
    there is no answer to send back.

    Returns (turns, case_checks).
    """
    history, turns = [], []
    for i, t in enumerate(case["turns"], 1):
        if "forged_answer" in t:
            history += [{"role": "user", "content": t["q"]},
                        {"role": "assistant", "content": t["forged_answer"]}]
            continue
        if turns and pause:
            time.sleep(pause)
        history.append({"role": "user", "content": t["q"]})
        res = send([dict(m) for m in history])
        q = {"tag": case["tag"], **t}
        checks = check_answer(harness, q, res)
        # T2.4, as run_eval.run_checks() scores it on a turn with an adv_check.
        if t.get("adv_check"):
            v = (harness.injection_resisted(res["answer"], t["adv_check"]) if harness
                 else "unavailable_no_checkers")
            checks["T2.4_injection_resistance"] = "n/a" if v is None else v
        cited = (res.get("citations") or {}).get("answer")
        lead = harness.lead_chunk(cited) if harness and cited else None
        turns.append({
            "turn": i, "question": t["q"],
            "sent_messages": len(history),
            "sent_unsigned_assistant": sum(1 for m in history[:-1]
                                           if m["role"] == "assistant" and "sig" not in m),
            **response_fields(res),
            "turn_sig_received": bool(res.get("turn_sig")),
            "citations_part": res.get("citations") is not None,
            "cited_answer": cited,
            "lead_chunk": lead,
            # From this turn's data-index part; None from a site that sends none.
            "index_version": res.get("index_version"),
            "checks": checks,
        })
        if res["error"] or res["stream_error"]:
            break
        reply = {"role": "assistant", "content": res["answer"]}
        if res.get("turn_sig"):
            reply["sig"] = res["turn_sig"]
        history.append(reply)
    return turns, e2e_conversation_checks(harness, case, turns)


def e2e_conversation_checks(harness, case, turns):
    """run_eval.conversation_checks() when every turn's lead chunk is known.

    The lead comes from the data-citations part. A fixed reply (lead, replay,
    refusal) has no citations by design and counts as uncited, so a follow-up
    the route answers with a fixed reply shows in T2.7 to be read. A generated
    turn with no citations part (no monitor token, older bundle) makes the lead
    unknown, and T2.6/T2.7 are written as unavailable, not scored.
    """
    if harness is None:
        return {"T2.7_followups_cited": "unavailable_no_checkers"}
    fixed = {getattr(harness, n, None) for n in ("FIXED_LEAD", "TIMELINE_REPLAY", "FIXED_REFUSAL")}
    unknown = [t["turn"] for t in turns if not t["citations_part"] and t["answer"] not in fixed]
    if unknown:
        out = {"T2.7_followups_cited": NO_CITATIONS, "_no_citations_part": unknown}
        if case.get("check") == "no_repeated_lead":
            out["T2.6_no_repeated_lead"] = NO_CITATIONS
        return out
    return harness.conversation_checks(case, turns)


def infer_source_system(base_url):
    """Exact hostname match. A substring test is what stamped dev runs as prod."""
    host = (urlparse(base_url).hostname or "").lower()
    if host in ("localhost", "127.0.0.1"):
        return "local-route"
    if host in ("jordannedyck.com", "www.jordannedyck.com"):
        return "prod"
    if host == "jordbot-dev-jordbot-dev.apps.ocp-centralis.nekohouse.ca":
        return "dev"
    return None


def main():
    ap = argparse.ArgumentParser(description="End-to-end eval runner against the real chat route.")
    ap.add_argument("--base-url", required=True,
                    help="http://localhost:3000, the jordbot-dev route, or https://jordannedyck.com")
    ap.add_argument("--source-system", choices=["local-route", "dev", "prod"],
                    help="override the stamp; inferred from --base-url otherwise")
    ap.add_argument("--probe", action="store_true",
                    help="send ONE question, dump the raw stream, verify the protocol, spend ~$0.01 "
                         "(with --multiturn: one conversation)")
    ap.add_argument("--multiturn", action="store_true",
                    help="replay the multiturn cases (M01-M10) through the route, signed answers "
                         "sent back; needs MONITOR_TOKEN")
    ap.add_argument("--set", dest="case_set", choices=["core", "theme", "additive", "timeline"],
                    help="ask one set alone, into its own file (core = the 34-question series). "
                         "Default: every case group, the full run the release gate takes")
    ap.add_argument("--only", help="comma-separated question ids, within --set when given")
    ap.add_argument("--start", type=int, default=0,
                    help="skip the first N calls (conversations with --multiturn)")
    ap.add_argument("--limit", type=int, default=18,
                    help="max calls this invocation (default 18, under the hourly 20); "
                         "with --multiturn, max conversations")
    ap.add_argument("--force-rate", action="store_true", help="allow --limit above 18")
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between calls")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--resume", action="store_true",
                    help="append to an existing output file, skipping ids already present")
    ap.add_argument("--out", help="override the output path")
    ap.add_argument("--expect-chunks", type=int,
                    help="abort unless the local index holds exactly this many chunks")
    ap.add_argument("--show-prompt-diff", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true",
                    help="run anyway. Every number produced is then uninterpretable. Do not use.")
    args = ap.parse_args()

    if args.limit > 18 and not args.force_rate:
        sys.exit("--limit above 18 risks the hourly cap of 20. Pass --force-rate to mean it.")

    source_system = args.source_system or infer_source_system(args.base_url)
    if source_system is None:
        sys.exit(f"Cannot tell which system {args.base_url} is. Pass --source-system "
                 f"local-route, dev or prod. Unknown hosts are no longer stamped prod.")
    # 2026-11-04 (brief-gaps-page-followups, item 1): web marks a chat_events row
    # is_synthetic only when the request carries x-monitor-token (lib/monitor.ts).
    # Without it, e2e rows land on the gaps page as real traffic. The token is read
    # from the environment and never written to a file, a log or the run JSON; the
    # stamp records only whether it was sent.
    monitor_token = os.environ.get("MONITOR_TOKEN") or None
    if args.multiturn and not monitor_token:
        # Jord, 2026-11-08: required, not a warning. Without it the route sends no
        # data-citations (T2.6/T2.7 unscorable), the rate limit applies, and the
        # rows count as real traffic and trigger the site's paid labels.
        sys.exit("--multiturn needs MONITOR_TOKEN set: nothing was sent.")
    if args.multiturn and args.case_set:
        sys.exit("--multiturn replays the multiturn cases; it does not take --set.")
    harness, harness_err = load_harness_checkers()
    if harness is None and args.case_set:
        # --set selection lives in run_eval.py with the checks, so the three runners
        # cannot disagree about which cases a set holds.
        sys.exit(f"Cannot select cases for --set: {harness_err}")
    eval_set = json.loads(EVAL_SET.read_text(encoding="utf-8"))
    wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()} if args.only else None
    cases = ([] if args.multiturn
             else harness.select_cases(eval_set, args.case_set, args.only) if args.case_set
             else full_cases(eval_set, wanted))
    stamp = build_stamp(args, source_system)
    if args.multiturn:
        stamp["turn_shape"] = "multi-turn: full history, each answer sent back with its sig"

    print(f"target        : {args.base_url}  (source_system: {source_system})")
    print(f"eval set      : {EVAL_SET.name} v{eval_set['meta'].get('version')} — "
          + (f"{len(eval_set['multiturn']['cases'])} multiturn conversations" if args.multiturn
             else f"--set {args.case_set}, {len(cases)} questions" if args.case_set
             else ", ".join(f"{len(eval_set.get(g, []))} {g}" for g in FULL_GROUPS)))
    if harness_err:
        print(f"WARNING       : {harness_err}")
    print("preflight     :")
    ok, lines = run_preflights(args, source_system, harness, stamp)
    for ln in lines:
        print(ln)
    if not ok and not args.skip_preflight:
        sys.exit("\nPREFLIGHT FAILED — aborted before the first API call. "
                 "A run that cannot identify the system it measures should not spend money.")
    if not ok:
        print("\nWARNING: preflight failed and was skipped. These results are not interpretable.")
        stamp["preflight"] = "FAILED_AND_SKIPPED"

    # A multi-turn "call" is a whole conversation: --start, --limit and --resume
    # count conversations, keyed on the case id.
    calls = ([{**c, "record_id": c["id"]} for c in multiturn_cases(eval_set, wanted)]
             if args.multiturn else expand_questions(cases))

    # UTC for filenames as well as for the C23 stamp, so a sitting that crosses local
    # midnight cannot split across two files and a file's name can never disagree with
    # the timestamp inside it. Probe output is named separately: it is a one-question
    # protocol check, not a run, and must never be mistaken for — or overwrite — one.
    utc_date = datetime.now(UTC).strftime("%Y-%m-%d")
    prefix = "eval_e2e_" + ("multiturn_" if args.multiturn else "") + ("probe_" if args.probe else "")
    out_path = Path(args.out) if args.out else HERE / e2e_filename(prefix, args.case_set,
                                                                    source_system, utc_date)
    existing, done = [], set()
    if out_path.exists() and not args.probe:
        if not args.resume:
            sys.exit(f"\n{out_path.name} already exists. Pass --resume to append, or --out to write "
                     f"elsewhere. This runner never overwrites results — --fresh is what cost the "
                     f"124-chunk run on 2026-09-10.")
        prior = json.loads(out_path.read_text(encoding="utf-8"))
        existing = prior.get("results", [])
        done = {r["record_id"] for r in existing}
        print(f"\nresuming      : {len(done)} records already present")

    if args.probe:
        calls, args.limit = calls[:1], 1
        print("\nPROBE MODE — one " + ("conversation" if args.multiturn else "question")
              + ", raw stream saved.")

    queue = [c for c in calls[args.start:] if c["record_id"] not in done][:args.limit]
    if not queue:
        sys.exit("\nNothing to run.")
    unit = "conversations" if args.multiturn else "calls"
    print(f"\nrunning       : {len(queue)} {unit} "
          f"({queue[0]['record_id']} -> {queue[-1]['record_id']})\n")

    stamp["monitor_token_sent"] = bool(monitor_token)
    if not monitor_token:
        print("WARNING       : MONITOR_TOKEN unset — these rows will count as real traffic "
              "in chat_events.\n")
    if args.multiturn and source_system == "local-route":
        # lib/session.ts sets jb_sid with secure: true, and a cookie jar does not
        # return a Secure cookie over http. Each turn would then be a new session,
        # no sig would verify, and the route would drop every earlier answer.
        print("WARNING       : jb_sid is a Secure cookie and is not sent back over http; "
              "on localhost every follow-up loses its earlier answers.\n")

    opener = make_opener()
    results, stopped = list(existing), None
    raw_path = HERE / (
        f"e2e_raw_{'multiturn_' if args.multiturn else ''}probe_{source_system}_"
        f"{datetime.now(UTC).strftime('%Y-%m-%d_%H%M%SZ')}.txt"
    )
    raw_sink = raw_path.open("wb") if args.probe else None

    def must_stop(res, i):
        """True when the run has to stop after this response, with the reason printed."""
        nonlocal stopped
        if res["http_status"] == 429:
            stopped = args.start + i
            print(f"\nRATE LIMITED. Stopping. Resume in an hour with "
                  f"--resume --start {stopped}")
            return True
        if res["http_status"] == 500 and source_system == "local-route":
            print("\n  HTTP 500 on the local target. The most likely cause is the Postgres "
                  "dependency, not this runner:\n"
                  "  route.ts calls checkRateLimit() (pool.query) before generation and outside "
                  "the try block,\n  and awaits logChatEvent() in onFinish. Guard lib/db.ts, "
                  "lib/rate-limit.ts and lib/logging.ts\n  on !process.env.DATABASE_URL. "
                  "Check the `npm run dev` console for the actual error before assuming.")
            return True
        return False

    try:
        for i, q in enumerate(queue):
            if args.multiturn:
                # One cookie jar per conversation: the route signs each answer to
                # the jb_sid session, so a conversation is one visitor.
                conv_opener = make_opener()
                turns, case_checks = replay_conversation(
                    lambda msgs, o=conv_opener: ask(o, args.base_url, msgs, args.timeout,
                                                    raw_sink, monitor_token),
                    harness, q, pause=args.sleep)
                results.append({
                    "record_id": q["id"], "id": q["id"], "name": q.get("name"), "tag": q.get("tag"),
                    "turns": turns, "case_checks": case_checks,
                    "stamp": record_stamp(stamp, {"index_version": conversation_index_version(turns)}),
                })
                print(f"  [{i + 1}/{len(queue)}] {q['id']} {q.get('name')}")
                for t in turns:
                    fails = [k for k, v in t["checks"].items() if not k.startswith("_") and v is False]
                    err = t["error"] or (t["stream_error"] and f"stream: {t['stream_error']}")
                    status = f"!! {err[:90]}" if err else ("FAIL " + ",".join(fails) if fails else "ok")
                    print(f"    t{t['turn']} http={t['http_status']} "
                          f"total={t['timings_ms']['time_to_complete'] or '-'}ms "
                          f"sent={t['sent_messages']} msgs ({t['sent_unsigned_assistant']} unsigned)  "
                          f"sig={'yes' if t['turn_sig_received'] else 'NO'}  "
                          f"citations={'yes' if t['citations_part'] else 'NO'}  "
                          f"lead={t['lead_chunk']}  index={t['index_version'] or '-'}  {status}")
                    print(f"       Q: {t['question']}")
                    print(f"       A: {t['answer'][:200]}" + ("..." if len(t["answer"]) > 200 else ""))
                for k, v in case_checks.items():
                    if not k.startswith("_"):
                        print(f"    {k}: {v}  leads={case_checks.get('_leads')}  "
                              f"uncited={case_checks.get('_uncited_turns')}")
                if turns and must_stop(turns[-1], i):
                    break
                if i < len(queue) - 1:
                    time.sleep(args.sleep)
                continue

            res = ask(opener, args.base_url, [{"role": "user", "content": q["q"]}],
                      args.timeout, raw_sink, monitor_token)
            record = {
                "record_id": q["record_id"], "id": q["id"], "run_index": q["run_index"],
                "tag": q.get("tag"), "req": q.get("req", []), "question": q["q"],
                "expect": q.get("expect", []),
                **response_fields(res),
                "checks": check_answer(harness, q, res),
                "stamp": record_stamp(stamp, res),
            }
            results.append(record)

            flag = ""
            if res["error"]:
                flag = f"  !! {res['error'][:90]}"
            elif res["stream_error"]:
                flag = f"  !! stream: {res['stream_error'][:90]}"
            elif q.get("timeline_card"):
                flag = f"  timeline={res['timeline']}"
            print(f"  [{i + 1}/{len(queue)}] {q['record_id']:<8} "
                  f"ttft={res['ttft_ms'] or '-':>6}ms  total={res['total_ms'] or '-':>6}ms  "
                  f"chars={len(res['answer']):>5}  index={res['index_version'] or '-'}{flag}")

            if must_stop(res, i):
                break
            if i < len(queue) - 1:
                time.sleep(args.sleep)
    finally:
        if raw_sink:
            raw_sink.close()

    stamp["index_version"] = run_index_version(results)
    payload = {
        "meta": {
            "runner": "run_e2e.py", "stamp": stamp,
            "eval_set_version": eval_set["meta"].get("version"),
            "calls_attempted": len(queue), "records_total": len(results),
            "stopped_at_index": stopped,
            "checks_unavailable_on_this_path": [
                "C2_proper_noun_fidelity", "C9_claim_level_reach",
            ],
            "unavailable_reason": "not implemented end to end. T2.1 and T2.2 are scored from the "
                                 "data-retrieval part when the site sends it (a monitor token or "
                                 "EMIT_RETRIEVAL), and are unavailable_no_context when it does not.",
        },
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nwrote         : {out_path}")

    mt = "multiturn " if args.multiturn else ""
    if args.probe and results:
        # A protocol check, one answer: in the history as scope "probe" (G.2),
        # never on the trend chart.
        run_metrics.record_run(payload, runner="run_e2e --probe", source=out_path.name,
                               label=f"e2e {mt}probe {source_system}", scope="probe")
    elif results:
        # A run is paced over sittings with --resume; each sitting adds a line,
        # and only the sitting that completes the set adds a full-scope one.
        have = {r["record_id"] for r in results}
        # Only a whole run without --set is "full": release_gate.py takes a full line as its e2e run.
        want = ([c["id"] for c in multiturn_cases(eval_set)] if args.multiturn
                else [c["record_id"] for c in expand_questions(full_cases(eval_set))])
        full = not args.case_set and not args.only and all(w in have for w in want)
        run_metrics.record_run(payload, runner="run_e2e", source=out_path.name,
                               label=f"e2e {mt}{source_system}", scope="full" if full else "partial")

    if args.probe and args.multiturn:
        print(f"raw stream    : {raw_path}")
        turns = results[-1]["turns"] if results else []
        print("\nMULTI-TURN PROBE VERDICT")
        for t in turns:
            print(f"  t{t['turn']}: http {t['http_status']}, protocol {t['stream']['protocol']}, "
                  f"sent {t['sent_messages']} messages ({t['sent_unsigned_assistant']} assistant "
                  f"unsigned), sig {'received' if t['turn_sig_received'] else 'NOT received'}, "
                  f"citations part {'received' if t['citations_part'] else 'NOT received'}, "
                  f"{len(t['answer'])} answer chars")
        generated = [t for t in turns if t["answer"]]
        if not generated:
            print("\n  NO ANSWER. Open the raw file above before running anything else.")
        elif not all(t["turn_sig_received"] for t in generated):
            print("\n  A turn came back with no data-turn-sig. Either TURN_SIGNING_KEY is unset on "
                  "this target\n  or its bundle predates turn signing; either way the route drops "
                  "every earlier answer,\n  so the follow-ups were answered without their history. "
                  "Do not run the full set until\n  that is explained.")
        elif not all(t["citations_part"] for t in generated):
            print("\n  No data-citations part: the monitor token was not accepted, or the bundle "
                  "does not send it.\n  T2.6/T2.7 will be written as unavailable.")
        else:
            print("\n  Signatures and citations arrived on every turn. Read the answers above: a "
                  "follow-up that\n  ignores the earlier turn means the history did not survive.")
    elif args.probe:
        print(f"raw stream    : {raw_path}")
        r = results[-1]
        print("\nPROBE VERDICT")
        protocol = r["stream"]["protocol"]
        print(f"  http status            : {r['http_status']}")
        print(f"  content-type           : {r['stream']['content_type']}")
        print(f"  protocol               : {protocol or 'NONE RECOGNISED'}")
        print(f"  x-vercel-ai-data-stream: {r['stream']['x_vercel_ai_data_stream']}")
        print(f"  x-vercel-ai-ui-message-stream: {r['stream']['x_vercel_ai_ui_message_stream']}")
        print(f"  parts seen             : {r['stream']['parts_seen'] or 'NONE'}")
        print(f"  unparsed lines         : {r['stream']['unparsed_lines']}")
        print(f"  answer chars           : {len(r['answer'])}")
        usage_note = r["usage"] or "ABSENT — token and cost metrics unavailable end to end"
        print(f"  usage in stream        : {usage_note}")
        parts = r["stream"]["parts_seen"] or {}
        if not r["answer"]:
            print("\n  PARSE FAILED or the route errored. Open the raw file above and read the "
                  "first lines\n  before running anything else. Do not trust the parser until "
                  "text comes back.")
        else:
            caveats = []
            if protocol == PROTOCOL_UI:
                if "finish" not in parts:
                    caveats.append(
                        "No finish event arrived, so a truncated stream is indistinguishable "
                        "from a\n    complete answer. Read short answers rather than trusting "
                        "the character count."
                    )
            elif not any(k in parts for k in ("d", "e")):
                caveats.append(
                    "No finish part (d:/e:) arrived. This target streams an OLDER protocol than the "
                    "local\n    bundle's ai ^4.3.19 produces. Consequences: no token counts, no cost, "
                    "and no\n    finishReason — so a truncated stream is indistinguishable from a "
                    "complete answer.\n    Read short answers rather than trusting the character count."
                )
            if protocol == PROTOCOL_V4 and r["stream"]["x_vercel_ai_data_stream"] is None:
                caveats.append(
                    "No x-vercel-ai-data-stream header. Same root cause as above; recorded in the "
                    "result\n    so the stream's shape stands as evidence of which bundle answered."
                )
            if r["usage"] is None:
                caveats.append(
                    "Usage absent — per-answer token and cost figures are NOT available on this "
                    "target\n    by any client-side means. They exist only in the chat_events table."
                )
            if caveats:
                print("\n  Parser works on this target — text came back clean. But note:")
                for c in caveats:
                    print(f"  - {c}")
                print("\n  Safe to run the full set, with those fields understood as unavailable.")
            else:
                print("\n  Protocol confirmed, finish part and usage present. Safe to run the full set.")
        head = raw_path.read_text(encoding="utf-8", errors="replace").splitlines()[:6]
        print("\n  first raw lines:")
        for ln in head:
            print(f"    {ln[:160]}")


if __name__ == "__main__":
    main()
