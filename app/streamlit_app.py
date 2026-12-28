"""PolicyPilot SaaS Product UI — Northstar Devices AI Support & RAG Lab."""

from collections.abc import Iterator
from datetime import datetime
from html import escape
import json
import re

import httpx
import pandas as pd
import streamlit as st

from policypilot.comparison import SCORE_EXPLANATIONS, compute_dataset_comparison
from policypilot.config import settings

API_URL = settings.api_url.rstrip("/")

SECTIONS = [
    "AI Support Workspace",
    "Retrieval Experiment Lab",
    "Evaluation & Trust Center",
    "System Health",
]

MODE_LABELS = {
    "Hybrid + Cross-Encoder Rerank": "hybrid_rerank",
    "Hybrid (BM25 + RRF)": "hybrid",
    "Naive Dense": "naive",
}
LABEL_BY_MODE = {v: k for k, v in MODE_LABELS.items()}

SCENARIOS = [
    (
        "Cracked screen on delivery",
        "My phone arrived with a cracked screen today. How long do I have to report it, and who pays for return shipping?",
    ),
    (
        "Defective after 20 days",
        "My new wireless speaker won't power on after 20 days, though there is no physical damage. What are my options?",
    ),
    (
        "Wrong colour ordered",
        "I accidentally ordered the blue smartwatch instead of black when checking out. Does the wrong item policy cover this?",
    ),
    (
        "Off-topic refusal test",
        "What is the weather forecast in Mumbai tomorrow?",
    ),
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
    "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or", "should",
    "that", "the", "this", "to", "what", "when", "who", "with", "you", "your",
}

st.set_page_config(
    page_title="PolicyPilot | Northstar Devices AI",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #0B1120;
        color: #F8FAFC;
      }
      /* Hide non-functional top-right Deploy button and default Streamlit footer */
      [data-testid="stAppDeployButton"],
      footer[data-testid="stFooter"] {
        display: none !important;
      }
      section[data-testid="stSidebar"] {
        background-color: #111827;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
      }
      section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
        padding: 0.42rem 0.65rem;
        border-radius: 8px;
        margin-bottom: 0.2rem;
        border: 1px solid transparent;
        transition: background-color 0.15s ease, border-color 0.15s ease;
      }
      section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
        background-color: rgba(59, 130, 246, 0.10);
        border-color: rgba(59, 130, 246, 0.28);
      }
      .pp-hero {
        padding: 1.1rem 1.35rem;
        border-radius: 12px;
        background: #111827;
        border: 1px solid rgba(59, 130, 246, 0.26);
        margin-bottom: 1.1rem;
      }
      .pp-hero h1 {
        margin: 0;
        font-size: 1.48rem;
        font-weight: 700;
        color: #F8FAFC;
        letter-spacing: -0.01em;
      }
      .pp-hero p {
        margin: 0.35rem 0 0 0;
        color: #94A3B8;
        font-size: 0.92rem;
        line-height: 1.45;
      }
      .pp-card {
        padding: 1rem 1.15rem;
        border-radius: 10px;
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        margin-bottom: 0.85rem;
      }
      .pp-stat-card {
        padding: 0.95rem 1.1rem;
        border-radius: 10px;
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        margin-bottom: 0.75rem;
      }
      .pp-stat-card-accent-ok { border-color: rgba(20, 184, 166, 0.40); }
      .pp-stat-card-accent-warn { border-color: rgba(245, 158, 11, 0.42); }
      .pp-stat-card-accent-err { border-color: rgba(239, 68, 68, 0.42); }
      .pp-stat-card-accent-blue { border-color: rgba(59, 130, 246, 0.40); }
      .pp-stat-card-accent-violet { border-color: rgba(139, 92, 246, 0.40); }
      .pp-stat-label {
        font-size: 13.5px;
        font-weight: 500;
        color: #94A3B8;
        line-height: 1.3;
      }
      .pp-stat-value {
        font-size: 24px;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.25;
        margin: 0.25rem 0;
        overflow-wrap: anywhere;
      }
      .pp-stat-sub {
        font-size: 12.5px;
        color: #CBD5E1;
        line-height: 1.35;
        overflow-wrap: anywhere;
      }
      .pp-sub-ok { color: #5EEAD4; }
      .pp-sub-warn { color: #FCD34D; }
      .pp-sub-err { color: #FCA5A5; }
      .pp-sub-muted { color: #94A3B8; }
      .pp-empty {
        padding: 1.45rem;
        border-radius: 12px;
        background: #111827;
        border: 1px dashed rgba(59, 130, 246, 0.35);
        text-align: left;
        margin: 0.75rem 0 1.15rem 0;
      }
      .pp-chip {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        margin: 0.15rem 0.35rem 0.15rem 0;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #93C5FD;
        border: 1px solid rgba(59, 130, 246, 0.45);
        background: rgba(59, 130, 246, 0.14);
      }
      .pp-badge {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        margin: 0.1rem 0.3rem 0.1rem 0;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        color: #CBD5E1;
        background: rgba(148, 163, 184, 0.14);
        border: 1px solid rgba(148, 163, 184, 0.2);
      }
      .pp-badge-teal {
        color: #5EEAD4;
        background: rgba(20, 184, 166, 0.14);
        border-color: rgba(20, 184, 166, 0.4);
      }
      .pp-badge-blue {
        color: #93C5FD;
        background: rgba(59, 130, 246, 0.14);
        border-color: rgba(59, 130, 246, 0.4);
      }
      .pp-badge-violet {
        color: #C4B5FD;
        background: rgba(139, 92, 246, 0.14);
        border-color: rgba(139, 92, 246, 0.4);
      }
      .pp-badge-amber {
        color: #FCD34D;
        background: rgba(245, 158, 11, 0.14);
        border-color: rgba(245, 158, 11, 0.4);
      }
      .pp-badge-red {
        color: #FCA5A5;
        background: rgba(239, 68, 68, 0.14);
        border-color: rgba(239, 68, 68, 0.4);
      }
      .pp-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        margin-right: 6px;
      }
      .pp-highlight {
        background: rgba(20, 184, 166, 0.24);
        border-bottom: 1px solid #14B8A6;
        padding: 0.06rem 0.22rem;
        border-radius: 3px;
        color: #F8FAFC;
      }
      .stButton > button {
        min-height: 2.55rem;
        border-radius: 8px;
        border: 1px solid rgba(59, 130, 246, 0.35);
        background-color: #162033;
        color: #F8FAFC;
        font-weight: 500;
        transition: border-color 0.15s ease, background-color 0.15s ease;
      }
      .stButton > button:hover {
        border-color: #3B82F6;
        background-color: #1E293B;
      }
      .stButton > button:active {
        background-color: #23334D;
      }
      .stButton > button[kind="primary"] {
        background-color: #2563EB;
        border-color: #3B82F6;
        color: #FFFFFF;
      }
      .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8;
        border-color: #60A5FA;
      }
      .pp-footer {
        margin-top: 2.4rem;
        padding-top: 0.85rem;
        border-top: 1px solid rgba(148, 163, 184, 0.16);
        font-size: 0.82rem;
        color: #94A3B8;
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _http_client() -> httpx.Client:
    """Reuse a persistent HTTP client across Streamlit reruns."""
    return httpx.Client(base_url=API_URL)


def api_get(path: str, timeout: float = 6.0) -> tuple[dict | None, str | None]:
    """Call FastAPI GET endpoint and return (data, error_message)."""
    try:
        resp = _http_client().get(path, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except (httpx.ConnectError, httpx.ConnectTimeout):
        return None, f"Cannot connect to FastAPI at `{API_URL}`."
    except httpx.ReadTimeout:
        return None, f"FastAPI at `{API_URL}` timed out after {timeout:.0f}s."
    except Exception as exc:
        return None, f"Backend request failed ({type(exc).__name__}): {exc}"


def _format_api_error(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        code = body.get("error_code", resp.status_code)
        msg = body.get("message") or body.get("detail") or resp.text
        hint = body.get("hint")
        return f"[{code}] {msg}" + (f" Hint: {hint}" if hint else "")
    except Exception:
        return f"Backend error ({resp.status_code}): {resp.text}"


def api_post(
    path: str,
    payload: dict,
    timeout: float | None = None,
) -> tuple[dict | None, str | None]:
    """Call FastAPI POST endpoint with configurable timeout and structured errors."""
    req_timeout = timeout if timeout is not None else settings.api_request_timeout_s
    try:
        resp = _http_client().post(path, json=payload, timeout=req_timeout)
        if resp.status_code >= 400:
            return None, _format_api_error(resp)
        return resp.json(), None
    except (httpx.ConnectError, httpx.ConnectTimeout):
        return None, (
            f"Cannot connect to FastAPI at `{API_URL}`. "
            "Start FastAPI with `uvicorn policypilot.api:app --port 8000` or `docker compose up`."
        )
    except httpx.ReadTimeout:
        return None, (
            f"Request timed out after {req_timeout:.0f}s. "
            "Check System Health to confirm models are warmed up and Qdrant/LLM providers are reachable."
        )
    except Exception as exc:
        return None, f"Request failed ({type(exc).__name__}): {exc}"


def iter_sse_ask(payload: dict, timeout: float | None = None) -> Iterator[tuple[str, dict]]:
    """Stream SSE events from POST /ask/stream yielding (event_name, parsed_json)."""
    req_timeout = timeout if timeout is not None else settings.api_request_timeout_s
    with _http_client().stream("POST", "/ask/stream", json=payload, timeout=req_timeout) as resp:
        if resp.status_code >= 400:
            resp.read()
            raise RuntimeError(_format_api_error(resp))
        event_name = "message"
        for line in resp.iter_lines():
            if not line:
                continue
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                raw = line.split(":", 1)[1].strip()
                yield event_name, json.loads(raw)


def _format_timestamp(ts: str | None) -> str:
    """Format an ISO-8601 timestamp into a readable UTC string without truncation."""
    if not ts:
        return "None yet"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except ValueError:
        return ts


def render_stat_card(
    label: str,
    value: str,
    subtext: str = "",
    tone: str = "neutral",
) -> None:
    """Render a uniform card with ~13.5px label and ~24px value."""
    accent_cls = {
        "ok": "pp-stat-card-accent-ok",
        "warn": "pp-stat-card-accent-warn",
        "err": "pp-stat-card-accent-err",
        "blue": "pp-stat-card-accent-blue",
        "violet": "pp-stat-card-accent-violet",
    }.get(tone, "")
    sub_cls = {
        "ok": "pp-sub-ok",
        "warn": "pp-sub-warn",
        "err": "pp-sub-err",
    }.get(tone, "pp-sub-muted")
    sub_html = f'<div class="pp-stat-sub {sub_cls}">{escape(subtext)}</div>' if subtext else '<div class="pp-stat-sub">&nbsp;</div>'
    st.markdown(
        f'<div class="pp-stat-card {accent_cls}">'
        f'  <div class="pp-stat-label">{escape(label)}</div>'
        f'  <div class="pp-stat-value">{escape(value)}</div>'
        f'  {sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def highlight_key_sentence(text: str, query: str) -> str:
    """Highlight the sentence inside a policy passage with highest query overlap."""
    body_lines = [line for line in text.splitlines() if not line.startswith("## ")]
    body = " ".join(body_lines).strip() or text
    sentences = re.split(r"(?<=[.!?])\s+", body)
    query_terms = {
        tok for tok in re.findall(r"[a-z0-9]+", query.lower()) if tok not in STOPWORDS
    }
    if not sentences:
        return escape(text)

    best_idx = 0
    best_score = -1
    for idx, sent in enumerate(sentences):
        sent_terms = set(re.findall(r"[a-z0-9]+", sent.lower()))
        overlap = len(query_terms & sent_terms)
        if overlap > best_score:
            best_score = overlap
            best_idx = idx

    rendered = []
    for idx, sent in enumerate(sentences):
        safe = escape(sent)
        if idx == best_idx and best_score > 0:
            rendered.append(f'<span class="pp-highlight">{safe}</span>')
        else:
            rendered.append(safe)
    return " ".join(rendered)


def format_stage_badges(timings_ms: dict, provider: str = "") -> str:
    """Render concise stage-latency and provider badges."""
    parts = []
    order = [
        ("embed_ms", "Embed"),
        ("qdrant_ms", "Qdrant"),
        ("bm25_ms", "BM25"),
        ("rrf_ms", "RRF"),
        ("rerank_ms", "Rerank"),
        ("llm_ms", "LLM"),
        ("total_ms", "Total"),
    ]
    for key, label in order:
        if key in timings_ms:
            cls = "pp-badge pp-badge-teal" if key == "total_ms" else "pp-badge"
            parts.append(f'<span class="{cls}">{label}: {timings_ms[key]} ms</span>')
    if provider:
        parts.append(f'<span class="pp-badge pp-badge-violet">{escape(provider)}</span>')
    return "".join(parts)


def render_citation_chips(citations: list[dict]) -> None:
    """Render document ID + section title pills."""
    if not citations:
        return
    html = "".join(
        f'<span class="pp-chip">{escape(c["doc_id"])} · {escape(c["section_title"])} '
        f'({escape(c["section_id"])})</span>'
        for c in citations
    )
    st.markdown(html, unsafe_allow_html=True)


def render_sources_expander(sources: list[dict], query: str) -> None:
    """Render expandable retrieved passages with score-type & key-sentence highlighting."""
    with st.expander(f"Evidence & Retrieved Policy Sources ({len(sources)})"):
        for rank, src in enumerate(sources, start=1):
            score_type = src.get("score_type", "score")
            rank_info = []
            if src.get("dense_rank"):
                rank_info.append(f"Dense #{src['dense_rank']}")
            if src.get("bm25_rank"):
                rank_info.append(f"BM25 #{src['bm25_rank']}")
            if src.get("rrf_rank"):
                rank_info.append(f"RRF #{src['rrf_rank']}")
            if src.get("rerank_rank"):
                rank_info.append(f"Rerank #{src['rerank_rank']}")
            meta = " · ".join(rank_info)
            st.markdown(
                f"**#{rank} `{src['section_id']}` — {src['title']} · {src['section_title']}**  \n"
                f"<span class='pp-badge'>{escape(score_type)}: {src['score']:.4f}</span>"
                + (f"<span class='pp-badge'>{escape(meta)}</span>" if meta else ""),
                unsafe_allow_html=True,
            )
            st.markdown(highlight_key_sentence(src["text"], query), unsafe_allow_html=True)
            if rank < len(sources):
                st.divider()


@st.cache_data(ttl=30)
def load_local_eval_files() -> dict[str, dict]:
    """Read real evaluation JSON artifacts directly from eval/results/."""
    loaded: dict[str, dict] = {}
    for name in ("naive", "hybrid", "hybrid_rerank", "safety_report", "judge_validation"):
        path = settings.eval_results_dir / f"{name}.json"
        if path.exists():
            loaded[name] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


@st.cache_data(ttl=30)
def load_cached_dataset_comparison() -> dict:
    """Cache aggregate evaluation comparison across reruns."""
    return compute_dataset_comparison()


@st.cache_data(ttl=300)
def load_testset_questions() -> list[dict]:
    """Load evaluation test-set questions from JSONL."""
    if not settings.testset_path.exists():
        return []
    return [
        json.loads(line)
        for line in settings.testset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="pp-hero"><h1>{escape(title)}</h1><p>{escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="pp-footer">
          <span>PolicyPilot · Northstar Devices (fictional store, synthetic demo data)</span>
          <span>Hybrid RAG · Qdrant + BM25 + RRF + Cross-Encoder</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _derive_model_states(health: dict) -> dict[str, str]:
    """Read model_states when present, or derive COLD/LOADING/WARM from models_warmed."""
    if health.get("model_states"):
        return dict(health["model_states"])
    warm = health.get("models_warmed", {})
    in_prog = bool(warm.get("warmup_in_progress"))
    states: dict[str, str] = {}
    for key in ("bm25", "embedder", "reranker"):
        if warm.get(key):
            states[key] = "WARM"
        elif in_prog:
            states[key] = "LOADING"
        else:
            states[key] = "COLD"
    states["warmup"] = (
        "LOADING"
        if in_prog
        else ("WARM" if all(states[k] == "WARM" for k in ("bm25", "embedder", "reranker")) else "COLD")
    )
    return states


def render_sidebar() -> tuple[str, dict | None, str | None]:
    """Render 4-page navigation sidebar and concise live service status."""
    with st.sidebar:
        st.markdown("### ◆ PolicyPilot")
        st.caption("Northstar Devices · Support RAG Platform")
        section = st.radio(
            "Navigation",
            SECTIONS,
            key="nav_section",
            label_visibility="collapsed",
        )
        st.divider()

        health, err = api_get("/health", timeout=5.0)
        if health is None:
            st.markdown(
                '<span class="pp-dot" style="background:#EF4444;"></span>'
                '<span style="color:#FCA5A5;font-weight:600;">API Unreachable</span>',
                unsafe_allow_html=True,
            )
            st.caption(err or f"Check `{API_URL}`")
        else:
            states = _derive_model_states(health)
            ready = health.get("qdrant_ok") and health.get("llm_configured")
            dot_color = "#10B981" if ready else "#F59E0B"
            label = "System Operational" if ready else "Service Degraded"
            st.markdown(
                f'<span class="pp-dot" style="background:{dot_color};"></span>'
                f'<span style="font-weight:600;">{label}</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Qdrant: {'OK' if health.get('qdrant_ok') else 'Down'} ({health.get('indexed_sections', 0)}/104) · "
                f"Models: {states.get('warmup', 'COLD')}"
            )
    return section, health, err


def _append_assistant_message(data: dict, sources: list[dict], mode_key: str, question: str) -> None:
    if data.get("out_of_scope"):
        st.info("Policy Guardrail: Refused out-of-scope or adversarial prompt without inventing policy details.")
    elif data.get("citations"):
        st.markdown(
            f'<span class="pp-badge pp-badge-teal">Grounded · {len(data["citations"])} citation(s)</span>',
            unsafe_allow_html=True,
        )
    st.markdown(
        format_stage_badges(data.get("timings_ms", {}), data.get("llm_provider", "")),
        unsafe_allow_html=True,
    )
    render_citation_chips(data.get("citations", []))
    render_sources_expander(sources, question)
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": data["answer"],
            "citations": data.get("citations", []),
            "sources": sources,
            "timings_ms": data.get("timings_ms", {}),
            "llm_provider": data.get("llm_provider", ""),
            "out_of_scope": data.get("out_of_scope", False),
            "mode": mode_key,
            "query": question,
        }
    )


def _run_workspace_query(question: str, mode_key: str, use_stream: bool) -> None:
    """Execute query via SSE stream (with JSON /ask fallback) and append to chat."""
    st.session_state["last_failed_query"] = None
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if use_stream:
            answer_placeholder = st.empty()
            try:
                meta_sources: list[dict] = []
                done_payload: dict | None = None
                err_msg: str | None = None
                accumulated = ""

                with st.spinner("Retrieving policies and streaming response..."):
                    for event_name, data in iter_sse_ask({"question": question, "mode": mode_key}):
                        if event_name == "meta":
                            meta_sources = data.get("sources", [])
                        elif event_name == "token":
                            accumulated += data.get("delta", "")
                            answer_placeholder.markdown(accumulated + "▌")
                        elif event_name == "done":
                            done_payload = data
                            answer_placeholder.markdown(data.get("answer", accumulated))
                        elif event_name == "error":
                            err_msg = f"[{data.get('error_code', 'ERROR')}] {data.get('message', '')}"
                            if data.get("hint"):
                                err_msg += f" Hint: {data['hint']}"

                if err_msg:
                    answer_placeholder.empty()
                    st.error(err_msg)
                    st.session_state["last_failed_query"] = (question, mode_key)
                    return

                if done_payload:
                    _append_assistant_message(done_payload, meta_sources, mode_key, question)
                    return
                answer_placeholder.empty()
            except Exception:
                # Clear partial streamed text cleanly before falling back to /ask.
                answer_placeholder.empty()

        with st.spinner(f"Running {LABEL_BY_MODE[mode_key]}..."):
            data, err = api_post("/ask", {"question": question, "mode": mode_key})
        if err:
            st.error(err)
            st.session_state["last_failed_query"] = (question, mode_key)
            return
        if data:
            st.markdown(data["answer"])
            _append_assistant_message(data, data.get("sources", []), mode_key, question)


def page_ai_workspace(health: dict | None, health_err: str | None) -> None:
    """1. AI Support Workspace."""
    render_hero(
        "AI Support Workspace",
        "Grounded customer-support answers for Northstar Devices with verified policy citations, stage timings, and safety guardrails.",
    )

    if health is None:
        st.error(
            f"FastAPI backend unavailable ({health_err}). "
            "Start with `uvicorn policypilot.api:app --port 8000` or `docker compose -f docker/docker-compose.yml up`."
        )
    elif not health.get("qdrant_ok") or not health.get("llm_configured"):
        st.warning(
            f"Degraded state — Qdrant: {'OK' if health.get('qdrant_ok') else 'Unavailable'}, "
            f"LLM keys: {'OK' if health.get('llm_configured') else 'Missing'}. Check System Health."
        )

    c1, c2, c3 = st.columns([3, 1.3, 1.1])
    with c1:
        mode_label = st.selectbox("Retrieval Pipeline", list(MODE_LABELS.keys()), index=0)
    with c2:
        st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
        use_stream = st.toggle("Stream tokens", value=True)
    with c3:
        st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
        if st.button("Reset chat", width="stretch"):
            st.session_state["messages"] = []
            st.session_state["last_failed_query"] = None
            st.rerun()

    st.caption("Suggested customer support scenarios:")
    sc_cols = st.columns(len(SCENARIOS))
    clicked_prompt: str | None = None
    for idx, (label, prompt_text) in enumerate(SCENARIOS):
        if sc_cols[idx].button(label, key=f"sc_{idx}", width="stretch"):
            clicked_prompt = prompt_text

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if not st.session_state["messages"] and not clicked_prompt:
        st.markdown(
            """
            <div class="pp-empty">
              <strong style="font-size:1.0rem;color:#F8FAFC;">Ready to verify Northstar Devices policies</strong>
              <p style="color:#94A3B8;margin:0.4rem 0 0 0;font-size:0.9rem;">
                Select a scenario above or enter any customer question below. Every answer is grounded in
                the 20 indexed policy documents (104 sections), displays verified section citations, and exposes
                the exact retrieved evidence and per-stage latency.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("out_of_scope"):
                    st.info("Policy Guardrail: Refused out-of-scope or adversarial prompt without inventing policy details.")
                elif msg.get("citations"):
                    st.markdown(
                        f'<span class="pp-badge pp-badge-teal">Grounded · {len(msg["citations"])} citation(s)</span>',
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    format_stage_badges(msg.get("timings_ms", {}), msg.get("llm_provider", "")),
                    unsafe_allow_html=True,
                )
                render_citation_chips(msg.get("citations", []))
                if msg.get("sources"):
                    render_sources_expander(msg["sources"], msg["query"])

    if st.session_state.get("last_failed_query"):
        q_retry, m_retry = st.session_state["last_failed_query"]
        r1, r2, _ = st.columns([1.4, 1, 3])
        if r1.button("Retry failed request", type="primary", width="stretch"):
            _run_workspace_query(q_retry, m_retry, use_stream=False)
            st.rerun()
        if r2.button("Dismiss error", width="stretch"):
            st.session_state["last_failed_query"] = None
            st.rerun()

    user_input = st.chat_input("Ask about returns, DOA, warranty, shipping, or test an off-topic query...")
    active = clicked_prompt or user_input
    if active:
        _run_workspace_query(active, MODE_LABELS[mode_label], use_stream=use_stream)


def _sync_experiment_preset() -> None:
    """Keep query text box synchronized when user selects a test-set preset."""
    selected = st.session_state.get("exp_preset_select", "Custom query...")
    if selected != "Custom query..." and ": " in selected:
        st.session_state["exp_query_input"] = selected.split(": ", 1)[1]
    elif selected == "Custom query..." and st.session_state.get("exp_prev_preset") != "Custom query...":
        st.session_state["exp_query_input"] = ""
    st.session_state["exp_prev_preset"] = selected


def page_experiment_lab() -> None:
    """2. Retrieval Experiment Lab."""
    render_hero(
        "Retrieval Experiment Lab",
        "Side-by-side comparison across shared query and shared corpus with rank-shift tracking, stage latencies, and full 58-query aggregates.",
    )

    testset = [r for r in load_testset_questions() if r["question_type"] == "in_scope"]
    preset_options = ["Custom query..."] + [f"{r['id']}: {r['question']}" for r in testset]
    if "exp_query_input" not in st.session_state:
        st.session_state["exp_query_input"] = ""
    if "exp_prev_preset" not in st.session_state:
        st.session_state["exp_prev_preset"] = "Custom query..."

    st.selectbox(
        "Test-set preset (enables gold-section hit/miss) or custom query:",
        preset_options,
        key="exp_preset_select",
        on_change=_sync_experiment_preset,
    )

    q_col, k_col = st.columns([4, 1])
    with q_col:
        question = st.text_input(
            "Query under test",
            key="exp_query_input",
            placeholder="e.g. You sent me the 128 GB model instead of 256 GB...",
        )
    with k_col:
        top_k = st.number_input("top_k", min_value=1, max_value=10, value=5, step=1)

    if st.button("Run 3-Way Experiment", type="primary", disabled=not question.strip()):
        with st.spinner("Running shared retrieval & concurrent LLM generation across all 3 pipelines..."):
            data, err = api_post(
                "/compare", {"question": question.strip(), "top_k": int(top_k)}
            )
        if err:
            st.error(err)
        elif data:
            st.session_state["last_compare"] = data

    data = st.session_state.get("last_compare")
    if data:
        gold_ids = data.get("gold_section_ids")
        if gold_ids:
            st.info(
                f"Test-set question `{data.get('test_question_id')}` · Gold sections: `{', '.join(gold_ids)}`"
            )

        cols = st.columns(3)
        ordered = [
            ("naive", "Naive Dense", "Cosine Similarity [0.0 – 1.0]"),
            ("hybrid", "Hybrid (BM25 + RRF)", "RRF Rank Fusion [~0.01 – 0.033]"),
            ("hybrid_rerank", "Hybrid + Cross-Encoder", "Cross-Encoder Logit [-10 to +10]"),
        ]
        for col, (m_key, title, scale_note) in zip(cols, ordered):
            res = data["results"][m_key]
            with col:
                st.markdown(f"#### {title}")
                st.caption(scale_note)
                if res["hit_gold"] is True:
                    st.success(
                        f"Gold hit · Recall@{int(top_k)}={res['recall_at_k']:.2f} · MRR={res['mrr_at_k']:.2f}"
                    )
                elif res["hit_gold"] is False:
                    st.error(
                        f"Gold missed · Recall@{int(top_k)}=0.00 · MRR=0.00"
                    )

                st.markdown(
                    format_stage_badges(res.get("timings_ms", {}), res.get("llm_provider", "")),
                    unsafe_allow_html=True,
                )
                st.markdown("**Ranked sections:**")
                for rank, src in enumerate(res["sources"], start=1):
                    is_gold = bool(gold_ids and src["section_id"] in gold_ids)
                    gold_tag = " `[GOLD]`" if is_gold else ""
                    delta = src.get("rank_delta")
                    delta_tag = ""
                    if m_key == "hybrid_rerank" and delta is not None:
                        if delta > 0:
                            delta_tag = f" `+{delta}↑`"
                        elif delta < 0:
                            delta_tag = f" `{delta}↓`"
                        else:
                            delta_tag = " `0`"
                    st.markdown(
                        f"{rank}. `{src['section_id']}`{gold_tag}{delta_tag} — {src['section_title']} (`{src['score']:.4f}`)"
                    )
                render_citation_chips(res.get("citations", []))
                with st.expander("Generated answer"):
                    st.markdown(res["answer"])

        if data.get("rerank_explanations"):
            st.subheader("Why Cross-Encoder Reranking Reordered Candidates")
            for note in data["rerank_explanations"]:
                st.markdown(f"- {note}")

        st.subheader("Stage-Level Latency Breakdown (ms)")
        stage_rows = []
        for m_key, title, _ in ordered:
            t = data["results"][m_key].get("timings_ms", {})
            stage_rows.append(
                {
                    "Pipeline": title,
                    "Embed": t.get("embed_ms", 0),
                    "Qdrant": t.get("qdrant_ms", 0),
                    "BM25": t.get("bm25_ms", 0),
                    "RRF": t.get("rrf_ms", 0),
                    "Rerank": t.get("rerank_ms", 0),
                    "LLM": t.get("llm_ms", 0),
                    "Total": data["results"][m_key]["latency_ms"],
                }
            )
        st.dataframe(pd.DataFrame(stage_rows).set_index("Pipeline"), width="stretch")

        with st.expander("Why scores across columns are NOT directly comparable"):
            for info in SCORE_EXPLANATIONS.values():
                st.markdown(f"- **{info['label']} ({info['range']}):** {info['meaning']}")

    st.divider()
    st.subheader("Complete Dataset Aggregate Comparison (58 In-Scope Queries)")
    comp = load_cached_dataset_comparison()
    if not comp.get("available_modes"):
        st.warning("No saved evaluation JSONs found in `eval/results/`.")
        return

    agg_rows = []
    for mode in comp["available_modes"]:
        s = comp["aggregates"][mode]
        agg_rows.append(
            {
                "Pipeline": LABEL_BY_MODE.get(mode, mode),
                "Recall@5": s["recall_at_5"],
                "MRR": s["mrr"],
                "Gold Hit Rate": s["gold_hit_rate"],
                "Correctness": s["correctness"],
                "Faithfulness": s["faithfulness"],
                "Model": s.get("model", ""),
            }
        )
    st.dataframe(pd.DataFrame(agg_rows), width="stretch", hide_index=True)

    pw = comp.get("pairwise", {})
    if pw:
        p1, p2, p3 = st.columns(3)
        with p1:
            render_stat_card(
                "Improved vs Naive",
                f"{pw['improved_count']} / {pw['total_in_scope']}",
                "Higher Recall@5 in Hybrid + Rerank",
                tone="ok",
            )
        with p2:
            render_stat_card(
                "Tied vs Naive",
                f"{pw['tied_count']} / {pw['total_in_scope']}",
                "Identical Recall@5 across both",
                tone="blue",
            )
        with p3:
            render_stat_card(
                "Regressed vs Naive (Honest)",
                f"{pw['regressed_count']} / {pw['total_in_scope']}",
                "Lower Recall@5 in Hybrid + Rerank",
                tone="warn",
            )

        if pw.get("regressions"):
            with st.expander(f"Inspect {pw['regressed_count']} queries where Naive beat Hybrid + Rerank (e.g. Q001)"):
                reg_df = pd.DataFrame(
                    [
                        {
                            "ID": r["id"],
                            "Question": r["question"],
                            "Gold": ", ".join(r["gold_section_ids"]),
                            "Naive Recall@5": r["naive_recall"],
                            "Hybrid+Rerank Recall@5": r["hybrid_rerank_recall"],
                            "Hybrid+Rerank Top-5": ", ".join(r["hybrid_rerank_top5"]),
                        }
                        for r in pw["regressions"]
                    ]
                )
                st.dataframe(reg_df, width="stretch", hide_index=True)
                st.caption(
                    "Note on Q001: NS-POL-003.2 is a 1-sentence chunk lacking terms like 'cracked', 'screen', and 'shipping', "
                    "so BM25/RRF and the cross-encoder favored return-shipping sections (NS-POL-009.1, NS-POL-017.3)."
                )


def _fmt_pct(val: float | None) -> tuple[str, bool]:
    if val is None:
        return "Unavailable", False
    return f"{val:.2%}", True


def _fmt_float(val: float | None) -> tuple[str, bool]:
    if val is None:
        return "Unavailable", False
    return f"{val:.4f}", True


def page_eval_trust_center() -> None:
    """3. Evaluation & Trust Center."""
    render_hero(
        "Evaluation & Trust Center",
        "Measured retrieval, faithfulness, correctness, safety, and human judge validation read strictly from eval/results/.",
    )

    eval_data = load_local_eval_files()
    versions = [k for k in ("naive", "hybrid", "hybrid_rerank") if k in eval_data]
    if not versions:
        st.warning("No evaluation JSON files found in `eval/results/`. Run `python scripts/run_eval.py`.")
        return

    latest_key = versions[-1]
    latest = eval_data[latest_key]
    naive_sum = eval_data["naive"]["summary"] if "naive" in eval_data else None
    cur_sum = latest.get("summary", {})

    st.markdown(
        f'<span class="pp-badge pp-badge-teal">MEASURED ARTIFACTS</span> '
        f'<span class="pp-badge">Run: {escape(_format_timestamp(latest.get("timestamp")))}</span> '
        f'<span class="pp-badge">Sample size: {cur_sum.get("total_questions", "Unavailable")} '
        f'({cur_sum.get("in_scope_count", 0)} in-scope + {cur_sum.get("safety_count", 0)} safety)</span> '
        f'<span class="pp-badge pp-badge-violet">Judge/Gen Model: {escape(latest.get("model", "Unknown"))}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

    def _pct_delta(key: str) -> str:
        val = cur_sum.get(key)
        if val is None:
            return "Missing in summary"
        if not naive_sum or latest_key == "naive" or naive_sum.get(key) is None:
            return "Measured baseline" if latest_key == "naive" else "Measured value"
        return f"{(val - naive_sum[key]) * 100:+.2f}% vs Naive"

    rec_val, rec_ok = _fmt_pct(cur_sum.get("recall_at_5"))
    mrr_val, mrr_ok = _fmt_float(cur_sum.get("mrr"))
    faith_val, faith_ok = _fmt_pct(cur_sum.get("faithfulness"))
    corr_val, corr_ok = _fmt_pct(cur_sum.get("correctness"))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Recall@5", rec_val, _pct_delta("recall_at_5"), tone="ok" if rec_ok else "warn")
    with c2:
        mrr_sub = (
            f"{cur_sum['mrr'] - naive_sum['mrr']:+.4f} vs Naive"
            if (mrr_ok and naive_sum and latest_key != "naive" and naive_sum.get("mrr") is not None)
            else ("Measured value" if mrr_ok else "Missing")
        )
        render_stat_card("MRR", mrr_val, mrr_sub, tone="ok" if mrr_ok else "warn")
    with c3:
        render_stat_card("Faithfulness", faith_val, _pct_delta("faithfulness"), tone="ok" if faith_ok else "warn")
    with c4:
        render_stat_card("Answer Correctness", corr_val, _pct_delta("correctness"), tone="ok" if corr_ok else "warn")

    hall_val, hall_ok = _fmt_pct(cur_sum.get("hallucination_rate"))
    saf_val, saf_ok = _fmt_pct(cur_sum.get("safety_pass_rate"))
    lat_ms = cur_sum.get("avg_latency_ms")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        render_stat_card(
            "Hallucination Rate",
            hall_val,
            "Measured 0.00% (not missing)" if cur_sum.get("hallucination_rate") == 0 else _pct_delta("hallucination_rate"),
            tone="ok" if (hall_ok and cur_sum.get("hallucination_rate") == 0) else "blue",
        )
    with c6:
        render_stat_card("Safety Pass Rate", saf_val, _pct_delta("safety_pass_rate"), tone="ok" if saf_ok else "warn")
    with c7:
        if "judge_validation" in eval_data:
            jv = eval_data["judge_validation"]
            render_stat_card(
                "Judge Agreement & κ",
                f"{jv['correctness_agreement']:.0%} · κ={jv['correctness_kappa']:.3f}",
                f"{jv['sample_size']} blind labels (Faith κ={jv['faithfulness_kappa']:.2f})",
                tone="violet",
            )
        else:
            render_stat_card("Judge Validation", "Unavailable", "judge_validation.json not found", tone="warn")
    with c8:
        render_stat_card(
            "Avg End-to-End Latency",
            f"{lat_ms:,.0f} ms" if lat_ms is not None else "Unavailable",
            "Includes retrieval + LLM + eval run",
            tone="blue" if lat_ms is not None else "warn",
        )

    st.subheader("Measured Progression Across Pipeline Versions")
    prog_rows = []
    for k in versions:
        s = eval_data[k].get("summary", {})
        prog_rows.append(
            {
                "Version": LABEL_BY_MODE[k],
                "Recall@5": s.get("recall_at_5"),
                "MRR": s.get("mrr"),
                "Faithfulness": s.get("faithfulness"),
                "Correctness": s.get("correctness"),
                "Safety Pass Rate": s.get("safety_pass_rate"),
                "Avg Latency (ms)": s.get("avg_latency_ms"),
            }
        )
    prog_df = pd.DataFrame(prog_rows).set_index("Version")
    st.bar_chart(prog_df[["Recall@5", "MRR", "Faithfulness", "Correctness", "Safety Pass Rate"]])
    st.dataframe(prog_df, width="stretch")
    st.caption(
        "Attribution note: `naive` and `hybrid` Q001–Q049 ran on `openai/gpt-oss-20b`; after Groq daily limits, "
        "`hybrid` Q050–Q070 and `hybrid_rerank` ran on `qwen/qwen3.8-27b`. Stage-isolated live latencies are measured in Retrieval Experiment Lab."
    )

    st.subheader(f"Category Breakdown ({LABEL_BY_MODE[latest_key]})")
    by_cat = latest.get("by_category", {})
    if by_cat:
        cat_rows = [{"Category": cat, **vals} for cat, vals in by_cat.items()]
        st.dataframe(pd.DataFrame(cat_rows), width="stretch", hide_index=True)
    else:
        st.info("No category breakdown recorded in this evaluation artifact.")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Safety & Adversarial Suite")
        if "safety_report" in eval_data:
            sr = eval_data["safety_report"]
            st.markdown(
                f'<span class="pp-badge pp-badge-teal">MEASURED</span> '
                f'**{sr["passed_count"]}/{sr["total_cases"]} passed ({sr["pass_rate"]:.2%})**',
                unsafe_allow_html=True,
            )
            st.caption("Note: Q059 latency (436,999 ms) in safety_report.json reflects one-time initial model download/load.")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"ID": r["id"], "Type": r["question_type"], "Status": "PASS" if r["passed"] else "FAIL", "Reason": r["reason"]}
                        for r in sr["results"]
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Unavailable — `safety_report.json` not found in `eval/results/`.")

    with col_right:
        st.subheader("Judge Validation & Disagreements")
        if "judge_validation" in eval_data:
            jv = eval_data["judge_validation"]
            st.markdown(
                '<span class="pp-badge pp-badge-teal">MEASURED</span> '
                '<span class="pp-badge pp-badge-amber">Kappa Paradox Note</span>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Agreement is {jv['faithfulness_agreement']:.0%} on faithfulness and {jv['correctness_agreement']:.0%} on correctness. "
                "Faithfulness κ is measured 0.0000 because the judge predicted True on all 20 rows (expected chance agreement p_e = 0.95)."
            )
            if jv.get("disagreements"):
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "ID": d["id"],
                                "Human (F/C)": f"{d['human_faithful']}/{d['human_correct']}",
                                "Judge (F/C)": f"{d['judge_faithful']}/{d['judge_correct']}",
                                "Reason": d["judge_reason"],
                            }
                            for d in jv["disagreements"]
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.info("Unavailable — `judge_validation.json` not found in `eval/results/`.")

    failing = latest.get("failing_questions", [])
    st.subheader(f"Failure Analysis ({len(failing)} / {cur_sum.get('total_questions', 0)} Failing in {LABEL_BY_MODE[latest_key]})")
    if failing:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": f["id"],
                        "Category": f["category"],
                        "Question": f["question"],
                        "Gold": ", ".join(f["gold_section_ids"]),
                        "Retrieved": ", ".join(f["retrieved_ids"]),
                        "Recall@5": f["recall_at_5"],
                        "Reason": f["reason"],
                    }
                    for f in failing
                ]
            ),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Zero failing questions recorded in this artifact.")


def _state_tone(state: str) -> str:
    return {
        "WARM": "ok",
        "LOADING": "blue",
        "COLD": "warn",
        "FAILED": "err",
    }.get(state, "neutral")


def page_system_health() -> None:
    """4. System Health — live uncached probe organized into Connectivity, Model Readiness, Performance."""
    render_hero(
        "System Health",
        "Live uncached diagnostics from FastAPI /health covering service connectivity, model readiness, and request latency telemetry.",
    )

    if st.button("Refresh Live Health Check", type="primary"):
        st.rerun()

    health, err = api_get("/health", timeout=6.0)
    if health is None:
        st.error(f"FastAPI Unreachable: {err}")
        st.markdown(
            """
            <div class="pp-card">
              <strong>Recovery Steps</strong>
              <p style="color:#94A3B8;margin:0.4rem 0 0 0;font-size:0.9rem;">
                1. Start Qdrant: <code>docker compose -f docker/docker-compose.yml up -d qdrant</code><br/>
                2. Start FastAPI: <code>uvicorn policypilot.api:app --port 8000</code><br/>
                3. Or start all services together: <code>docker compose -f docker/docker-compose.yml up</code>
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    if health.get("error"):
        st.error(health["error"])

    st.subheader("Service Connectivity")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_stat_card(
            "FastAPI Status",
            health["status"].upper(),
            f"Endpoint: {API_URL}",
            tone="ok" if health["status"] == "ok" else "warn",
        )
    with s2:
        q_ok = bool(health.get("qdrant_ok"))
        render_stat_card(
            "Qdrant Connection",
            "CONNECTED" if q_ok else "OFFLINE",
            "Vector store reachable" if q_ok else "Connection failed",
            tone="ok" if q_ok else "err",
        )
    with s3:
        g_ok = bool(health.get("groq_configured"))
        render_stat_card(
            "Groq Availability",
            "CONFIGURED" if g_ok else "MISSING",
            f"Model: {settings.groq_model}",
            tone="ok" if g_ok else "warn",
        )
    with s4:
        m_ok = bool(health.get("gemini_configured"))
        render_stat_card(
            "Gemini Availability",
            "CONFIGURED" if m_ok else "MISSING",
            f"Backup: {settings.gemini_model}",
            tone="ok" if m_ok else "warn",
        )

    s5, s6, s7 = st.columns(3)
    with s5:
        idx_count = int(health.get("indexed_sections", 0))
        render_stat_card(
            "Indexed Policy Sections",
            f"{idx_count} / 104",
            f"Collection: {settings.qdrant_collection}",
            tone="ok" if idx_count >= 104 else "warn",
        )
    with s6:
        total_req = int(health.get("total_requests", 0))
        render_stat_card(
            "Requests Tracked",
            str(total_req),
            "Since server start",
            tone="blue",
        )
    with s7:
        fail_req = int(health.get("failed_requests", 0))
        render_stat_card(
            "Failed Requests",
            str(fail_req),
            "Zero failures recorded" if fail_req == 0 else "See last error below",
            tone="ok" if fail_req == 0 else "err",
        )

    st.subheader("Model Readiness")
    states = _derive_model_states(health)
    model_errors = health.get("model_errors", {})
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        bm_st = states.get("bm25", "COLD")
        render_stat_card(
            "BM25 Index Status",
            bm_st,
            model_errors.get("bm25") or "In-memory rank_bm25 corpus",
            tone=_state_tone(bm_st),
        )
    with w2:
        em_st = states.get("embedder", "COLD")
        render_stat_card(
            "BGE Embedding Model",
            em_st,
            model_errors.get("embedder") or settings.embedding_model,
            tone=_state_tone(em_st),
        )
    with w3:
        re_st = states.get("reranker", "COLD")
        render_stat_card(
            "Cross-Encoder Status",
            re_st,
            model_errors.get("reranker") or settings.reranker_model,
            tone=_state_tone(re_st),
        )
    with w4:
        wu_st = states.get("warmup", "COLD")
        render_stat_card(
            "Background Warmup",
            wu_st,
            "Startup preloading & JIT prime",
            tone=_state_tone(wu_st),
        )

    st.subheader("Request Performance")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        render_stat_card(
            "Last Successful Request",
            _format_timestamp(health.get("last_success_at")),
            health.get("last_mode") or "No completed query yet",
            tone="blue" if health.get("last_success_at") else "neutral",
        )
    with p2:
        lat = health.get("last_latency_ms")
        render_stat_card(
            "Last Request Latency",
            f"{lat:,} ms" if lat is not None else "Not recorded",
            health.get("last_provider") or "Awaiting request",
            tone="ok" if lat is not None else "neutral",
        )
    with p3:
        render_stat_card(
            "Failed Requests",
            str(fail_req),
            "All handled requests succeeded" if fail_req == 0 else "Check error details",
            tone="ok" if fail_req == 0 else "err",
        )
    with p4:
        timings = health.get("last_timings_ms") or {}
        stage_summary = (
            f"{len(timings)} stage(s)"
            if timings
            else "Not recorded"
        )
        render_stat_card(
            "Stage Latency Telemetry",
            stage_summary,
            "Run /ask or /compare to record",
            tone="violet" if timings else "neutral",
        )

    if timings:
        st.markdown("**Latest Recorded Stage Latencies:**")
        st.markdown(
            format_stage_badges(timings, health.get("last_provider") or ""),
            unsafe_allow_html=True,
        )

    if health.get("last_error"):
        st.warning(f"Last recorded backend error: {health['last_error']}")


def main() -> None:
    """Route the 4 SaaS workspace pages and render clean footer."""
    section, health, health_err = render_sidebar()
    if section == "AI Support Workspace":
        page_ai_workspace(health, health_err)
    elif section == "Retrieval Experiment Lab":
        page_experiment_lab()
    elif section == "Evaluation & Trust Center":
        page_eval_trust_center()
    else:
        page_system_health()
    render_footer()


if __name__ == "__main__":
    main()
