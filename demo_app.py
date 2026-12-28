import os
import re
import time
from typing import Set, Tuple

import faiss
import httpx
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="LLM Gateway Live Demo", page_icon="⚡", layout="wide")
st.title("⚡ LLM Gateway — Interactive Demo")
st.caption("Semantic Caching (FAISS HNSW) · Token-Bucket Rate Limiting · Upstream Failover")
st.markdown(
    "ℹ️ *Lightweight interactive demo running the core cache, rate limiter, and failover logic. "
    "See the [full v3 GitHub repo](https://github.com/suhas-kanamadi/llm-gateway) for Docker Compose, "
    "Redpanda async telemetry, Redis Lua rate limiting, local Ollama fallback, Prometheus & Grafana.*"
)

PREFERRED_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "allam-2-7b",
]

# Pairs of opposing action/intent terms that often share high embedding overlap
POLARITY_PAIRS = [
    (
        {"enable", "enabled", "activate", "allow", "permit", "grant"},
        {"disable", "disabled", "deactivate", "deny", "block", "revoke"},
    ),
    (
        {"create", "add", "insert", "install", "attach", "mount"},
        {"delete", "remove", "drop", "uninstall", "detach", "unmount"},
    ),
    (
        {"start", "open", "begin", "launch", "run", "resume"},
        {"stop", "close", "end", "kill", "terminate", "pause", "halt"},
    ),
    (
        {"increase", "raise", "upgrade", "expand", "lock"},
        {"decrease", "lower", "downgrade", "shrink", "unlock"},
    ),
    (
        {"encrypt", "compress", "encode", "serialize", "show"},
        {"decrypt", "decompress", "decode", "deserialize", "hide"},
    ),
    (
        {"advantage", "advantages", "pro", "pros"},
        {"disadvantage", "disadvantages", "con", "cons"},
    ),
]

NEGATION_PATTERN = re.compile(
    r"\b(not|n't|no|never|without|cannot|can't|dont|don't|doesnt|doesn't|wont|won't)\b"
)
TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def _extract_polarity(text: str) -> Tuple[Set[str], bool]:
    """Returns (normalized_words, has_negation)."""
    low = text.lower()
    words = set(TOKEN_PATTERN.findall(low))
    if "turn on" in low or "switch on" in low:
        words.add("enable")
    if "turn off" in low or "switch off" in low:
        words.add("disable")
    if "scale up" in low:
        words.add("increase")
    if "scale down" in low:
        words.add("decrease")
    has_negation = bool(NEGATION_PATTERN.search(low))
    return words, has_negation


def has_polarity_conflict(query: str, cached_prompt: str) -> bool:
    """Returns True if query and cached_prompt express conflicting polarity or negation."""
    q_words, q_neg = _extract_polarity(query)
    c_words, c_neg = _extract_polarity(cached_prompt)

    if q_neg != c_neg:
        return True

    for pos_set, neg_set in POLARITY_PAIRS:
        q_pos, q_neg_term = bool(q_words & pos_set), bool(q_words & neg_set)
        c_pos, c_neg_term = bool(c_words & pos_set), bool(c_words & neg_set)
        if (q_pos and c_neg_term and not q_neg_term) or (
            q_neg_term and c_pos and not q_pos
        ):
            return True

    return False


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()

if "store" not in st.session_state:
    dim = model.get_sentence_embedding_dimension()
    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efSearch = 64
    st.session_state.index = index
    st.session_state.store = {}
    st.session_state.id_counter = 0
    st.session_state.tokens = 5.0
    st.session_state.last_refill = time.time()
    st.session_state.history = []

index = st.session_state.index


def take_token(capacity=5.0, refill_per_sec=0.5):
    now = time.time()
    elapsed = now - st.session_state.last_refill
    st.session_state.tokens = min(capacity, st.session_state.tokens + elapsed * refill_per_sec)
    st.session_state.last_refill = now
    if st.session_state.tokens >= 1.0:
        st.session_state.tokens -= 1.0
        return True
    return False


def get_groq_api_key():
    if "GROQ_API_KEY" in st.secrets:
        return st.secrets["GROQ_API_KEY"]
    return os.getenv("GROQ_API_KEY")


@st.cache_data(ttl=3600)
def get_available_groq_model(api_key: str):
    r = httpx.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=10.0,
    )
    if r.status_code != 200:
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    models = [m["id"] for m in r.json().get("data", [])]

    for preferred in PREFERRED_MODELS:
        if preferred in models:
            return preferred, None

    chat_models = [
        m for m in models
        if not any(
            skip in m.lower()
            for skip in ("whisper", "tts", "orpheus", "guard", "safeguard", "embed")
        )
    ]
    if not chat_models:
        return None, f"No chat models found in: {models}"
    return chat_models[0], None


def call_groq_or_fallback(prompt: str, simulate_429: bool):
    api_key = get_groq_api_key()
    if simulate_429:
        time.sleep(0.6)
        return (
            f"[Failover Activated — Simulated 429] Primary Groq provider was bypassed. "
            f"Served fallback response for: '{prompt}'.",
            "fallback_mock",
            True,
        )

    if not api_key:
        time.sleep(0.6)
        return (
            f"[Fallback Provider] Concise answer for: '{prompt}'. "
            "(Add a GROQ_API_KEY secret in Streamlit to use live Groq inference.)",
            "fallback_mock",
            True,
        )
    model_id, err = get_available_groq_model(api_key)
    if err:
        return f"[Failover Mock] Could not list Groq models ({err})", "fallback_mock", True
    try:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 300,
            },
            timeout=15.0,
        )
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"], f"groq ({model_id})", False
        return f"[Failover Mock] Groq HTTP {r.status_code} ({model_id}): {r.text[:200]}", "fallback_mock", True
    except Exception as e:
        return f"[Failover Mock] Groq error: {e}", "fallback_mock", True


with st.sidebar:
    st.header("Gateway Controls")
    threshold = st.slider("Cosine Similarity Threshold", 0.50, 0.99, 0.85, 0.01)
    simulate_429 = st.checkbox("Simulate Primary 429 (Force Failover)", value=False)
    st.metric("Rate-Limit Bucket", f"{st.session_state.tokens:.1f} / 5 tokens")
    if st.button("Reset Cache"):
        index.reset()
        st.session_state.store = {}
        st.session_state.id_counter = 0
        st.session_state.history = []
        st.rerun()

prompt = st.text_input(
    "Ask a question (try asking it twice in different words!)",
    value="What is a Bloom filter in two sentences?",
)

if st.button("Send Request", type="primary") and prompt.strip():
    if not take_token():
        st.error("HTTP 429 Too Many Requests — Token bucket exhausted. Wait 2 seconds and retry.")
    else:
        t0 = time.perf_counter()
        vec = np.asarray(model.encode([prompt], normalize_embeddings=True), dtype=np.float32)

        hit = False
        polarity_blocked = False
        best_score = 0.0
        answer = ""
        provider = ""
        failover = False

        if index.ntotal > 0:
            scores, indices = index.search(vec, k=1)
            best_score = float(scores[0][0])
            best_id = int(indices[0][0])
            if best_id != -1 and best_score >= threshold and best_id in st.session_state.store:
                cached = st.session_state.store[best_id]
                if has_polarity_conflict(prompt, cached["prompt"]):
                    polarity_blocked = True
                else:
                    answer = cached["response"]
                    provider = "faiss_cache"
                    hit = True

        if not hit:
            answer, provider, failover = call_groq_or_fallback(prompt, simulate_429)
            if not failover:
                item_id = st.session_state.id_counter
                st.session_state.id_counter += 1
                index.add(vec)
                st.session_state.store[item_id] = {"prompt": prompt, "response": answer}

        latency_ms = (time.perf_counter() - t0) * 1000

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cache Status", "HIT" if hit else "MISS")
        c2.metric("Similarity Score", f"{best_score:.3f}")
        c3.metric("Provider", provider)
        c4.metric("Latency", f"{latency_ms:.1f} ms")

        if polarity_blocked:
            st.warning(
                f"Polarity guard triggered: similarity score ({best_score:.3f}) met threshold "
                f"({threshold:.2f}), but opposing polarity/negation was detected. Forced cache MISS."
            )

        if hit:
            st.success(answer)
        else:
            st.info(answer)

        st.session_state.history.insert(0, {
            "Prompt": prompt, "Status": "HIT" if hit else "MISS",
            "Score": round(best_score, 3), "Provider": provider,
            "Polarity Guard": polarity_blocked,
            "Failover": failover, "Latency (ms)": round(latency_ms, 1),
        })

if st.session_state.history:
    st.subheader("Telemetry Log (Recent Requests)")
    st.dataframe(st.session_state.history, use_container_width=True)
