# app.py — paste-only version with anti-throttle (2 Bedrock calls total)
import json
import re
import time
import random
from datetime import datetime
from typing import List, Tuple, Dict, Any

import boto3
import streamlit as st

# ----------------------- Config -----------------------
REGION_DEFAULT = "us-east-2"
MODEL_ID_DEFAULT = "us.meta.llama4-maverick-17b-instruct-v1:0"  # your working ID

st.set_page_config(
    page_title="Lyric Style Distiller 🎤",
    page_icon="🎧",
    layout="wide",
)

# ----------------------- Bedrock client -----------------------
@st.cache_resource(show_spinner=False)
def get_bedrock_client(region: str):
    return boto3.client("bedrock-runtime", region_name=region)

# ----------------------- Core invoke with backoff -----------------------
def _bedrock_invoke(runtime, model_id: str, body: Dict[str, Any], max_retries: int = 5) -> Dict[str, Any]:
    """
    Invoke Bedrock with exponential backoff on throttling.
    Expects Meta Llama-style payload/response.
    """
    for attempt in range(max_retries):
        try:
            resp = runtime.invoke_model(
                modelId=model_id,
                body=json.dumps(body),
                accept="application/json",
                contentType="application/json",
            )
            data = json.loads(resp["body"].read().decode("utf-8"))
            return data
        except runtime.exceptions.ThrottlingException:
            # Backoff with jitter
            sleep = min(1.5 * (2 ** attempt), 10.0) + random.uniform(0, 0.5)
            time.sleep(sleep)
        except Exception as e:
            # For other errors, only retry a couple times; re-raise if persistent
            if attempt >= max_retries - 1:
                raise
            time.sleep(0.8 + random.uniform(0, 0.4))
    # Should never get here due to raise above
    raise RuntimeError("Exhausted retries")

def _extract_text_meta_llama(data: dict) -> str:
    """
    Meta Llama on Bedrock typically returns {"generation": "..."}.
    Be lenient just in case.
    """
    if isinstance(data.get("generation"), str) and data["generation"].strip():
        return data["generation"]
    if isinstance(data.get("generated_text"), str) and data["generated_text"].strip():
        return data["generated_text"]
    # Some providers: {"outputs":[{"text":"..."}]}
    outs = data.get("outputs")
    if isinstance(outs, list) and outs:
        t = outs[0].get("text") if isinstance(outs[0], dict) else None
        if isinstance(t, str) and t.strip():
            return t
    return ""

# ----------------------- JSON extraction helpers -----------------------
def _extract_json_block(text: str) -> Dict[str, Any]:
    """
    Extract the first top-level JSON object from text robustly.
    Finds the first '{' ... matching '}' block and json.loads it.
    """
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object start '{' found in model output.")
    # naive brace matching
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                raw = text[start:i+1]
                return json.loads(raw)
    raise ValueError("JSON object not closed properly in model output.")

# ----------------------- High-level tasks (2 calls total) -----------------------
def summarize_and_style(runtime, model_id: str, excerpts: List[str], temperature: float, top_p: float) -> Tuple[List[str], str]:
    """
    Single LLM call: given multiple lyric excerpts, return:
      - summaries: list[str] (same length as excerpts)
      - style_card: str
    Response must be strict JSON.
    """
    numbered = "\n\n".join(f"EXCERPT {i+1}:\n{ex}" for i, ex in enumerate(excerpts))
    prompt = f"""
You are a music analyst and editor. You will be given multiple lyric EXCERPTS.
First, analyze each excerpt's STYLE ONLY and write a short bullet-point summary per excerpt.
Then, synthesize ONE master STYLE CARD (250–350 words) that captures the common style across all excerpts.

Return your answer as STRICT JSON only, with this schema:
{{
  "summaries": [ "bullet summary for excerpt 1", "bullet summary for excerpt 2", ... ],
  "style_card": "a single 250-350 word style card"
}}

Guidelines:
- Summaries: focus on style, not plot; include: themes/mood, POV, rhyme/cadence, structure, diction/imagery.
- Do NOT quote lines.
- The style_card must be prescriptive and original (themes/moods, voice/stance, structure & bar counts, rhyme/rhythm rules, diction/imagery constraints, do/don't list).
- Output ONLY valid JSON, no extra commentary.

EXCERPTS:
{numbered}
""".strip()

    body = {
        "prompt": prompt,                 # Meta Llama expects "prompt"
        "max_gen_len": 900,              # plenty for JSON+style card
        "temperature": temperature,
        "top_p": top_p,
    }
    data = _bedrock_invoke(runtime, model_id, body)
    text = _extract_text_meta_llama(data)
    if not text.strip():
        raise RuntimeError(f"No text returned for summarize_and_style. Raw: {json.dumps(data, ensure_ascii=False)}")

    try:
        obj = _extract_json_block(text)
    except Exception as e:
        raise RuntimeError(f"Failed to parse JSON from summarize_and_style output. Text was:\n{text}") from e

    if not isinstance(obj.get("summaries"), list) or not isinstance(obj.get("style_card"), str):
        raise RuntimeError(f"JSON missing keys or wrong types: {obj}")

    # sanity: ensure same count or at least 1 summary
    if len(obj["summaries"]) == 0:
        raise RuntimeError("Model returned empty summaries.")

    return [str(x) for x in obj["summaries"]], obj["style_card"]

def generate_lyrics(runtime, model_id: str, style_card: str, topic_hint: str, bars: int, temperature: float, top_p: float) -> str:
    prompt = f"""
You are a creative lyricist. Write an ORIGINAL Hindi rap of exactly {bars} lines about:
Topic: {topic_hint}

STYLE CARD:
{style_card}

OUTPUT FORMAT (STRICT):
- Produce EXACTLY {bars} non-empty lines.
- Each line must be in this format:
"<Hindi in Devanagari>" - "<Latin transliteration>"
- Use ASCII letters for transliteration (no diacritics). Examples:
"कैसा है तू" -> "kaisa hai tu", "नहीं" -> "nahin", "मैं" -> "main".
- No headings, numbering, or extra commentary. One line per bar, nothing else.

Constraints:
- Do NOT imitate any specific living artist.
- Do NOT copy or closely paraphrase lines from any source. All lines must be novel.
- Maintain rhyme/cadence per the Style Card and keep a coherent arc.
""".strip()

    body = {
        "prompt": prompt,
        "max_gen_len": min(1400, 60 * 20),  # safety cap
        "temperature": temperature,
        "top_p": top_p,
    }
    data = _bedrock_invoke(runtime, model_id, body)
    text = _extract_text_meta_llama(data)
    if not text.strip():
        raise RuntimeError(f"No text returned for generate_lyrics. Raw: {json.dumps(data, ensure_ascii=False)}")
    return text

# ----------------------- Pasting helpers -----------------------
def parse_pasted_lyrics(text: str, split_mode: str, delimiter: str, min_len: int, max_excerpts: int = 10) -> List[str]:
    """
    Accepts raw pasted text -> list of excerpts.
    Keeps up to max_excerpts to avoid overloading prompts.
    """
    t = text.strip()
    if not t:
        return []

    # Try JSON first
    if t.startswith("{") or t.startswith("["):
        try:
            data = json.loads(t)
            if isinstance(data, dict) and "lyrics" in data and isinstance(data["lyrics"], list):
                items = [str(x).strip() for x in data["lyrics"]]
                items = [x for x in items if len(x) >= min_len]
                return items[:max_excerpts]
            if isinstance(data, list):
                items = [str(x).strip() for x in data]
                items = [x for x in items if len(x) >= min_len]
                return items[:max_excerpts]
        except Exception:
            pass  # fall back to text splitting

    # Text splitting
    if split_mode == "Blank lines":
        parts = [p.strip() for p in t.split("\n\n") if p.strip()]
    else:
        delim = delimiter if delimiter else "---"
        parts = [p.strip() for p in t.split(delim) if p.strip()]

    parts = [p for p in parts if len(p) >= min_len]
    return parts[:max_excerpts]

# ----------------------- UI -----------------------
def header():
    st.markdown(
        """
        # 🎤 Lyric Style Distiller → Hindi Rap Generator
        Paste sample lyrics → we build a **Style Card** → generate **original lyrics** for your chosen topic.
        """
    )

def sidebar_controls():
    with st.sidebar:
        st.markdown("## Settings")
        region = st.text_input("AWS Region", value=REGION_DEFAULT)
        model_id = st.text_input("Bedrock Model ID", value=MODEL_ID_DEFAULT)
        bars = st.number_input("Bars (lines)", min_value=8, max_value=64, step=2, value=16)
        st.markdown("---")
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.5, value=0.6, step=0.05)
        top_p = st.slider("Top-p", min_value=0.1, max_value=1.0, value=0.9, step=0.05)
        st.markdown("---")
        split_mode = st.radio("How to split multiple lyrics?", ["Blank lines", "Custom delimiter"], horizontal=True)
        delimiter = ""
        if split_mode == "Custom delimiter":
            delimiter = st.text_input("Delimiter", value="---", help="Type the string that separates lyrics (e.g., ---)")
        min_len = st.number_input("Minimum characters per lyric", min_value=10, max_value=5000, value=80, step=10)
        st.caption("Set AWS creds via env vars: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (/ AWS_SESSION_TOKEN).")
    return region, model_id, bars, temperature, top_p, split_mode, delimiter, min_len

def main():
    header()
    region, model_id, bars, temperature, top_p, split_mode, delimiter, min_len = sidebar_controls()
    runtime = get_bedrock_client(region)

    st.markdown("### 1) Paste Lyrics")
    raw = st.text_area(
        "Lyrics input",
        height=240,
        placeholder="Paste your lyric(s) here…"
    )

    # Preview
    lyrics_preview = parse_pasted_lyrics(raw, split_mode, delimiter, min_len, max_excerpts=10)
    with st.expander(f"Preview parsed excerpts ({len(lyrics_preview)})", expanded=False):
        for i, ex in enumerate(lyrics_preview, start=1):
            st.markdown(f"**Excerpt {i}** — {len(ex)} chars")
            st.write(ex[:800] + ("…" if len(ex) > 800 else ""))

    st.markdown("### 2) Topic")
    topic = st.text_input("What should the new lyrics be about?", placeholder="e.g., finding your voice in a crowded city")

    run = st.button("Build Style & Generate 🎶", type="primary", use_container_width=True)

    ss = st.session_state
    ss.setdefault("summaries", None)
    ss.setdefault("style_card", None)
    ss.setdefault("generated", None)
    ss.setdefault("timestamp", None)

    if run:
        if not lyrics_preview:
            st.error("Please paste at least one non-empty lyric (meet min length) or adjust splitting.")
            st.stop()
        if not topic.strip():
            st.error("Please enter a topic for the generated lyrics.")
            st.stop()

        ss.timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

        try:
            st.info("Summarizing excerpts and synthesizing Style Card (single LLM call)…")
            summaries, style_card = summarize_and_style(runtime, model_id, lyrics_preview, temperature, top_p)
            ss.summaries = summaries
            ss.style_card = style_card

            st.info("Generating original lyrics…")
            ss.generated = generate_lyrics(runtime, model_id, ss.style_card, topic_hint=topic, bars=bars, temperature=temperature, top_p=top_p)

            st.success("Done! Scroll to view results and downloads.")
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    # Results
    if ss.get("summaries"):
        with st.expander("🔎 Summaries (per excerpt)"):
            for i, s in enumerate(ss.summaries, start=1):
                st.markdown(f"**Excerpt Summary {i}**")
                st.write(s)

    if ss.get("style_card"):
        st.markdown("### 📇 Style Card")
        st.text_area("Style Card", ss.style_card, height=260)
        st.download_button(
            "Download Style Card",
            data=ss.style_card.encode("utf-8"),
            file_name=f"{ss.timestamp}-style-card.txt",
            mime="text/plain",
            use_container_width=True
        )

    if ss.get("generated"):
        st.markdown("### 🎙️ Generated Lyrics")
        st.code(ss.generated)
        st.download_button(
            "Download Lyrics",
            data=ss.generated.encode("utf-8"),
            file_name=f"{ss.timestamp}-lyrics.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.markdown("---")
    with st.expander("ℹ️ Notes & Setup"):
        st.markdown(
            """
            - This app minimizes Bedrock calls (only 2 per run) and retries on throttling with exponential backoff.
            - Ensure your IAM policy allows `bedrock:InvokeModel` for the chosen model.
            - If you still see throttling, reduce the number of excerpts or raise `min_len` to merge smaller chunks.
            """
        )

if __name__ == "__main__":
    main()