"""
graph.py
========
LangGraph pipeline for the AI Town Policy Advisor.

Pipeline stages
---------------
  load_data  →  extract_dashboards  →  generate_insights  →  generate_policy  →  END

Key change from previous version
---------------------------------
The LLM never sees raw CSV rows or flat stat blobs.
Instead, dashboard_extractor.py converts each dataset into a structured
"chart extract" (trend direction, stats, anomalies, highlights, NL summary).
The LLM receives these extracts — the same focused signals a dashboard chart
would communicate visually — so every token in the prompt window carries
decision-relevant information.
"""

from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Dict
import pandas as pd
import os
import json
import re
import hashlib
import time
from google import genai as google_genai
from dotenv import load_dotenv
from pathlib import Path

from dashboard_extractor import build_chart_extracts


# ─────────────────────────── ENV ─────────────────────────────────────────────
# Load .env from this folder, regardless of the current working directory.
load_dotenv(dotenv_path=Path(__file__).with_name(".env"))

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise EnvironmentError("GEMINI_API_KEY not set in .env")

# New official SDK (replaces deprecated google.generativeai).
_gemini_client = google_genai.Client(api_key=api_key)
_GEMINI_MODEL = "gemini-1.5-flash"


# ─────────────────────────── CACHE + RETRY ───────────────────────────────────
_cache: Dict[str, str] = {}

def _cache_key(prompt: str) -> str:
    return hashlib.md5(prompt.encode()).hexdigest()

def _cached_generate(prompt: str, retries: int = 3, delay: float = 1.5) -> str:
    key = _cache_key(prompt)
    if key in _cache:
        return _cache[key]

    last_err = None
    for attempt in range(retries):
        try:
            response = _gemini_client.models.generate_content(
                model=_GEMINI_MODEL,
                contents=prompt,
            )
            text = (response.text or "").strip()
            if not text:
                raise RuntimeError("Gemini returned empty text")
            _cache[key] = text
            return text
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))

    raise RuntimeError(f"Gemini failed after {retries} attempts: {last_err}")


# ─────────────────────────── STATE ───────────────────────────────────────────
class GraphState(TypedDict):
    user_query:     str
    town_data:      dict           # raw DataFrames {name: pd.DataFrame}
    chart_extracts: dict           # structured extracts from dashboard_extractor
    insights:       str            # LLM-generated insight text
    policies:       List[Dict]     # final policy recommendations
    errors:         List[str]      # non-fatal error log


# ─────────────────────────── DATA LOADING ────────────────────────────────────
_DATASETS = ["economy", "demographics", "education",
             "healthcare", "infrastructure", "governance"]

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "Data")

def load_data() -> Dict[str, pd.DataFrame]:
    data = {}
    for name in _DATASETS:
        path = os.path.join(DATA_PATH, f"{name}.csv")
        try:
            data[name] = pd.read_csv(path)
        except FileNotFoundError:
            data[name] = pd.DataFrame()
    return data


# ─────────────────────────── NODE 1: extract_dashboards ──────────────────────
def extract_dashboards(state: GraphState) -> GraphState:
    """
    Convert all raw DataFrames into structured chart extracts.
    This is the key architectural change: instead of dumping raw stats into
    the prompt, we produce the same compressed, signal-rich representation
    that a dashboard chart communicates visually.
    """
    try:
        state["chart_extracts"] = build_chart_extracts(state["town_data"])
    except Exception as e:
        state["errors"].append(f"extract_dashboards: {e}")
        state["chart_extracts"] = {}
    return state


# ─────────────────────────── NODE 2: generate_insights ───────────────────────

def _build_insight_context(chart_extracts: dict) -> str:
    """
    Flatten chart extracts into a compact, token-efficient context block.
    We include only the signals that matter for policy reasoning:
      - the NL summary (one sentence per dataset)
      - highlights (top 3 signals per dataset)
      - anomalies (if any)
    Detailed per-column stats are intentionally omitted to keep the prompt
    focused — the LLM does not need raw p25/p75 values to reason about policy.
    """
    lines = []
    for name, extract in chart_extracts.items():
        lines.append(f"[{name.upper()}]")
        lines.append(f"  Summary   : {extract.get('nl_summary', 'N/A')}")

        highlights = extract.get("highlights", [])
        for h in highlights:
            lines.append(f"  Signal    : {h}")

        anomalies = extract.get("anomalies", {})
        for col, info in anomalies.items():
            lines.append(
                f"  ANOMALY   : '{col}' is {info['direction']} mean by "
                f"{info['deviation_sigmas']}σ (latest={info['latest']}, "
                f"mean={info['mean']})"
            )
        lines.append("")
    return "\n".join(lines)


_INSIGHTS_PROMPT = """You are an urban data analyst advising city policymakers.

Below are structured extracts from 6 town datasets. Each extract was derived
from dashboard charts and contains trend signals, anomalies, and key highlights.
These are NOT raw numbers — they are pre-processed signals designed for
decision-making.

Dashboard chart extracts:
{context}

Citizen request: "{user_query}"

Produce exactly 3 concise, actionable insights (2-3 sentences each) that:
  1. Are grounded in the data signals above
  2. Are directly relevant to the citizen's request
  3. Identify the most critical issues or opportunities

Respond ONLY with a numbered list:
1. <insight>
2. <insight>
3. <insight>"""

def generate_insights(state: GraphState) -> GraphState:
    context = _build_insight_context(state["chart_extracts"])
    prompt  = _INSIGHTS_PROMPT.format(
        context=context[:5000],          # hard cap to protect token budget
        user_query=state["user_query"],
    )
    try:
        state["insights"] = _cached_generate(prompt)
    except Exception as e:
        state["errors"].append(f"generate_insights: {e}")
        state["insights"] = (
            "1. Multiple datasets indicate economic stress signals requiring intervention.\n"
            "2. Infrastructure and governance data show opportunities for targeted reform.\n"
            "3. Demographic signals suggest workforce development as a priority."
        )
    return state


# ─────────────────────────── NODE 3: generate_policy ─────────────────────────
_FALLBACK_POLICIES = [
    {
        "name": "Economic Stimulus Package",
        "description": "Targeted grants and micro-loans to small businesses in affected sectors.",
        "benefits": "Boosts local employment and economic activity.",
        "risks": "Budget strain if not monitored; potential misallocation.",
        "affected": "Small business owners, job seekers",
    },
    {
        "name": "Workforce Skills Programme",
        "description": "Community job-training centres focused on current labour market gaps.",
        "benefits": "Reduces structural unemployment; increases long-term tax base.",
        "risks": "Long ramp-up time; requires sustained funding commitment.",
        "affected": "Unemployed adults, youth aged 18–30",
    },
    {
        "name": "Infrastructure Modernisation",
        "description": "Phased upgrade of roads, broadband, and public transport networks.",
        "benefits": "Attracts inward investment; improves resident quality of life.",
        "risks": "High upfront capital requirement; procurement complexity.",
        "affected": "All residents, commuters, businesses",
    },
]

_POLICY_PROMPT = """You are a senior government policy advisor for a smart city.

Data-driven insights (from dashboard chart analysis):
{insights}

Citizen request: "{user_query}"

Using the insights above — which were derived from real dashboard signals,
NOT invented — generate EXACTLY 3 policy recommendations.

Return ONLY a JSON array. No markdown, no preamble, no explanation.

Required schema per policy:
[
  {{
    "name":        "Policy title (5-8 words)",
    "description": "What the policy does (2-3 sentences)",
    "benefits":    "Concrete expected benefits",
    "risks":       "Key risks or limitations",
    "affected":    "Which population segments are affected"
  }}
]"""

def _extract_json(text: str) -> str:
    """Strip markdown fences, then find the outermost JSON array."""
    fence = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if fence:
        return fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text.strip()

def _validate_policies(data: list) -> List[Dict]:
    required = {"name", "description", "benefits", "risks", "affected"}
    cleaned  = [
        {k: str(item.get(k, "N/A")) for k in required}
        for item in data
        if isinstance(item, dict)
    ]
    return cleaned if cleaned else _FALLBACK_POLICIES

def generate_policy(state: GraphState) -> GraphState:
    prompt = _POLICY_PROMPT.format(
        insights=state["insights"],
        user_query=state["user_query"],
    )
    try:
        raw    = _cached_generate(prompt)
        clean  = _extract_json(raw)
        parsed = json.loads(clean)
        if not isinstance(parsed, list):
            parsed = [parsed]
        state["policies"] = _validate_policies(parsed)

    except json.JSONDecodeError as e:
        state["errors"].append(f"generate_policy JSON error: {e}")
        state["policies"] = _FALLBACK_POLICIES

    except Exception as e:
        state["errors"].append(f"generate_policy error: {e}")
        state["policies"] = _FALLBACK_POLICIES

    return state


# ─────────────────────────── BUILD GRAPH ─────────────────────────────────────
def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("extract_dashboards",  extract_dashboards)
    builder.add_node("generate_insights",   generate_insights)
    builder.add_node("generate_policy",     generate_policy)

    builder.set_entry_point("extract_dashboards")
    builder.add_edge("extract_dashboards", "generate_insights")
    builder.add_edge("generate_insights",  "generate_policy")
    builder.add_edge("generate_policy",    END)

    return builder.compile()

graph = build_graph()


# ─────────────────────────── PUBLIC API ──────────────────────────────────────
def run_graph(user_query: str) -> dict:
    """
    Execute the full pipeline.

    Returns
    -------
    {
      "policies":       list of policy dicts,
      "chart_extracts": dict of per-dataset extracts (for dashboard rendering),
      "errors":         list of non-fatal error strings
    }
    """
    state: GraphState = {
        "user_query":     user_query,
        "town_data":      load_data(),
        "chart_extracts": {},
        "insights":       "",
        "policies":       [],
        "errors":         [],
    }
    result = graph.invoke(state)
    return {
        "policies":       result["policies"],
        "chart_extracts": result["chart_extracts"],
        "errors":         result["errors"],
    }
