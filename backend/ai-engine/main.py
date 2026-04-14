"""
main.py
=======
FastAPI entry point for the AI Town Policy Engine.

Endpoints
---------
GET  /                   health check
POST /policy             run the full LangGraph pipeline
GET  /extracts/{dataset} return the chart extract for one dataset
                         (lets the frontend drive its dashboard charts
                          from the same data the LLM reasoned over)
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from graph import run_graph, load_data
from dashboard_extractor import build_chart_extracts

app = FastAPI(title="AI Town – Policy Engine", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────── REQUEST / RESPONSE MODELS ───────────────────────────
class PolicyRequest(BaseModel):
    message: str

    @field_validator("message")
    @classmethod
    def message_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query message cannot be empty.")
        return v.strip()


# ─────────────────────── ROUTES ──────────────────────────────────────────────
@app.get("/")
def health():
    return {"status": "ok", "service": "AI Town Policy Engine v2"}


@app.post("/policy")
def get_policy(request: PolicyRequest):
    """
    Run the full pipeline:
      load data → extract dashboards → insights → policy

    Response
    --------
    {
      "response":       [ {name, description, benefits, risks, affected}, ... ],
      "chart_extracts": { dataset_name: { stats, anomalies, highlights, ... }, ... },
      "warnings":       [ "error message if any non-fatal issues occurred" ]
    }
    """
    result = run_graph(request.message)
    return {
        "response":       result["policies"],
        "chart_extracts": result["chart_extracts"],
        "warnings":       result["errors"],
    }


@app.get("/extracts/{dataset_name}")
def get_extract(dataset_name: str):
    """
    Return the chart extract for a single dataset by name.
    Useful for the frontend to refresh a specific dashboard panel
    without re-running the full policy pipeline.

    Valid names: economy, demographics, education,
                 healthcare, infrastructure, governance
    """
    valid = {"economy", "demographics", "education",
             "healthcare", "infrastructure", "governance"}
    if dataset_name not in valid:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown dataset '{dataset_name}'. Valid: {sorted(valid)}"
        )
    data     = load_data()
    extracts = build_chart_extracts(data)
    return extracts.get(dataset_name, {})
