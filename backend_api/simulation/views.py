import pandas as pd
import joblib
import json
import uuid
import importlib.util
import sys
import datetime
from pathlib import Path
from rest_framework.decorators import api_view
from rest_framework.response import Response
from django.http import FileResponse, Http404

# load model
ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "backend" / "model.pkl"
CLUSTERED_DATA_PATH = ROOT_DIR / "backend" / "output" / "clustered_towns.csv"
AGENTS_PATH = ROOT_DIR / "backend" / "agents.json"
REPORTS_DIR = ROOT_DIR / "backend" / "output" / "simulation_reports"
AI_ENGINE_MAIN_PATH = ROOT_DIR / "backend" / "ai-engine" / "main.py"
AI_ENGINE_GRAPH_PATH = ROOT_DIR / "backend" / "ai-engine" / "graph.py"

model = joblib.load(MODEL_PATH)

policy_map = {
    0: "Employment Boost",
    1: "Education Improvement",
    2: "Infrastructure Development",
    3: "Healthcare Investment"
}

def apply_policy(df, policy):
    df = df.copy()

    df["literacy_rate"] += policy.get("education_boost", 0)
    df["employment_rate"] += policy.get("employment_boost", 0)
    df["electricity_access"] += policy.get("infra_boost", 0)
    df["hospitals"] += policy.get("health_boost", 0)
    df["avg_income"] += policy.get("income_boost", 0)
    df["poverty_rate"] -= policy.get("poverty_reduction", 0)
    df["schools"] += policy.get("school_increase", 0)

    return df


def _load_csv(name: str) -> pd.DataFrame:
    base_dir = ROOT_DIR / "Data"
    return pd.read_csv(base_dir / name)


def _load_agents():
    with open(AGENTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _clamp(value, low, high):
    return max(low, min(high, value))


def _agent_policy_impacts(policy):
    agents = _load_agents()
    impacts = []

    # Policy levers used for scoring and reaction generation.
    lever_values = {
        "education": float(policy.get("education_boost", 0)),
        "employment": float(policy.get("employment_boost", 0)),
        "infra": float(policy.get("infra_boost", 0)),
        "health": float(policy.get("health_boost", 0)),
        "income": float(policy.get("income_boost", 0) / 2000.0),
        "poverty": float(policy.get("poverty_reduction", 0)),
        "schools": float(policy.get("school_increase", 0) / 2.0),  # Gov school expansion proxy
    }

    cluster_weights = {
        0: {"employment": 1.0, "income": 1.0, "poverty": 1.1, "education": 0.6, "schools": 0.5},
        1: {"employment": 1.2, "income": 1.4, "infra": 0.8, "education": 0.4, "schools": 0.3},
        2: {"infra": 1.3, "employment": 1.2, "income": 0.8, "schools": 0.4},
        3: {"poverty": 1.5, "health": 1.1, "employment": 0.8, "schools": 0.5},
        4: {"education": 1.4, "schools": 1.5, "employment": 0.6, "income": 0.4},
        5: {"education": 1.5, "schools": 1.2, "employment": 1.0, "income": 0.6},
        6: {"employment": 1.4, "poverty": 1.4, "income": 0.7, "schools": 0.4},
        7: {"education": 1.1, "schools": 1.1, "infra": 1.2, "health": 1.0, "poverty": 1.2},
        8: {"infra": 1.3, "income": 1.1, "employment": 1.0, "education": 0.5},
        9: {"poverty": 1.3, "employment": 1.0, "income": 0.9, "schools": 0.6, "health": 0.7},
    }

    for agent in agents:
        cluster = int(agent.get("cluster", -1))
        weights = cluster_weights.get(cluster, {})
        raw_delta = 0.0
        for lever, weight in weights.items():
            raw_delta += lever_values.get(lever, 0) * weight

        # Penalties for unbalanced policies (too much school expansion with weak support levers).
        school_push = lever_values["schools"] + lever_values["education"]
        support_capacity = lever_values["income"] + lever_values["employment"] + lever_values["infra"] + lever_values["health"]
        imbalance_penalty = 0.0
        if school_push > 12 and support_capacity < 8:
            imbalance_penalty = 6.0
        elif school_push > 8 and support_capacity < 5:
            imbalance_penalty = 4.0

        score = _clamp(round(50 + (raw_delta * 2.1) - imbalance_penalty), 0, 100)
        sentiment = "positive" if score >= 65 else ("neutral" if score >= 45 else "negative")

        positives = []
        negatives = []

        if lever_values["schools"] > 0 or lever_values["education"] > 0:
            positives.append("Government school expansion improves education access in underserved areas.")
        if lever_values["employment"] >= 5:
            positives.append("Job readiness and local employment outcomes improve with stronger workforce programs.")
        if lever_values["poverty"] >= 4:
            positives.append("Poverty pressure declines as welfare and support outcomes improve.")
        if lever_values["infra"] >= 5:
            positives.append("Infrastructure support helps schools and services scale sustainably.")

        if school_push >= 10 and lever_values["income"] < 3:
            negatives.append("Rapid school expansion may strain budget and recurring operational costs.")
        if school_push >= 9 and lever_values["employment"] < 4:
            negatives.append("Without matching teacher hiring, classroom quality may decline short term.")
        if lever_values["health"] <= 1 and school_push >= 8:
            negatives.append("Social spending concentration on education can delay healthcare improvements.")

        if not positives:
            positives.append("Policy impact is moderate; targeted tuning can increase effectiveness.")
        if not negatives:
            negatives.append("No major downside detected for this cluster at current policy levels.")

        impacts.append({
            "cluster": cluster,
            "name": agent.get("name"),
            "score": score,
            "rating": (
                "Very Positive" if score >= 80
                else "Positive" if score >= 65
                else "Neutral" if score >= 45
                else "Negative"
            ),
            "sentiment": sentiment,
            "positives": positives[:2],
            "negatives": negatives[:2],
        })

    return sorted(impacts, key=lambda x: x["score"], reverse=True)


def _run_simulation_core(policy, row_limit=50):
    df = pd.read_csv(CLUSTERED_DATA_PATH)

    features = df[[
        "literacy_rate", "employment_rate", "avg_income",
        "poverty_rate", "electricity_access", "hospitals", "schools"
    ]]
    original = model.predict(features)

    df_policy = apply_policy(df, policy)
    features_policy = df_policy[[
        "literacy_rate", "employment_rate", "avg_income",
        "poverty_rate", "electricity_access", "hospitals", "schools"
    ]]
    new = model.predict(features_policy)

    df_result = df.copy()
    df_result["original_decision"] = [policy_map[i] for i in original]
    df_result["new_decision"] = [policy_map[i] for i in new]
    df_result["changed"] = df_result["original_decision"] != df_result["new_decision"]

    changes = int(df_result["changed"].sum())

    summary_cards = [
        {"label": "Decision Changes", "value": changes},
        {"label": "Avg Employment", "value": round(float(df_policy["employment_rate"].mean()), 2)},
        {"label": "Avg Literacy", "value": round(float(df_policy["literacy_rate"].mean()), 2)},
        {"label": "Avg Income", "value": round(float(df_policy["avg_income"].mean()), 2)},
        {"label": "Avg Poverty", "value": round(float(df_policy["poverty_rate"].mean()), 2)},
    ]

    compare_metrics = [
        {
            "metric": "Employment Rate",
            "baseline": round(float(df["employment_rate"].mean()), 2),
            "simulated": round(float(df_policy["employment_rate"].mean()), 2),
            "delta": round(float(df_policy["employment_rate"].mean() - df["employment_rate"].mean()), 2),
        },
        {
            "metric": "Literacy Rate",
            "baseline": round(float(df["literacy_rate"].mean()), 2),
            "simulated": round(float(df_policy["literacy_rate"].mean()), 2),
            "delta": round(float(df_policy["literacy_rate"].mean() - df["literacy_rate"].mean()), 2),
        },
        {
            "metric": "Average Income",
            "baseline": round(float(df["avg_income"].mean()), 2),
            "simulated": round(float(df_policy["avg_income"].mean()), 2),
            "delta": round(float(df_policy["avg_income"].mean() - df["avg_income"].mean()), 2),
        },
        {
            "metric": "Poverty Rate",
            "baseline": round(float(df["poverty_rate"].mean()), 2),
            "simulated": round(float(df_policy["poverty_rate"].mean()), 2),
            "delta": round(float(df_policy["poverty_rate"].mean() - df["poverty_rate"].mean()), 2),
        },
        {
            "metric": "Schools",
            "baseline": round(float(df["schools"].mean()), 2),
            "simulated": round(float(df_policy["schools"].mean()), 2),
            "delta": round(float(df_policy["schools"].mean() - df["schools"].mean()), 2),
        },
    ]

    original_counts = df_result["original_decision"].value_counts().to_dict()
    new_counts = df_result["new_decision"].value_counts().to_dict()
    decision_distribution = []
    for decision in policy_map.values():
        decision_distribution.append({
            "decision": decision,
            "baseline": int(original_counts.get(decision, 0)),
            "simulated": int(new_counts.get(decision, 0)),
        })

    response_payload = {
        "changes": changes,
        "summaryCards": summary_cards,
        "compareMetrics": compare_metrics,
        "decisionDistribution": decision_distribution,
        "agentImpacts": _agent_policy_impacts(policy),
        "data": df_result.head(row_limit).to_dict(orient="records"),
    }

    return response_payload, df_result


def _fallback_policy_recommendations(goal: str, constraints: str = ""):
    goal_text = goal.lower()
    constraint_text = constraints.lower()

    budget_cautious = "budget" in constraint_text or "cost" in constraint_text or "low spend" in constraint_text
    protect_vulnerable = "senior" in constraint_text or "vulnerable" in constraint_text or "poor" in constraint_text

    policies = [
        {
            "name": "Targeted Government School Expansion",
            "description": "Increase school capacity in low-enrollment and underserved towns, with phased teacher recruitment and classroom upgrades.",
            "benefits": "Improves literacy and long-term workforce quality while reducing education inequality.",
            "risks": "If hiring and operating budgets lag behind expansion, learning quality may dip short term.",
            "affected": "Students, teachers, low-income households, local education departments",
        },
        {
            "name": "Town Employment Accelerator Program",
            "description": "Align local skills training with private-sector demand and incentivize hiring in high-unemployment pockets.",
            "benefits": "Raises employment and household income, reducing pressure on welfare systems.",
            "risks": "Placement outcomes depend on sustained employer participation and training quality.",
            "affected": "Youth job seekers, small businesses, local labor offices",
        },
        {
            "name": "Integrated Basic Services Upgrade",
            "description": "Bundle school expansion with transport, digital connectivity, and primary healthcare support for high-need areas.",
            "benefits": "Makes policy outcomes more durable by reducing infrastructure and service bottlenecks.",
            "risks": "Cross-department coordination can slow implementation without clear governance ownership.",
            "affected": "Rural/underserved communities, women and children, local public service providers",
        },
    ]

    if "housing" in goal_text:
        policies[1]["name"] = "Affordable Housing and Jobs Linkage"
        policies[1]["description"] = "Combine rental support with construction-linked local hiring and skill pathways."
    if budget_cautious:
        policies[2]["name"] = "Phased Services Upgrade Plan"
        policies[2]["description"] = "Prioritize highest-impact towns first and expand in phases to keep annual spend controlled."
    if protect_vulnerable:
        policies[0]["affected"] = "Low-income households, girls, vulnerable communities, district education teams"

    return policies


def _run_ai_engine_policy(goal: str):
    ai_engine_dir = str(AI_ENGINE_MAIN_PATH.parent)
    if ai_engine_dir not in sys.path:
        sys.path.insert(0, ai_engine_dir)

    spec = importlib.util.spec_from_file_location("ai_engine_graph", AI_ENGINE_GRAPH_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("AI engine module not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "run_graph"):
        raise RuntimeError("AI engine run_graph not available")
    result = module.run_graph(goal)
    return result


@api_view(['POST'])
def run_simulation(request):
    policy = request.data or {}
    payload, _ = _run_simulation_core(policy, row_limit=50)
    return Response(payload)


@api_view(['POST'])
def advisor_policy(request):
    goal = str(request.data.get("message", "")).strip()
    constraints = str(request.data.get("constraints", "")).strip()
    if not goal:
        return Response({"error": "Goal message is required."}, status=400)

    query = goal if not constraints else f"{goal}\nConstraints: {constraints}"
    warnings = []
    engine_status = "ai-engine"

    try:
        result = _run_ai_engine_policy(query)
        policies = result.get("policies", [])
        warnings.extend(result.get("errors", []))
        if not isinstance(policies, list) or not policies:
            raise RuntimeError("AI engine returned no policies")
    except Exception as e:
        engine_status = "fallback"
        warnings.append(f"AI engine unavailable, used fallback recommender: {e}")
        policies = _fallback_policy_recommendations(goal, constraints)

    return Response({
        "response": policies[:3],
        "warnings": warnings,
        "engineStatus": engine_status,
    })


@api_view(['POST'])
def save_simulation_report(request):
    policy = request.data or {}
    payload, result_df = _run_simulation_core(policy, row_limit=50)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_id = f"sim_{uuid.uuid4().hex[:12]}"
    csv_path = REPORTS_DIR / f"{report_id}.csv"
    json_path = REPORTS_DIR / f"{report_id}.json"

    result_df.to_csv(csv_path, index=False)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "reportId": report_id,
                "policy": policy,
                "summary": {
                    "changes": payload["changes"],
                    "summaryCards": payload["summaryCards"],
                    "compareMetrics": payload["compareMetrics"],
                    "agentImpacts": payload["agentImpacts"],
                },
            },
            f,
            ensure_ascii=True,
            indent=2,
        )

    return Response({
        "message": "Simulation report saved.",
        "reportId": report_id,
        "exportUrl": f"/api/reports/{report_id}/export/",
    })


@api_view(['GET'])
def export_simulation_report(request, report_id):
    csv_path = REPORTS_DIR / f"{report_id}.csv"
    if not csv_path.exists():
        raise Http404("Report not found")
    return FileResponse(open(csv_path, "rb"), as_attachment=True, filename=f"{report_id}.csv")


@api_view(['GET'])
def list_simulation_reports(request):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    reports = []

    for json_file in sorted(REPORTS_DIR.glob("sim_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                report = json.load(f)
            report_id = report.get("reportId")
            summary = report.get("summary", {})
            changes = summary.get("changes")
            changed_text = f"{changes} decision changes" if isinstance(changes, int) else "Simulation report"
            reports.append({
                "reportId": report_id,
                "title": f"Simulation Report {report_id}",
                "type": "simulation",
                "description": changed_text,
                "createdAt": json_file.stat().st_mtime,
                "exportUrl": f"/api/reports/{report_id}/export/",
            })
        except Exception:
            continue

    return Response({"reports": reports})


def _format_report_date(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts).strftime("%b %d, %Y")


def _policy_short_name(policy: dict) -> str:
    p = {
        "education_boost": int(policy.get("education_boost") or 0),
        "employment_boost": int(policy.get("employment_boost") or 0),
        "infra_boost": int(policy.get("infra_boost") or 0),
        "health_boost": int(policy.get("health_boost") or 0),
        "poverty_reduction": int(policy.get("poverty_reduction") or 0),
        "school_increase": int(policy.get("school_increase") or 0),
        "income_boost": int(policy.get("income_boost") or 0),
    }
    bits = []
    if p["education_boost"]:
        bits.append(f"Edu +{p['education_boost']}")
    if p["employment_boost"]:
        bits.append(f"Jobs +{p['employment_boost']}")
    if p["infra_boost"]:
        bits.append(f"Infra +{p['infra_boost']}")
    if p["health_boost"]:
        bits.append(f"Health +{p['health_boost']}")
    if p["poverty_reduction"]:
        bits.append(f"Poverty −{p['poverty_reduction']}")
    if p["school_increase"]:
        bits.append(f"Schools +{p['school_increase']}")
    ib = p["income_boost"]
    if ib:
        bits.append(f"Income +{ib // 1000}k" if ib >= 1000 else f"Income +{ib}")
    name = ", ".join(bits[:4]) if bits else "Policy simulation"
    if len(name) > 52:
        name = name[:49] + "…"
    return name


def _policy_focus_type(policy: dict) -> str:
    weights = [
        ("education_boost", "Education", float(policy.get("education_boost") or 0)),
        ("employment_boost", "Labor market", float(policy.get("employment_boost") or 0)),
        ("infra_boost", "Infrastructure", float(policy.get("infra_boost") or 0)),
        ("health_boost", "Healthcare", float(policy.get("health_boost") or 0)),
        ("poverty_reduction", "Poverty relief", float(policy.get("poverty_reduction") or 0)),
        ("school_increase", "Schools", float(policy.get("school_increase") or 0) / 4.0),
        ("income_boost", "Income support", float(policy.get("income_boost") or 0) / 2000.0),
    ]
    best_label = "Policy simulation"
    best_w = -1.0
    for _, label, w in weights:
        if w > best_w:
            best_w = w
            best_label = label
    return best_label


def _simulation_score_from_summary(summary: dict) -> int:
    impacts = summary.get("agentImpacts") or []
    scores = []
    for x in impacts:
        s = x.get("score")
        if isinstance(s, (int, float)):
            scores.append(float(s))
    if scores:
        return int(_clamp(round(sum(scores) / len(scores)), 0, 99))
    changes = summary.get("changes")
    if isinstance(changes, int) and changes > 0:
        return int(_clamp(50 + min(45, changes // 15), 40, 95))
    return 55


def _build_dashboard_alerts():
    economy = _load_csv("economy.csv")
    healthcare = _load_csv("healthcare.csv")
    infrastructure = _load_csv("infrastructure.csv")
    education = _load_csv("education.csv")

    alerts = []
    next_id = 1
    avg_unemp = float(economy["unemployment_rate"].mean())
    high_unemp = int((economy["unemployment_rate"] >= 15).sum())
    if avg_unemp >= 8 or high_unemp > 0:
        sev = "danger" if avg_unemp >= 12 or high_unemp >= 10 else "warning"
        alerts.append({
            "id": next_id,
            "type": sev,
            "title": "Unemployment pressure detected",
            "description": (
                f"Average unemployment is {avg_unemp:.1f}%; {high_unemp} towns are at 15% or higher. "
                "Prioritize jobs, skills, and local employer partnerships."
            ),
            "date": "Live dataset",
        })
        next_id += 1

    crit_pov = int((economy["poverty_rate"] >= 30).sum())
    avg_poverty = float(economy["poverty_rate"].mean())
    if crit_pov > 0 or avg_poverty >= 22:
        alerts.append({
            "id": next_id,
            "type": "danger" if crit_pov >= 5 else "warning",
            "title": "High poverty concentration",
            "description": (
                f"{crit_pov} towns have poverty at 30% or above (average {avg_poverty:.1f}%). "
                "Target welfare, livelihoods, and education access."
            ),
            "date": "Live dataset",
        })
        next_id += 1

    low_net = int((infrastructure["internet_penetration"] < 35).sum())
    if low_net > 3:
        alerts.append({
            "id": next_id,
            "type": "info",
            "title": "Digital connectivity gaps",
            "description": (
                f"{low_net} towns show internet penetration under 35%. "
                "Infrastructure and digital literacy programs can widen access."
            ),
            "date": "Live dataset",
        })
        next_id += 1

    avg_infant = float(healthcare["infant_mortality"].mean())
    if avg_infant >= 20:
        alerts.append({
            "id": next_id,
            "type": "warning",
            "title": "Healthcare stress signal",
            "description": (
                f"Average infant mortality is {avg_infant:.1f}. "
                "Strengthen primary care, maternal health, and facility coverage."
            ),
            "date": "Live dataset",
        })
        next_id += 1

    avg_lit = float(education["literacy_rate"].mean())
    if avg_lit < 70:
        alerts.append({
            "id": next_id,
            "type": "info",
            "title": "Literacy below target band",
            "description": (
                f"Mean literacy is {avg_lit:.1f}%. "
                "School quality, attendance, and adult learning can lift outcomes."
            ),
            "date": "Live dataset",
        })
        next_id += 1

    if not alerts:
        alerts.append({
            "id": 1,
            "type": "info",
            "title": "Town indicators in a stable band",
            "description": "No severe threshold breaches in the current CSV snapshot. Continue monitoring vulnerable towns.",
            "date": "Live dataset",
        })

    return alerts


@api_view(['GET'])
def dashboard_alerts(request):
    try:
        alerts = _build_dashboard_alerts()
    except Exception as e:
        return Response({"error": str(e), "alerts": []}, status=500)
    return Response({"alerts": alerts, "count": len(alerts)})


@api_view(['GET'])
def recent_simulations(request):
    limit = request.query_params.get("limit", "6")
    try:
        n = max(1, min(20, int(limit)))
    except ValueError:
        n = 6

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = []

    for json_file in sorted(REPORTS_DIR.glob("sim_*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        if len(out) >= n:
            break
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                report = json.load(f)
            report_id = report.get("reportId")
            if not report_id:
                continue
            policy = report.get("policy") or {}
            summary = report.get("summary") or {}
            mtime = json_file.stat().st_mtime
            out.append({
                "id": report_id,
                "name": _policy_short_name(policy),
                "date": _format_report_date(mtime),
                "score": _simulation_score_from_summary(summary),
                "type": _policy_focus_type(policy),
            })
        except Exception:
            continue

    return Response({"simulations": out})


@api_view(['GET'])
def town_analytics(request):
    demographics = _load_csv("demographics.csv")
    economy = _load_csv("economy.csv")
    infrastructure = _load_csv("infrastructure.csv")

    # Population by age group, split using overall male/female ratio.
    male_total = demographics["male_population"].sum()
    female_total = demographics["female_population"].sum()
    total_gender = male_total + female_total
    male_ratio = float(male_total / total_gender) if total_gender else 0.5
    female_ratio = 1 - male_ratio

    age_groups = [
        ("0-14", "age_0_14"),
        ("15-24", "age_15_60"),
        ("25-34", "age_15_60"),
        ("35-44", "age_15_60"),
        ("45-54", "age_15_60"),
        ("55-64", "age_60_plus"),
        ("65+", "age_60_plus"),
    ]
    population_data = []
    for label, col in age_groups:
        group_total = demographics[col].sum()
        population_data.append({
            "group": label,
            "male": int(group_total * male_ratio),
            "female": int(group_total * female_ratio),
        })

    # Create year-wise trend by bucketing towns into 7 groups.
    years = ["2019", "2020", "2021", "2022", "2023", "2024", "2025"]
    economy = economy.copy()
    economy["year_bucket"] = (economy["town_id"] % 7).map(lambda x: years[x])
    trend = (
        economy.groupby("year_bucket", as_index=False)[["employment_rate", "unemployment_rate"]]
        .mean()
        .round(2)
    )
    year_order = {year: idx for idx, year in enumerate(years)}
    trend = trend.sort_values("year_bucket", key=lambda s: s.map(year_order))
    employment_trend = [
        {"year": row["year_bucket"], "employed": row["employment_rate"], "unemployed": row["unemployment_rate"]}
        for _, row in trend.iterrows()
    ]

    # Income distribution from real avg income.
    bins = [0, 100000, 200000, 300000, 400000, 500000, 10_000_000]
    labels = ["<$100k", "$100-200k", "$200-300k", "$300-400k", "$400-500k", ">$500k"]
    income_bins = pd.cut(economy["avg_income"], bins=bins, labels=labels, include_lowest=True)
    income_counts = income_bins.value_counts().reindex(labels, fill_value=0)
    income_distribution = [
        {"bracket": bracket, "count": int(count)} for bracket, count in income_counts.items()
    ]

    # Economic sector shares from economy CSV averages.
    economic_sectors = [
        {"sector": "Agriculture", "share": round(float(economy["agriculture_percent"].mean()), 2)},
        {"sector": "Industry", "share": round(float(economy["industry_percent"].mean()), 2)},
        {"sector": "Services", "share": round(float(economy["services_percent"].mean()), 2)},
    ]

    # Cost-of-living proxy index using income, unemployment and slum% (normalized).
    merged = economy.merge(infrastructure[["town_id", "slum_population_percent"]], on="town_id", how="left")
    merged["year_bucket"] = (merged["town_id"] % 6).map(lambda x: str(2020 + x))
    by_year = merged.groupby("year_bucket", as_index=False).agg({
        "avg_income": "mean",
        "unemployment_rate": "mean",
        "slum_population_percent": "mean",
    })
    min_income, max_income = by_year["avg_income"].min(), by_year["avg_income"].max()
    min_unemp, max_unemp = by_year["unemployment_rate"].min(), by_year["unemployment_rate"].max()
    min_slum, max_slum = by_year["slum_population_percent"].min(), by_year["slum_population_percent"].max()

    def _norm(val, low, high):
        return (val - low) / (high - low) if high > low else 0.5

    index_rows = []
    for _, row in by_year.iterrows():
        income_score = _norm(row["avg_income"], min_income, max_income)
        unemp_score = 1 - _norm(row["unemployment_rate"], min_unemp, max_unemp)
        slum_score = 1 - _norm(row["slum_population_percent"], min_slum, max_slum)
        score = (0.45 * income_score) + (0.35 * unemp_score) + (0.20 * slum_score)
        index_rows.append({"year": row["year_bucket"], "score": score})

    min_score = min(x["score"] for x in index_rows)
    max_score = max(x["score"] for x in index_rows)
    cost_of_living_index = []
    for row in sorted(index_rows, key=lambda x: x["year"]):
        scaled = 100 + (20 * _norm(row["score"], min_score, max_score))
        cost_of_living_index.append({"year": row["year"], "index": round(float(scaled), 2)})

    return Response({
        "populationData": population_data,
        "employmentTrend": employment_trend,
        "incomeDistribution": income_distribution,
        "economicSectors": economic_sectors,
        "costOfLivingIndex": cost_of_living_index,
    })


@api_view(['GET'])
def analytics_summary(request):
    demographics = _load_csv("demographics.csv")
    economy = _load_csv("economy.csv")
    healthcare = _load_csv("healthcare.csv")
    infrastructure = _load_csv("infrastructure.csv")

    total_population = int(demographics["total_population"].sum())
    avg_employment = round(float(economy["employment_rate"].mean()), 2)
    avg_unemployment = round(float(economy["unemployment_rate"].mean()), 2)
    avg_income = round(float(economy["avg_income"].mean()), 2)
    avg_poverty = round(float(economy["poverty_rate"].mean()), 2)
    avg_literacy = round(float(_load_csv("education.csv")["literacy_rate"].mean()), 2)
    avg_infant_mortality = round(float(healthcare["infant_mortality"].mean()), 2)
    avg_internet = round(float(infrastructure["internet_penetration"].mean()), 2)

    summary_lines = [
        f"The dataset covers {len(demographics)} towns with a combined population of {total_population:,}.",
        f"Average employment is {avg_employment}% while unemployment is {avg_unemployment}%.",
        f"Average annual income is {avg_income:,.0f} and poverty rate is {avg_poverty}%.",
        f"Literacy averages {avg_literacy}%, with internet penetration at {avg_internet}%.",
        f"Healthcare risk remains notable with average infant mortality at {avg_infant_mortality}.",
    ]

    key_risk = (
        "High unemployment and poverty overlap in multiple towns; targeted jobs + education policy should be prioritized."
        if avg_unemployment >= 10 and avg_poverty >= 20
        else "Core indicators are stable, but vulnerable towns still need focused social support."
    )

    # 10-agent reaction block from backend/agents.json.
    agents = _load_agents()
    top_poverty_towns = int((economy["poverty_rate"] >= 30).sum())
    low_employment_towns = int((economy["employment_rate"] < 60).sum())
    low_infra_towns = int((infrastructure["internet_penetration"] < 40).sum())

    agent_reactions = []
    for agent in agents:
        focus = ", ".join(agent.get("focus_areas", [])[:2])
        reaction = (
            f"{agent['name']} suggests prioritizing {focus}. "
            f"Signal snapshot: {top_poverty_towns} high-poverty towns, "
            f"{low_employment_towns} low-employment towns, {low_infra_towns} low-connectivity towns."
        )
        agent_reactions.append({
            "cluster": agent.get("cluster"),
            "name": agent.get("name"),
            "reaction": reaction,
        })

    return Response({
        "title": "AI-Generated Narrative Report",
        "subtitle": "Generated from live town CSV analytics",
        "summaryLines": summary_lines,
        "keyRisk": key_risk,
        "agentReactions": agent_reactions,
    })