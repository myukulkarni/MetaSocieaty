import pandas as pd
import joblib

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load("backend/model.pkl")

policy_map = {
    0: "Employment Boost",
    1: "Education Improvement",
    2: "Infrastructure Development",
    3: "Healthcare Investment"
}

# ==========================
# APPLY POLICY (DYNAMIC INPUT)
# ==========================
def apply_policy(df, policy_inputs):
    
    df = df.copy()

    # 🔥 Dynamic inputs (expandable)
    df["literacy_rate"] += policy_inputs.get("education_boost", 0)
    df["employment_rate"] += policy_inputs.get("employment_boost", 0)
    df["electricity_access"] += policy_inputs.get("infra_boost", 0)
    df["hospitals"] += policy_inputs.get("health_boost", 0)

    # NEW FACTORS 👇
    df["avg_income"] += policy_inputs.get("income_boost", 0)
    df["poverty_rate"] -= policy_inputs.get("poverty_reduction", 0)
    df["schools"] += policy_inputs.get("school_increase", 0)

    return df

# ==========================
# RUN SIMULATION (NO SAVE)
# ==========================
def simulate(policy_inputs):
    
    df = pd.read_csv("backend/output/clustered_towns.csv")

    df_policy = apply_policy(df, policy_inputs)

    features = df_policy[[
        "literacy_rate",
        "employment_rate",
        "avg_income",
        "poverty_rate",
        "electricity_access",
        "hospitals",
        "schools"
    ]]

    predictions = model.predict(features)

    df_policy["decision"] = [policy_map[p] for p in predictions]

    return df_policy  # 👈 IMPORTANT (no saving)

# ==========================
# SAVE REPORT (ONLY WHEN CALLED)
# ==========================
def save_report(df, filename="backend/output/final_report.csv"):
    df.to_csv(filename, index=False)
    print(f"✅ Report saved at {filename}")