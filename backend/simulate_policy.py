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
# APPLY POLICY (DYNAMIC)
# ==========================
def apply_policy(df, policy_inputs):

    df = df.copy()

    df["literacy_rate"] += policy_inputs.get("education_boost", 0)
    df["employment_rate"] += policy_inputs.get("employment_boost", 0)
    df["electricity_access"] += policy_inputs.get("infra_boost", 0)
    df["hospitals"] += policy_inputs.get("health_boost", 0)

    # 🔥 Advanced controls
    df["avg_income"] += policy_inputs.get("income_boost", 0)
    df["poverty_rate"] -= policy_inputs.get("poverty_reduction", 0)
    df["schools"] += policy_inputs.get("school_increase", 0)

    return df

# ==========================
# SIMULATE (NO SAVE)
# ==========================
def simulate(policy_inputs):

    df = pd.read_csv("backend/output/clustered_towns.csv")

    # 🔹 Original decisions
    features = df[[
        "literacy_rate",
        "employment_rate",
        "avg_income",
        "poverty_rate",
        "electricity_access",
        "hospitals",
        "schools"
    ]]

    original_pred = model.predict(features)
    df["original_decision"] = [policy_map[p] for p in original_pred]

    # 🔹 Apply policy
    df_policy = apply_policy(df, policy_inputs)

    features_policy = df_policy[[
        "literacy_rate",
        "employment_rate",
        "avg_income",
        "poverty_rate",
        "electricity_access",
        "hospitals",
        "schools"
    ]]

    new_pred = model.predict(features_policy)
    df["new_decision"] = [policy_map[p] for p in new_pred]

    # 🔥 Compare
    df["changed"] = df["original_decision"] != df["new_decision"]

    return df   # 👈 RETURN, DO NOT SAVE

# ==========================
# SAVE REPORT (MANUAL)
# ==========================
def save_report(df, filename="backend/output/final_report.csv"):
    df.to_csv(filename, index=False)
    print(f"✅ Report saved at {filename}")

# ==========================
# TEST RUN (OPTIONAL)
# ==========================
if __name__ == "__main__":

    sample_policy = {
        "education_boost": 5,
        "employment_boost": 5,
        "infra_boost": 5,
        "health_boost": 5,
        "income_boost": 10000,
        "poverty_reduction": 5,
        "school_increase": 10
    }

    result = simulate(sample_policy)

    print("✅ Simulation complete!")
    print(result.head())

    # save manually if needed
    # save_report(result)