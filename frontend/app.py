import streamlit as st
import pandas as pd
import json
import matplotlib.pyplot as plt
import requests

# ==========================
# LOAD AGENTS
# ==========================
with open("backend/agents.json", "r") as f:
    agents = json.load(f)

# ==========================
# SESSION STATE
# ==========================
if "result_df" not in st.session_state:
    st.session_state.result_df = None

if "changes" not in st.session_state:
    st.session_state.changes = 0

# ==========================
# UI HEADER
# ==========================
st.title("🏙️ AI Town Policy Simulation Dashboard")
st.markdown("### ⚙️ Adjust Policies & Simulate Impact")

st.info("Modify policy inputs below and click **Run Simulation** to see real-time impact.")

# ==========================
# POLICY CONTROLS (MAIN UI)
# ==========================
col1, col2, col3 = st.columns(3)

with col1:
    education_boost = st.slider("📚 Literacy Boost (%)", 0, 20, 5)
    employment_boost = st.slider("💼 Employment Boost (%)", 0, 20, 5)

with col2:
    infra_boost = st.slider("🏗️ Infrastructure Boost (%)", 0, 20, 5)
    health_boost = st.slider("🏥 Hospitals Increase", 0, 20, 5)

with col3:
    income_boost = st.slider("💰 Income Boost", 0, 50000, 10000)
    poverty_reduction = st.slider("📉 Poverty Reduction (%)", 0, 20, 5)
    school_increase = st.slider("🏫 Schools Increase", 0, 50, 10)

# ==========================
# RUN BUTTON
# ==========================
run = st.button("🚀 Run Simulation")

# ==========================
# API CALL
# ==========================
if run:

    policy = {
        "education_boost": education_boost,
        "employment_boost": employment_boost,
        "infra_boost": infra_boost,
        "health_boost": health_boost,
        "income_boost": income_boost,
        "poverty_reduction": poverty_reduction,
        "school_increase": school_increase
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/api/simulate/",
            json=policy
        )

        if response.status_code == 200:
            result = response.json()

            df = pd.DataFrame(result["data"])
            st.session_state.result_df = df
            st.session_state.changes = result["changes"]

        else:
            st.error("❌ API Error! Check backend server.")

    except:
        st.error("❌ Cannot connect to backend. Make sure Django server is running.")

# ==========================
# DISPLAY RESULTS
# ==========================
if st.session_state.result_df is not None:

    df = st.session_state.result_df

    # ==========================
    # SUMMARY
    # ==========================
    st.subheader("🧠 Summary")
    st.success(f"🔄 Decisions changed for **{st.session_state.changes} towns**")

    # ==========================
    # GRAPH
    # ==========================
    st.subheader("📊 Decision Distribution")

    if "new_decision" in df.columns:
        decision_counts = df["new_decision"].value_counts()

        fig, ax = plt.subplots()
        decision_counts.plot(kind="bar", ax=ax)
        plt.xticks(rotation=45)

        st.pyplot(fig)

    # ==========================
    # AGENT LEVEL VIEW
    # ==========================
    st.subheader("🤖 Agent Reactions")

    agent_outputs = []

    for cluster_id in range(10):
        agent = next(a for a in agents if a["cluster"] == cluster_id)
        cluster_data = df[df["cluster"] == cluster_id]

        if not cluster_data.empty:
            decision = cluster_data["new_decision"].mode()[0]
        else:
            decision = "No Data"

        agent_outputs.append({
            "Agent": agent["name"],
            "Cluster": cluster_id,
            "Decision": decision
        })

    agent_df = pd.DataFrame(agent_outputs)
    st.dataframe(agent_df, use_container_width=True)

    # ==========================
    # INDIVIDUAL VIEW
    # ==========================
    st.subheader("📍 Individual Town Decisions")

    st.dataframe(
        df[[
            "town_id",
            "cluster",
            "original_decision",
            "new_decision"
        ]],
        use_container_width=True
    )

    # ==========================
    # SAVE REPORT
    # ==========================
    if st.button("💾 Save Report"):
        df.to_csv("backend/output/final_report.csv", index=False)
        st.success("✅ Report Saved Successfully!")