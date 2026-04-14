import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==============================
# 📂 LOAD DATA
# ==============================
demographics = pd.read_csv("data/demographics.csv")
economy = pd.read_csv("data/economy.csv")
education = pd.read_csv("data/education.csv")
healthcare = pd.read_csv("data/healthcare.csv")
infrastructure = pd.read_csv("data/infrastructure.csv")
governance = pd.read_csv("data/governance.csv")

# ==============================
# 🔗 MERGE DATA
# ==============================
df = demographics.merge(economy, on="town_id") \
                 .merge(education, on="town_id") \
                 .merge(healthcare, on="town_id") \
                 .merge(infrastructure, on="town_id") \
                 .merge(governance, on="town_id")

print("✅ Data merged successfully")
print("Dataset shape:", df.shape)

# ==============================
# 🎯 SELECT FEATURES
# ==============================
features = df[[
    "literacy_rate",
    "employment_rate",
    "avg_income",
    "poverty_rate",
    "electricity_access",
    "hospitals",
    "schools"
]]

# ==============================
# ⚖️ SCALE DATA
# ==============================
scaler = StandardScaler()
scaled = scaler.fit_transform(features)

# ==============================
# 🤖 APPLY K-MEANS
# ==============================
NUM_CLUSTERS = 10   # 🔥 change this (5–15 recommended)

kmeans = KMeans(n_clusters=NUM_CLUSTERS, random_state=42)
df["cluster"] = kmeans.fit_predict(scaled)

print("\n✅ Clustering done!")

# ==============================
# 📊 PRINT RESULTS
# ==============================

# Total clusters
total_clusters = df["cluster"].nunique()
print(f"\n🔢 Total Clusters Created: {total_clusters}")

# Towns per cluster
print("\n📊 Towns per Cluster:")
print(df["cluster"].value_counts())

# Cluster characteristics
print("\n🧠 Cluster Characteristics (Average Values):")
cluster_summary = df.groupby("cluster")[[
    "literacy_rate",
    "employment_rate",
    "avg_income",
    "poverty_rate",
    "electricity_access",
    "hospitals",
    "schools"
]].mean()

print(cluster_summary)

# ==============================
# 💾 SAVE OUTPUT
# ==============================
output_path = "backend/output/clustered_towns.csv"
df.to_csv(output_path, index=False)

print(f"\n💾 File saved at: {output_path}")
print("✅ Ready for Agent Creation 🚀")