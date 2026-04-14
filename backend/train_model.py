import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# load clustered data
df = pd.read_csv("backend/output/clustered_towns.csv")

# create labels
def assign_policy(row):
    if row["poverty_rate"] > 25:
        return 0
    elif row["literacy_rate"] < 70:
        return 1
    elif row["electricity_access"] < 75:
        return 2
    else:
        return 3

df["policy"] = df.apply(assign_policy, axis=1)

# features
X = df[[
    "literacy_rate",
    "employment_rate",
    "avg_income",
    "poverty_rate",
    "electricity_access",
    "hospitals",
    "schools"
]]

y = df["policy"]

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# save model
joblib.dump(model, "backend/model.pkl")

print("✅ Model trained and saved!")