import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import seaborn as sns
import matplotlib.pyplot as plt

# ----------------------------
# LOAD DATA
# ----------------------------
# Example: Load CSV file
df = pd.read_excel("rawdata1.xlsx")

   # <-- change to your filename
print("Data Loaded Successfully!")
print(df.head())

# ----------------------------
# SELECT NUMERIC COLUMNS
# ----------------------------
numeric_df = df.select_dtypes(include=np.number)
numeric_cols = numeric_df.columns.tolist()

if len(numeric_cols) < 2:
    print("⚠️ Not enough numeric columns to perform clustering.")
    exit()

# ----------------------------
# KMEANS CLUSTERING
# ----------------------------
print("\nRunning KMeans Clustering...")

# Prepare data
X = numeric_df.fillna(0)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply KMeans clustering
kmeans = KMeans(n_clusters=3, random_state=42)
df['Study_Type'] = kmeans.fit_predict(X_scaled)

# Recommendation function
def recommend(study_type):
    if study_type == 0:
        return "Focus on consistency — use 25–30 min Pomodoro sessions with short breaks."
    elif study_type == 1:
        return "Excellent focus! Maintain deep work sessions and regular review cycles."
    else:
        return "Irregular study pattern — create a fixed timetable and track daily goals."

# Assign recommendations
df['Recommendation'] = df['Study_Type'].apply(recommend)

print("\nClustering Completed!")
print(df[['Study_Type', 'Recommendation']].head())

# ----------------------------
# VISUALIZE CLUSTER COUNTS
# ----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x=df['Study_Type'])
plt.title("Cluster Distribution")
plt.show()

# ----------------------------
# SAVE OUTPUT
# ----------------------------
df.to_csv("cluster_recommendations_output.csv", index=False)
print("\nResults saved as: cluster_recommendations_output.csv")
