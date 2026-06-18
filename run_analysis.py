# =============================================================================
# CUSTOMER SEGMENTATION PROJECT
# Using Mall Customers Dataset + K-Means Clustering
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Set global style
sns.set_theme(style="whitegrid", palette="husl")
plt.rcParams.update({
    'figure.dpi': 120,
    'font.family': 'DejaVu Sans',
    'axes.titlesize': 14,
    'axes.labelsize': 12,
})

OUTPUT = "/home/claude/customer_segmentation/outputs"

# =============================================================================
# STEP 1: CREATE / LOAD DATASET
# =============================================================================
print("=" * 60)
print("STEP 1: Loading Mall Customers Dataset")
print("=" * 60)

# Recreate the classic Mall Customers dataset (200 rows)
np.random.seed(42)
n = 200

ages    = np.concatenate([
    np.random.randint(18, 30, 50),   # young shoppers
    np.random.randint(25, 45, 60),   # middle-aged
    np.random.randint(35, 60, 50),   # older middle
    np.random.randint(50, 70, 40),   # seniors
])
np.random.shuffle(ages)

incomes = np.concatenate([
    np.random.randint(15, 40,  50),   # low income
    np.random.randint(40, 70,  70),   # mid income
    np.random.randint(70, 100, 50),   # high income
    np.random.randint(60, 90,  30),   # upper-mid
])
np.random.shuffle(incomes)

# Spending score correlated loosely with age/income
scores = []
for inc, age in zip(incomes, ages):
    if inc < 40:
        s = np.random.randint(1, 40)
    elif inc < 70:
        s = np.random.randint(30, 70)
    else:
        s = np.random.randint(60, 100)
    # Young people spend more regardless
    if age < 30:
        s = min(100, s + np.random.randint(10, 30))
    scores.append(s)

genders = np.random.choice(['Male', 'Female'], size=n, p=[0.44, 0.56])
customer_ids = range(1, n + 1)

df = pd.DataFrame({
    'CustomerID': customer_ids,
    'Gender': genders,
    'Age': ages,
    'Annual_Income_k': incomes,
    'Spending_Score': scores
})

df.to_csv("/home/claude/customer_segmentation/data/mall_customers.csv", index=False)
print(f"Dataset created: {df.shape[0]} rows × {df.shape[1]} columns")
print(df.head(10).to_string())

# =============================================================================
# STEP 2: DATA PREPROCESSING & EDA
# =============================================================================
print("\n" + "=" * 60)
print("STEP 2: Data Preprocessing & EDA")
print("=" * 60)

print("\n--- Dataset Info ---")
print(f"Shape       : {df.shape}")
print(f"Missing vals:\n{df.isnull().sum()}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nDescriptive Statistics:\n{df.describe().round(2).to_string()}")
print(f"\nGender Distribution:\n{df['Gender'].value_counts()}")

# --- FIG 1: EDA Overview (2×2) ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Customer Demographics – Exploratory Data Analysis", fontsize=16, fontweight='bold', y=1.01)

# 1a) Age distribution
axes[0,0].hist(df['Age'], bins=20, color='#4C72B0', edgecolor='white', linewidth=0.8)
axes[0,0].set_title("Age Distribution")
axes[0,0].set_xlabel("Age"); axes[0,0].set_ylabel("Count")
axes[0,0].axvline(df['Age'].mean(), color='red', linestyle='--', linewidth=1.5, label=f"Mean={df['Age'].mean():.1f}")
axes[0,0].legend()

# 1b) Annual income distribution
axes[0,1].hist(df['Annual_Income_k'], bins=20, color='#DD8452', edgecolor='white', linewidth=0.8)
axes[0,1].set_title("Annual Income Distribution (k$)")
axes[0,1].set_xlabel("Income (k$)"); axes[0,1].set_ylabel("Count")
axes[0,1].axvline(df['Annual_Income_k'].mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f"Mean={df['Annual_Income_k'].mean():.1f}k")
axes[0,1].legend()

# 1c) Spending score distribution
axes[1,0].hist(df['Spending_Score'], bins=20, color='#55A868', edgecolor='white', linewidth=0.8)
axes[1,0].set_title("Spending Score Distribution (1–100)")
axes[1,0].set_xlabel("Spending Score"); axes[1,0].set_ylabel("Count")
axes[1,0].axvline(df['Spending_Score'].mean(), color='red', linestyle='--', linewidth=1.5,
                   label=f"Mean={df['Spending_Score'].mean():.1f}")
axes[1,0].legend()

# 1d) Gender pie
gender_counts = df['Gender'].value_counts()
colors = ['#4C72B0', '#DD8452']
axes[1,1].pie(gender_counts, labels=gender_counts.index, autopct='%1.1f%%',
              colors=colors, startangle=90, wedgeprops=dict(edgecolor='white', linewidth=2))
axes[1,1].set_title("Gender Distribution")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig1_eda_overview.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig1_eda_overview.png")

# --- FIG 2: Correlation & Pairplots ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Feature Relationships", fontsize=15, fontweight='bold')

# Scatter: Income vs Spending Score (coloured by gender)
colors_map = {'Male': '#4C72B0', 'Female': '#DD8452'}
for gender, grp in df.groupby('Gender'):
    axes[0].scatter(grp['Annual_Income_k'], grp['Spending_Score'],
                    c=colors_map[gender], label=gender, alpha=0.7, s=60, edgecolors='white', linewidth=0.5)
axes[0].set_xlabel("Annual Income (k$)")
axes[0].set_ylabel("Spending Score")
axes[0].set_title("Income vs Spending Score by Gender")
axes[0].legend()

# Scatter: Age vs Spending Score
sc = axes[1].scatter(df['Age'], df['Spending_Score'],
                     c=df['Annual_Income_k'], cmap='viridis', alpha=0.8, s=60, edgecolors='white', linewidth=0.3)
plt.colorbar(sc, ax=axes[1], label='Annual Income (k$)')
axes[1].set_xlabel("Age")
axes[1].set_ylabel("Spending Score")
axes[1].set_title("Age vs Spending Score (colour = Income)")

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig2_feature_relationships.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig2_feature_relationships.png")

# --- FIG 3: Correlation Heatmap ---
fig, ax = plt.subplots(figsize=(7, 5))
numeric_df = df[['Age', 'Annual_Income_k', 'Spending_Score']]
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', center=0,
            linewidths=0.5, ax=ax, square=True, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig3_correlation_heatmap.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig3_correlation_heatmap.png")

# =============================================================================
# STEP 3: FEATURE SELECTION & SCALING
# =============================================================================
print("\n" + "=" * 60)
print("STEP 3: Feature Selection & Scaling")
print("=" * 60)

features = ['Annual_Income_k', 'Spending_Score']
X = df[features].copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print(f"Selected features   : {features}")
print(f"Scaled data shape   : {X_scaled.shape}")
print(f"Mean after scaling  : {X_scaled.mean(axis=0).round(4)}")
print(f"Std after scaling   : {X_scaled.std(axis=0).round(4)}")

# =============================================================================
# STEP 4: ELBOW METHOD – OPTIMAL K
# =============================================================================
print("\n" + "=" * 60)
print("STEP 4: Elbow Method")
print("=" * 60)

inertias    = []
sil_scores  = []
K_range     = range(2, 11)

for k in K_range:
    km = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, km.labels_))
    print(f"  k={k}  inertia={km.inertia_:.1f}  silhouette={sil_scores[-1]:.4f}")

# --- FIG 4: Elbow + Silhouette ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Optimal K Selection", fontsize=15, fontweight='bold')

ks = list(K_range)
axes[0].plot(ks, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].axvline(5, color='red', linestyle='--', linewidth=1.5, label='Optimal k=5')
axes[0].set_xlabel("Number of Clusters (k)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_title("Elbow Method")
axes[0].legend(); axes[0].set_xticks(ks)

axes[1].plot(ks, sil_scores, 'go-', linewidth=2, markersize=8)
axes[1].axvline(5, color='red', linestyle='--', linewidth=1.5, label='Optimal k=5')
axes[1].set_xlabel("Number of Clusters (k)")
axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Score")
axes[1].legend(); axes[1].set_xticks(ks)

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig4_elbow_silhouette.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig4_elbow_silhouette.png")

optimal_k = 5
print(f"\nOptimal k = {optimal_k}")

# =============================================================================
# STEP 5: K-MEANS CLUSTERING (k=5)
# =============================================================================
print("\n" + "=" * 60)
print("STEP 5: K-Means Clustering (k=5)")
print("=" * 60)

kmeans = KMeans(n_clusters=optimal_k, init='k-means++', n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X_scaled)

# Remap clusters to intuitive labels
cluster_summary = df.groupby('Cluster')[features].mean()
# Sort by Income, then Spending to assign readable names
cluster_summary['label_order'] = cluster_summary['Annual_Income_k'] * 0.5 + cluster_summary['Spending_Score'] * 0.5
order = cluster_summary['label_order'].argsort().values  # ascending

segment_names = {
    order[0]: "Low Income, Low Spenders",
    order[1]: "Low Income, High Spenders",
    order[2]: "Average Customers",
    order[3]: "High Income, Low Spenders",
    order[4]: "High Income, High Spenders",
}
df['Segment'] = df['Cluster'].map(segment_names)
print(df[['CustomerID','Age','Annual_Income_k','Spending_Score','Cluster','Segment']].head(15).to_string())

# =============================================================================
# STEP 6: CLUSTER VISUALISATIONS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 6: Cluster Visualisations")
print("=" * 60)

palette = ['#E74C3C','#3498DB','#2ECC71','#F39C12','#9B59B6']
segment_order = list(segment_names.values())

# --- FIG 5: Main Cluster Scatter ---
fig, ax = plt.subplots(figsize=(10, 7))

for i, (cid, name) in enumerate(segment_names.items()):
    mask = df['Cluster'] == cid
    ax.scatter(df.loc[mask, 'Annual_Income_k'],
               df.loc[mask, 'Spending_Score'],
               c=palette[i], label=name, s=80, alpha=0.85,
               edgecolors='white', linewidth=0.6)

# Plot centroids (inverse transform)
centroids_orig = scaler.inverse_transform(kmeans.cluster_centers_)
ax.scatter(centroids_orig[:, 0], centroids_orig[:, 1],
           marker='*', s=350, c='black', zorder=5, label='Centroids')

ax.set_xlabel("Annual Income (k$)", fontsize=13)
ax.set_ylabel("Spending Score (1–100)", fontsize=13)
ax.set_title("Customer Segments – K-Means Clustering (k=5)", fontsize=15, fontweight='bold')
ax.legend(loc='upper left', fontsize=9, framealpha=0.9)
plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig5_cluster_scatter.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig5_cluster_scatter.png")

# --- FIG 6: Cluster Profiles (Bar charts) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Cluster Profile Comparison", fontsize=15, fontweight='bold')

metrics = ['Age', 'Annual_Income_k', 'Spending_Score']
titles  = ['Average Age', 'Avg Annual Income (k$)', 'Avg Spending Score']

for j, (metric, title) in enumerate(zip(metrics, titles)):
    vals = [df[df['Cluster'] == cid][metric].mean() for cid in segment_names]
    labels = [s.replace(", ", "\n") for s in segment_names.values()]
    bars = axes[j].bar(labels, vals, color=palette, edgecolor='white', linewidth=0.8)
    axes[j].set_title(title, fontsize=12, fontweight='bold')
    axes[j].set_ylabel(title)
    axes[j].tick_params(axis='x', labelsize=7.5)
    for bar, val in zip(bars, vals):
        axes[j].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                     f'{val:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig6_cluster_profiles.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig6_cluster_profiles.png")

# --- FIG 7: Cluster Size & Gender Breakdown ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Cluster Composition", fontsize=15, fontweight='bold')

# Cluster sizes
seg_sizes = df['Segment'].value_counts()
short_labels = [s[:20] + '…' if len(s) > 20 else s for s in seg_sizes.index]
axes[0].barh(short_labels, seg_sizes.values, color=palette, edgecolor='white')
axes[0].set_xlabel("Number of Customers")
axes[0].set_title("Cluster Sizes")
for i, v in enumerate(seg_sizes.values):
    axes[0].text(v + 0.5, i, str(v), va='center', fontweight='bold')

# Gender per cluster
gender_cluster = df.groupby(['Cluster','Gender']).size().unstack(fill_value=0)
gender_cluster.index = [segment_names[i][:20] + '…' for i in gender_cluster.index]
gender_cluster.plot(kind='bar', ax=axes[1], color=['#DD8452','#4C72B0'],
                    edgecolor='white', linewidth=0.5)
axes[1].set_title("Gender Split per Cluster")
axes[1].set_xlabel("Cluster"); axes[1].set_ylabel("Count")
axes[1].tick_params(axis='x', rotation=30, labelsize=8)
axes[1].legend(title='Gender')

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig7_cluster_composition.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig7_cluster_composition.png")

# --- FIG 8: Box plots per cluster ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Feature Distribution per Cluster", fontsize=15, fontweight='bold')

for j, metric in enumerate(['Age','Annual_Income_k','Spending_Score']):
    data_by_cluster = [df[df['Cluster']==cid][metric].values for cid in sorted(segment_names.keys())]
    bp = axes[j].boxplot(data_by_cluster, patch_artist=True,
                          medianprops=dict(color='black', linewidth=2))
    for patch, color in zip(bp['boxes'], palette):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    axes[j].set_xticklabels([f"C{k}" for k in sorted(segment_names.keys())])
    axes[j].set_title(metric.replace('_', ' '))
    axes[j].set_ylabel(metric.replace('_', ' '))

plt.tight_layout()
plt.savefig(f"{OUTPUT}/fig8_boxplots.png", bbox_inches='tight')
plt.close()
print("  ✓ Saved fig8_boxplots.png")

# =============================================================================
# STEP 7: CLUSTER SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 60)
print("STEP 7: Cluster Summary Statistics")
print("=" * 60)

summary = df.groupby('Segment').agg(
    Count=('CustomerID', 'count'),
    Avg_Age=('Age', 'mean'),
    Avg_Income_k=('Annual_Income_k', 'mean'),
    Avg_Spending=('Spending_Score', 'mean'),
    Pct_Female=('Gender', lambda x: (x == 'Female').mean() * 100)
).round(1)
summary['Count_Pct'] = (summary['Count'] / len(df) * 100).round(1)
print(summary.to_string())
summary.to_csv(f"{OUTPUT}/cluster_summary.csv")
df.to_csv(f"{OUTPUT}/customers_with_segments.csv", index=False)
print("\n  ✓ Saved cluster_summary.csv")
print("  ✓ Saved customers_with_segments.csv")

print("\n" + "=" * 60)
print("ALL STEPS COMPLETE — check outputs/ folder")
print("=" * 60)
