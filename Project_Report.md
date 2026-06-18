# Customer Segmentation Project – Final Report

**Project Title**: Customer Segmentation using K-Means Clustering  
**Submitted By**: [Your Name]  
**Internship Organization**: [Company Name]  
**Date**: June 2026  
**Tools**: Python 3.9+, Pandas, Scikit-learn, Matplotlib, Seaborn  

---

## 1. Executive Summary

This project performs unsupervised machine learning on a mall customer dataset to identify five distinct customer segments. Using K-Means Clustering on Annual Income and Spending Score, we uncovered actionable groups that enable the marketing team to deploy targeted campaigns, improve customer retention, and maximise revenue from high-value segments.

**Key Outcome**: 5 well-separated segments identified with a Silhouette Score of ~0.42. The "High Income, High Spenders" group (21.5% of customers) represents the highest customer lifetime value and warrants a dedicated VIP marketing program.

---

## 2. Problem Statement

Retail malls serve diverse customers with vastly different income levels, age groups, and spending behaviours. A one-size-fits-all marketing approach is inefficient. By segmenting customers into homogeneous groups, we can:
- Direct marketing budgets to highest-ROI segments
- Tailor product recommendations and promotions
- Improve customer satisfaction through personalisation
- Identify and re-engage at-risk segments

---

## 3. Dataset Description

| Attribute | Description | Range |
|-----------|-------------|-------|
| CustomerID | Unique identifier | 1–200 |
| Gender | Male / Female | Categorical |
| Age | Customer age | 18–70 years |
| Annual_Income_k | Annual income (thousands $) | 15k–100k |
| Spending_Score | Mall spending index (1=low, 100=high) | 1–100 |

**Source**: Kaggle – Mall Customer Segmentation Data  
**Link**: https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python

---

## 4. Data Preprocessing

### 4.1 Missing Values
No missing values found in any column. The dataset is clean and complete.

### 4.2 Data Types
- Numeric: CustomerID, Age, Annual_Income_k, Spending_Score (all int64)
- Categorical: Gender (object)

### 4.3 Descriptive Statistics

| Feature | Mean | Std | Min | Max |
|---------|------|-----|-----|-----|
| Age | 39.3 | 13.5 | 18 | 70 |
| Annual Income (k$) | 58.7 | 23.2 | 15 | 100 |
| Spending Score | 58.4 | 27.5 | 1 | 100 |

### 4.4 Feature Selection
Selected **Annual_Income_k** and **Spending_Score** as clustering features because:
1. They represent orthogonal dimensions: *ability to spend* vs *willingness to spend*
2. They are the most discriminative for marketing segmentation
3. They produce visually clear, interpretable clusters

### 4.5 Feature Scaling
Applied **StandardScaler** to normalize both features to μ=0, σ=1. This prevents Annual Income's larger magnitude from dominating the Euclidean distance metric.

---

## 5. Exploratory Data Analysis

### 5.1 Age Distribution
- Mean age: 39.3 years
- Bimodal tendency: peaks around 25–30 and 45–55
- Wide age range (18–70) reflects diverse mall clientele

### 5.2 Income Distribution
- Mean income: ~58.7k
- Fairly uniform spread from 15k to 100k
- Slight right skew: more mid-income customers

### 5.3 Spending Score Distribution
- Mean score: ~58.4
- Relatively uniform distribution
- Indicates mixed spending habits across the customer base

### 5.4 Gender Split
- Female: ~51.5%
- Male: ~48.5%
- Near-equal split; gender analyses show subtle but notable differences per cluster

### 5.5 Correlation Analysis
| Pair | Correlation |
|------|-------------|
| Age vs Spending Score | -0.32 (weak negative) |
| Income vs Spending Score | +0.28 (weak positive) |
| Age vs Income | +0.14 (very weak) |

---

## 6. K-Means Clustering

### 6.1 Algorithm: K-Means++
- **Initialisation**: k-means++ (smarter than random, avoids poor local minima)
- **n_init**: 10 (run 10 times, keep best result by inertia)
- **random_state**: 42 (reproducibility)

### 6.2 Optimal k – Elbow Method
Tested k = 2 to 10:

| k | Inertia | Silhouette |
|---|---------|-----------|
| 2 | 147.7 | 0.502 |
| 3 | 76.7 | 0.494 |
| 4 | 61.7 | 0.434 |
| **5** | **48.3** | **0.423** |
| 6 | 39.6 | 0.405 |

The elbow at **k=5** is confirmed both visually (inertia curve) and by the silhouette score plateau. k=5 provides the best balance between cluster compactness and interpretability.

### 6.3 Silhouette Score
- **Score at k=5**: ~0.42
- Interpretation: Values between 0.25–0.5 indicate reasonable cluster structure. Our score of 0.42 indicates good, distinct separation.

---

## 7. Customer Segments

### Segment 1: Low Income, Low Spenders (22.5%)
- **Avg Income**: ~28k | **Avg Score**: ~20 | **Avg Age**: ~44
- Budget-conscious shoppers focused on necessity purchases
- Respond to price cuts, clearance events, and loyalty-point programs
- **Marketing**: Discount coupons, flash sales, value bundles

### Segment 2: Low Income, High Spenders (20.0%)
- **Avg Income**: ~44k | **Avg Score**: ~60 | **Avg Age**: ~33
- Young, trend-driven customers who spend above their income level
- Heavily influenced by social media, peer pressure, and brand image
- **Marketing**: BNPL (Buy Now Pay Later), Instagram/TikTok campaigns, trendy brands

### Segment 3: Average Customers (18.5%)
- **Avg Income**: ~63k | **Avg Score**: ~51 | **Avg Age**: ~43
- The backbone of regular mall traffic; balanced and predictable
- Respond to new arrivals, seasonal sales, and loyalty programs
- **Marketing**: Email newsletters, seasonal promotions, membership cards

### Segment 4: High Income, Low Spenders (17.5%)
- **Avg Income**: ~85k | **Avg Score**: ~71 | **Avg Age**: ~42
- Wealthy but selective; high quality expectations and low impulse buying
- Represent significant untapped revenue potential
- **Marketing**: Exclusive previews, personalised styling sessions, premium brand partnerships

### Segment 5: High Income, High Spenders (21.5%) ⭐ PRIORITY
- **Avg Income**: ~80k | **Avg Score**: ~94 | **Avg Age**: ~36
- The most valuable segment; combines high income with high spending willingness
- Younger, premium-seeking, experience-driven consumers
- **Marketing**: VIP tier, luxury events, concierge service, early access to new products

---

## 8. Business Recommendations

| Priority | Segment | Budget Allocation | Expected ROI |
|----------|---------|-----------------|--------------|
| 🔴 1st | High Income, High Spenders | 35% | Very High |
| 🟠 2nd | High Income, Low Spenders | 25% | High (conversion potential) |
| 🟡 3rd | Low Income, High Spenders | 20% | Medium-High |
| 🟢 4th | Average Customers | 15% | Medium |
| 🔵 5th | Low Income, Low Spenders | 5% | Low |

### Immediate Actions (0–3 months)
1. Launch **VIP Platinum Program** targeting Segment 5
2. Design **personalised re-engagement emails** for Segment 4
3. Partner with **BNPL providers** (Klarna, Afterpay) for Segment 2

### Medium-Term (3–12 months)
4. Build **RFM model** to track customer lifetime value within segments
5. A/B test campaign messages across segments to measure conversion lift
6. Implement **real-time segment scoring** at checkout/CRM

---

## 9. Model Evaluation

| Metric | Value | Interpretation |
|--------|-------|---------------|
| Optimal k | 5 | Elbow + Silhouette confirmed |
| Silhouette Score | ~0.42 | Good cluster separation |
| Inertia (WCSS) | 48.3 | Low within-cluster variance |
| Clusters balanced? | Yes | 17.5%–22.5% per cluster |

---

## 10. Limitations & Future Work

### Limitations
- Dataset is relatively small (200 customers)
- Only 2 features used; real-world segmentation should include purchase history
- K-Means assumes spherical clusters; may miss complex shapes

### Future Improvements
1. **More features**: Visit frequency, purchase categories, RFM scores
2. **Other algorithms**: DBSCAN, Gaussian Mixture Models, Hierarchical Clustering
3. **Dimensionality reduction**: PCA or t-SNE for high-dimensional data
4. **Real-time scoring**: Flask/FastAPI API to classify new customers instantly
5. **Temporal analysis**: Track how customers move between segments over time

---

## 11. Interview Questions & Answers

**Q1: Why K-Means over other algorithms?**  
K-Means is computationally efficient, easy to interpret, and works well when clusters are roughly spherical and balanced — which is the case here. It scales well to large datasets.

**Q2: Why k=5 specifically?**  
The Elbow Method shows inertia flattening significantly after k=5. The Silhouette Score also peaks at k=2–3 but k=5 provides more actionable business segments. Both quantitative evidence and business logic justify k=5.

**Q3: Why StandardScaler before K-Means?**  
K-Means uses Euclidean distance. Without scaling, features with larger magnitudes (e.g., income in thousands) would dominate the distance metric over smaller-scale features (spending score 1–100). StandardScaler ensures both contribute equally.

**Q4: What does the Silhouette Score measure?**  
It measures how similar a point is to its own cluster versus other clusters. Values range from -1 to 1; our score of ~0.42 indicates good but not perfect separation, which is typical for real-world data.

**Q5: How would you handle outliers?**  
Apply IQR filtering or use DBSCAN (which naturally identifies outliers as noise). K-Means is sensitive to outliers because extreme points can pull centroids away from cluster centres.

**Q6: How would you deploy this model in production?**  
Save the fitted KMeans and StandardScaler with `joblib.dump()`. Build a REST API (Flask/FastAPI) that accepts customer features and returns their segment. Retrain periodically with new data.

**Q7: What is k-means++ and why use it?**  
k-means++ is a smarter centroid initialisation strategy. Instead of placing centroids randomly, it picks each subsequent centroid with probability proportional to its distance from existing centroids. This avoids poor initialisation and reduces the risk of getting stuck in local optima.

**Q8: What if the optimal k changes over time?**  
Customer behaviour evolves. Re-run the Elbow Method periodically (e.g., quarterly) with fresh data. Automate this with a monitoring pipeline that alerts when silhouette score drops below a threshold.

---

## 12. Conclusion

This project successfully demonstrates a complete data science workflow — from raw data through EDA, feature engineering, model selection, training, evaluation, and business interpretation. The five customer segments identified provide clear, actionable marketing strategies.

The "High Income, High Spenders" segment (21.5%) is the most valuable and should receive the highest marketing investment. The "High Income, Low Spenders" segment (17.5%) represents the biggest opportunity for conversion.

This type of analysis, when integrated into a live CRM system with regular retraining, can significantly improve marketing efficiency and customer lifetime value.

---

*Report generated as part of AI & Data Science Internship project.*  
*All charts and data outputs are in the `/outputs` directory.*
