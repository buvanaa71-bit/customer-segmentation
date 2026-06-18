# 🛍️ Customer Segmentation using K-Means Clustering

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn)](https://scikit-learn.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Internship Project** | AI & Data Science | Customer Segmentation with Unsupervised Machine Learning

---

## 📌 Overview

This project applies **K-Means Clustering** to segment mall customers into distinct groups based on their **Annual Income** and **Spending Score**. The insights enable targeted marketing strategies for each customer group.

## 🎯 Objective

Identify distinct customer groups to help the marketing team:
- Personalise campaigns for each segment
- Optimise marketing spend
- Improve customer retention
- Maximise revenue from high-value customers

---

## 📁 Project Structure

```
customer_segmentation/
│
├── notebooks/
│   └── Customer_Segmentation.ipynb   # Complete analysis notebook
│
├── data/
│   └── mall_customers.csv            # Dataset (200 customers, 5 features)
│
├── outputs/
│   ├── fig1_eda_overview.png         # Demographics distribution charts
│   ├── fig2_feature_relationships.png # Scatter plots by gender/income
│   ├── fig3_correlation_heatmap.png  # Feature correlation matrix
│   ├── fig4_elbow_silhouette.png     # Optimal k selection
│   ├── fig5_cluster_scatter.png      # Main clustering result
│   ├── fig6_cluster_profiles.png     # Segment comparison bars
│   ├── fig7_cluster_composition.png  # Cluster sizes & gender split
│   ├── fig8_boxplots.png             # Feature distributions per cluster
│   ├── cluster_summary.csv           # Aggregated segment statistics
│   └── customers_with_segments.csv   # Full dataset with segment labels
│
├── reports/
│   └── Project_Report.md             # Detailed project report
│
├── README.md                         # This file
└── requirements.txt                  # Python dependencies
```

---

## 📊 Dataset

| Field | Source |
|-------|--------|
| **Name** | Mall Customers Dataset |
| **Rows** | 200 customers |
| **Features** | CustomerID, Gender, Age, Annual_Income_k, Spending_Score |
| **Kaggle** | https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python |

---

## 🔬 Methodology

```
Raw Data → Preprocessing → EDA → Feature Scaling → Elbow Method → K-Means → Insights
```

| Step | Tool | Detail |
|------|------|--------|
| Data Cleaning | Pandas | Check nulls, dtypes, duplicates |
| EDA | Matplotlib, Seaborn | Distributions, correlations |
| Feature Scaling | StandardScaler | Mean=0, Std=1 |
| Optimal K | Elbow + Silhouette | k=5 identified |
| Clustering | KMeans (k-means++) | n_init=10, random_state=42 |
| Evaluation | Silhouette Score | ~0.42 |

---

## 🧩 Customer Segments (k=5)

| Segment | Avg Income | Avg Score | Size | Strategy |
|---------|-----------|-----------|------|----------|
| 🔴 Low Income, Low Spenders | ~28k | ~20 | 22.5% | Discounts & loyalty points |
| 🔵 Low Income, High Spenders | ~44k | ~60 | 20.0% | BNPL, social media ads |
| 🟢 Average Customers | ~63k | ~51 | 18.5% | Email, seasonal promos |
| 🟡 High Income, Low Spenders | ~85k | ~71 | 17.5% | Premium personalised offers |
| ⭐ High Income, High Spenders | ~80k | ~94 | 21.5% | VIP tier, luxury events |

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/customer-segmentation.git
cd customer-segmentation
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebooks/Customer_Segmentation.ipynb
```

Or run the standalone script:
```bash
python run_analysis.py
```

---

## 📈 Key Results

- **5 clusters** identified using the Elbow Method
- **Silhouette Score**: ~0.42 (good cluster separation)
- **Best segment**: High Income, High Spenders (~21.5% of customers, highest CLV)
- **Opportunity segment**: High Income, Low Spenders (~17.5%, untapped revenue)

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.9+ | Core language |
| pandas | 2.0+ | Data manipulation |
| numpy | 1.24+ | Numerical computing |
| scikit-learn | 1.3+ | Machine learning |
| matplotlib | 3.7+ | Visualisation |
| seaborn | 0.12+ | Statistical plots |

---

## 📝 Future Improvements

- [ ] Add RFM (Recency, Frequency, Monetary) features
- [ ] Compare with DBSCAN and Hierarchical Clustering
- [ ] Dimensionality reduction with PCA / t-SNE
- [ ] Deploy as a Flask/FastAPI web app
- [ ] Automate segment assignment for new customers

---

## 👤 Author

**[Your Name]**  
AI & Data Science Intern  
📧 your.email@example.com  
🔗 [LinkedIn](https://linkedin.com) | [GitHub](https://github.com)

---

## 📄 License

This project is licensed under the MIT License – see [LICENSE](LICENSE) for details.
