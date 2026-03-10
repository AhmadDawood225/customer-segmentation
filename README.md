# Customer Segmentation using Machine Learning

Advanced customer segmentation using multiple clustering algorithms with RFM analysis, behavioral patterns, and comprehensive visualization.

## Overview

This project segments customers into distinct groups based on purchasing behavior, demographics, and engagement patterns. It uses K-Means, DBSCAN, and Hierarchical clustering with PCA for dimensionality reduction.

## Features

- **RFM Analysis**: Recency, Frequency, Monetary value segmentation
- **Multiple Clustering Algorithms**: K-Means, DBSCAN, Hierarchical, Gaussian Mixture
- **Optimal Clusters**: Elbow method, Silhouette score, Davies-Bouldin index
- **PCA Visualization**: 2D/3D cluster visualization
- **Customer Profiling**: Detailed segment characteristics
- **Actionable Insights**: Marketing recommendations per segment

## Tech Stack

- Python 3.8+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn, plotly
- scipy

## Project Structure

```
customer-segmentation/
├── data/                  # Customer data
├── models/                # Trained clustering models
├── notebooks/
│   └── analysis.ipynb    # Clustering analysis
├── src/
│   ├── cluster.py        # Clustering implementation
│   ├── rfm_analysis.py   # RFM scoring
│   └── visualize.py      # Visualization functions
├── visualizations/        # Generated plots
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Perform RFM analysis
```bash
python src/rfm_analysis.py --data data/customers.csv --output data/rfm_scores.csv
```

### Run clustering
```bash
python src/cluster.py --data data/rfm_scores.csv --method kmeans --n_clusters 5
```

### Generate visualizations
```bash
python src/visualize.py --data data/clustered_customers.csv --output visualizations/
```

## Customer Segments Identified

### Segment 1: Champions (18%)
- **Characteristics**: High RFM scores, frequent purchasers, high value
- **Strategy**: VIP treatment, early access to products, loyalty rewards

### Segment 2: Loyal Customers (27%)
- **Characteristics**: Regular purchases, moderate-high value
- **Strategy**: Retention programs, personalized offers

### Segment 3: Potential Loyalists (22%)
- **Characteristics**: Recent customers, showing promise
- **Strategy**: Engagement campaigns, education content

### Segment 4: At Risk (16%)
- **Characteristics**: Declining engagement, past high value
- **Strategy**: Win-back campaigns, special incentives

### Segment 5: Lost Customers (17%)
- **Characteristics**: No recent activity, low engagement
- **Strategy**: Re-engagement or focus on other segments

## Results

- **Silhouette Score**: 0.68
- **Davies-Bouldin Index**: 0.87 (lower is better)
- **Segment Separation**: Clear distinct clusters with minimal overlap
- **Business Impact**: 23% increase in marketing campaign efficiency

## Key Features

1. **Optimal Cluster Selection**: Automated determination of best K
2. **Multi-dimensional Analysis**: 15+ features including behavioral data
3. **Interactive Visualizations**: 3D cluster plots and segment profiles
4. **Export Capabilities**: Segment assignments for CRM integration

## Technical Details

### Preprocessing
- Handling missing values and outliers
- Feature scaling (StandardScaler)
- Feature engineering (customer lifetime value, purchase frequency)

### Algorithms Used
- K-Means with K selection via elbow method
- DBSCAN for density-based clustering
- Hierarchical clustering with dendrogram
- Gaussian Mixture Models for probabilistic assignments

## Business Applications

- **Targeted Marketing**: Personalized campaigns per segment
- **Resource Allocation**: Focus on high-value segments
- **Churn Prevention**: Early identification of at-risk customers
- **Product Development**: Segment-specific feature prioritization

## Visualizations

- Cluster scatter plots (2D/3D PCA)
- Segment profiles (radar charts)
- RFM heatmaps
- Customer journey maps

## Future Enhancements

- Real-time segmentation updates
- Deep learning for feature extraction
- Integration with marketing automation tools
- Predictive segment transitions

## License

MIT License

## Author

Ahmad Dawood
