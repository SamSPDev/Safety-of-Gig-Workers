# Safety-of-Gig-Workers
## 📌 Project Overview
The rapid expansion of quick-commerce platforms in Indian Tier-2 cities has introduced an occupational safety crisis. Delivery riders are routinely subjected to algorithmically determined Estimated Times of Arrival (ETAs) that systematically underestimate actual travel time. 

This project proposes and operationalises a novel metric—the **Time Pressure Index (TPI)**—defined as the normalised deviation between a traffic-aware Baseline ETA and the Platform App ETA. Through a richly parameterised synthetic dataset calibrated to Lucknow's road, weather, and operational conditions, this study leverages a dual machine learning framework to identify and predict risky riding behavior.

---

## 📊 Dataset Design
Real-world gig delivery telemetry is proprietary and generally inaccessible. Therefore, this project employs a **principled synthetic dataset** calibrated to the urban context of Lucknow.
* **Size:** 5,000 Delivery Trips
* **Features:** 28 Operational Features (Temporal, Rider Profile, Order Context, Lucknow Zone/Road, ETA Variables, Outcome Variables)
* **Risk Labels:** Derived from a weighted composite risk score combining TPI, Speed Violations, Fatigue, Delay Ratios, and Bad Weather.
  * **Binary:** Safe (88.9%) / High-Risk (11.1%)
  * **Ordinal:** Low (20.8%) / Medium (68.1%) / High (11.1%)

---

## 🧠 Methodology

### 1. Unsupervised Anomaly Detection
Identifies high-risk delivery episodes without labelled data:
* **Isolation Forest:** An ensemble of 200 trees (contamination=0.11) effectively flagged 550 anomalous trips (AUC: 0.709), successfully identifying the high-TPI, high-speed-violation corner of the feature space.
* **DBSCAN:** Applied to a 7-feature scaled set (eps=1.5, min_samples=15). Identified extreme outliers and revealed distinct operational clusters.

### 2. Supervised Risk Classification
Classifiers implemented for binary and multiclass ordinal targets:
* **Logistic Regression:** Serves as a baseline, demonstrating the linear separability of the feature space.
* **Random Forest:** Ensemble of 300 trees offering robust performance (AUC: 0.9916).
* **Gradient Boosting:** The best-performing model, using 200 boosting rounds to achieve near-perfect binary discrimination (ROC-AUC: 0.9985, F1-Score: 0.9148). 

---

## 🔑 Key Findings & Feature Importance
Model-native and permutation-based feature importance revealed:
1. **Time Pressure Index (TPI) [40.8%]:** The dominant predictor. A critical threshold exists near `TPI = 0.15`, validating the hypothesis that platform-imposed time pressure drives systemic risk.
2. **Weather Condition [18.3%]:** Environmental factors (e.g., fog, heavy rain) heavily impact delays.
3. **Delay Ratio [16.3%] & Fatigue Index [16.3%]:** The outcome of pressure and cumulative shift exhaustion are co-equal risk drivers.

*Counterintuitively, direct speed features contributed minimally (1.2%) due to the strong collinearity structure captured by TPI, fatigue, and delays.*

---

## 🚀 ETA Policy Simulation
To provide actionable governance recommendations, four alternative ETA policies were simulated by adjusting the `app_eta_min` feature and generating predictions via the Gradient Boosting model:

| ETA Policy | Predicted High-Risk % | Efficiency Penalty (Delay Ratio) | Recommendation |
| :--- | :--- | :--- | :--- |
| **Baseline (Current)** | 11.1% | 0.711 | No Change |
| **+10% ETA Buffer** | 3.1% | 0.555 | Moderate - Acceptable |
| **+20% ETA Buffer** | 0.7% | 0.426 | **Good - Recommended** |
| **+30% ETA Buffer** | 0.1% | 0.316 | Very Good - Low Urgency |
| **Adaptive ETA** | 0.0% | 0.228 | **Optimal - Best Safety** |

**Conclusion:** A +20% ETA buffer reduces predicted high-risk trips by 94% with only modest efficiency costs. This represents an immediately deployable, low-cost safety intervention for platforms.

---

## 💻 Requirements & Usage
The analysis pipeline is built in Python using standard data science libraries:
* `numpy`
* `pandas`
* `scikit-learn`
* `matplotlib` & `seaborn`

To replicate the study:
1. Ensure the required packages are installed.
2. Run the `Risky_Driving_Behaviour_Gig_Workers.ipynb` Jupyter Notebook.
3. The script will automatically generate the synthetic dataset (`lucknow_gig_delivery_data.csv`), perform exploratory data analysis (EDA), train the anomaly detection and classification models, and output the policy simulation Pareto frontiers.

---

## 🚧 Limitations
* **Synthetic Data:** Validation on real-world GPS telemetry and platform ETA logs is necessary for deployment-grade conclusions.
* **Risk Label Proxy:** Labels are based on a weighted heuristic rather than observed crash data.
* **Geographical Generalization:** Parameterized specifically for Lucknow; expanding to other Tier-2 cities requires recalibration.
