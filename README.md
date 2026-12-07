# NYC Taxi Fare Prediction with Multi-Layer Perceptron (MLP)

An end-to-end, modular deep learning project predicting New York City taxi fares from a 55.4M-row compressed dataset using TensorFlow/Keras. The pipeline emphasizes memory-efficient streaming, domain-driven spatiotemporal feature engineering, leakage-free preprocessing, and systematic model benchmarking.

## Project Highlights
- **Memory-Efficient Streaming Sampling:** Extracted a uniform 1,000,000-row sample directly from a 55.4M-row `.zip` archive without loading the full dataset into RAM, verified for statistical representativeness.
- **Domain-Driven Feature Engineering:** Cleaned anomalies and engineered **23 vectorized features** across **960,482 valid trips**, including Haversine and Manhattan distances, coordinate deltas, proximity to major NYC airports (JFK, LGA, EWR), and cyclical temporal encodings (`sin`/`cos` for hour, day of week, and day of year).
- **Leakage-Free Pipeline:** Split data into Train (672,337), Validation (144,072), and Test (144,073) sets before fitting `StandardScaler` exclusively on training data.
- **Strong Generalization:** The Regularized Deep MLP (`256-128-64`) reduced validation RMSE by **16.8%** compared to the Ridge linear baseline and achieved **$3.02 RMSE** and **$R^2 = 0.8939$** on the held-out test set.

## Model Benchmark Results

### Validation Set Comparison
| Model | RMSE (USD) | MAE (USD) | $R^2$ | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| Ridge Regression (Linear Baseline) | $3.6957 | $2.0013 | 0.8429 | < 1 |
| Baseline MLP (`128 -> 64 -> 1`) | $3.1257 | $1.5701 | 0.8876 | 119.9 |
| **Regularized Deep MLP (`256 -> 128 -> 64 -> 1`)** | **$3.0755** | **$1.4970** | **0.8912** | **292.6** |

### Final Held-Out Test Set Evaluation (Regularized Deep MLP)
- **Test RMSE:** `$3.0188`
- **Test MAE:** `$1.4966`
- **Test $R^2$:** `0.8939`

## Visual Diagnostics

### Training & Validation Learning Curves
![Learning Curves](reports/figures/04_training_learning_curves.png)

### Test Set Predictions & Residual Distribution
![Test Predictions and Residuals](reports/figures/05_test_predictions_and_residuals.png)

## Repository Structure
```text
nyc-taxi-fare-mlp/
├── notebooks/
│   ├── part1_sampling_and_eda.ipynb              # Streaming 1M sample & EDA
│   ├── part2_preprocessing_and_features.ipynb    # Cleaning, 23 features & leakage-free scaling
│   └── part3_mlp_modeling_and_evaluation.ipynb   # Ridge vs. MLP training & test evaluation
├── reports/
│   └── figures/                                  # 300 dpi EDA & evaluation plots
├── models/                                       # Saved Keras models & scaler (ignored in git)
├── data/                                         # Raw & processed datasets (ignored in git)
├── .gitignore
├── requirements.txt
└── README.md
```

## How to Run
1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the Kaggle NYC Taxi Fare dataset (`train.csv.zip`) in `data/raw/`.
3. Execute the notebooks sequentially inside `notebooks/` (`part1` -> `part2` -> `part3`).

## Author
**MohammadAmir Yousefi**
- GitHub: [@Mohammadamiryousefi](https://github.com/Mohammadamiryousefi)
- Email: mohammadamir.yousefi.dev@gmail.com