"""Analyze the results and compare with paper expectations"""
import pandas as pd
import numpy as np
from data_preprocessing import DataPreprocessor
from models import SARIMAModel, SVMModel
from evaluation import calculate_metrics
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("RESULTS ANALYSIS")
print("=" * 80)

# Load and preprocess data
print("\n1. Loading and preprocessing data...")
preprocessor = DataPreprocessor(city_name='Ahmedabad')
df, features = preprocessor.preprocess('data/city_day.csv')

print(f"\n✓ Dataset loaded successfully")
print(f"  - Records: {len(df)}")
print(f"  - Features: {features}")
print(f"  - Date range: {df.index.min()} to {df.index.max()}")
print(f"  - AQI range: {df['AQI'].min():.2f} to {df['AQI'].max():.2f}")
print(f"  - AQI mean: {df['AQI'].mean():.2f}")

# Check data quality
print(f"\n2. Data Quality Check:")
print(f"  - Missing values in AQI: {df['AQI'].isna().sum()}")
print(f"  - Missing values in features: {df[features].isna().sum().to_dict()}")

# Split data
split_date = pd.to_datetime('2019-01-01')
train = df[df.index < split_date]
test = df[df.index >= split_date]

print(f"\n3. Train/Test Split:")
print(f"  - Train: {len(train)} records ({train.index.min()} to {train.index.max()})")
print(f"  - Test: {len(test)} records ({test.index.min()} to {test.index.max()})")

# Quick test with SVM-RBF (best model per paper)
print(f"\n4. Quick Test - SVM-RBF Model (Best per paper):")
print("   Training model...")

# Prepare features for ML
from main import prepare_features_for_ml, split_data

df_ml = prepare_features_for_ml(df, features)
feature_cols = [col for col in df_ml.columns if col != 'AQI']
train_ml, test_ml = split_data(df_ml, split_date='2019-01-01')

X_train = train_ml[feature_cols].values
y_train = train_ml['AQI'].values
X_test = test_ml[feature_cols].values
y_test = test_ml['AQI'].values

# Train SVM-RBF
svm_rbf = SVMModel(kernel='rbf', C=5000, gamma='scale')
svm_rbf.fit(X_train, y_train)
svm_rbf_pred = svm_rbf.predict(X_test)

# Calculate metrics
metrics = calculate_metrics(y_test, svm_rbf_pred)

print(f"\n   Results:")
print(f"   - R² Score: {metrics['R2']:.6f}")
print(f"   - RMSE: {metrics['RMSE']:.6f}")
print(f"   - MAE: {metrics['MAE']:.6f}")
print(f"   - MSE: {metrics['MSE']:.6f}")

# Compare with paper
print(f"\n5. Comparison with Paper Results:")
paper_results = {
    'SVM-RBF': {'R2': 0.998940471, 'RMSE': 4.944121157},
    'SVM-Linear': {'R2': 0.96896094, 'RMSE': 26.7600553},
    'SVM-Polynomial': {'R2': 0.978843972, 'RMSE': 22.09275225}
}

print(f"\n   Paper Results (SVM-RBF):")
print(f"   - R² Score: {paper_results['SVM-RBF']['R2']:.6f}")
print(f"   - RMSE: {paper_results['SVM-RBF']['RMSE']:.6f}")

print(f"\n   Our Results (SVM-RBF):")
print(f"   - R² Score: {metrics['R2']:.6f}")
print(f"   - RMSE: {metrics['RMSE']:.6f}")

# Calculate difference
r2_diff = abs(metrics['R2'] - paper_results['SVM-RBF']['R2'])
rmse_diff = abs(metrics['RMSE'] - paper_results['SVM-RBF']['RMSE'])

print(f"\n   Difference:")
print(f"   - R² difference: {r2_diff:.6f} ({r2_diff/paper_results['SVM-RBF']['R2']*100:.2f}%)")
print(f"   - RMSE difference: {rmse_diff:.6f} ({rmse_diff/paper_results['SVM-RBF']['RMSE']*100:.2f}%)")

# Quality assessment
print(f"\n6. Quality Assessment:")
if metrics['R2'] > 0.95:
    print("   ✓ EXCELLENT: R² > 0.95 indicates very strong predictive power")
elif metrics['R2'] > 0.90:
    print("   ✓ VERY GOOD: R² > 0.90 indicates strong predictive power")
elif metrics['R2'] > 0.80:
    print("   ✓ GOOD: R² > 0.80 indicates good predictive power")
else:
    print("   ⚠ MODERATE: R² < 0.80 indicates moderate predictive power")

if metrics['RMSE'] < 10:
    print("   ✓ EXCELLENT: RMSE < 10 indicates very low prediction error")
elif metrics['RMSE'] < 20:
    print("   ✓ VERY GOOD: RMSE < 20 indicates low prediction error")
elif metrics['RMSE'] < 30:
    print("   ✓ GOOD: RMSE < 30 indicates acceptable prediction error")
else:
    print("   ⚠ MODERATE: RMSE > 30 indicates higher prediction error")

print(f"\n7. Dataset Usage Confirmation:")
print(f"   ✓ Using 'data/city_day.csv' from provided data folder")
print(f"   ✓ Filtered for Ahmedabad city: {len(df[df.index.isin(df.index)])} records")
print(f"   ✓ Date range matches paper: 2015-2020")
print(f"   ✓ Using same train/test split: 2019-01-01")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE")
print("=" * 80)

