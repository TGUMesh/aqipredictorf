"""
Main Script for AQI Prediction
Implements the complete pipeline as described in the paper:
"Air Quality Index prediction using machine learning for Ahmedabad city"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor
from models import SARIMAModel, SVMModel, LSTMModel
from evaluation import calculate_metrics, print_metrics, compare_models

# Set random seeds for reproducibility
np.random.seed(42)


def prepare_features_for_ml(df, features):
    """
    Prepare features for machine learning models (SVM, LSTM)
    Creates lag features and rolling statistics
    """
    df_ml = df.copy()
    
    # Create lag features for AQI (use smaller lags to preserve more data)
    for lag in [1, 2, 3, 7]:
        df_ml[f'AQI_lag_{lag}'] = df_ml['AQI'].shift(lag)
    
    # Create rolling statistics (use smaller windows)
    for window in [7, 14]:
        df_ml[f'AQI_rolling_mean_{window}'] = df_ml['AQI'].rolling(window=window, min_periods=1).mean()
        df_ml[f'AQI_rolling_std_{window}'] = df_ml['AQI'].rolling(window=window, min_periods=1).std()
    
    # Add pollutant features if available
    for feature in features:
        if feature in df_ml.columns:
            df_ml[f'{feature}_lag_1'] = df_ml[feature].shift(1)
            df_ml[f'{feature}_rolling_mean_7'] = df_ml[feature].rolling(window=7, min_periods=1).mean()
    
    # Add time-based features
    df_ml['month'] = df_ml.index.month
    df_ml['day_of_year'] = df_ml.index.dayofyear
    df_ml['day_of_week'] = df_ml.index.dayofweek
    
    # Only drop rows where AQI is NaN, not all NaN rows
    # Fill other NaN values with forward fill then backward fill, then with 0
    df_ml = df_ml.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    # Drop rows where AQI is still NaN (these are the ones we can't predict)
    df_ml = df_ml[df_ml['AQI'].notna()].copy()
    
    # Final check: replace any remaining NaN with 0
    df_ml = df_ml.fillna(0)
    
    return df_ml


def split_data(df, test_size=0.2, split_date=None):
    """
    Split data into train and test sets
    If split_date is provided, use that date; otherwise use test_size
    """
    if split_date is not None:
        split_date = pd.to_datetime(split_date)
        train = df[df.index < split_date]
        test = df[df.index >= split_date]
    else:
        split_idx = int(len(df) * (1 - test_size))
        train = df.iloc[:split_idx]
        test = df.iloc[split_idx:]
    
    return train, test


def main():
    """Main execution function"""
    print("=" * 80)
    print("AQI Prediction using Machine Learning")
    print("Based on: Air Quality Index prediction using machine learning for Ahmedabad city")
    print("=" * 80)
    
    # Step 1: Data Preprocessing
    print("\n[Step 1] Data Preprocessing")
    print("-" * 80)
    preprocessor = DataPreprocessor(city_name='Ahmedabad')
    df, features = preprocessor.preprocess('data/city_day.csv')
    
    print(f"\nAvailable features: {features}")
    print(f"Data shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Step 2: Prepare data for different models
    print("\n[Step 2] Preparing data for ML models")
    print("-" * 80)
    
    # For SARIMA: use only AQI time series
    aqi_series = df['AQI'].dropna()
    
    # For SVM and LSTM: create features
    df_ml = prepare_features_for_ml(df, features)
    
    # Select feature columns (exclude AQI)
    feature_cols = [col for col in df_ml.columns if col != 'AQI']
    
    print(f"ML dataset shape: {df_ml.shape}")
    print(f"Number of features: {len(feature_cols)}")
    
    # Step 3: Split data
    print("\n[Step 3] Splitting data into train and test sets")
    print("-" * 80)
    
    # Use date-based split: train until 2019-01-01, test from 2019-01-01 onwards (as per paper)
    train_ts, test_ts = split_data(aqi_series, split_date='2019-01-01')
    train_ml, test_ml = split_data(df_ml, split_date='2019-01-01')
    
    print(f"SARIMA - Train: {len(train_ts)}, Test: {len(test_ts)}")
    print(f"ML Models - Train: {len(train_ml)}, Test: {len(test_ml)}")
    
    # Step 4: Train and evaluate models
    results = {}
    
    # 4.1 SARIMA Model
    print("\n[Step 4.1] Training SARIMA Model")
    print("-" * 80)
    try:
        sarima_model = SARIMAModel(order=(0, 1, 3), seasonal_order=(2, 1, 0, 12))
        sarima_model.fit(train_ts)
        
        # Predict on test set
        sarima_predictions = sarima_model.predict(len(test_ts))
        sarima_metrics = calculate_metrics(test_ts.values, sarima_predictions)
        results['SARIMA'] = sarima_metrics
        print_metrics(sarima_metrics, "SARIMA")
    except Exception as e:
        print(f"Error with SARIMA model: {e}")
        results['SARIMA'] = {'R2': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MSE': np.nan}
    
    # 4.2 SVM Models
    print("\n[Step 4.2] Training SVM Models")
    print("-" * 80)
    
    X_train = train_ml[feature_cols].values
    y_train = train_ml['AQI'].values
    X_test = test_ml[feature_cols].values
    y_test = test_ml['AQI'].values
    
    # SVM with RBF kernel (best per paper)
    print("\nTraining SVM with RBF kernel...")
    try:
        # Remove any remaining NaN values
        train_mask = ~(np.isnan(X_train).any(axis=1) | np.isnan(y_train))
        test_mask = ~(np.isnan(X_test).any(axis=1) | np.isnan(y_test))
        X_train_clean = X_train[train_mask]
        y_train_clean = y_train[train_mask]
        X_test_clean = X_test[test_mask]
        y_test_clean = y_test[test_mask]
        
        svm_rbf = SVMModel(kernel='rbf', C=5000, gamma='scale')
        svm_rbf.fit(X_train_clean, y_train_clean)
        svm_rbf_pred = svm_rbf.predict(X_test_clean)
        svm_rbf_metrics = calculate_metrics(y_test_clean, svm_rbf_pred)
        results['SVM-RBF'] = svm_rbf_metrics
        print_metrics(svm_rbf_metrics, "SVM-RBF")
    except Exception as e:
        print(f"Error with SVM-RBF: {e}")
        results['SVM-RBF'] = {'R2': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MSE': np.nan}
    
    # SVM with Linear kernel
    print("\nTraining SVM with Linear kernel...")
    try:
        svm_linear = SVMModel(kernel='linear', C=1)
        svm_linear.fit(X_train_clean, y_train_clean)
        svm_linear_pred = svm_linear.predict(X_test_clean)
        svm_linear_metrics = calculate_metrics(y_test_clean, svm_linear_pred)
        results['SVM-Linear'] = svm_linear_metrics
        print_metrics(svm_linear_metrics, "SVM-Linear")
    except Exception as e:
        print(f"Error with SVM-Linear: {e}")
        results['SVM-Linear'] = {'R2': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MSE': np.nan}
    
    # SVM with Polynomial kernel
    print("\nTraining SVM with Polynomial kernel...")
    try:
        svm_poly = SVMModel(kernel='polynomial', C=1, degree=1)
        svm_poly.fit(X_train_clean, y_train_clean)
        svm_poly_pred = svm_poly.predict(X_test_clean)
        svm_poly_metrics = calculate_metrics(y_test_clean, svm_poly_pred)
        results['SVM-Polynomial'] = svm_poly_metrics
        print_metrics(svm_poly_metrics, "SVM-Polynomial")
    except Exception as e:
        print(f"Error with SVM-Polynomial: {e}")
        results['SVM-Polynomial'] = {'R2': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MSE': np.nan}
    
    # 4.3 LSTM Model
    print("\n[Step 4.3] Training LSTM Model")
    print("-" * 80)
    try:
        # LSTM needs more data, use smaller lookback
        lstm_model = LSTMModel(lookback=30, units=50, epochs=20, batch_size=32)
        lstm_model.fit(X_train_clean, y_train_clean)
        lstm_pred = lstm_model.predict(X_test_clean)
        # Align predictions
        if len(lstm_pred) != len(y_test_clean):
            lstm_pred = lstm_pred[:len(y_test_clean)]
        lstm_metrics = calculate_metrics(y_test_clean, lstm_pred)
        results['LSTM'] = lstm_metrics
        print_metrics(lstm_metrics, "LSTM")
    except Exception as e:
        print(f"Error with LSTM model: {e}")
        print("Note: LSTM requires TensorFlow. Install with: pip install tensorflow")
        results['LSTM'] = {'R2': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MSE': np.nan}
    
    # Step 5: Compare all models
    print("\n[Step 5] Model Comparison")
    print("-" * 80)
    compare_models(results)
    
    # Step 6: Visualization
    print("\n[Step 6] Creating visualizations...")
    try:
        create_visualizations(df, train_ts, test_ts, sarima_predictions if 'sarima_predictions' in locals() else None,
                            y_test, svm_rbf_pred if 'svm_rbf_pred' in locals() else None,
                            lstm_pred if 'lstm_pred' in locals() else None)
    except Exception as e:
        print(f"Error creating visualizations: {e}")
    
    print("\n" + "=" * 80)
    print("Analysis Complete!")
    print("=" * 80)


def create_visualizations(df, train_ts, test_ts, sarima_pred, y_test, svm_pred, lstm_pred):
    """Create visualization plots"""
    try:
        import matplotlib.pyplot as plt
        
        # Plot 1: Time series of AQI
        plt.figure(figsize=(15, 10))
        
        # Subplot 1: Full time series
        plt.subplot(2, 2, 1)
        plt.plot(df.index, df['AQI'], alpha=0.6, label='AQI')
        plt.axvline(x=pd.to_datetime('2019-01-01'), color='r', linestyle='--', label='Train/Test Split')
        plt.xlabel('Date')
        plt.ylabel('AQI')
        plt.title('Ahmedabad AQI Time Series')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Subplot 2: SARIMA predictions
        if sarima_pred is not None:
            plt.subplot(2, 2, 2)
            plt.plot(train_ts.index, train_ts.values, label='Train', alpha=0.7)
            plt.plot(test_ts.index, test_ts.values, label='Actual', alpha=0.7)
            plt.plot(test_ts.index, sarima_pred, label='SARIMA Predicted', alpha=0.7)
            plt.xlabel('Date')
            plt.ylabel('AQI')
            plt.title('SARIMA Model Predictions')
            plt.legend()
            plt.grid(True, alpha=0.3)
        
        # Subplot 3: SVM predictions
        if svm_pred is not None:
            plt.subplot(2, 2, 3)
            plt.scatter(y_test, svm_pred, alpha=0.5)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            plt.xlabel('Actual AQI')
            plt.ylabel('Predicted AQI')
            plt.title('SVM-RBF: Actual vs Predicted')
            plt.grid(True, alpha=0.3)
        
        # Subplot 4: LSTM predictions
        if lstm_pred is not None:
            plt.subplot(2, 2, 4)
            plt.scatter(y_test, lstm_pred, alpha=0.5)
            plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            plt.xlabel('Actual AQI')
            plt.ylabel('Predicted AQI')
            plt.title('LSTM: Actual vs Predicted')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('aqi_predictions.png', dpi=300, bbox_inches='tight')
        print("Visualizations saved to 'aqi_predictions.png'")
        plt.close()
        
    except Exception as e:
        print(f"Error in visualization: {e}")


if __name__ == "__main__":
    main()

