"""
Hyperparameter Tuning Script for AQI Prediction Models
Uses grid search and validation to find optimal hyperparameters
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor
from models import SARIMAModel, SVMModel, LSTMModel
from evaluation import calculate_metrics, print_metrics, compare_models
from main import prepare_features_for_ml, split_data

# Set random seeds for reproducibility
np.random.seed(42)


def rmse_scorer(y_true, y_pred):
    """Custom RMSE scorer for sklearn"""
    return -np.sqrt(mean_squared_error(y_true, y_pred))


def tune_svm_models(X_train, y_train, X_val, y_val):
    """
    Tune SVM models with different kernels
    Returns best models and their parameters
    """
    print("\n" + "=" * 80)
    print("TUNING SVM MODELS")
    print("=" * 80)
    
    results = {}
    
    # 1. Tune RBF Kernel
    print("\n[1] Tuning SVM-RBF Kernel...")
    print("-" * 80)
    
    rbf_params = {
        'C': [100, 500, 1000, 5000, 10000],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1.0]
    }
    
    best_rbf_score = -np.inf
    best_rbf_params = None
    best_rbf_model = None
    
    for C in rbf_params['C']:
        for gamma in rbf_params['gamma']:
            try:
                model = SVMModel(kernel='rbf', C=C, gamma=gamma)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = r2_score(y_val, y_pred)
                
                if score > best_rbf_score:
                    best_rbf_score = score
                    best_rbf_params = {'C': C, 'gamma': gamma, 'kernel': 'rbf'}
                    best_rbf_model = model
                
                print(f"  C={C:5d}, gamma={str(gamma):6s} -> R² = {score:.6f}")
            except Exception as e:
                print(f"  C={C:5d}, gamma={str(gamma):6s} -> Error: {e}")
                continue
    
    if best_rbf_model:
        metrics = calculate_metrics(y_val, best_rbf_model.predict(X_val))
        results['SVM-RBF-Tuned'] = {
            'model': best_rbf_model,
            'params': best_rbf_params,
            'metrics': metrics
        }
        print(f"\n✓ Best RBF: C={best_rbf_params['C']}, gamma={best_rbf_params['gamma']}")
        print_metrics(metrics, "SVM-RBF (Tuned)")
    
    # 2. Tune Linear Kernel
    print("\n[2] Tuning SVM-Linear Kernel...")
    print("-" * 80)
    
    linear_params = {
        'C': [0.1, 1, 10, 100, 1000, 5000]
    }
    
    best_linear_score = -np.inf
    best_linear_params = None
    best_linear_model = None
    
    for C in linear_params['C']:
        try:
            model = SVMModel(kernel='linear', C=C)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            score = r2_score(y_val, y_pred)
            
            if score > best_linear_score:
                best_linear_score = score
                best_linear_params = {'C': C, 'kernel': 'linear'}
                best_linear_model = model
            
            print(f"  C={C:5d} -> R² = {score:.6f}")
        except Exception as e:
            print(f"  C={C:5d} -> Error: {e}")
            continue
    
    if best_linear_model:
        metrics = calculate_metrics(y_val, best_linear_model.predict(X_val))
        results['SVM-Linear-Tuned'] = {
            'model': best_linear_model,
            'params': best_linear_params,
            'metrics': metrics
        }
        print(f"\n✓ Best Linear: C={best_linear_params['C']}")
        print_metrics(metrics, "SVM-Linear (Tuned)")
    
    # 3. Tune Polynomial Kernel
    print("\n[3] Tuning SVM-Polynomial Kernel...")
    print("-" * 80)
    
    poly_params = {
        'C': [0.1, 1, 10, 100, 1000],
        'degree': [1, 2, 3, 4]
    }
    
    best_poly_score = -np.inf
    best_poly_params = None
    best_poly_model = None
    
    for C in poly_params['C']:
        for degree in poly_params['degree']:
            try:
                model = SVMModel(kernel='polynomial', C=C, degree=degree)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = r2_score(y_val, y_pred)
                
                if score > best_poly_score:
                    best_poly_score = score
                    best_poly_params = {'C': C, 'degree': degree, 'kernel': 'polynomial'}
                    best_poly_model = model
                
                print(f"  C={C:5d}, degree={degree} -> R² = {score:.6f}")
            except Exception as e:
                print(f"  C={C:5d}, degree={degree} -> Error: {e}")
                continue
    
    if best_poly_model:
        metrics = calculate_metrics(y_val, best_poly_model.predict(X_val))
        results['SVM-Polynomial-Tuned'] = {
            'model': best_poly_model,
            'params': best_poly_params,
            'metrics': metrics
        }
        print(f"\n✓ Best Polynomial: C={best_poly_params['C']}, degree={best_poly_params['degree']}")
        print_metrics(metrics, "SVM-Polynomial (Tuned)")
    
    return results


def tune_sarima_model(train_ts, val_ts):
    """
    Tune SARIMA model parameters
    """
    print("\n" + "=" * 80)
    print("TUNING SARIMA MODEL")
    print("=" * 80)
    
    # Try different SARIMA configurations
    sarima_configs = [
        # Paper's default
        {'order': (0, 1, 3), 'seasonal_order': (2, 1, 0, 12)},
        # Variations
        {'order': (1, 1, 1), 'seasonal_order': (1, 1, 1, 12)},
        {'order': (2, 1, 2), 'seasonal_order': (1, 1, 1, 12)},
        {'order': (0, 1, 2), 'seasonal_order': (2, 1, 0, 12)},
        {'order': (1, 1, 2), 'seasonal_order': (2, 1, 0, 12)},
        {'order': (0, 1, 1), 'seasonal_order': (1, 1, 1, 12)},
        {'order': (1, 1, 0), 'seasonal_order': (1, 1, 1, 12)},
    ]
    
    best_score = -np.inf
    best_config = None
    best_model = None
    
    for i, config in enumerate(sarima_configs):
        try:
            print(f"\n[{i+1}] Testing SARIMA{config['order']}x{config['seasonal_order']}...")
            model = SARIMAModel(
                order=config['order'],
                seasonal_order=config['seasonal_order']
            )
            model.fit(train_ts)
            predictions = model.predict(len(val_ts))
            
            # Calculate R² score
            score = r2_score(val_ts.values, predictions)
            
            if score > best_score:
                best_score = score
                best_config = config
                best_model = model
            
            metrics = calculate_metrics(val_ts.values, predictions)
            print(f"  R² = {metrics['R2']:.6f}, RMSE = {metrics['RMSE']:.6f}")
        except Exception as e:
            print(f"  Error: {e}")
            continue
    
    if best_model:
        metrics = calculate_metrics(val_ts.values, best_model.predict(len(val_ts)))
        print(f"\n✓ Best SARIMA: {best_config}")
        print_metrics(metrics, "SARIMA (Tuned)")
        return {
            'model': best_model,
            'params': best_config,
            'metrics': metrics
        }
    
    return None


def tune_lstm_model(X_train, y_train, X_val, y_val):
    """
    Tune LSTM model hyperparameters
    """
    print("\n" + "=" * 80)
    print("TUNING LSTM MODEL")
    print("=" * 80)
    
    try:
        # LSTM hyperparameters to tune
        lstm_configs = [
            {'lookback': 30, 'units': 32, 'epochs': 20, 'batch_size': 16},
            {'lookback': 30, 'units': 50, 'epochs': 30, 'batch_size': 32},
            {'lookback': 60, 'units': 50, 'epochs': 30, 'batch_size': 32},
            {'lookback': 30, 'units': 64, 'epochs': 25, 'batch_size': 32},
            {'lookback': 60, 'units': 64, 'epochs': 25, 'batch_size': 32},
        ]
        
        best_score = -np.inf
        best_config = None
        best_model = None
        
        for i, config in enumerate(lstm_configs):
            try:
                print(f"\n[{i+1}] Testing LSTM: lookback={config['lookback']}, units={config['units']}, "
                      f"epochs={config['epochs']}...")
                
                model = LSTMModel(
                    lookback=config['lookback'],
                    units=config['units'],
                    epochs=config['epochs'],
                    batch_size=config['batch_size']
                )
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                
                # Align predictions
                if len(y_pred) != len(y_val):
                    y_pred = y_pred[:len(y_val)]
                
                score = r2_score(y_val, y_pred)
                
                if score > best_score:
                    best_score = score
                    best_config = config
                    best_model = model
                
                metrics = calculate_metrics(y_val, y_pred)
                print(f"  R² = {metrics['R2']:.6f}, RMSE = {metrics['RMSE']:.6f}")
            except Exception as e:
                print(f"  Error: {e}")
                continue
        
        if best_model:
            y_pred = best_model.predict(X_val)
            if len(y_pred) != len(y_val):
                y_pred = y_pred[:len(y_val)]
            metrics = calculate_metrics(y_val, y_pred)
            print(f"\n✓ Best LSTM: {best_config}")
            print_metrics(metrics, "LSTM (Tuned)")
            return {
                'model': best_model,
                'params': best_config,
                'metrics': metrics
            }
    except ImportError:
        print("TensorFlow not available. Skipping LSTM tuning.")
    
    return None


def main():
    """Main tuning function"""
    print("=" * 80)
    print("HYPERPARAMETER TUNING FOR AQI PREDICTION MODELS")
    print("=" * 80)
    
    # Step 1: Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")
    print("-" * 80)
    preprocessor = DataPreprocessor(city_name='Ahmedabad')
    df, features = preprocessor.preprocess('data/city_day.csv')
    
    print(f"Data shape: {df.shape}")
    print(f"Features: {features}")
    
    # Step 2: Prepare data
    print("\n[Step 2] Preparing data for ML models...")
    print("-" * 80)
    
    # For SARIMA
    aqi_series = df['AQI'].dropna()
    
    # For SVM/LSTM
    df_ml = prepare_features_for_ml(df, features)
    feature_cols = [col for col in df_ml.columns if col != 'AQI']
    
    # Step 3: Split data (train, validation, test)
    print("\n[Step 3] Splitting data...")
    print("-" * 80)
    
    # Split: Train (2015-2018), Validation (2019), Test (2020)
    train_ts, temp_ts = split_data(aqi_series, split_date='2019-01-01')
    val_ts, test_ts = split_data(temp_ts, split_date='2020-01-01')
    
    train_ml, temp_ml = split_data(df_ml, split_date='2019-01-01')
    val_ml, test_ml = split_data(temp_ml, split_date='2020-01-01')
    
    print(f"SARIMA - Train: {len(train_ts)}, Val: {len(val_ts)}, Test: {len(test_ts)}")
    print(f"ML Models - Train: {len(train_ml)}, Val: {len(val_ml)}, Test: {len(test_ml)}")
    
    # Prepare features
    X_train = train_ml[feature_cols].values
    y_train = train_ml['AQI'].values
    X_val = val_ml[feature_cols].values
    y_val = val_ml['AQI'].values
    X_test = test_ml[feature_cols].values
    y_test = test_ml['AQI'].values
    
    # Step 4: Tune models
    all_results = {}
    
    # 4.1 Tune SARIMA
    sarima_result = tune_sarima_model(train_ts, val_ts)
    if sarima_result:
        all_results['SARIMA-Tuned'] = sarima_result['metrics']
    
    # 4.2 Tune SVM models
    svm_results = tune_svm_models(X_train, y_train, X_val, y_val)
    for name, result in svm_results.items():
        all_results[name] = result['metrics']
    
    # 4.3 Tune LSTM
    lstm_result = tune_lstm_model(X_train, y_train, X_val, y_val)
    if lstm_result:
        all_results['LSTM-Tuned'] = lstm_result['metrics']
    
    # Step 5: Evaluate on test set with best models
    print("\n" + "=" * 80)
    print("EVALUATING TUNED MODELS ON TEST SET")
    print("=" * 80)
    
    test_results = {}
    
    # Test best SARIMA
    if sarima_result:
        print("\nTesting SARIMA on test set...")
        try:
            # Retrain on train+val for final model
            full_train_ts = pd.concat([train_ts, val_ts])
            final_sarima = SARIMAModel(
                order=sarima_result['params']['order'],
                seasonal_order=sarima_result['params']['seasonal_order']
            )
            final_sarima.fit(full_train_ts)
            sarima_test_pred = final_sarima.predict(len(test_ts))
            test_results['SARIMA-Tuned'] = calculate_metrics(test_ts.values, sarima_test_pred)
            print_metrics(test_results['SARIMA-Tuned'], "SARIMA-Tuned (Test Set)")
        except Exception as e:
            print(f"Error testing SARIMA: {e}")
    
    # Test best SVM models
    for name, result in svm_results.items():
        print(f"\nTesting {name} on test set...")
        try:
            # Retrain on train+val
            X_full_train = np.vstack([X_train, X_val])
            y_full_train = np.hstack([y_train, y_val])
            
            final_svm = SVMModel(**result['params'])
            final_svm.fit(X_full_train, y_full_train)
            svm_test_pred = final_svm.predict(X_test)
            test_results[name] = calculate_metrics(y_test, svm_test_pred)
            print_metrics(test_results[name], f"{name} (Test Set)")
        except Exception as e:
            print(f"Error testing {name}: {e}")
    
    # Test best LSTM
    if lstm_result:
        print("\nTesting LSTM on test set...")
        try:
            # Retrain on train+val
            X_full_train = np.vstack([X_train, X_val])
            y_full_train = np.hstack([y_train, y_val])
            
            final_lstm = LSTMModel(**lstm_result['params'])
            final_lstm.fit(X_full_train, y_full_train)
            lstm_test_pred = final_lstm.predict(X_test)
            if len(lstm_test_pred) != len(y_test):
                lstm_test_pred = lstm_test_pred[:len(y_test)]
            test_results['LSTM-Tuned'] = calculate_metrics(y_test, lstm_test_pred)
            print_metrics(test_results['LSTM-Tuned'], "LSTM-Tuned (Test Set)")
        except Exception as e:
            print(f"Error testing LSTM: {e}")
    
    # Step 6: Compare all tuned models
    print("\n" + "=" * 80)
    print("FINAL COMPARISON - TUNED MODELS (TEST SET)")
    print("=" * 80)
    compare_models(test_results)
    
    # Step 7: Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    # Save to CSV
    results_df = pd.DataFrame(test_results).T
    results_df.to_csv('tuning_results.csv')
    print("✓ Results saved to 'tuning_results.csv'")
    
    # Save best parameters
    best_params = {}
    if sarima_result:
        best_params['SARIMA'] = sarima_result['params']
    for name, result in svm_results.items():
        best_params[name] = result['params']
    if lstm_result:
        best_params['LSTM'] = lstm_result['params']
    
    import json
    with open('best_parameters.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    print("✓ Best parameters saved to 'best_parameters.json'")
    
    print("\n" + "=" * 80)
    print("TUNING COMPLETE!")
    print("=" * 80)
    
    return test_results, best_params


if __name__ == "__main__":
    results, params = main()

