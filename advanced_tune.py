"""
Advanced Hyperparameter Tuning with Feature Engineering and Ensemble Methods
Analyzes results and applies sophisticated tuning techniques
"""

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor
from models import SVMModel
from evaluation import calculate_metrics, print_metrics, compare_models
from main import prepare_features_for_ml, split_data

np.random.seed(42)


def analyze_current_results():
    """Analyze existing tuning results"""
    print("=" * 80)
    print("ANALYZING CURRENT RESULTS")
    print("=" * 80)
    
    try:
        import json
        with open('quick_tune_results.json', 'r') as f:
            results = json.load(f)
        
        print("\nCurrent Best Results:")
        print(f"  Validation R²: {results['validation_metrics']['R2']:.6f}")
        print(f"  Validation RMSE: {results['validation_metrics']['RMSE']:.6f}")
        print(f"  Test R²: {results['test_metrics']['R2']:.6f}")
        print(f"  Test RMSE: {results['test_metrics']['RMSE']:.6f}")
        print(f"\nBest Parameters: {results['best_params']}")
        
        # Compare with paper
        print("\nComparison with Paper:")
        print(f"  Paper R²: 0.999")
        print(f"  Our R²: {results['test_metrics']['R2']:.6f}")
        print(f"  Gap: {0.999 - results['test_metrics']['R2']:.6f}")
        
        return results
    except FileNotFoundError:
        print("No previous results found. Starting fresh tuning.")
        return None


def enhanced_feature_engineering(df, features):
    """
    Enhanced feature engineering with more sophisticated features
    """
    df_enhanced = df.copy()
    
    # Original features
    for lag in [1, 2, 3, 7, 14, 30]:
        df_enhanced[f'AQI_lag_{lag}'] = df_enhanced['AQI'].shift(lag)
    
    # Rolling statistics with multiple windows
    for window in [3, 7, 14, 30, 60]:
        df_enhanced[f'AQI_rolling_mean_{window}'] = df_enhanced['AQI'].rolling(window=window, min_periods=1).mean()
        df_enhanced[f'AQI_rolling_std_{window}'] = df_enhanced['AQI'].rolling(window=window, min_periods=1).std()
        df_enhanced[f'AQI_rolling_min_{window}'] = df_enhanced['AQI'].rolling(window=window, min_periods=1).min()
        df_enhanced[f'AQI_rolling_max_{window}'] = df_enhanced['AQI'].rolling(window=window, min_periods=1).max()
    
    # Exponential moving averages
    for span in [7, 14, 30]:
        df_enhanced[f'AQI_ema_{span}'] = df_enhanced['AQI'].ewm(span=span, adjust=False).mean()
    
    # Rate of change
    df_enhanced['AQI_diff_1'] = df_enhanced['AQI'].diff(1)
    df_enhanced['AQI_diff_7'] = df_enhanced['AQI'].diff(7)
    df_enhanced['AQI_pct_change'] = df_enhanced['AQI'].pct_change()
    
    # Pollutant features with enhanced engineering
    for feature in features:
        if feature in df_enhanced.columns:
            # Lag features
            for lag in [1, 2, 7]:
                df_enhanced[f'{feature}_lag_{lag}'] = df_enhanced[feature].shift(lag)
            
            # Rolling statistics
            for window in [7, 14]:
                df_enhanced[f'{feature}_rolling_mean_{window}'] = df_enhanced[feature].rolling(window=window, min_periods=1).mean()
                df_enhanced[f'{feature}_rolling_std_{window}'] = df_enhanced[feature].rolling(window=window, min_periods=1).std()
            
            # Interactions with AQI
            df_enhanced[f'{feature}_AQI_ratio'] = df_enhanced[feature] / (df_enhanced['AQI'] + 1e-6)
    
    # Time-based features (enhanced)
    df_enhanced['month'] = df_enhanced.index.month
    df_enhanced['day_of_year'] = df_enhanced.index.dayofyear
    df_enhanced['day_of_week'] = df_enhanced.index.dayofweek
    df_enhanced['week_of_year'] = df_enhanced.index.isocalendar().week
    df_enhanced['quarter'] = df_enhanced.index.quarter
    df_enhanced['is_weekend'] = (df_enhanced.index.dayofweek >= 5).astype(int)
    
    # Cyclical encoding for time features
    df_enhanced['month_sin'] = np.sin(2 * np.pi * df_enhanced['month'] / 12)
    df_enhanced['month_cos'] = np.cos(2 * np.pi * df_enhanced['month'] / 12)
    df_enhanced['day_sin'] = np.sin(2 * np.pi * df_enhanced['day_of_year'] / 365)
    df_enhanced['day_cos'] = np.cos(2 * np.pi * df_enhanced['day_of_year'] / 365)
    
    # Fill NaN values
    df_enhanced = df_enhanced.fillna(method='ffill').fillna(method='bfill').fillna(0)
    df_enhanced = df_enhanced[df_enhanced['AQI'].notna()].copy()
    df_enhanced = df_enhanced.fillna(0)
    
    return df_enhanced


def advanced_svm_tuning(X_train, y_train, X_val, y_val):
    """
    Advanced SVM tuning with finer grid search and cross-validation
    """
    print("\n" + "=" * 80)
    print("ADVANCED SVM-RBF TUNING")
    print("=" * 80)
    
    # Expanded and refined parameter grid
    C_values = [500, 1000, 2000, 5000, 10000, 15000, 20000, 30000]
    gamma_values = ['scale', 'auto', 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05]
    
    best_score = -np.inf
    best_params = None
    best_model = None
    results_list = []
    
    print(f"\nTesting {len(C_values) * len(gamma_values)} combinations...")
    print("-" * 80)
    
    for C in C_values:
        for gamma in gamma_values:
            try:
                model = SVMModel(kernel='rbf', C=C, gamma=gamma)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = r2_score(y_val, y_pred)
                rmse = np.sqrt(mean_squared_error(y_val, y_pred))
                
                results_list.append({
                    'C': C,
                    'gamma': gamma,
                    'R2': score,
                    'RMSE': rmse
                })
                
                if score > best_score:
                    best_score = score
                    best_params = {'C': C, 'gamma': gamma, 'kernel': 'rbf'}
                    best_model = model
                
                if len(results_list) % 10 == 0:
                    print(f"  Progress: {len(results_list)}/{len(C_values) * len(gamma_values)} tested...")
            except Exception as e:
                continue
    
    # Sort results
    results_df = pd.DataFrame(results_list)
    results_df = results_df.sort_values('R2', ascending=False)
    
    print(f"\nTop 10 Parameter Combinations:")
    print(results_df.head(10).to_string(index=False))
    
    if best_model:
        metrics = calculate_metrics(y_val, best_model.predict(X_val))
        print(f"\n✓ Best Parameters: C={best_params['C']}, gamma={best_params['gamma']}")
        print_metrics(metrics, "SVM-RBF (Advanced Tuned)")
        
        return best_model, best_params, metrics, results_df
    
    return None, None, None, None


def tune_ensemble_models(X_train, y_train, X_val, y_val):
    """
    Tune ensemble models (Random Forest, Gradient Boosting)
    """
    print("\n" + "=" * 80)
    print("TUNING ENSEMBLE MODELS")
    print("=" * 80)
    
    results = {}
    
    # Random Forest
    print("\n[1] Tuning Random Forest...")
    rf_params = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    best_rf_score = -np.inf
    best_rf_params = None
    best_rf_model = None
    
    # Sample key combinations (full grid would be too slow)
    test_configs = [
        {'n_estimators': 100, 'max_depth': 20, 'min_samples_split': 2, 'min_samples_leaf': 1},
        {'n_estimators': 200, 'max_depth': 30, 'min_samples_split': 5, 'min_samples_leaf': 2},
        {'n_estimators': 300, 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1},
        {'n_estimators': 200, 'max_depth': 20, 'min_samples_split': 10, 'min_samples_leaf': 4},
    ]
    
    for config in test_configs:
        try:
            model = RandomForestRegressor(random_state=42, **config)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            score = r2_score(y_val, y_pred)
            
            if score > best_rf_score:
                best_rf_score = score
                best_rf_params = config
                best_rf_model = model
            
            print(f"  {config} -> R² = {score:.6f}")
        except Exception as e:
            print(f"  {config} -> Error: {e}")
            continue
    
    if best_rf_model:
        metrics = calculate_metrics(y_val, best_rf_model.predict(X_val))
        results['RandomForest'] = {
            'model': best_rf_model,
            'params': best_rf_params,
            'metrics': metrics
        }
        print(f"\n✓ Best RF: {best_rf_params}")
        print_metrics(metrics, "Random Forest")
    
    # Gradient Boosting
    print("\n[2] Tuning Gradient Boosting...")
    gb_configs = [
        {'n_estimators': 100, 'max_depth': 5, 'learning_rate': 0.1},
        {'n_estimators': 200, 'max_depth': 5, 'learning_rate': 0.05},
        {'n_estimators': 300, 'max_depth': 7, 'learning_rate': 0.1},
        {'n_estimators': 200, 'max_depth': 10, 'learning_rate': 0.05},
    ]
    
    best_gb_score = -np.inf
    best_gb_params = None
    best_gb_model = None
    
    for config in gb_configs:
        try:
            model = GradientBoostingRegressor(random_state=42, **config)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            score = r2_score(y_val, y_pred)
            
            if score > best_gb_score:
                best_gb_score = score
                best_gb_params = config
                best_gb_model = model
            
            print(f"  {config} -> R² = {score:.6f}")
        except Exception as e:
            print(f"  {config} -> Error: {e}")
            continue
    
    if best_gb_model:
        metrics = calculate_metrics(y_val, best_gb_model.predict(X_val))
        results['GradientBoosting'] = {
            'model': best_gb_model,
            'params': best_gb_params,
            'metrics': metrics
        }
        print(f"\n✓ Best GB: {best_gb_params}")
        print_metrics(metrics, "Gradient Boosting")
    
    return results


def create_ensemble_predictions(models_dict, X):
    """Create ensemble predictions from multiple models"""
    predictions = []
    weights = []
    
    for name, result in models_dict.items():
        if 'model' in result:
            pred = result['model'].predict(X)
            # Weight by R² score
            weight = result['metrics']['R2'] if result['metrics']['R2'] > 0 else 0.1
            predictions.append(pred)
            weights.append(weight)
    
    if predictions:
        predictions = np.array(predictions)
        weights = np.array(weights)
        weights = weights / weights.sum()  # Normalize weights
        
        ensemble_pred = np.average(predictions, axis=0, weights=weights)
        return ensemble_pred
    
    return None


def main():
    """Advanced tuning main function"""
    print("=" * 80)
    print("ADVANCED HYPERPARAMETER TUNING WITH FEATURE ENGINEERING")
    print("=" * 80)
    
    # Analyze current results
    current_results = analyze_current_results()
    
    # Load and preprocess data
    print("\n[Step 1] Loading and preprocessing data...")
    print("-" * 80)
    preprocessor = DataPreprocessor(city_name='Ahmedabad')
    df, features = preprocessor.preprocess('data/city_day.csv')
    
    print(f"Original data shape: {df.shape}")
    print(f"Features: {features}")
    
    # Enhanced feature engineering
    print("\n[Step 2] Enhanced feature engineering...")
    print("-" * 80)
    df_enhanced = enhanced_feature_engineering(df, features)
    feature_cols = [col for col in df_enhanced.columns if col != 'AQI']
    
    print(f"Enhanced data shape: {df_enhanced.shape}")
    print(f"Number of features: {len(feature_cols)}")
    print(f"Feature types: {len(feature_cols)} total features")
    
    # Split data
    print("\n[Step 3] Splitting data...")
    print("-" * 80)
    train_ml, temp_ml = split_data(df_enhanced, split_date='2019-01-01')
    val_ml, test_ml = split_data(temp_ml, split_date='2020-01-01')
    
    X_train = train_ml[feature_cols].values
    y_train = train_ml['AQI'].values
    X_val = val_ml[feature_cols].values
    y_val = val_ml['AQI'].values
    X_test = test_ml[feature_cols].values
    y_test = test_ml['AQI'].values
    
    print(f"Train: {len(train_ml)}, Val: {len(val_ml)}, Test: {len(test_ml)}")
    
    # Advanced SVM tuning
    print("\n[Step 4] Advanced SVM tuning...")
    svm_model, svm_params, svm_metrics, svm_results_df = advanced_svm_tuning(
        X_train, y_train, X_val, y_val
    )
    
    # Tune ensemble models
    print("\n[Step 5] Tuning ensemble models...")
    ensemble_results = tune_ensemble_models(X_train, y_train, X_val, y_val)
    
    # Combine all models
    all_models = {}
    if svm_model:
        all_models['SVM-RBF-Advanced'] = {
            'model': svm_model,
            'params': svm_params,
            'metrics': svm_metrics
        }
    all_models.update(ensemble_results)
    
    # Test ensemble
    print("\n[Step 6] Testing ensemble predictions...")
    print("-" * 80)
    ensemble_pred_val = create_ensemble_predictions(all_models, X_val)
    if ensemble_pred_val is not None:
        ensemble_metrics = calculate_metrics(y_val, ensemble_pred_val)
        print_metrics(ensemble_metrics, "Ensemble (Validation)")
        all_models['Ensemble'] = {
            'metrics': ensemble_metrics,
            'type': 'ensemble'
        }
    
    # Final evaluation on test set
    print("\n" + "=" * 80)
    print("FINAL EVALUATION ON TEST SET")
    print("=" * 80)
    
    test_results = {}
    
    # Test SVM
    if svm_model:
        print("\nTesting SVM-RBF (Advanced) on test set...")
        X_full_train = np.vstack([X_train, X_val])
        y_full_train = np.hstack([y_train, y_val])
        
        final_svm = SVMModel(**svm_params)
        final_svm.fit(X_full_train, y_full_train)
        svm_test_pred = final_svm.predict(X_test)
        test_results['SVM-RBF-Advanced'] = calculate_metrics(y_test, svm_test_pred)
        print_metrics(test_results['SVM-RBF-Advanced'], "SVM-RBF-Advanced (Test)")
    
    # Test ensemble models
    for name, result in ensemble_results.items():
        print(f"\nTesting {name} on test set...")
        X_full_train = np.vstack([X_train, X_val])
        y_full_train = np.hstack([y_train, y_val])
        
        final_model = type(result['model'])(random_state=42, **result['params'])
        final_model.fit(X_full_train, y_full_train)
        test_pred = final_model.predict(X_test)
        test_results[name] = calculate_metrics(y_test, test_pred)
        print_metrics(test_results[name], f"{name} (Test)")
    
    # Test ensemble
    if ensemble_pred_val is not None:
        print("\nTesting Ensemble on test set...")
        ensemble_models_test = {}
        for name, result in all_models.items():
            if name != 'Ensemble' and 'model' in result:
                X_full_train = np.vstack([X_train, X_val])
                y_full_train = np.hstack([y_train, y_val])
                
                if name.startswith('SVM'):
                    final_model = SVMModel(**result['params'])
                    final_model.fit(X_full_train, y_full_train)
                else:
                    final_model = type(result['model'])(random_state=42, **result['params'])
                    final_model.fit(X_full_train, y_full_train)
                
                ensemble_models_test[name] = {
                    'model': final_model,
                    'metrics': result['metrics']
                }
        
        ensemble_test_pred = create_ensemble_predictions(ensemble_models_test, X_test)
        if ensemble_test_pred is not None:
            test_results['Ensemble'] = calculate_metrics(y_test, ensemble_test_pred)
            print_metrics(test_results['Ensemble'], "Ensemble (Test)")
    
    # Compare all models
    print("\n" + "=" * 80)
    print("FINAL COMPARISON - ALL MODELS (TEST SET)")
    print("=" * 80)
    compare_models(test_results)
    
    # Save results
    print("\n" + "=" * 80)
    print("SAVING RESULTS")
    print("=" * 80)
    
    # Save to CSV
    results_df = pd.DataFrame(test_results).T
    results_df.to_csv('advanced_tuning_results.csv')
    print("✓ Results saved to 'advanced_tuning_results.csv'")
    
    # Save SVM tuning details
    if svm_results_df is not None:
        svm_results_df.to_csv('svm_tuning_details.csv', index=False)
        print("✓ SVM tuning details saved to 'svm_tuning_details.csv'")
    
    # Save best parameters
    best_params = {}
    if svm_params:
        best_params['SVM-RBF-Advanced'] = svm_params
    for name, result in ensemble_results.items():
        best_params[name] = result['params']
    
    import json
    with open('advanced_best_parameters.json', 'w') as f:
        json.dump(best_params, f, indent=2)
    print("✓ Best parameters saved to 'advanced_best_parameters.json'")
    
    # Comparison with previous results
    if current_results:
        print("\n" + "=" * 80)
        print("IMPROVEMENT ANALYSIS")
        print("=" * 80)
        prev_r2 = current_results['test_metrics']['R2']
        prev_rmse = current_results['test_metrics']['RMSE']
        
        best_model_name = max(test_results.items(), key=lambda x: x[1]['R2'])[0]
        best_r2 = test_results[best_model_name]['R2']
        best_rmse = test_results[best_model_name]['RMSE']
        
        print(f"\nPrevious Best (Quick Tune):")
        print(f"  R²: {prev_r2:.6f}, RMSE: {prev_rmse:.6f}")
        print(f"\nCurrent Best ({best_model_name}):")
        print(f"  R²: {best_r2:.6f}, RMSE: {best_rmse:.6f}")
        print(f"\nImprovement:")
        print(f"  R²: {best_r2 - prev_r2:+.6f} ({(best_r2/prev_r2 - 1)*100:+.2f}%)")
        print(f"  RMSE: {best_rmse - prev_rmse:+.6f} ({(1 - best_rmse/prev_rmse)*100:+.2f}% reduction)")
    
    print("\n" + "=" * 80)
    print("ADVANCED TUNING COMPLETE!")
    print("=" * 80)
    
    return test_results, best_params


if __name__ == "__main__":
    results, params = main()

