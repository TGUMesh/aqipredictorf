"""
Quick Hyperparameter Tuning Script
Faster version with fewer parameter combinations for quick testing
"""

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

from data_preprocessing import DataPreprocessor
from models import SVMModel
from evaluation import calculate_metrics, print_metrics
from main import prepare_features_for_ml, split_data

np.random.seed(42)


def quick_tune_svm(X_train, y_train, X_val, y_val):
    """Quick tuning of SVM-RBF (most promising model)"""
    print("=" * 80)
    print("QUICK TUNING - SVM-RBF MODEL")
    print("=" * 80)
    
    # Focused parameter grid for quick tuning
    C_values = [1000, 5000, 10000, 20000]
    gamma_values = ['scale', 'auto', 0.001, 0.01]
    
    best_score = -np.inf
    best_params = None
    best_model = None
    
    print(f"\nTesting {len(C_values) * len(gamma_values)} combinations...")
    print("-" * 80)
    
    for C in C_values:
        for gamma in gamma_values:
            try:
                model = SVMModel(kernel='rbf', C=C, gamma=gamma)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_val)
                score = r2_score(y_val, y_pred)
                
                if score > best_score:
                    best_score = score
                    best_params = {'C': C, 'gamma': gamma, 'kernel': 'rbf'}
                    best_model = model
                
                print(f"C={C:6d}, gamma={str(gamma):6s} -> R² = {score:.6f}")
            except Exception as e:
                print(f"C={C:6d}, gamma={str(gamma):6s} -> Error")
                continue
    
    if best_model:
        metrics = calculate_metrics(y_val, best_model.predict(X_val))
        print("\n" + "=" * 80)
        print("BEST PARAMETERS FOUND")
        print("=" * 80)
        print(f"C: {best_params['C']}")
        print(f"gamma: {best_params['gamma']}")
        print_metrics(metrics, "SVM-RBF (Best)")
        
        return best_model, best_params, metrics
    
    return None, None, None


def main():
    """Quick tuning main function"""
    print("Loading data...")
    preprocessor = DataPreprocessor(city_name='Ahmedabad')
    df, features = preprocessor.preprocess('data/city_day.csv')
    
    print("Preparing features...")
    df_ml = prepare_features_for_ml(df, features)
    feature_cols = [col for col in df_ml.columns if col != 'AQI']
    
    # Split data
    train_ml, temp_ml = split_data(df_ml, split_date='2019-01-01')
    val_ml, test_ml = split_data(temp_ml, split_date='2020-01-01')
    
    X_train = train_ml[feature_cols].values
    y_train = train_ml['AQI'].values
    X_val = val_ml[feature_cols].values
    y_val = val_ml['AQI'].values
    X_test = test_ml[feature_cols].values
    y_test = test_ml['AQI'].values
    
    print(f"Train: {len(train_ml)}, Val: {len(val_ml)}, Test: {len(test_ml)}")
    
    # Quick tune
    best_model, best_params, val_metrics = quick_tune_svm(X_train, y_train, X_val, y_val)
    
    if best_model:
        # Test on test set
        print("\n" + "=" * 80)
        print("TESTING ON TEST SET")
        print("=" * 80)
        
        # Retrain on train+val
        X_full_train = np.vstack([X_train, X_val])
        y_full_train = np.hstack([y_train, y_val])
        
        final_model = SVMModel(**best_params)
        final_model.fit(X_full_train, y_full_train)
        test_pred = final_model.predict(X_test)
        test_metrics = calculate_metrics(y_test, test_pred)
        
        print_metrics(test_metrics, "SVM-RBF (Test Set)")
        
        # Save results
        import json
        with open('quick_tune_results.json', 'w') as f:
            json.dump({
                'best_params': best_params,
                'validation_metrics': val_metrics,
                'test_metrics': test_metrics
            }, f, indent=2)
        
        print("\n✓ Results saved to 'quick_tune_results.json'")
    
    print("\n" + "=" * 80)
    print("QUICK TUNING COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()

