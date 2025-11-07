"""
Evaluation Metrics Module
Implements R2 Score, RMSE, MAE, and MSE as described in the paper
"""

import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


def calculate_metrics(y_true, y_pred):
    """
    Calculate all evaluation metrics
    
    Parameters:
    -----------
    y_true : array-like
        Actual values
    y_pred : array-like
        Predicted values
    
    Returns:
    --------
    dict : Dictionary containing R2, RMSE, MAE, MSE
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Remove any NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    
    if len(y_true) == 0:
        return {
            'R2': np.nan,
            'RMSE': np.nan,
            'MAE': np.nan,
            'MSE': np.nan
        }
    
    # Calculate metrics
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    
    return {
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae,
        'MSE': mse
    }


def print_metrics(metrics, model_name="Model"):
    """Print evaluation metrics in a formatted way"""
    print(f"\n{model_name} Performance Metrics:")
    print("-" * 50)
    print(f"R² Score:        {metrics['R2']:.6f}")
    print(f"RMSE:            {metrics['RMSE']:.6f}")
    print(f"MAE:             {metrics['MAE']:.6f}")
    print(f"MSE:             {metrics['MSE']:.6f}")
    print("-" * 50)


def compare_models(results_dict):
    """Compare multiple models and print results in a table"""
    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)
    print(f"{'Model':<20} {'R² Score':<15} {'RMSE':<15} {'MAE':<15} {'MSE':<15}")
    print("-" * 80)
    
    for model_name, metrics in results_dict.items():
        print(f"{model_name:<20} {metrics['R2']:<15.6f} {metrics['RMSE']:<15.6f} "
              f"{metrics['MAE']:<15.6f} {metrics['MSE']:<15.6f}")
    
    print("=" * 80)
    
    # Find best model based on R2 score
    best_model = max(results_dict.items(), key=lambda x: x[1]['R2'])
    print(f"\nBest Model (by R² Score): {best_model[0]} with R² = {best_model[1]['R2']:.6f}")
    
    # Find best model based on RMSE
    best_rmse = min(results_dict.items(), key=lambda x: x[1]['RMSE'])
    print(f"Best Model (by RMSE): {best_rmse[0]} with RMSE = {best_rmse[1]['RMSE']:.6f}")

