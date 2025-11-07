"""
Analyze and visualize tuning results
Compares different tuning approaches and shows improvements
"""

import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


def load_all_results():
    """Load all available result files"""
    results = {}
    
    # Quick tune results
    try:
        with open('quick_tune_results.json', 'r') as f:
            results['Quick Tune'] = json.load(f)
    except FileNotFoundError:
        pass
    
    # Advanced tune results
    try:
        results_df = pd.read_csv('advanced_tuning_results.csv', index_col=0)
        results['Advanced Tune'] = results_df.to_dict('index')
    except FileNotFoundError:
        pass
    
    # Original results (from analyze_results.py output)
    results['Original'] = {
        'R2': 0.569491,
        'RMSE': 189.781749,
        'MAE': 136.052545,
        'MSE': 36017.112235
    }
    
    return results


def create_comparison_table(results):
    """Create a comparison table of all results"""
    print("=" * 100)
    print("COMPREHENSIVE RESULTS COMPARISON")
    print("=" * 100)
    
    comparison_data = []
    
    for method_name, method_results in results.items():
        if method_name == 'Quick Tune':
            test_metrics = method_results.get('test_metrics', {})
            comparison_data.append({
                'Method': method_name,
                'R² Score': test_metrics.get('R2', np.nan),
                'RMSE': test_metrics.get('RMSE', np.nan),
                'MAE': test_metrics.get('MAE', np.nan),
                'MSE': test_metrics.get('MSE', np.nan)
            })
        elif method_name == 'Advanced Tune':
            # Get best model from advanced tune
            if isinstance(method_results, dict):
                best_model = max(method_results.items(), key=lambda x: x[1].get('R2', -np.inf) if isinstance(x[1], dict) else -np.inf)
                if isinstance(best_model[1], dict):
                    comparison_data.append({
                        'Method': f"{method_name} ({best_model[0]})",
                        'R² Score': best_model[1].get('R2', np.nan),
                        'RMSE': best_model[1].get('RMSE', np.nan),
                        'MAE': best_model[1].get('MAE', np.nan),
                        'MSE': best_model[1].get('MSE', np.nan)
                    })
        else:
            comparison_data.append({
                'Method': method_name,
                'R² Score': method_results.get('R2', np.nan),
                'RMSE': method_results.get('RMSE', np.nan),
                'MAE': method_results.get('MAE', np.nan),
                'MSE': method_results.get('MSE', np.nan)
            })
    
    df = pd.DataFrame(comparison_data)
    print("\n" + df.to_string(index=False))
    
    # Paper comparison
    print("\n" + "-" * 100)
    print("COMPARISON WITH PAPER RESULTS")
    print("-" * 100)
    paper_results = {
        'Method': 'Paper (SVM-RBF)',
        'R² Score': 0.998940,
        'RMSE': 4.944121,
        'MAE': np.nan,
        'MSE': np.nan
    }
    
    paper_df = pd.DataFrame([paper_results])
    print("\n" + paper_df.to_string(index=False))
    
    # Calculate improvements
    if 'Original' in results and 'Quick Tune' in results:
        orig_r2 = results['Original']['R2']
        quick_r2 = results['Quick Tune']['test_metrics']['R2']
        improvement = ((quick_r2 - orig_r2) / orig_r2) * 100
        
        print("\n" + "-" * 100)
        print("IMPROVEMENT ANALYSIS")
        print("-" * 100)
        print(f"Original → Quick Tune:")
        print(f"  R² improvement: {improvement:+.2f}%")
        print(f"  RMSE reduction: {((1 - results['Quick Tune']['test_metrics']['RMSE'] / results['Original']['RMSE']) * 100):+.2f}%")
    
    return df


def create_visualizations(results):
    """Create visualization plots"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        methods = []
        r2_scores = []
        rmse_scores = []
        
        # Extract data
        for method_name, method_results in results.items():
            if method_name == 'Quick Tune':
                methods.append('Quick Tune')
                r2_scores.append(method_results['test_metrics']['R2'])
                rmse_scores.append(method_results['test_metrics']['RMSE'])
            elif method_name == 'Original':
                methods.append('Original')
                r2_scores.append(method_results['R2'])
                rmse_scores.append(method_results['RMSE'])
        
        # Add paper results
        methods.append('Paper')
        r2_scores.append(0.998940)
        rmse_scores.append(4.944121)
        
        # Plot 1: R² Scores
        axes[0, 0].bar(methods, r2_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        axes[0, 0].set_ylabel('R² Score')
        axes[0, 0].set_title('R² Score Comparison')
        axes[0, 0].set_ylim([0, 1.1])
        axes[0, 0].grid(True, alpha=0.3)
        for i, v in enumerate(r2_scores):
            axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')
        
        # Plot 2: RMSE
        axes[0, 1].bar(methods, rmse_scores, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        axes[0, 1].set_ylabel('RMSE')
        axes[0, 1].set_title('RMSE Comparison')
        axes[0, 1].grid(True, alpha=0.3)
        for i, v in enumerate(rmse_scores):
            axes[0, 1].text(i, v + 5, f'{v:.1f}', ha='center', va='bottom')
        
        # Plot 3: Improvement percentage
        if 'Original' in results and 'Quick Tune' in results:
            orig_r2 = results['Original']['R2']
            quick_r2 = results['Quick Tune']['test_metrics']['R2']
            improvement = ((quick_r2 - orig_r2) / orig_r2) * 100
            
            axes[1, 0].bar(['R² Improvement'], [improvement], color='green')
            axes[1, 0].set_ylabel('Improvement (%)')
            axes[1, 0].set_title('Improvement from Original to Quick Tune')
            axes[1, 0].grid(True, alpha=0.3)
            axes[1, 0].text(0, improvement + 1, f'{improvement:+.1f}%', ha='center', va='bottom')
        
        # Plot 4: Gap to paper
        if 'Quick Tune' in results:
            paper_r2 = 0.998940
            quick_r2 = results['Quick Tune']['test_metrics']['R2']
            gap = paper_r2 - quick_r2
            
            axes[1, 1].bar(['Gap to Paper'], [gap], color='orange')
            axes[1, 1].set_ylabel('R² Gap')
            axes[1, 1].set_title('Gap to Paper Results')
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].text(0, gap + 0.01, f'{gap:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('tuning_results_analysis.png', dpi=300, bbox_inches='tight')
        print("\n✓ Visualization saved to 'tuning_results_analysis.png'")
        plt.close()
        
    except Exception as e:
        print(f"Error creating visualizations: {e}")


def main():
    """Main analysis function"""
    print("=" * 100)
    print("TUNING RESULTS ANALYSIS")
    print("=" * 100)
    
    # Load results
    results = load_all_results()
    
    print(f"\nFound results from {len(results)} methods:")
    for method in results.keys():
        print(f"  - {method}")
    
    # Create comparison
    comparison_df = create_comparison_table(results)
    
    # Create visualizations
    print("\n" + "=" * 100)
    print("CREATING VISUALIZATIONS")
    print("=" * 100)
    create_visualizations(results)
    
    # Recommendations
    print("\n" + "=" * 100)
    print("RECOMMENDATIONS")
    print("=" * 100)
    
    if 'Quick Tune' in results:
        quick_r2 = results['Quick Tune']['test_metrics']['R2']
        print(f"\nCurrent Best R²: {quick_r2:.6f}")
        print(f"Paper R²: 0.998940")
        print(f"Gap: {0.998940 - quick_r2:.6f}")
        
        print("\nTo further improve:")
        print("1. Run advanced_tune.py for enhanced feature engineering")
        print("2. Try ensemble methods (Random Forest, Gradient Boosting)")
        print("3. Experiment with different preprocessing approaches")
        print("4. Consider using station-level data instead of city-level")
        print("5. Investigate data quality issues (missing values, outliers)")
    
    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    main()

