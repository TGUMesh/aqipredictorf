# Implementation Summary

## Project Overview
This project implements the AQI (Air Quality Index) prediction system described in the paper:
**"Air Quality Index prediction using machine learning for Ahmedabad city"** by Nilesh N. Maltare and Safvan Vahora.

## Files Created

### 1. `data_preprocessing.py`
- **DataPreprocessor class**: Handles all data preprocessing steps
- **Features**:
  - Loads and filters data by city (default: Ahmedabad)
  - Feature selection (focuses on CO, PM2.5, O3 as key features)
  - Outlier removal using Z-score method (threshold=3)
  - Missing value handling with season-specific mean imputation
  - AQI calculation if not present in dataset

### 2. `models.py`
- **SARIMAModel class**: 
  - Implements Seasonal ARIMA model
  - Default: SARIMA(0, 1, 3)×(2, 1, 0, 12)₁₂ (as per paper)
  - Includes stationarity checking
  
- **SVMModel class**:
  - Support Vector Machine with multiple kernels
  - Supports: RBF (default C=5000), Linear, Polynomial
  - Includes feature scaling
  
- **LSTMModel class**:
  - Long Short-Term Memory neural network
  - 2-layer LSTM architecture with dropout
  - Lookback period: 60 time steps
  - Requires TensorFlow

### 3. `evaluation.py`
- **Evaluation metrics**:
  - R² Score (Coefficient of determination)
  - RMSE (Root Mean Squared Error)
  - MAE (Mean Absolute Error)
  - MSE (Mean Squared Error)
- **Comparison functions**: Compare multiple models side-by-side

### 4. `main.py`
- **Main execution script**:
  - Complete pipeline from data loading to model comparison
  - Trains all three model types (SARIMA, SVM variants, LSTM)
  - Generates visualizations
  - Prints comprehensive results

### 5. `requirements.txt`
- Lists all Python dependencies needed

### 6. `README.md`
- Comprehensive documentation
- Installation instructions
- Usage guide
- Project structure

## Key Implementation Details

### Data Preprocessing Pipeline
1. **Load Data**: Reads city_day.csv and filters for Ahmedabad
2. **Feature Selection**: Selects CO, PM2.5, O3 as primary features (as per paper)
3. **Outlier Removal**: Z-score method removes outliers beyond 3 standard deviations
4. **Missing Values**: Season-specific mean imputation (4 seasons: Winter, Spring, Summer, Fall)
5. **AQI Calculation**: Computes AQI if missing using max of pollutant sub-indices

### Model Training
- **Train/Test Split**: Data split at 2019-01-01 (as per paper)
- **Feature Engineering**: For SVM/LSTM, creates lag features and rolling statistics
- **Hyperparameters**: 
  - SARIMA: (0,1,3)×(2,1,0,12)₁₂
  - SVM-RBF: C=5000, gamma='scale'
  - LSTM: 2 layers, 50 units each, 60 lookback

### Evaluation
- All models evaluated on same test set
- Metrics: R², RMSE, MAE, MSE
- Results compared in tabular format

## Expected Results (Based on Paper)

According to the paper:
- **SVM-RBF** performs best with:
  - R² Score: ~0.999
  - RMSE: ~4.94
- **SVM-Linear**: R² ~0.969, RMSE ~26.76
- **SVM-Polynomial**: R² ~0.979, RMSE ~22.09
- **SARIMA**: Lower performance than SVM-RBF
- **LSTM**: Comparable but slightly lower than SVM-RBF

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run the complete pipeline
python main.py
```

## Notes

1. **TensorFlow**: Required only for LSTM model. If not installed, LSTM will be skipped.
2. **Data**: The script expects data in `data/city_day.csv`
3. **City**: Default is Ahmedabad, but will use first available city if Ahmedabad not found
4. **Visualizations**: Results saved to `aqi_predictions.png`

## Future Enhancements

- Add hyperparameter tuning
- Implement cross-validation
- Add more feature engineering options
- Support for multiple cities
- Real-time prediction capability

