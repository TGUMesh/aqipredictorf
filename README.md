# Air Quality Index (AQI) Prediction using Machine Learning

This project implements the methodology described in the paper:
**"Air Quality Index prediction using machine learning for Ahmedabad city"** by Nilesh N. Maltare and Safvan Vahora.

## Overview

The project compares three machine learning approaches for predicting Air Quality Index (AQI):
1. **SARIMA** (Seasonal Auto-Regressive Integrated Moving Average) - Time series model
2. **SVM** (Support Vector Machine) with different kernels (RBF, Linear, Polynomial)
3. **LSTM** (Long Short-Term Memory) - Deep learning model

## Dataset

The project uses air quality data from the Central Pollution Control Board (CPCB) of India, focusing on Ahmedabad city. The dataset includes:
- Daily air quality measurements from 2015 to 2021
- Multiple pollutants: PM2.5, PM10, CO, O3, NO2, SO2, NH3, etc.
- City-level and station-level data

## Project Structure

```
.
├── data/
│   ├── city_day.csv          # Daily city-level air quality data
│   ├── city_hour.csv          # Hourly city-level air quality data
│   ├── station_day.csv        # Daily station-level air quality data
│   ├── station_hour.csv       # Hourly station-level air quality data
│   └── stations.csv           # Station metadata
├── data_preprocessing.py      # Data preprocessing module
├── models.py                  # ML models (SARIMA, SVM, LSTM)
├── evaluation.py              # Evaluation metrics
├── main.py                    # Main execution script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

1. Clone or download this repository
2. Install required packages:
```bash
pip install -r requirements.txt
```

**Note:** For LSTM model, TensorFlow is required. If you don't need LSTM, you can skip installing TensorFlow.

## Usage

### Basic Usage

Run the main script:
```bash
python main.py
```

The script will:
1. Load and preprocess the data
2. Train SARIMA, SVM (with 3 kernels), and LSTM models
3. Evaluate all models using R², RMSE, MAE, and MSE metrics
4. Compare results and identify the best model
5. Generate visualizations

### Hyperparameter Tuning

For improved results, use the tuning scripts:

**Quick Tuning (Fast):**
```bash
python quick_tune.py
```
- Quick tuning of SVM-RBF model
- Tests focused parameter combinations
- Faster execution (~5-10 minutes)

**Full Tuning (Comprehensive):**
```bash
python tune_models.py
```
- Comprehensive tuning of all models (SARIMA, SVM, LSTM)
- Tests multiple parameter combinations
- Takes longer but finds better parameters (~30-60 minutes)
- Saves results to `tuning_results.csv` and `best_parameters.json`

## Data Preprocessing

The preprocessing pipeline includes:
- **Feature Selection**: Focuses on key pollutants (CO, PM2.5, O3) as identified in the paper
- **Outlier Removal**: Uses Z-score method (threshold=3) to remove outliers
- **Missing Value Handling**: Season-specific mean imputation
- **AQI Calculation**: Computes AQI if not present in the dataset

## Models

### SARIMA
- Default parameters: SARIMA(0, 1, 3)×(2, 1, 0, 12)₁₂ (as per paper)
- Handles seasonality in time series data
- Best for univariate time series forecasting

### SVM (Support Vector Machine)
- **RBF Kernel**: C=5000, gamma='scale' (best performing per paper)
- **Linear Kernel**: C=1
- **Polynomial Kernel**: C=1, degree=1
- Uses feature engineering with lag features and rolling statistics

### LSTM
- Architecture: 2 LSTM layers (50 units each) with dropout
- Lookback period: 60 time steps
- Requires TensorFlow

## Evaluation Metrics

- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **MSE**: Mean Squared Error

## Results

According to the paper, **SVM with RBF kernel** performs best for AQI prediction in Ahmedabad city with:
- R² Score: ~0.999
- RMSE: ~4.94

## Key Findings from Paper

1. SVM with RBF kernel outperforms other SVM kernels and SARIMA/LSTM models
2. CO, PM2.5, and O3 are the most important features for Ahmedabad
3. Season-specific mean imputation works well for missing values
4. Z-score outlier removal improves model performance

## References

Maltare, N. N., & Vahora, S. (2023). Air Quality Index prediction using machine learning for Ahmedabad city. *Digital Chemical Engineering*, 7, 100093.

## License

This implementation is for educational and research purposes.

