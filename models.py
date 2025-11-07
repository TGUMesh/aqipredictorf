"""
Machine Learning Models for AQI Prediction
Implements SARIMA, SVM, and LSTM models as described in the paper
"""

import numpy as np
import pandas as pd
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not available. LSTM model will not work.")


class SARIMAModel:
    """SARIMA (Seasonal ARIMA) Model for AQI Prediction"""
    
    def __init__(self, order=(0, 1, 3), seasonal_order=(2, 1, 0, 12)):
        """
        Initialize SARIMA model
        Default: SARIMA(0, 1, 3)x(2, 1, 0, 12)12 as per paper
        """
        self.order = order
        self.seasonal_order = seasonal_order
        self.model = None
        self.fitted_model = None
        
    def check_stationarity(self, series):
        """Check if time series is stationary using ADF test"""
        result = adfuller(series.dropna())
        return result[1] < 0.05  # p-value < 0.05 means stationary
    
    def fit(self, y_train):
        """Fit SARIMA model to training data"""
        try:
            self.fitted_model = SARIMAX(
                y_train,
                order=self.order,
                seasonal_order=self.seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False)
            return self
        except Exception as e:
            print(f"Error fitting SARIMA model: {e}")
            # Try simpler model if default fails
            try:
                self.order = (1, 1, 1)
                self.seasonal_order = (1, 1, 1, 12)
                self.fitted_model = SARIMAX(
                    y_train,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False
                ).fit(disp=False)
                return self
            except Exception as e2:
                print(f"Error with simplified SARIMA model: {e2}")
                raise
    
    def predict(self, n_periods):
        """Predict future values"""
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before prediction")
        return self.fitted_model.forecast(steps=n_periods)
    
    def get_fitted_values(self):
        """Get fitted values for training data"""
        if self.fitted_model is None:
            raise ValueError("Model must be fitted before getting fitted values")
        return self.fitted_model.fittedvalues


class SVMModel:
    """Support Vector Machine Model for AQI Prediction"""
    
    def __init__(self, kernel='rbf', C=5000, gamma='scale', degree=1):
        """
        Initialize SVM model
        kernel: 'rbf', 'linear', or 'polynomial'
        C: Regularization parameter (default 5000 for RBF as per paper)
        """
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
    def fit(self, X_train, y_train):
        """Fit SVM model to training data"""
        # Scale features
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        # Handle both pandas Series and numpy arrays
        if hasattr(y_train, 'values'):
            y_train_array = y_train.values
        else:
            y_train_array = y_train
        y_train_scaled = self.scaler_y.fit_transform(y_train_array.reshape(-1, 1)).ravel()
        
        # Create and fit model
        if self.kernel == 'polynomial':
            self.model = SVR(kernel='poly', C=self.C, gamma=self.gamma, degree=self.degree)
        else:
            self.model = SVR(kernel=self.kernel, C=self.C, gamma=self.gamma)
        
        self.model.fit(X_train_scaled, y_train_scaled)
        return self
    
    def predict(self, X):
        """Predict AQI values"""
        if self.model is None:
            raise ValueError("Model must be fitted before prediction")
        X_scaled = self.scaler_X.transform(X)
        y_pred_scaled = self.model.predict(X_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        return y_pred


class LSTMModel:
    """Long Short-Term Memory Model for AQI Prediction"""
    
    def __init__(self, lookback=60, units=50, epochs=50, batch_size=32):
        """
        Initialize LSTM model
        lookback: Number of previous time steps to use
        units: Number of LSTM units
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM model")
        
        self.lookback = lookback
        self.units = units
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        
    def create_sequences(self, data, lookback):
        """Create sequences for LSTM input"""
        X, y = [], []
        for i in range(lookback, len(data)):
            X.append(data[i-lookback:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def fit(self, X_train, y_train):
        """Fit LSTM model to training data"""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM model")
        
        # Scale features
        X_train_scaled = self.scaler_X.fit_transform(X_train)
        # Handle both pandas Series and numpy arrays
        if hasattr(y_train, 'values'):
            y_train_array = y_train.values
        else:
            y_train_array = y_train
        y_train_scaled = self.scaler_y.fit_transform(y_train_array.reshape(-1, 1)).ravel()
        
        # Create sequences
        X_seq, y_seq = self.create_sequences(X_train_scaled, self.lookback)
        
        # Reshape for LSTM: (samples, timesteps, features)
        X_seq = X_seq.reshape((X_seq.shape[0], X_seq.shape[1], X_train_scaled.shape[1]))
        
        # Build LSTM model
        self.model = Sequential([
            LSTM(self.units, return_sequences=True, input_shape=(self.lookback, X_train_scaled.shape[1])),
            Dropout(0.2),
            LSTM(self.units, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])
        
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
        # Train model
        self.model.fit(
            X_seq, y_seq,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
            validation_split=0.2
        )
        
        return self
    
    def predict(self, X):
        """Predict AQI values"""
        if self.model is None:
            raise ValueError("Model must be fitted before prediction")
        
        # Scale features
        X_scaled = self.scaler_X.transform(X)
        
        # For prediction, we need to create sequences
        # This is a simplified version - in practice, you'd need to maintain state
        if len(X_scaled) < self.lookback:
            # If not enough data, pad with first row
            padding = np.tile(X_scaled[0:1], (self.lookback - len(X_scaled), 1))
            X_scaled = np.vstack([padding, X_scaled])
        
        # Create sequences
        X_seq = []
        for i in range(self.lookback, len(X_scaled) + 1):
            X_seq.append(X_scaled[i-self.lookback:i])
        
        if len(X_seq) == 0:
            # If we can't create sequences, return predictions based on last available data
            X_seq = [X_scaled[-self.lookback:]]
        
        X_seq = np.array(X_seq)
        
        # Reshape for LSTM
        if len(X_seq.shape) == 2:
            X_seq = X_seq.reshape((X_seq.shape[0], X_seq.shape[1], 1))
        else:
            X_seq = X_seq.reshape((X_seq.shape[0], X_seq.shape[1], X_scaled.shape[1]))
        
        # Predict
        y_pred_scaled = self.model.predict(X_seq, verbose=0)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled).ravel()
        
        return y_pred

