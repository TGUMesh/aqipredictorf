"""
Data Preprocessing Module for AQI Prediction
Based on the paper: Air Quality Index prediction using machine learning for Ahmedabad city
"""

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Handles data preprocessing including feature selection, outlier removal, and missing value handling"""
    
    def __init__(self, city_name='Ahmedabad'):
        self.city_name = city_name
        self.scaler = StandardScaler()
        self.key_features = ['CO', 'PM2.5', 'O3']  # Key features as per paper
        
    def load_data(self, file_path='data/city_day.csv'):
        """Load the air quality data"""
        df = pd.read_csv(file_path)
        # Filter for the specified city
        if 'City' in df.columns:
            if self.city_name not in df['City'].unique():
                available_cities = df['City'].unique()[:10]  # Show first 10
                print(f"Warning: {self.city_name} not found in dataset.")
                print(f"Available cities (first 10): {list(available_cities)}")
                # Use first available city if specified city not found
                if len(df['City'].unique()) > 0:
                    self.city_name = df['City'].unique()[0]
                    print(f"Using {self.city_name} instead.")
            df = df[df['City'] == self.city_name].copy()
        # Convert Date to datetime
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        return df
    
    def feature_selection(self, df):
        """
        Select key features for AQI prediction
        As per paper: CO, PM2.5, and O3 are key features for Ahmedabad
        """
        # Select features that are available and relevant
        available_features = []
        for feature in self.key_features:
            if feature in df.columns:
                available_features.append(feature)
        
        # Also include other important pollutants if available
        additional_features = ['PM10', 'NO2', 'SO2', 'NH3']
        for feature in additional_features:
            if feature in df.columns and feature not in available_features:
                available_features.append(feature)
        
        # Select Date, AQI, and selected features
        columns_to_keep = ['Date'] + available_features
        if 'AQI' in df.columns:
            columns_to_keep.append('AQI')
        
        df_selected = df[columns_to_keep].copy()
        return df_selected, available_features
    
    def remove_outliers_zscore(self, df, features, threshold=3):
        """
        Remove outliers using Z-score method
        Z-score threshold of 3 means data points beyond 3 standard deviations are outliers
        """
        df_clean = df.copy()
        
        for feature in features:
            if feature in df_clean.columns:
                # Calculate Z-scores
                z_scores = np.abs(stats.zscore(df_clean[feature].dropna()))
                
                # Find indices where Z-score is within threshold
                valid_indices = df_clean[feature].notna()
                if valid_indices.sum() > 0:
                    z_scores_aligned = np.full(len(df_clean), np.nan)
                    z_scores_aligned[valid_indices] = z_scores
                    
                    # Mark outliers as NaN
                    outlier_mask = z_scores_aligned > threshold
                    df_clean.loc[outlier_mask, feature] = np.nan
        
        return df_clean
    
    def handle_missing_values(self, df, features):
        """
        Handle missing values using season-specific mean imputation
        As per paper: season-specific mean value is used in place of Null value
        """
        df_imputed = df.copy()
        
        # Extract season from date
        df_imputed['Season'] = df_imputed['Date'].dt.month % 12 // 3
        # 0: Winter (Dec, Jan, Feb), 1: Spring (Mar, Apr, May), 
        # 2: Summer (Jun, Jul, Aug), 3: Fall (Sep, Oct, Nov)
        
        for feature in features:
            if feature in df_imputed.columns:
                # Calculate season-specific means
                for season in range(4):
                    season_mask = df_imputed['Season'] == season
                    season_mean = df_imputed.loc[season_mask, feature].mean()
                    
                    if pd.notna(season_mean):
                        # Fill missing values in this season with season mean
                        missing_in_season = season_mask & df_imputed[feature].isna()
                        df_imputed.loc[missing_in_season, feature] = season_mean
                
                # If still missing, use overall mean
                if df_imputed[feature].isna().any():
                    overall_mean = df_imputed[feature].mean()
                    if pd.notna(overall_mean):
                        df_imputed[feature].fillna(overall_mean, inplace=True)
        
        # Drop the Season column
        df_imputed = df_imputed.drop('Season', axis=1)
        
        return df_imputed
    
    def calculate_aqi(self, df, features):
        """
        Calculate AQI if not present
        AQI = Max of all pollutant sub-indices
        """
        if 'AQI' in df.columns and df['AQI'].notna().sum() > 0:
            return df
        
        # Simplified AQI calculation based on available pollutants
        # This is a simplified version - actual CPCB calculation is more complex
        sub_indices = []
        
        # PM2.5 sub-index (simplified)
        if 'PM2.5' in df.columns:
            pm25 = df['PM2.5'].values
            pm25_index = np.where(pm25 <= 30, pm25,
                          np.where(pm25 <= 60, 50 + (pm25 - 30) * 50/30,
                          np.where(pm25 <= 90, 100 + (pm25 - 60) * 100/30,
                          np.where(pm25 <= 120, 200 + (pm25 - 90) * 100/30,
                          np.where(pm25 <= 250, 300 + (pm25 - 120) * 100/130,
                          400 + (pm25 - 250) * 100/150)))))
            sub_indices.append(pm25_index)
        
        # PM10 sub-index (simplified)
        if 'PM10' in df.columns:
            pm10 = df['PM10'].values
            pm10_index = np.where(pm10 <= 50, pm10,
                         np.where(pm10 <= 100, 50 + (pm10 - 50) * 50/50,
                         np.where(pm10 <= 250, 100 + (pm10 - 100) * 100/150,
                         np.where(pm10 <= 350, 200 + (pm10 - 250),
                         np.where(pm10 <= 430, 300 + (pm10 - 350) * 100/80,
                         400 + (pm10 - 430) * 100/80)))))
            sub_indices.append(pm10_index)
        
        # CO sub-index (simplified)
        if 'CO' in df.columns:
            co = df['CO'].values * 1000  # Convert to μg/m3
            co_index = np.where(co <= 1, co * 50,
                       np.where(co <= 2, 50 + (co - 1) * 50,
                       np.where(co <= 10, 100 + (co - 2) * 100/8,
                       np.where(co <= 17, 200 + (co - 10) * 100/7,
                       np.where(co <= 34, 300 + (co - 17) * 100/17,
                       400 + (co - 34) * 100/66)))))
            sub_indices.append(co_index)
        
        # O3 sub-index (simplified)
        if 'O3' in df.columns:
            o3 = df['O3'].values
            o3_index = np.where(o3 <= 50, o3,
                       np.where(o3 <= 100, 50 + (o3 - 50) * 50/50,
                       np.where(o3 <= 168, 100 + (o3 - 100) * 100/68,
                       np.where(o3 <= 208, 200 + (o3 - 168) * 100/40,
                       np.where(o3 <= 748, 300 + (o3 - 208) * 100/540,
                       400 + (o3 - 748) * 100/252)))))
            sub_indices.append(o3_index)
        
        # Calculate AQI as max of sub-indices
        if sub_indices:
            df['AQI'] = np.max(sub_indices, axis=0)
        else:
            df['AQI'] = np.nan
        
        return df
    
    def preprocess(self, file_path='data/city_day.csv'):
        """
        Complete preprocessing pipeline
        """
        print("Loading data...")
        df = self.load_data(file_path)
        print(f"Loaded {len(df)} records")
        
        print("Selecting features...")
        df, features = self.feature_selection(df)
        print(f"Selected features: {features}")
        
        print("Removing outliers using Z-score...")
        df = self.remove_outliers_zscore(df, features, threshold=3)
        
        print("Handling missing values with season-specific mean imputation...")
        df = self.handle_missing_values(df, features)
        
        print("Calculating AQI if needed...")
        df = self.calculate_aqi(df, features)
        
        # Remove rows where AQI is still missing
        df = df[df['AQI'].notna()].copy()
        
        # Ensure Date is the index for time series
        df = df.set_index('Date')
        df = df.sort_index()
        
        print(f"Final dataset: {len(df)} records")
        print(f"Date range: {df.index.min()} to {df.index.max()}")
        
        return df, features

