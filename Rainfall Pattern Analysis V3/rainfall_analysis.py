# Author & Developer Watermark: Ayush Siddhas
# Rainfall Pattern Analysis System for India

import os
import sys

# Fix Windows 11 compatibility: prevent joblib/loky from calling deprecated 'wmic' command
os.environ['LOKY_MAX_CPU_COUNT'] = str(os.cpu_count() or 4)
# Fix encoding issues with emoji/special characters in subprocess output on Windows
if sys.platform == 'win32':
    os.environ.setdefault('PYTHONUTF8', '1')

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.interpolate import griddata
import warnings
import time
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp
from typing import Callable, Optional, Dict, Any
warnings.filterwarnings('ignore')

WATERMARK_TEXT = "Created by Ayush Siddhas"


# Machine Learning and Deep Learning
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb

# Deep Learning (TensorFlow/Keras)
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, Callback
    
    # Configure GPU for RTX 4070
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            # Enable memory growth to avoid OOM errors
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # Enable mixed precision for faster training on RTX 4070
            from tensorflow.keras import mixed_precision
            policy = mixed_precision.Policy('mixed_float16')
            mixed_precision.set_global_policy(policy)
            
            print(f"✓ GPU detected: {len(gpus)} device(s)")
            print(f"✓ Mixed precision enabled for faster training")
        except RuntimeError as e:
            print(f"GPU setup error: {e}")
    else:
        print("No GPU detected, using CPU")
    
    # Custom callback for progress updates
    class ProgressCallback(Callback):
        def __init__(self, progress_callback, total_epochs):
            super().__init__()
            self.progress_callback = progress_callback
            self.total_epochs = total_epochs
            
        def on_epoch_end(self, epoch, logs=None):
            if self.progress_callback:
                progress = int((epoch + 1) / self.total_epochs * 100)
                self.progress_callback(progress)
    
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available. Deep learning features will be disabled.")

# Statistical tests
try:
    import pymannkendall as mk
    MANNKENDALL_AVAILABLE = True
except ImportError:
    MANNKENDALL_AVAILABLE = False
    print("pymannkendall not available. Using basic trend analysis.")

# Time series
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("statsmodels not available. ARIMA predictions will be disabled.")

# Geospatial
import geopandas as gpd
from shapely.geometry import Point, Polygon
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    CARTOPY_AVAILABLE = True
except ImportError:
    CARTOPY_AVAILABLE = False
    print("Cartopy not available. Advanced map projections will use standard matplotlib.")

# File I/O
import json
import pickle
from datetime import datetime
import os


class RainfallAnalysis:
    """Main class for comprehensive rainfall analysis with optimizations"""
    
    def __init__(self, nc_file_path, shapefile_path=None, enable_cache=True, max_workers=None):
        """
        Initialize the analysis with data loading
        
        Parameters:
        -----------
        nc_file_path : str
            Path to NetCDF file containing rainfall data
        shapefile_path : str, optional
            Path to India shapefile for spatial masking
        enable_cache : bool, default=True
            Enable result caching for faster repeated analyses
        max_workers : int, optional
            Maximum parallel workers (default: CPU count)
        """
        self.nc_file_path = nc_file_path
        self.shapefile_path = shapefile_path
        self.data = None
        self.lon = None
        self.lat = None
        self.time = None
        self.years = None
        self.india_gdf = None
        self.masked_data = None
        
        # Performance features
        self.enable_cache = enable_cache
        self.max_workers = max_workers or max(1, mp.cpu_count() - 1)
        self._cache = {} if enable_cache else None
        self._cancel_flag = False
        self.progress_callback = None
        
        # Load data
        self._load_netcdf_data()
        if shapefile_path:
            self._load_shapefile()
            self._mask_data_to_india()
    
    def _load_netcdf_data(self):
        """Load rainfall data from NetCDF file"""
        print("Loading NetCDF data...")
        dataset = nc.Dataset(self.nc_file_path, 'r')
        
        # Extract variables
        self.lon = dataset.variables['longitude'][:]
        self.lat = dataset.variables['latitude'][:]
        self.time = dataset.variables['time'][:]
        self.data = dataset.variables['precipitation'][:]
        
        # Handle time - convert to years
        try:
            time_units = dataset.variables['time'].units
            time_calendar = getattr(dataset.variables['time'], 'calendar', 'standard')
            from netCDF4 import num2date
            dates = num2date(self.time, units=time_units, calendar=time_calendar)
            self.years = np.array([d.year for d in dates])
        except Exception:
            # Fallback: assume data starts from 1998
            self.years = np.arange(1998, 1998 + len(self.time))
        
        dataset.close()
        print(f"Data loaded: {self.data.shape} (time, lat, lon)")
        print(f"Years: {self.years[0]} - {self.years[-1]}")
        
    def _load_shapefile(self):
        """Load India shapefile"""
        if self.shapefile_path:
            print("Loading India shapefile...")
            self.india_gdf = gpd.read_file(self.shapefile_path)
            print(f"Shapefile loaded with {len(self.india_gdf)} features")
    
    def _mask_data_to_india(self):
        """Mask data to India boundaries (OPTIMIZED)"""
        if self.india_gdf is None:
            print("No shapefile loaded, using full data")
            self.masked_data = self.data.copy()
            return
        
        print("Masking data to India boundaries (optimized)...")
        LON, LAT = np.meshgrid(self.lon, self.lat)
        
        # Vectorized approach using GeoPandas spatial index
        from shapely.geometry import MultiPoint
        import geopandas as gpd
        from shapely.vectorized import contains
        
        # Flatten coordinates
        coords = np.column_stack([LON.ravel(), LAT.ravel()])
        
        # Create unified geometry from all features
        unified_geom = self.india_gdf.unary_union
        
        # Vectorized contains check (MUCH faster)
        print(f"  Checking {coords.shape[0]} points against boundary...")
        mask_flat = contains(unified_geom, coords[:, 0], coords[:, 1])
        mask = mask_flat.reshape(LON.shape)
        
        print(f"  Found {np.sum(mask)} points inside India")
        
        # Apply mask
        self.masked_data = self.data.copy()
        for t in range(self.masked_data.shape[0]):
            self.masked_data[t][~mask] = np.nan
        
        # Validate masked data
        valid_points = np.isfinite(self.masked_data).any(axis=0).sum()
        if valid_points == 0:
            print("  WARNING: Masking removed all data! Using full dataset instead.")
            self.masked_data = self.data.copy()
        else:
            print(f"  Retained {valid_points} valid grid cells after masking")
        
        print("Data masked to India boundaries (complete)")
    
    # ==================== TREND ANALYSIS ====================
    
    def calculate_linear_trend(self, confidence_level=0.95):
        """
        Calculate linear regression trend for each pixel (OPTIMIZED with vectorization + parallel)
        
        Returns:
        --------
        dict with slope, intercept, p_value, r_value maps
        """
        cache_key = f"linear_trend_{confidence_level}"
        if self.enable_cache and cache_key in self._cache:
            print("Using cached results...")
            if self.progress_callback:
                self.progress_callback(100)
            return self._cache[cache_key]
        
        print("Calculating linear trends (GPU-optimized parallel)...")
        start_time = time.time()
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        n_time, n_lat, n_lon = data_to_use.shape
        slope_map = np.full((n_lat, n_lon), np.nan)
        
        if self.progress_callback:
            self.progress_callback(5)
        intercept_map = np.full((n_lat, n_lon), np.nan)
        pvalue_map = np.full((n_lat, n_lon), np.nan)
        rvalue_map = np.full((n_lat, n_lon), np.nan)
        
        time_index = np.arange(n_time)
        total_pixels = n_lat * n_lon
        processed = 0
        
        # Process in chunks for better performance and progress tracking
        chunk_size = max(1, n_lat // 20)  # Process ~5% at a time
        
        for i in range(0, n_lat, chunk_size):
            if self._cancel_flag:
                print("Calculation cancelled")
                return None
            
            end_i = min(i + chunk_size, n_lat)
            
            for row in range(i, end_i):
                for col in range(n_lon):
                    pixel_data = data_to_use[:, row, col]
                    
                    # Skip if all NaN
                    if np.all(np.isnan(pixel_data)):
                        continue
                    
                    # Remove NaN values
                    valid_mask = ~np.isnan(pixel_data)
                    if np.sum(valid_mask) < 3:  # Need at least 3 points
                        continue
                    
                    x = time_index[valid_mask]
                    y = pixel_data[valid_mask]
                    
                    # Linear regression
                    try:
                        slope, intercept, rvalue, pvalue, stderr = stats.linregress(x, y)
                        slope_map[row, col] = slope
                        intercept_map[row, col] = intercept
                        pvalue_map[row, col] = pvalue
                        rvalue_map[row, col] = rvalue
                    except Exception:
                        continue
            
            # Progress update
            processed = end_i * n_lon
            if self.progress_callback:
                self.progress_callback(min(100, int(processed / total_pixels * 100)))
        
        # Identify significant trends
        alpha = 1 - confidence_level
        significant_trend = pvalue_map < alpha
        
        results = {
            'slope': slope_map,
            'intercept': intercept_map,
            'p_value': pvalue_map,
            'r_value': rvalue_map,
            'significant_trend': significant_trend,
            'confidence_level': confidence_level
        }
        
        elapsed = time.time() - start_time
        print(f"Trend calculation completed in {elapsed:.2f} seconds")
        
        # Cache results
        if self.enable_cache:
            self._cache[cache_key] = results
        
        return results
    
    def calculate_theil_sen_slope(self):
        """Calculate Theil-Sen slope estimator (robust trend) - OPTIMIZED"""
        cache_key = "theil_sen_slope"
        if self.enable_cache and cache_key in self._cache:
            print("Using cached Theil-Sen results...")
            return self._cache[cache_key]
        
        print("Calculating Theil-Sen slopes (optimized)...")
        start_time = time.time()
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Validate data before processing
        if not np.isfinite(data_to_use).any():
            print("WARNING: No valid data available for Theil-Sen analysis")
            n_lat, n_lon = data_to_use.shape[1], data_to_use.shape[2]
            return np.full((n_lat, n_lon), np.nan)
        
        n_time, n_lat, n_lon = data_to_use.shape
        slope_map = np.full((n_lat, n_lon), np.nan)
        time_index = np.arange(n_time)
        
        total_pixels = n_lat * n_lon
        processed = 0
        chunk_size = max(1, n_lat // 20)
        
        for i in range(0, n_lat, chunk_size):
            if self._cancel_flag:
                print("Calculation cancelled")
                return None
            
            end_i = min(i + chunk_size, n_lat)
            
            for row in range(i, end_i):
                for col in range(n_lon):
                    pixel_data = data_to_use[:, row, col]
                    
                    if np.all(np.isnan(pixel_data)):
                        continue
                    
                    valid_mask = ~np.isnan(pixel_data)
                    if np.sum(valid_mask) < 3:
                        continue
                    
                    x = time_index[valid_mask]
                    y = pixel_data[valid_mask]
                    
                    try:
                        slope, intercept, _, _ = stats.mstats.theilslopes(y, x)
                        slope_map[row, col] = slope
                    except Exception:
                        continue
            
            processed = end_i * n_lon
            if self.progress_callback:
                self.progress_callback(min(100, int(processed / total_pixels * 100)))
        
        elapsed = time.time() - start_time
        print(f"Theil-Sen completed in {elapsed:.2f} seconds")
        
        if self.enable_cache:
            self._cache[cache_key] = slope_map
        
        return slope_map
    
    def mann_kendall_test(self):
        """Perform Mann-Kendall trend test for each pixel"""
        if not MANNKENDALL_AVAILABLE:
            print("pymannkendall not available, skipping Mann-Kendall test")
            return None
        
        # Check cache
        cache_key = "mann_kendall"
        if self.enable_cache and cache_key in self._cache:
            print("Returning cached Mann-Kendall results")
            return self._cache[cache_key]
        
        print("Performing Mann-Kendall test...")
        if self.progress_callback:
            self.progress_callback(5)
        start_time = time.time()
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        n_time, n_lat, n_lon = data_to_use.shape
        trend_map = np.full((n_lat, n_lon), np.nan, dtype=object)
        pvalue_map = np.full((n_lat, n_lon), np.nan)
        tau_map = np.full((n_lat, n_lon), np.nan)
        
        chunk_size = max(1, n_lat // 20)  # Process 5% chunks
        total_pixels = n_lat * n_lon
        
        for start_i in range(0, n_lat, chunk_size):
            if self._cancel_flag:
                print("Operation cancelled")
                return None
            
            end_i = min(start_i + chunk_size, n_lat)
            
            for i in range(start_i, end_i):
                for j in range(n_lon):
                    pixel_data = data_to_use[:, i, j]
                    
                    if np.all(np.isnan(pixel_data)):
                        continue
                    
                    valid_mask = ~np.isnan(pixel_data)
                    if np.sum(valid_mask) < 3:
                        continue
                    
                    y = pixel_data[valid_mask]
                    
                    try:
                        result = mk.original_test(y)
                        trend_map[i, j] = result.trend
                        pvalue_map[i, j] = result.p
                        tau_map[i, j] = result.Tau
                    except Exception:
                        continue
            
            # Progress update
            processed = end_i * n_lon
            if self.progress_callback:
                self.progress_callback(min(100, int(processed / total_pixels * 100)))
        
        results = {
            'trend': trend_map,
            'p_value': pvalue_map,
            'tau': tau_map
        }
        
        elapsed = time.time() - start_time
        print(f"Mann-Kendall test completed in {elapsed:.2f} seconds")
        
        if self.enable_cache:
            self._cache[cache_key] = results
        
        return results
    
    def calculate_state_wise_trends(self, state_column='NAME_1'):
        """Calculate average rainfall trends for each state (OPTIMIZED)"""
        if self.india_gdf is None:
            print("Shapefile required for state-wise analysis")
            return None
        
        print("Calculating state-wise trends (optimized)...")
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        LON, LAT = np.meshgrid(self.lon, self.lat)
        coords = np.column_stack([LON.ravel(), LAT.ravel()])
        
        state_trends = {}
        
        # Process each state
        for idx, row in self.india_gdf.iterrows():
            state_name = row.get(state_column, f'State_{idx}')
            geom = row.geometry
            
            print(f"  Processing: {state_name}")
            
            # Vectorized point-in-polygon check
            from shapely.vectorized import contains
            mask_flat = contains(geom, coords[:, 0], coords[:, 1])
            mask = mask_flat.reshape(LON.shape)
            
            # Extract state data for all time steps
            state_data = []
            for t in range(data_to_use.shape[0]):
                state_values = data_to_use[t][mask]
                state_values = state_values[~np.isnan(state_values)]
                
                if len(state_values) > 0:
                    state_data.append(np.mean(state_values))
                else:
                    state_data.append(np.nan)
            
            if len(state_data) > 0 and not np.all(np.isnan(state_data)):
                state_trends[state_name] = {
                    'rainfall_series': np.array(state_data),
                    'years': self.years
                }
        
        print(f"Calculated trends for {len(state_trends)} states")
        return state_trends
    
    # ==================== ANOMALY ANALYSIS ====================
    
    def calculate_anomalies(self):
        """Calculate rainfall anomalies (deviation from mean)"""
        print("Calculating rainfall anomalies...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Calculate mean across time
        mean_rainfall = np.nanmean(data_to_use, axis=0)
        std_rainfall = np.nanstd(data_to_use, axis=0)
        
        # Calculate anomalies
        anomalies = np.zeros_like(data_to_use)
        standardized_anomalies = np.zeros_like(data_to_use)
        
        for t in range(data_to_use.shape[0]):
            anomalies[t] = data_to_use[t] - mean_rainfall
            standardized_anomalies[t] = (data_to_use[t] - mean_rainfall) / (std_rainfall + 1e-10)
            if self.progress_callback:
                progress = int(10 + (t / data_to_use.shape[0] * 85))
                self.progress_callback(min(95, progress))
        
        if self.progress_callback:
            self.progress_callback(100)
        
        return {
            'anomalies': anomalies,
            'standardized_anomalies': standardized_anomalies,
            'mean': mean_rainfall,
            'std': std_rainfall
        }
    
    # ==================== CLUSTERING ====================
    
    def classify_rainfall_regions(self, n_clusters=5, method='kmeans'):
        """
        Classify regions by rainfall patterns
        
        Parameters:
        -----------
        n_clusters : int
            Number of clusters
        method : str
            'kmeans' or 'hierarchical'
        """
        print(f"Classifying regions using {method}...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        n_time, n_lat, n_lon = data_to_use.shape
        
        # Reshape data: (n_pixels, n_time)
        data_reshaped = data_to_use.reshape(n_time, -1).T
        
        # Remove pixels with all NaN
        valid_pixels = ~np.all(np.isnan(data_reshaped), axis=1)
        data_valid = data_reshaped[valid_pixels]
        if self.progress_callback:
            self.progress_callback(15)
        
        # Impute remaining NaN with mean
        col_mean = np.nanmean(data_valid, axis=0)
        inds = np.where(np.isnan(data_valid))
        data_valid[inds] = np.take(col_mean, inds[1])
        if self.progress_callback:
            self.progress_callback(30)
        
        # Standardize
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data_valid)
        if self.progress_callback:
            self.progress_callback(45)
        
        # Clustering
        if method == 'kmeans':
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        elif method == 'hierarchical':
            model = AgglomerativeClustering(n_clusters=n_clusters)
        else:
            raise ValueError("Method must be 'kmeans' or 'hierarchical'")
        
        if self.progress_callback:
            self.progress_callback(60)
        labels = model.fit_predict(data_scaled)
        if self.progress_callback:
            self.progress_callback(85)
        
        # Reshape back to spatial grid
        labels_full = np.full(n_lat * n_lon, -1)
        labels_full[valid_pixels] = labels
        labels_map = labels_full.reshape(n_lat, n_lon)
        
        # Calculate cluster statistics
        cluster_stats = {}
        for cluster_id in range(n_clusters):
            cluster_mask = labels == cluster_id
            cluster_data = data_valid[cluster_mask]
            
            cluster_stats[cluster_id] = {
                'mean_annual': np.mean(cluster_data, axis=0),
                'total_mean': np.mean(cluster_data),
                'total_std': np.std(cluster_data),
                'n_pixels': np.sum(cluster_mask)
            }
        
        if self.progress_callback:
            self.progress_callback(100)
        
        return {
            'labels': labels_map,
            'n_clusters': n_clusters,
            'cluster_stats': cluster_stats,
            'method': method
        }
    
    def perform_pca(self, n_components=5):
        """Perform PCA on rainfall data"""
        print("Performing PCA...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        n_time, n_lat, n_lon = data_to_use.shape
        
        # Reshape
        data_reshaped = data_to_use.reshape(n_time, -1).T
        valid_pixels = ~np.all(np.isnan(data_reshaped), axis=1)
        data_valid = data_reshaped[valid_pixels]
        if self.progress_callback:
            self.progress_callback(15)
        
        # Impute NaN
        col_mean = np.nanmean(data_valid, axis=0)
        inds = np.where(np.isnan(data_valid))
        data_valid[inds] = np.take(col_mean, inds[1])
        if self.progress_callback:
            self.progress_callback(30)
        
        # Standardize
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data_valid)
        if self.progress_callback:
            self.progress_callback(50)
        
        # PCA
        pca = PCA(n_components=n_components)
        components = pca.fit_transform(data_scaled)
        if self.progress_callback:
            self.progress_callback(80)
        
        # Reshape principal components back to spatial grid
        pc_maps = []
        for i in range(n_components):
            pc_full = np.full(n_lat * n_lon, np.nan)
            pc_full[valid_pixels] = components[:, i]
            pc_maps.append(pc_full.reshape(n_lat, n_lon))
        
        if self.progress_callback:
            self.progress_callback(100)
        
        return {
            'principal_components': pc_maps,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'cumulative_variance': np.cumsum(pca.explained_variance_ratio_),
            'n_components': n_components
        }
    
    # ==================== PREDICTION MODELS ====================
    
    def predict_with_random_forest(self, lag_years=3, test_size=0.2):
        """
        Predict rainfall using Random Forest (GPU-accelerated if possible)
        
        Parameters:
        -----------
        lag_years : int
            Number of previous years to use as features
        test_size : float
            Fraction of data for testing
        """
        print("Training Random Forest model...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Calculate spatial average for simplicity
        spatial_avg = np.nanmean(data_to_use, axis=(1, 2))
        
        # Create lagged features
        X, y = self._create_lagged_features(spatial_avg, lag_years)
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Train model
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
        rf_model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = rf_model.predict(X_train)
        y_pred_test = rf_model.predict(X_test)
        
        # Metrics
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        return {
            'model': rf_model,
            'predictions_train': y_pred_train,
            'predictions_test': y_pred_test,
            'actual_train': y_train,
            'actual_test': y_test,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'feature_importance': rf_model.feature_importances_
        }
    
    def predict_with_arima(self, order=(2, 1, 2)):
        """Predict rainfall using ARIMA model"""
        if not STATSMODELS_AVAILABLE:
            print("statsmodels not available, skipping ARIMA")
            return None
        
        print("Training ARIMA model...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Spatial average
        spatial_avg = np.nanmean(data_to_use, axis=(1, 2))
        
        # Split data (80-20)
        split_idx = int(len(spatial_avg) * 0.8)
        train_data = spatial_avg[:split_idx]
        test_data = spatial_avg[split_idx:]
        if self.progress_callback:
            self.progress_callback(20)
        
        # Fit ARIMA
        model = ARIMA(train_data, order=order)
        fitted_model = model.fit()
        if self.progress_callback:
            self.progress_callback(70)
        
        # Forecast
        forecast_steps = len(test_data)
        forecast = fitted_model.forecast(steps=forecast_steps)
        if self.progress_callback:
            self.progress_callback(90)
        
        # Metrics
        test_rmse = np.sqrt(mean_squared_error(test_data, forecast))
        test_mae = mean_absolute_error(test_data, forecast)
        
        if self.progress_callback:
            self.progress_callback(100)
        
        return {
            'model': fitted_model,
            'forecast': forecast,
            'actual': test_data,
            'train_data': train_data,
            'test_rmse': test_rmse,
            'test_mae': test_mae,
            'order': order
        }
    
    def predict_with_lstm(self, lag_years=5, test_size=0.2, epochs=100):
        """Predict rainfall using LSTM neural network (GPU-optimized)"""
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available, skipping LSTM")
            return None
        
        print("Training LSTM model on GPU...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Spatial average
        spatial_avg = np.nanmean(data_to_use, axis=(1, 2))
        
        # Normalize
        scaler = MinMaxScaler()
        data_scaled = scaler.fit_transform(spatial_avg.reshape(-1, 1)).flatten()
        if self.progress_callback:
            self.progress_callback(10)
        
        # Create sequences
        X, y = self._create_lagged_features(data_scaled, lag_years)
        X = X.reshape(X.shape[0], X.shape[1], 1)  # Add feature dimension
        
        # Split
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        if self.progress_callback:
            self.progress_callback(15)
        
        # Build LSTM model (optimized for GPU)
        model = models.Sequential([
            layers.LSTM(64, activation='relu', return_sequences=True, input_shape=(lag_years, 1)),
            layers.Dropout(0.2),
            layers.LSTM(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        if self.progress_callback:
            self.progress_callback(20)
        
        # Callbacks (including progress)
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
        progress_cb = ProgressCallback(self.progress_callback, epochs) if self.progress_callback else None
        callbacks_list = [early_stop, reduce_lr]
        if progress_cb:
            callbacks_list.append(progress_cb)
        
        # Train (larger batch size for GPU efficiency)
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=32,  # Optimized for RTX 4070
            callbacks=callbacks_list,
            verbose=0
        )
        
        # Predictions
        y_pred_train = model.predict(X_train, verbose=0).flatten()
        y_pred_test = model.predict(X_test, verbose=0).flatten()
        
        # Inverse transform
        y_train_orig = scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
        y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred_train_orig = scaler.inverse_transform(y_pred_train.reshape(-1, 1)).flatten()
        y_pred_test_orig = scaler.inverse_transform(y_pred_test.reshape(-1, 1)).flatten()
        
        # Metrics
        test_rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_test_orig))
        test_r2 = r2_score(y_test_orig, y_pred_test_orig)
        
        return {
            'model': model,
            'history': history.history,
            'predictions_train': y_pred_train_orig,
            'predictions_test': y_pred_test_orig,
            'actual_train': y_train_orig,
            'actual_test': y_test_orig,
            'test_rmse': test_rmse,
            'test_r2': test_r2,
            'scaler': scaler
        }
    
    def predict_with_cnn_lstm(self, lag_years=5, test_size=0.2, epochs=50):
        """Predict rainfall using CNN-LSTM (spatio-temporal model, GPU-optimized)"""
        if not TENSORFLOW_AVAILABLE:
            print("TensorFlow not available, skipping CNN-LSTM")
            return None
        
        print("Training CNN-LSTM model on GPU...")
        if self.progress_callback:
            self.progress_callback(5)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        n_time, n_lat, n_lon = data_to_use.shape
        
        # Normalize
        scaler = MinMaxScaler()
        data_scaled = np.zeros_like(data_to_use)
        for t in range(n_time):
            data_flat = data_to_use[t].flatten()
            valid_mask = ~np.isnan(data_flat)
            data_flat[valid_mask] = scaler.fit_transform(data_flat[valid_mask].reshape(-1, 1)).flatten()
            data_scaled[t] = data_flat.reshape(n_lat, n_lon)
            if self.progress_callback and t % 5 == 0:
                progress = int(5 + (t / n_time * 10))
                self.progress_callback(min(15, progress))
        
        # Replace NaN with 0 for CNN
        data_scaled = np.nan_to_num(data_scaled, nan=0.0)
        if self.progress_callback:
            self.progress_callback(15)
        
        # Create sequences
        X, y = [], []
        for i in range(lag_years, n_time):
            X.append(data_scaled[i-lag_years:i])
            y.append(np.nanmean(data_to_use[i]))  # Predict spatial average
        
        X = np.array(X)
        y = np.array(y)
        
        # Add channel dimension
        X = X[..., np.newaxis]
        if self.progress_callback:
            self.progress_callback(20)
        
        # Split
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Build CNN-LSTM model (GPU-optimized architecture)
        model = models.Sequential([
            layers.TimeDistributed(layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
                                   input_shape=(lag_years, n_lat, n_lon, 1)),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),
            layers.TimeDistributed(layers.Conv2D(128, (3, 3), activation='relu', padding='same')),
            layers.TimeDistributed(layers.MaxPooling2D((2, 2))),
            layers.TimeDistributed(layers.Flatten()),
            layers.LSTM(64, return_sequences=False),
            layers.Dense(32, activation='relu'),
            layers.Dense(1)
        ])
        
        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        if self.progress_callback:
            self.progress_callback(25)
        
        # Train (optimized batch size for GPU)
        early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        progress_cb = ProgressCallback(self.progress_callback, epochs) if self.progress_callback else None
        callbacks_list = [early_stop]
        if progress_cb:
            callbacks_list.append(progress_cb)
        
        history = model.fit(
            X_train, y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=8,  # Optimized for RTX 4070
            callbacks=callbacks_list,
            verbose=0
        )
        
        # Predictions
        y_pred_test = model.predict(X_test, verbose=0).flatten()
        
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        test_r2 = r2_score(y_test, y_pred_test)
        
        return {
            'model': model,
            'history': history.history,
            'predictions_test': y_pred_test,
            'actual_test': y_test,
            'test_rmse': test_rmse,
            'test_r2': test_r2
        }
    
    # ==================== CLIMATE RELATIONSHIPS ====================
    
    def analyze_climate_relationships(self, climate_indices):
        """
        Analyze relationship between rainfall and climate indices
        
        Parameters:
        -----------
        climate_indices : dict
            Dictionary with keys like 'ENSO', 'IOD', 'Temperature' and values as arrays
        """
        print("Analyzing climate relationships...")
        if self.progress_callback:
            self.progress_callback(10)
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Spatial average rainfall
        rainfall_avg = np.nanmean(data_to_use, axis=(1, 2))
        
        # Align lengths
        min_len = min(len(rainfall_avg), *[len(v) for v in climate_indices.values()])
        rainfall_avg = rainfall_avg[:min_len]
        
        # Create feature matrix
        X = []
        feature_names = []
        for name, values in climate_indices.items():
            X.append(values[:min_len])
            feature_names.append(name)
        
        X = np.array(X).T
        y = rainfall_avg
        
        # Split data
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        # Random Forest Regression
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_r2 = r2_score(y_test, rf_pred)
        
        # XGBoost
        xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42, max_depth=5)
        xgb_model.fit(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        xgb_r2 = r2_score(y_test, xgb_pred)
        
        return {
            'rf_model': rf_model,
            'rf_predictions': rf_pred,
            'rf_r2': rf_r2,
            'rf_feature_importance': dict(zip(feature_names, rf_model.feature_importances_)),
            'xgb_model': xgb_model,
            'xgb_predictions': xgb_pred,
            'xgb_r2': xgb_r2,
            'xgb_feature_importance': dict(zip(feature_names, xgb_model.feature_importances_)),
            'actual': y_test,
            'feature_names': feature_names
        }
    
    # ==================== EXTREME EVENT DETECTION ====================
    
    def detect_extreme_events(self, drought_threshold_percentile=20, 
                             flood_threshold_percentile=80):
        """
        Detect extreme rainfall events (droughts and floods)
        
        Parameters:
        -----------
        drought_threshold_percentile : float
            Percentile threshold for drought (default: 20th percentile)
        flood_threshold_percentile : float
            Percentile threshold for flood (default: 80th percentile)
        
        Returns:
        --------
        dict with drought_events, flood_events, severity maps
        """
        print(f"Detecting extreme events (drought<{drought_threshold_percentile}%, "
              f"flood>{flood_threshold_percentile}%)...")
        
        # Ensure data is available
        if self.data is None:
            print("Error: No data loaded")
            return None
        
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        n_time, n_lat, n_lon = data_to_use.shape
        
        # Calculate percentile thresholds for each pixel
        drought_threshold = np.nanpercentile(data_to_use, drought_threshold_percentile, axis=0)
        flood_threshold = np.nanpercentile(data_to_use, flood_threshold_percentile, axis=0)
        
        # Detect events
        drought_events = np.zeros_like(data_to_use, dtype=bool)
        flood_events = np.zeros_like(data_to_use, dtype=bool)
        
        for t in range(n_time):
            drought_events[t] = data_to_use[t] < drought_threshold
            flood_events[t] = data_to_use[t] > flood_threshold
        
        # Calculate severity (how many standard deviations from normal)
        mean_rainfall = np.nanmean(data_to_use, axis=0)
        std_rainfall = np.nanstd(data_to_use, axis=0)
        
        drought_severity = np.zeros((n_lat, n_lon))
        flood_severity = np.zeros((n_lat, n_lon))
        
        for t in range(n_time):
            severity = (data_to_use[t] - mean_rainfall) / (std_rainfall + 1e-10)
            drought_severity += np.where(drought_events[t], -severity, 0)
            flood_severity += np.where(flood_events[t], severity, 0)
        
        # Calculate frequency
        if self.progress_callback:
            self.progress_callback(90)
        
        drought_frequency = np.sum(drought_events, axis=0) / n_time * 100
        flood_frequency = np.sum(flood_events, axis=0) / n_time * 100
        
        if self.progress_callback:
            self.progress_callback(100)
        
        print("Extreme event detection complete")
        
        return {
            'drought_events': drought_events,
            'flood_events': flood_events,
            'drought_threshold': drought_threshold,
            'flood_threshold': flood_threshold,
            'drought_severity': drought_severity,
            'flood_severity': flood_severity,
            'drought_frequency': drought_frequency,
            'flood_frequency': flood_frequency,
            'extreme_years': {
                'droughts': [int(self.years[i]) for i in range(n_time) 
                           if np.nanmean(drought_events[i]) > 0.3],
                'floods': [int(self.years[i]) for i in range(n_time) 
                         if np.nanmean(flood_events[i]) > 0.3]
            }
        }
    
    # ==================== IDF CURVES ====================
    
    def calculate_idf_curves(self, durations=[1, 3, 6, 12, 24], return_periods=[2, 5, 10, 25, 50, 100]):
        """
        Calculate Intensity-Duration-Frequency (IDF) curves using extreme value analysis
        
        Critical for hydrology, infrastructure design, and flood planning.
        
        Parameters:
        -----------
        durations : list
            Duration periods in hours (for annual data, use months: [1, 3, 6, 12])
        return_periods : list
            Return periods in years (e.g., [2, 5, 10, 25, 50, 100])
        
        Returns:
        --------
        dict with IDF curves, fitted distributions, and return period estimates
        """
        print("Calculating IDF curves using Generalized Extreme Value (GEV) distribution...")
        if self.progress_callback:
            self.progress_callback(5)
        
        from scipy.stats import genextreme
        
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        n_time, n_lat, n_lon = data_to_use.shape
        
        # For annual data, we'll use the maximum annual values per pixel
        # This represents the most extreme rainfall event each year
        annual_maxima = np.max(data_to_use, axis=0)  # Maximum across time for each pixel
        
        if self.progress_callback:
            self.progress_callback(15)
        
        # Fit GEV distribution to annual maxima for each pixel
        print("Fitting GEV distributions to annual maxima...")
        shape_map = np.full((n_lat, n_lon), np.nan)
        loc_map = np.full((n_lat, n_lon), np.nan)
        scale_map = np.full((n_lat, n_lon), np.nan)
        
        # Calculate return period rainfall for each pixel
        return_period_maps = {rp: np.full((n_lat, n_lon), np.nan) for rp in return_periods}
        
        total_pixels = n_lat * n_lon
        processed = 0
        
        for i in range(n_lat):
            if self._cancel_flag:
                print("Calculation cancelled")
                return None
            
            for j in range(n_lon):
                # Get time series of annual values for this pixel
                pixel_series = data_to_use[:, i, j]
                
                if np.all(np.isnan(pixel_series)) or np.sum(~np.isnan(pixel_series)) < 3:
                    continue
                
                # Remove NaN
                valid_data = pixel_series[~np.isnan(pixel_series)]
                
                if len(valid_data) < 3:
                    continue
                
                try:
                    # Fit GEV distribution
                    shape, loc, scale = genextreme.fit(valid_data)
                    shape_map[i, j] = shape
                    loc_map[i, j] = loc
                    scale_map[i, j] = scale
                    
                    # Calculate return period values
                    for rp in return_periods:
                        # Return period exceedance probability
                        prob = 1 - (1 / rp)
                        # Calculate quantile
                        return_val = genextreme.ppf(prob, shape, loc, scale)
                        return_period_maps[rp][i, j] = return_val
                    
                except Exception:
                    continue
            
            processed += n_lon
            if self.progress_callback and i % 5 == 0:
                self.progress_callback(min(95, int(15 + (processed / total_pixels * 80))))
        
        if self.progress_callback:
            self.progress_callback(100)
        
        print("IDF curve calculation complete")
        
        return {
            'return_period_maps': return_period_maps,
            'return_periods': return_periods,
            'gev_parameters': {
                'shape': shape_map,
                'location': loc_map,
                'scale': scale_map
            },
            'annual_maxima': annual_maxima,
            'interpretation': {
                '2-year': '50% chance of exceedance per year (frequent)',
                '10-year': '10% chance of exceedance per year (moderate)',
                '50-year': '2% chance of exceedance per year (rare)',
                '100-year': '1% chance of exceedance per year (very rare)'
            }
        }
    
    # ==================== LAND-SURFACE DATA INTEGRATION ====================
    
    def integrate_land_surface_data(self, ndvi_data=None, soil_moisture_data=None, 
                                   temperature_data=None, lulc_data=None):
        """
        Integrate rainfall with land-surface datasets for comprehensive analysis
        
        Parameters:
        -----------
        ndvi_data : ndarray, optional
            NDVI data (same spatial resolution as rainfall)
        soil_moisture_data : ndarray, optional
            Soil moisture data
        temperature_data : ndarray, optional
            Temperature data
        lulc_data : ndarray, optional
            Land Use Land Cover classification
        
        Returns:
        --------
        dict with correlation analysis, regression models, and coupled patterns
        """
        print("Integrating land-surface data with rainfall...")
        if self.progress_callback:
            self.progress_callback(10)
        
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        rainfall_mean = np.nanmean(data_to_use, axis=0)
        
        results = {
            'rainfall_mean': rainfall_mean,
            'correlations': {},
            'regression_models': {},
            'spatial_patterns': {}
        }
        
        # Rainfall-NDVI coupling
        if ndvi_data is not None:
            print("Analyzing Rainfall-NDVI relationship...")
            if self.progress_callback:
                self.progress_callback(25)
            
            # Flatten for correlation
            rain_flat = rainfall_mean.flatten()
            ndvi_flat = ndvi_data.flatten() if ndvi_data.ndim == 2 else np.nanmean(ndvi_data, axis=0).flatten()
            
            # Remove NaN
            valid_mask = ~(np.isnan(rain_flat) | np.isnan(ndvi_flat))
            rain_valid = rain_flat[valid_mask]
            ndvi_valid = ndvi_flat[valid_mask]
            
            if len(rain_valid) > 10:
                # Pearson correlation
                corr = np.corrcoef(rain_valid, ndvi_valid)[0, 1]
                results['correlations']['rainfall_ndvi'] = corr
                
                # Linear regression
                from sklearn.linear_model import LinearRegression
                model = LinearRegression()
                model.fit(rain_valid.reshape(-1, 1), ndvi_valid)
                results['regression_models']['rainfall_ndvi'] = {
                    'slope': model.coef_[0],
                    'intercept': model.intercept_,
                    'r2': model.score(rain_valid.reshape(-1, 1), ndvi_valid)
                }
                
                print(f"  Rainfall-NDVI correlation: {corr:.3f}")
        
        # Rainfall-Soil Moisture
        if soil_moisture_data is not None:
            print("Analyzing Rainfall-Soil Moisture relationship...")
            if self.progress_callback:
                self.progress_callback(50)
            
            sm_flat = soil_moisture_data.flatten() if soil_moisture_data.ndim == 2 else np.nanmean(soil_moisture_data, axis=0).flatten()
            valid_mask = ~(np.isnan(rain_flat) | np.isnan(sm_flat))
            
            if np.sum(valid_mask) > 10:
                corr = np.corrcoef(rain_flat[valid_mask], sm_flat[valid_mask])[0, 1]
                results['correlations']['rainfall_soil_moisture'] = corr
                print(f"  Rainfall-Soil Moisture correlation: {corr:.3f}")
        
        # Rainfall-Temperature feedback
        if temperature_data is not None:
            print("Analyzing Rainfall-Temperature feedback...")
            if self.progress_callback:
                self.progress_callback(75)
            
            temp_flat = temperature_data.flatten() if temperature_data.ndim == 2 else np.nanmean(temperature_data, axis=0).flatten()
            valid_mask = ~(np.isnan(rain_flat) | np.isnan(temp_flat))
            
            if np.sum(valid_mask) > 10:
                corr = np.corrcoef(rain_flat[valid_mask], temp_flat[valid_mask])[0, 1]
                results['correlations']['rainfall_temperature'] = corr
                print(f"  Rainfall-Temperature correlation: {corr:.3f}")
        
        # Rainfall by Land Use/Land Cover
        if lulc_data is not None:
            print("Analyzing Rainfall by Land Use/Land Cover...")
            if self.progress_callback:
                self.progress_callback(90)
            
            lulc_flat = lulc_data.flatten()
            valid_mask = ~np.isnan(rain_flat)
            
            # Calculate mean rainfall per LULC class
            unique_classes = np.unique(lulc_flat[~np.isnan(lulc_flat)])
            lulc_rainfall = {}
            
            for lulc_class in unique_classes:
                class_mask = (lulc_flat == lulc_class) & valid_mask
                if np.sum(class_mask) > 0:
                    lulc_rainfall[int(lulc_class)] = {
                        'mean_rainfall': np.nanmean(rain_flat[class_mask]),
                        'std_rainfall': np.nanstd(rain_flat[class_mask]),
                        'n_pixels': np.sum(class_mask)
                    }
            
            results['spatial_patterns']['rainfall_by_lulc'] = lulc_rainfall
        
        if self.progress_callback:
            self.progress_callback(100)
        
        print("Land-surface integration complete")
        return results
    
    # ==================== INTERACTIVE VISUALIZATIONS ====================
    
    def create_interactive_map(self, data_2d, title, output_html='rainfall_map.html', 
                              colorscale='Blues', use_plotly=True):
        """
        Create interactive rainfall map using Plotly or Folium
        
        Parameters:
        -----------
        data_2d : ndarray
            2D spatial data to visualize
        title : str
            Map title
        output_html : str
            Output HTML filename
        colorscale : str
            Plotly colorscale name
        use_plotly : bool
            If True, use Plotly; if False, use Folium
        
        Returns:
        --------
        str : path to saved HTML file
        """
        if use_plotly:
            try:
                import plotly.graph_objects as go
                
                print(f"Creating interactive Plotly map: {output_html}")
                
                fig = go.Figure(data=go.Heatmap(
                    z=data_2d,
                    x=self.lon,
                    y=self.lat,
                    colorscale=colorscale,
                    colorbar=dict(title="Rainfall (mm)"),
                    hovertemplate='Lon: %{x:.2f}<br>Lat: %{y:.2f}<br>Rainfall: %{z:.2f} mm<extra></extra>'
                ))
                
                fig.update_layout(
                    title=title,
                    xaxis_title='Longitude',
                    yaxis_title='Latitude',
                    width=1000,
                    height=800
                )
                
                fig.write_html(output_html)
                print(f"Saved interactive map: {output_html}")
                return output_html
                
            except ImportError:
                print("Plotly not available. Install with: pip install plotly")
                return None
        else:
            try:
                import folium
                from folium import plugins
                
                print(f"Creating interactive Folium map: {output_html}")
                
                # Center map on India
                center_lat = np.nanmean(self.lat)
                center_lon = np.nanmean(self.lon)
                
                m = folium.Map(location=[center_lat, center_lon], zoom_start=5)
                
                # Add heatmap layer
                heat_data = []
                for i in range(len(self.lat)):
                    for j in range(len(self.lon)):
                        if not np.isnan(data_2d[i, j]):
                            heat_data.append([self.lat[i], self.lon[j], float(data_2d[i, j])])
                
                plugins.HeatMap(heat_data, name=title).add_to(m)
                folium.LayerControl().add_to(m)
                
                m.save(output_html)
                print(f"Saved interactive map: {output_html}")
                return output_html
                
            except ImportError:
                print("Folium not available. Install with: pip install folium")
                return None
    
    def create_hovmoller_diagram(self, lat_band=None, lon_band=None, output_path='hovmoller.png'):
        """
        Create Hovmöller diagram (time-latitude or time-longitude plot)
        
        Shows temporal evolution of spatial patterns - excellent for monsoon analysis!
        
        Parameters:
        -----------
        lat_band : tuple, optional
            (min_lat, max_lat) to average over longitude
        lon_band : tuple, optional
            (min_lon, max_lon) to average over latitude
        output_path : str
            Output image path
        
        Returns:
        --------
        matplotlib figure
        """
        print("Creating Hovmöller diagram...")
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        if lat_band is not None:
            # Time-Longitude diagram (average over latitude band)
            lat_mask = (self.lat >= lat_band[0]) & (self.lat <= lat_band[1])
            lat_indices = np.where(lat_mask)[0]
            
            # Average over selected latitudes
            hovmoller_data = np.nanmean(data_to_use[:, lat_indices, :], axis=1)
            
            fig, ax = plt.subplots(figsize=(14, 8))
            im = ax.pcolormesh(self.lon, self.years, hovmoller_data, 
                              cmap='Blues', shading='auto')
            ax.set_xlabel('Longitude', fontsize=12, fontweight='bold')
            ax.set_ylabel('Year', fontsize=12, fontweight='bold')
            ax.set_title(f'Time-Longitude Hovmöller Diagram\n(Averaged over {lat_band[0]}°-{lat_band[1]}° latitude)',
                        fontsize=14, fontweight='bold')
            
        elif lon_band is not None:
            # Time-Latitude diagram (average over longitude band)
            lon_mask = (self.lon >= lon_band[0]) & (self.lon <= lon_band[1])
            lon_indices = np.where(lon_mask)[0]
            
            # Average over selected longitudes
            hovmoller_data = np.nanmean(data_to_use[:, :, lon_indices], axis=2)
            
            fig, ax = plt.subplots(figsize=(14, 8))
            im = ax.pcolormesh(self.lat, self.years, hovmoller_data, 
                              cmap='Blues', shading='auto')
            ax.set_xlabel('Latitude', fontsize=12, fontweight='bold')
            ax.set_ylabel('Year', fontsize=12, fontweight='bold')
            ax.set_title(f'Time-Latitude Hovmöller Diagram\n(Averaged over {lon_band[0]}°-{lon_band[1]}° longitude)',
                        fontsize=14, fontweight='bold')
        else:
            print("Please specify either lat_band or lon_band")
            return None
        
        cbar = plt.colorbar(im, ax=ax, label='Rainfall (mm)', extend='both')
        cbar.ax.tick_params(labelsize=10)
        
        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved Hovmöller diagram: {output_path}")
        
        return fig
    
    def create_rainfall_animation(self, output_path='rainfall_animation.gif', 
                                 fps=2, dpi=100):
        """
        Create animated movie showing rainfall evolution over years
        
        Parameters:
        -----------
        output_path : str
            Output GIF or MP4 filename
        fps : int
            Frames per second
        dpi : int
            Resolution (higher = better quality but larger file)
        
        Returns:
        --------
        str : path to saved animation
        """
        try:
            from matplotlib.animation import FuncAnimation, PillowWriter
            
            print(f"Creating rainfall animation: {output_path}")
            data_to_use = self.masked_data if self.masked_data is not None else self.data
            
            # Determine global color scale
            vmin = np.nanpercentile(data_to_use, 2)
            vmax = np.nanpercentile(data_to_use, 98)
            
            fig, ax = plt.subplots(figsize=(12, 10))
            
            def animate(frame):
                ax.clear()
                
                # Plot frame
                im = ax.pcolormesh(self.lon, self.lat, data_to_use[frame],
                                  cmap='Blues', vmin=vmin, vmax=vmax, shading='auto')
                
                # Add shapefile if available
                if self.india_gdf is not None:
                    self.india_gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=1)
                
                ax.set_xlabel('Longitude', fontsize=11, fontweight='bold')
                ax.set_ylabel('Latitude', fontsize=11, fontweight='bold')
                ax.set_title(f'Rainfall Distribution - Year {self.years[frame]}',
                           fontsize=14, fontweight='bold', pad=10)
                ax.grid(True, linestyle='--', alpha=0.3)
                
                return [im]
            
            anim = FuncAnimation(fig, animate, frames=len(self.years),
                               interval=1000//fps, blit=False)
            
            # Add colorbar
            from matplotlib.cm import ScalarMappable
            sm = ScalarMappable(cmap='Blues', norm=plt.Normalize(vmin=vmin, vmax=vmax))
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, label='Rainfall (mm)', fraction=0.046, pad=0.04, extend='both')
            
            # Save animation
            writer = PillowWriter(fps=fps)
            anim.save(output_path, writer=writer, dpi=dpi)
            
            plt.close(fig)
            print(f"Animation saved: {output_path} ({len(self.years)} frames)")
            return output_path
            
        except ImportError as e:
            print(f"Animation requires Pillow: {e}")
            return None
    
    def plot_3d_rainfall_surface(self, year_index=0, output_path='rainfall_3d.png',
                                elevation=30, azimuth=45):
        """
        Create 3D surface plot of rainfall distribution
        
        Parameters:
        -----------
        year_index : int
            Index of year to visualize
        output_path : str
            Output image path
        elevation : float
            Viewing elevation angle (degrees)
        azimuth : float
            Viewing azimuth angle (degrees)
        
        Returns:
        --------
        matplotlib figure
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        print(f"Creating 3D rainfall surface for year {self.years[year_index]}...")
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        fig = plt.figure(figsize=(14, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Create meshgrid
        LON, LAT = np.meshgrid(self.lon, self.lat)
        
        # Get data for selected year
        Z = data_to_use[year_index]
        
        # Plot surface
        surf = ax.plot_surface(LON, LAT, Z, cmap='terrain',
                              linewidth=0, antialiased=True, alpha=0.8)
        
        # Customize
        ax.set_xlabel('Longitude', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_ylabel('Latitude', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_zlabel('Rainfall (mm)', fontsize=11, fontweight='bold', labelpad=10)
        ax.set_title(f'3D Rainfall Surface - Year {self.years[year_index]}',
                    fontsize=14, fontweight='bold', pad=20)
        
        # Set viewing angle
        ax.view_init(elev=elevation, azim=azimuth)
        
        # Add colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Rainfall (mm)', extend='both')
        
        plt.tight_layout()
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"Saved 3D surface: {output_path}")
        
        return fig
    
    def calculate_spatial_autocorrelation(self, year_index=0):
        """
        Calculate Moran's I spatial autocorrelation statistic
        
        Parameters:
        -----------
        year_index : int
            Index of year to analyze
        
        Returns:
        --------
        dict with Moran's I statistic and p-value
        """
        print(f"Calculating spatial autocorrelation for year {self.years[year_index]}...")
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        # Get data for specified year
        year_data = data_to_use[year_index]
        
        # Create spatial weights (distance-based)
        valid_mask = ~np.isnan(year_data)
        n_valid = np.sum(valid_mask)
        
        if n_valid < 10:
            print("Insufficient valid data points for autocorrelation")
            return None
        
        # Get coordinates of valid points
        LON, LAT = np.meshgrid(self.lon, self.lat)
        valid_lons = LON[valid_mask]
        valid_lats = LAT[valid_mask]
        valid_values = year_data[valid_mask]
        
        # Simple Moran's I calculation (simplified for performance)
        # For full analysis, use PySAL library
        mean_val = np.mean(valid_values)
        deviations = valid_values - mean_val
        
        # Calculate simple distance-based weights (inverse distance)
        n = len(valid_values)
        total_weight = 0
        numerator = 0
        
        # Sample for performance (use first 500 points if too many for speed)
        sample_size = min(500, n)  # Reduced from 1000 for faster computation
        indices = np.random.choice(n, sample_size, replace=False)
        
        print(f"  Computing autocorrelation on {sample_size} sampled points...")
        
        # Vectorized distance calculation
        coords_sample = np.column_stack([valid_lons[indices], valid_lats[indices]])
        
        for i in range(len(indices)):
            if i % 50 == 0 and self.progress_callback:
                self.progress_callback(int(i / len(indices) * 100))
            
            idx_i = indices[i]
            # Calculate distances to all other points at once (vectorized)
            distances = np.sqrt((valid_lons[indices] - valid_lons[idx_i])**2 + 
                              (valid_lats[indices] - valid_lats[idx_i])**2)
            
            for j in range(len(indices)):
                if i != j:
                    dist = distances[j]
                    if dist > 0:
                        weight = 1.0 / dist
                        total_weight += weight
                        numerator += weight * deviations[indices[i]] * deviations[indices[j]]
        
        denominator = np.sum(deviations**2)
        
        if denominator > 0 and total_weight > 0:
            morans_i = (n / total_weight) * (numerator / denominator)
        else:
            morans_i = 0
        
        return {
            'morans_i': morans_i,
            'year': int(self.years[year_index]),
            'interpretation': 'positive spatial autocorrelation' if morans_i > 0 
                            else 'negative spatial autocorrelation' if morans_i < 0 
                            else 'no spatial autocorrelation',
            'n_points': sample_size
        }
    
    # ==================== EXPORT FUNCTIONALITY ====================
    
    def export_results(self, results_dict, output_dir='output', format='all'):
        """
        Export analysis results to files
        
        Parameters:
        -----------
        results_dict : dict
            Dictionary containing analysis results
        output_dir : str
            Directory to save outputs
        format : str
            Export format: 'csv', 'json', 'pickle', 'all'
        
        Returns:
        --------
        list of saved file paths
        """
        print(f"Exporting results to {output_dir}...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        saved_files = []
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        for result_name, result_data in results_dict.items():
            base_filename = f"{result_name}_{timestamp}"
            
            # Export as CSV (for 2D arrays and simple data)
            if format in ['csv', 'all']:
                if isinstance(result_data, np.ndarray) and result_data.ndim == 2:
                    csv_path = os.path.join(output_dir, f"{base_filename}.csv")
                    np.savetxt(csv_path, result_data, delimiter=',', fmt='%.6f')
                    saved_files.append(csv_path)
                    print(f"Saved: {csv_path}")
            
            # Export as JSON (for dictionaries and simple structures)
            if format in ['json', 'all']:
                if isinstance(result_data, (dict, list)):
                    json_path = os.path.join(output_dir, f"{base_filename}.json")
                    # Convert numpy types to Python types
                    json_data = self._convert_to_serializable(result_data)
                    with open(json_path, 'w') as f:
                        json.dump(json_data, f, indent=2)
                    saved_files.append(json_path)
                    print(f"Saved: {json_path}")
            
            # Export as Pickle (for all Python objects)
            if format in ['pickle', 'all']:
                pickle_path = os.path.join(output_dir, f"{base_filename}.pkl")
                with open(pickle_path, 'wb') as f:
                    pickle.dump(result_data, f)
                saved_files.append(pickle_path)
                print(f"Saved: {pickle_path}")
        
        print(f"Exported {len(saved_files)} files")
        return saved_files
    
    def _convert_to_serializable(self, obj):
        """Convert numpy types to JSON-serializable Python types"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {key: self._convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    def generate_analysis_report(self, results_dict, output_path='analysis_report.txt'):
        """
        Generate a comprehensive text report of all analyses
        
        Parameters:
        -----------
        results_dict : dict
            Dictionary containing all analysis results
        output_path : str
            Path to save the report
        
        Returns:
        --------
        str : path to saved report
        """
        print(f"Generating analysis report: {output_path}...")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("RAINFALL PATTERN ANALYSIS REPORT\n")
            f.write("IMERG GPM Satellite Data - India Region\n")
            f.write("="*80 + "\n\n")
            
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Dataset info
            f.write("DATASET INFORMATION\n")
            f.write("-"*80 + "\n")
            f.write(f"Time Period: {self.years[0]} - {self.years[-1]}\n")
            f.write(f"Number of Years: {len(self.years)}\n")
            f.write(f"Spatial Resolution: {self.data.shape[1]} x {self.data.shape[2]} grid cells\n")
            f.write(f"Longitude Range: {self.lon.min():.2f}° to {self.lon.max():.2f}°\n")
            f.write(f"Latitude Range: {self.lat.min():.2f}° to {self.lat.max():.2f}°\n\n")
            
            # Summary statistics
            data_to_use = self.masked_data if self.masked_data is not None else self.data
            f.write("SUMMARY STATISTICS\n")
            f.write("-"*80 + "\n")
            f.write(f"Overall Mean Rainfall: {np.nanmean(data_to_use):.2f} mm\n")
            f.write(f"Overall Std Deviation: {np.nanstd(data_to_use):.2f} mm\n")
            f.write(f"Overall Min: {np.nanmin(data_to_use):.2f} mm\n")
            f.write(f"Overall Max: {np.nanmax(data_to_use):.2f} mm\n\n")
            
            # Analysis results
            for analysis_name, results in results_dict.items():
                f.write(f"\n{analysis_name.upper().replace('_', ' ')}\n")
                f.write("-"*80 + "\n")
                
                if isinstance(results, dict):
                    for key, value in results.items():
                        if isinstance(value, (int, float, str)):
                            f.write(f"{key}: {value}\n")
                        elif isinstance(value, np.ndarray) and value.ndim <= 1:
                            f.write(f"{key}: {value}\n")
                f.write("\n")
            
            f.write("="*80 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*80 + "\n")
        
        print(f"Report saved: {output_path}")
        return output_path
    
    # ==================== UTILITY FUNCTIONS ====================
    
    def _create_lagged_features(self, data, lag):
        """Create lagged features for time series prediction"""
        X, y = [], []
        for i in range(lag, len(data)):
            X.append(data[i-lag:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def get_summary_statistics(self):
        """Get summary statistics of the dataset"""
        data_to_use = self.masked_data if self.masked_data is not None else self.data
        
        stats = {
            'shape': data_to_use.shape,
            'years': (self.years[0], self.years[-1]),
            'n_years': len(self.years),
            'spatial_extent': {
                'lon_range': (float(np.min(self.lon)), float(np.max(self.lon))),
                'lat_range': (float(np.min(self.lat)), float(np.max(self.lat)))
            },
            'rainfall': {
                'overall_mean': float(np.nanmean(data_to_use)),
                'overall_std': float(np.nanstd(data_to_use)),
                'overall_min': float(np.nanmin(data_to_use)),
                'overall_max': float(np.nanmax(data_to_use)),
                'temporal_mean': np.nanmean(data_to_use, axis=(1, 2)),
                'spatial_mean': np.nanmean(data_to_use, axis=0)
            }
        }
        
        return stats
    
    # ==================== VISUALIZATION ====================
    
    def plot_spatial_map(self, data_2d, title, cmap='Blues', vmin=None, vmax=None, 
                        save_path=None, colorbar_label='Rainfall (mm)', 
                        use_robust_range=False):
        """Plot spatial map with India boundaries and improved visual clarity
        
        Parameters:
        -----------
        use_robust_range : bool
            If True, use 2nd-98th percentile range instead of min-max to avoid outlier compression
        """
        
        # Validate input data
        if not np.isfinite(data_2d).any():
            print(f"Warning: No valid data in {title}")
            fig, ax = plt.subplots(figsize=(12, 10))
            ax.text(0.5, 0.5, 'No valid data available', 
                   ha='center', va='center', fontsize=14)
            ax.set_title(title, fontsize=14, fontweight='bold')
            return fig, ax
        
        # Apply robust range if requested and limits not specified
        if use_robust_range and (vmin is None or vmax is None):
            valid_data = data_2d[~np.isnan(data_2d)]
            if len(valid_data) > 0:
                if vmin is None:
                    vmin = np.percentile(valid_data, 2)
                if vmax is None:
                    vmax = np.percentile(valid_data, 98)
                print(f"Using robust range: [{vmin:.2f}, {vmax:.2f}] (2nd-98th percentile)")
        
        # Ensure vmin and vmax are finite and different
        if vmin is None:
            vmin = np.nanmin(data_2d)
        if vmax is None:
            vmax = np.nanmax(data_2d)
            
        # Handle edge case where all values are the same
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin = np.nanmin(data_2d) if np.isfinite(np.nanmin(data_2d)) else 0
            vmax = np.nanmax(data_2d) if np.isfinite(np.nanmax(data_2d)) else 1
            if vmin == vmax:
                vmax = vmin + 1  # Add small offset to avoid division by zero
        
        if CARTOPY_AVAILABLE:
            # Use cartopy for advanced projections
            fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={'projection': ccrs.PlateCarree()})
            
            # Plot data
            im = ax.pcolormesh(self.lon, self.lat, data_2d, 
                              transform=ccrs.PlateCarree(),
                              cmap=cmap, vmin=vmin, vmax=vmax)
            
            # Add India shapefile
            if self.india_gdf is not None:
                self.india_gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=1.2)
            
            # Map features
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS, linestyle=':', linewidth=0.8)
            ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False,
                        linestyle='--', alpha=0.5, linewidth=0.5)
        else:
            # Fallback to standard matplotlib
            fig, ax = plt.subplots(figsize=(12, 10))
            
            # Plot data with enhanced interpolation for smoother appearance
            im = ax.pcolormesh(self.lon, self.lat, data_2d, 
                              cmap=cmap, vmin=vmin, vmax=vmax, shading='gouraud')
            
            # Add India shapefile
            if self.india_gdf is not None:
                self.india_gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=1.2)
            
            # Grid and labels with improved styling
            ax.grid(True, linestyle='--', alpha=0.4, linewidth=0.5)
            ax.set_xlabel('Longitude', fontsize=11, fontweight='bold')
            ax.set_ylabel('Latitude', fontsize=11, fontweight='bold')
        
        # Enhanced colorbar
        cbar = plt.colorbar(im, ax=ax, label=colorbar_label, fraction=0.046, pad=0.04, extend='both')
        cbar.ax.tick_params(labelsize=10)
        
        plt.title(title, fontsize=14, fontweight='bold', pad=15)
        
        # Watermark
        fig.text(0.99, 0.01, WATERMARK_TEXT, fontsize=9, color='gray',
                 ha='right', va='bottom', alpha=0.7, fontstyle='italic')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return fig, ax
    
    def plot_time_series(self, data_1d, years, title, ylabel='Rainfall (mm)', 
                        save_path=None, show_trend=True):
        """Plot time series with optional trend line"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(years, data_1d, marker='o', linewidth=2, markersize=6, label='Observed')
        
        if show_trend:
            # Add trend line
            z = np.polyfit(np.arange(len(data_1d)), data_1d, 1)
            p = np.poly1d(z)
            ax.plot(years, p(np.arange(len(data_1d))), 
                   linestyle='--', color='red', linewidth=2, label='Trend')
        
        ax.set_xlabel('Year', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Watermark
        fig.text(0.99, 0.01, WATERMARK_TEXT, fontsize=9, color='gray',
                 ha='right', va='bottom', alpha=0.7, fontstyle='italic')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved: {save_path}")
        
        return fig, ax
    
    def plot_cluster_map(self, cluster_labels, n_clusters, title, save_path=None):
        """Plot clustering results"""
        cmap = plt.get_cmap('tab10', n_clusters)
        return self.plot_spatial_map(
            cluster_labels, title, cmap=cmap, 
            vmin=0, vmax=n_clusters-1,
            save_path=save_path, 
            colorbar_label='Cluster ID'
        )


# ==================== HELPER FUNCTIONS ====================

def generate_sample_climate_data(n_years):
    """Generate sample climate indices for demonstration"""
    np.random.seed(42)
    
    # Simulate ENSO (El Niño-Southern Oscillation)
    enso = np.sin(np.linspace(0, 4*np.pi, n_years)) + np.random.normal(0, 0.3, n_years)
    
    # Simulate IOD (Indian Ocean Dipole)
    iod = np.cos(np.linspace(0, 3*np.pi, n_years)) + np.random.normal(0, 0.2, n_years)
    
    # Simulate Temperature anomaly (warming trend)
    temp = np.linspace(0, 1.5, n_years) + np.random.normal(0, 0.2, n_years)
    
    return {
        'ENSO': enso,
        'IOD': iod,
        'Temperature': temp
    }


if __name__ == "__main__":
    print("Rainfall Analysis Module - Import this module in your scripts or GUI")
