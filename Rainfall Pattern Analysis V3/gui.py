# Author & Developer Watermark: Ayush Siddhas
# Rainfall Pattern Analysis GUI Application

import os
import sys

# Fix Windows 11 compatibility: prevent joblib/loky from calling deprecated 'wmic' command
os.environ['LOKY_MAX_CPU_COUNT'] = str(os.cpu_count() or 4)
# Fix encoding issues with emoji/special characters in subprocess output on Windows
if sys.platform == 'win32':
    os.environ.setdefault('PYTHONUTF8', '1')

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import threading
import time

# Import our analysis module
from rainfall_analysis import RainfallAnalysis, generate_sample_climate_data, WATERMARK_TEXT


class RainfallAnalysisGUI:
    """Main GUI Application"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Rainfall Pattern Analysis System for India | Developed by Ayush Siddhas")
        self.root.geometry("1400x900")
        self.root.state('zoomed')  # Maximize window
        
        # Data
        self.analyzer = None
        self.nc_file_path = None
        self.shapefile_path = None
        
        # Results storage
        self.results = {}
        
        # Performance tracking
        self.current_operation = None
        self.operation_start_time = None
        
        # Setup GUI
        self._setup_styles()
        self._create_widgets()
        
    def _setup_styles(self):
        """Configure ttk styles"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('Header.TLabel', font=('Arial', 12, 'bold'), foreground='#2c3e50')
        style.configure('SubHeader.TLabel', font=('Arial', 10, 'bold'), foreground='#34495e')
        style.configure('Info.TLabel', font=('Arial', 9), foreground='#7f8c8d')
        style.configure('Action.TButton', font=('Arial', 9, 'bold'), padding=5)
        
    def _create_widgets(self):
        """Create all GUI widgets"""
        
        # Main container
        main_container = ttk.Frame(self.root, padding="10")
        main_container.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        
        # Title with Watermark / Credit
        title_label = ttk.Label(main_container, 
                               text="🌧️ IMERG GPM Rainfall Pattern Analysis for India (By Ayush Siddhas)",
                               style='Header.TLabel')
        title_label.grid(row=0, column=0, columnspan=2, pady=10)
        
        # Left panel - Controls
        left_panel = ttk.Frame(main_container, padding="5")
        left_panel.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        # Right panel - Visualization
        right_panel = ttk.Frame(main_container, padding="5")
        right_panel.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        
        main_container.columnconfigure(0, weight=1, minsize=400)
        main_container.columnconfigure(1, weight=3, minsize=800)
        main_container.rowconfigure(1, weight=1)
        
        # === LEFT PANEL CONTENTS ===
        
        # Data Loading Section
        data_frame = ttk.LabelFrame(left_panel, text="📁 Data Loading", padding="10")
        data_frame.grid(row=0, column=0, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(data_frame, text="Load NetCDF File", 
                  command=self.load_netcdf, style='Action.TButton').grid(row=0, column=0, sticky=tk.W, pady=2)
        
        self.data_status_label = ttk.Label(data_frame, text="No data loaded", style='Info.TLabel')
        self.data_status_label.grid(row=1, column=0, sticky=tk.W, pady=5)
        
        ttk.Separator(data_frame, orient='horizontal').grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Button(data_frame, text="⚡ Pre-Analyze All (Cache Results)", 
                  command=self.pre_analyze_all, style='Action.TButton').grid(row=3, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(data_frame, text="   ℹ️ Run all analyses in advance for instant results", 
                 style='Info.TLabel', wraplength=300).grid(row=4, column=0, sticky=tk.W, padx=5)
        
        self.pre_analyze_status = ttk.Label(data_frame, text="", style='Info.TLabel')
        self.pre_analyze_status.grid(row=5, column=0, sticky=tk.W, pady=2)
        
        # Notebook for analysis categories
        self.notebook = ttk.Notebook(left_panel)
        self.notebook.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        left_panel.rowconfigure(1, weight=1)
        
        # Tab 1: Trend Analysis
        trend_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(trend_tab, text="📈 Trends")
        
        ttk.Label(trend_tab, text="Trend Analysis Methods:", style='SubHeader.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        
        # Linear Regression
        ttk.Button(trend_tab, text="Linear Regression Trend", 
                  command=self.run_linear_trend).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(trend_tab, text="   ℹ️ Shows mm/year change. Blue=increasing, Red=decreasing.", 
                 style='Info.TLabel', wraplength=300).grid(row=2, column=0, sticky=tk.W, padx=5)
        
        # Theil-Sen
        ttk.Button(trend_tab, text="Theil-Sen Slope", 
                  command=self.run_theil_sen).grid(row=3, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(trend_tab, text="   ℹ️ Robust trend (resistant to outliers). Blue=up, Red=down.", 
                 style='Info.TLabel', wraplength=300).grid(row=4, column=0, sticky=tk.W, padx=5)
        
        # Mann-Kendall
        ttk.Button(trend_tab, text="Mann-Kendall Test", 
                  command=self.run_mann_kendall).grid(row=5, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(trend_tab, text="   ℹ️ Non-parametric trend test. Blue=Increasing, White=No trend, Red=Decreasing", 
                 style='Info.TLabel', wraplength=300).grid(row=6, column=0, sticky=tk.W, padx=5)
        
        # State-wise Analysis Section
        ttk.Separator(trend_tab, orient='horizontal').grid(row=7, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(trend_tab, text="State-wise Analysis:", style='SubHeader.TLabel').grid(row=8, column=0, sticky=tk.W, pady=5)
        
        ttk.Button(trend_tab, text="📍 Load Shapefile/GeoJSON", 
                  command=self.load_shapefile, style='Action.TButton').grid(row=9, column=0, sticky=(tk.W, tk.E), pady=2)
        
        self.shapefile_status_label = ttk.Label(trend_tab, text="   No shapefile loaded", style='Info.TLabel', foreground='#e74c3c')
        self.shapefile_status_label.grid(row=10, column=0, sticky=tk.W, padx=5, pady=2)
        
        ttk.Button(trend_tab, text="Calculate State-wise Trends", 
                  command=self.run_state_trends).grid(row=11, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(trend_tab, text="   ℹ️ Average trends per state (shapefile required)", 
                 style='Info.TLabel', wraplength=300).grid(row=12, column=0, sticky=tk.W, padx=5)
        
        ttk.Separator(trend_tab, orient='horizontal').grid(row=13, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(trend_tab, text="Confidence Level:", style='Info.TLabel').grid(row=14, column=0, sticky=tk.W, pady=(10,2))
        ttk.Label(trend_tab, text="   (Higher = stricter significance test)", 
                 style='Info.TLabel', wraplength=300).grid(row=15, column=0, sticky=tk.W)
        self.confidence_var = tk.DoubleVar(value=0.95)
        ttk.Spinbox(trend_tab, from_=0.80, to=0.99, increment=0.01, 
                   textvariable=self.confidence_var, width=10).grid(row=16, column=0, sticky=tk.W, pady=2)
        
        # Tab 2: Anomaly & Prediction
        pred_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(pred_tab, text="🔮 Predictions")
        
        ttk.Label(pred_tab, text="Anomaly Analysis:", style='SubHeader.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Button(pred_tab, text="Calculate Anomalies", 
                  command=self.calculate_anomalies).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(pred_tab, text="   ℹ️ Deviation from long-term average (wet/dry periods)", 
                 style='Info.TLabel', wraplength=300).grid(row=2, column=0, sticky=tk.W, padx=5)
        
        ttk.Separator(pred_tab, orient='horizontal').grid(row=3, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(pred_tab, text="Prediction Models:", style='SubHeader.TLabel').grid(row=4, column=0, sticky=tk.W, pady=5)
        
        ttk.Button(pred_tab, text="Random Forest Prediction", 
                  command=self.run_random_forest).grid(row=5, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(pred_tab, text="   ℹ️ Machine learning ensemble - predicts next year rainfall", 
                 style='Info.TLabel', wraplength=300).grid(row=6, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(pred_tab, text="ARIMA Prediction", 
                  command=self.run_arima).grid(row=7, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(pred_tab, text="   ℹ️ Time series forecasting - captures seasonal patterns", 
                 style='Info.TLabel', wraplength=300).grid(row=8, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(pred_tab, text="LSTM Prediction", 
                  command=self.run_lstm).grid(row=9, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(pred_tab, text="   ℹ️ Deep learning - learns long-term rainfall patterns", 
                 style='Info.TLabel', wraplength=300).grid(row=10, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(pred_tab, text="CNN-LSTM (Spatio-temporal)", 
                  command=self.run_cnn_lstm).grid(row=11, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(pred_tab, text="   ℹ️ Advanced - captures both spatial and temporal patterns", 
                 style='Info.TLabel', wraplength=300).grid(row=12, column=0, sticky=tk.W, padx=5)
        
        ttk.Label(pred_tab, text="Lag Years:", style='Info.TLabel').grid(row=13, column=0, sticky=tk.W, pady=(10,2))
        ttk.Label(pred_tab, text="   (How many past years to use for prediction)", 
                 style='Info.TLabel', wraplength=300).grid(row=14, column=0, sticky=tk.W)
        self.lag_var = tk.IntVar(value=3)
        ttk.Spinbox(pred_tab, from_=2, to=10, increment=1, 
                   textvariable=self.lag_var, width=10).grid(row=15, column=0, sticky=tk.W, pady=2)
        
        # Tab 3: Clustering
        cluster_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(cluster_tab, text="🗺️ Clustering")
        
        ttk.Label(cluster_tab, text="Clustering Methods:", style='SubHeader.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        
        ttk.Button(cluster_tab, text="K-means Clustering", 
                  command=lambda: self.run_clustering('kmeans')).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(cluster_tab, text="   ℹ️ Groups similar rainfall patterns into regions", 
                 style='Info.TLabel', wraplength=300).grid(row=2, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(cluster_tab, text="Hierarchical Clustering", 
                  command=lambda: self.run_clustering('hierarchical')).grid(row=3, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(cluster_tab, text="   ℹ️ Tree-based grouping showing cluster relationships", 
                 style='Info.TLabel', wraplength=300).grid(row=4, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(cluster_tab, text="PCA Analysis", 
                  command=self.run_pca).grid(row=5, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(cluster_tab, text="   ℹ️ Dimensionality reduction - finds main rainfall patterns", 
                 style='Info.TLabel', wraplength=300).grid(row=6, column=0, sticky=tk.W, padx=5)
        
        ttk.Label(cluster_tab, text="Number of Clusters:", style='Info.TLabel').grid(row=7, column=0, sticky=tk.W, pady=(10,2))
        ttk.Label(cluster_tab, text="   (How many distinct rainfall regions to identify)", 
                 style='Info.TLabel', wraplength=300).grid(row=8, column=0, sticky=tk.W)
        self.n_clusters_var = tk.IntVar(value=5)
        ttk.Spinbox(cluster_tab, from_=2, to=10, increment=1, 
                   textvariable=self.n_clusters_var, width=10).grid(row=9, column=0, sticky=tk.W, pady=2)
        
        # Tab 4: Advanced Visualizations
        viz_advanced_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(viz_advanced_tab, text="🎨 Advanced Viz")
        
        ttk.Label(viz_advanced_tab, text="Interactive Maps:", style='SubHeader.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Button(viz_advanced_tab, text="Create Interactive HTML Map", 
                  command=self.create_interactive_map).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(viz_advanced_tab, text="   ℹ️ Interactive Plotly/Folium map (zoomable, hoverable)", 
                 style='Info.TLabel', wraplength=300).grid(row=2, column=0, sticky=tk.W, padx=5)
        
        ttk.Separator(viz_advanced_tab, orient='horizontal').grid(row=3, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(viz_advanced_tab, text="Hovmöller Diagrams:", style='SubHeader.TLabel').grid(row=4, column=0, sticky=tk.W, pady=5)
        ttk.Button(viz_advanced_tab, text="Time-Latitude Hovmöller", 
                  command=self.create_hovmoller_time_lat).grid(row=5, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(viz_advanced_tab, text="   ℹ️ Shows monsoon progression over time", 
                 style='Info.TLabel', wraplength=300).grid(row=6, column=0, sticky=tk.W, padx=5)
        
        ttk.Separator(viz_advanced_tab, orient='horizontal').grid(row=7, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(viz_advanced_tab, text="Animations:", style='SubHeader.TLabel').grid(row=8, column=0, sticky=tk.W, pady=5)
        ttk.Button(viz_advanced_tab, text="Create Rainfall Animation", 
                  command=self.create_animation).grid(row=9, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(viz_advanced_tab, text="   ℹ️ Animated GIF showing yearly rainfall evolution", 
                 style='Info.TLabel', wraplength=300).grid(row=10, column=0, sticky=tk.W, padx=5)
        
        ttk.Separator(viz_advanced_tab, orient='horizontal').grid(row=11, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(viz_advanced_tab, text="3D Surfaces:", style='SubHeader.TLabel').grid(row=12, column=0, sticky=tk.W, pady=5)
        ttk.Button(viz_advanced_tab, text="Create 3D Rainfall Surface", 
                  command=self.create_3d_surface).grid(row=13, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(viz_advanced_tab, text="   ℹ️ 3D topographic-style rainfall visualization", 
                 style='Info.TLabel', wraplength=300).grid(row=14, column=0, sticky=tk.W, padx=5)
        
        # Tab 5: Export & Reports
        export_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(export_tab, text="💾 Export")
        
        ttk.Label(export_tab, text="Export Analysis Results:", style='SubHeader.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        
        ttk.Button(export_tab, text="Export All Results (CSV/JSON)", 
                  command=self.export_results).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(export_tab, text="   ℹ️ Save all analysis results to files", 
                 style='Info.TLabel', wraplength=300).grid(row=2, column=0, sticky=tk.W, padx=5)
        
        ttk.Button(export_tab, text="Generate Analysis Report", 
                  command=self.generate_report).grid(row=3, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(export_tab, text="   ℹ️ Create comprehensive text report", 
                 style='Info.TLabel', wraplength=300).grid(row=4, column=0, sticky=tk.W, padx=5)
        
        ttk.Separator(export_tab, orient='horizontal').grid(row=5, column=0, sticky=(tk.W, tk.E), pady=10)
        
        ttk.Label(export_tab, text="Batch Processing:", style='SubHeader.TLabel').grid(row=6, column=0, sticky=tk.W, pady=5)
        ttk.Button(export_tab, text="Run All Analyses", 
                  command=self.run_batch_analysis).grid(row=7, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Label(export_tab, text="   ℹ️ Execute all available analyses sequentially", 
                 style='Info.TLabel', wraplength=300).grid(row=8, column=0, sticky=tk.W, padx=5)
        
        # Tab 8: Summary
        summary_tab = ttk.Frame(self.notebook, padding="10")
        self.notebook.add(summary_tab, text="📊 Summary")
        
        ttk.Label(summary_tab, text="Dataset Summary:", style='SubHeader.TLabel').grid(row=0, column=0, sticky=tk.W, pady=5)
        ttk.Button(summary_tab, text="Show Statistics", 
                  command=self.show_summary).grid(row=1, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Button(summary_tab, text="Plot Yearly Averages", 
                  command=self.plot_yearly_avg).grid(row=2, column=0, sticky=(tk.W, tk.E), pady=2)
        ttk.Button(summary_tab, text="Plot Spatial Mean", 
                  command=self.plot_spatial_mean).grid(row=3, column=0, sticky=(tk.W, tk.E), pady=2)
        
        # === RIGHT PANEL CONTENTS ===
        
        # Visualization area with tabs
        self.viz_notebook = ttk.Notebook(right_panel)
        self.viz_notebook.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=1)
        
        # Viz Tab 1: Plot
        plot_frame = ttk.Frame(self.viz_notebook)
        self.viz_notebook.add(plot_frame, text="📊 Visualization")
        
        # Matplotlib canvas
        self.figure = Figure(figsize=(10, 8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Toolbar
        toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        toolbar.update()
        
        # Viz Tab 2: Console/Log
        log_frame = ttk.Frame(self.viz_notebook)
        self.viz_notebook.add(log_frame, text="📝 Log/Results")
        
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, height=20, font=('Courier', 9))
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Bottom status bar
        status_bar = ttk.Frame(main_container)
        status_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        self.status_label = ttk.Label(status_bar, text="Ready", style='Info.TLabel')
        self.status_label.pack(side=tk.LEFT)
        
        # Cancel button (hidden by default)
        self.cancel_button = ttk.Button(status_bar, text="⏸ Cancel", command=self.cancel_operation)
        self.cancel_button.pack(side=tk.RIGHT, padx=5)
        self.cancel_button.pack_forget()  # Hide initially
        
        # Progress bar with percentage
        progress_frame = ttk.Frame(status_bar)
        progress_frame.pack(side=tk.RIGHT, padx=10)
        
        self.progress = ttk.Progressbar(progress_frame, mode='determinate', length=200)
        self.progress.pack(side=tk.LEFT)
        
        self.progress_label = ttk.Label(progress_frame, text="0%", style='Info.TLabel', width=6)
        self.progress_label.pack(side=tk.LEFT, padx=5)
        
    # ==================== DATA LOADING ====================
    
    def load_netcdf(self):
        """Load NetCDF file"""
        filename = filedialog.askopenfilename(
            title="Select NetCDF File",
            filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")],
            initialdir=os.getcwd()
        )
        
        if filename:
            self.nc_file_path = filename
            self.log(f"Selected NetCDF: {filename}")
            self._initialize_analyzer()
    
    def pre_analyze_all(self):
        """Pre-run all analysis methods to cache results for instant access"""
        if not self._check_data_loaded():
            return
        
        def pre_analyze():
            try:
                # Show we're starting
                self.pre_analyze_status.config(text="⏳ Pre-analyzing... 0%", foreground='#f39c12')
                self.status_label.config(text="Pre-analyzing all methods...")
                self.progress.start()
                
                self.log("\n" + "="*60)
                self.log("🚀 STARTING PRE-ANALYSIS - CACHING ALL RESULTS")
                self.log(f"Cache enabled: {self.analyzer.enable_cache}")
                self.log(f"Current cache size: {len(self.analyzer._cache)} items")
                self.log("="*60)
                
                # Store results in GUI's results dict for instant access
                confidence = self.confidence_var.get()
                lag = self.lag_var.get()
                
                analyses = [
                    # Trend Analyses
                    ("Linear Regression Trend", 
                     lambda: self.analyzer.calculate_linear_trend(confidence),
                     'linear_trend'),
                    ("Theil-Sen Slope", 
                     lambda: self.analyzer.calculate_theil_sen_slope(),
                     'theil_sen'),
                    ("Mann-Kendall Test", 
                     lambda: self.analyzer.mann_kendall_test(),
                     'mann_kendall'),
                    
                    # Anomaly & Pattern Analysis
                    ("Anomaly Analysis", 
                     lambda: self.analyzer.calculate_anomalies(),
                     'anomalies'),
                    ("Spatial Autocorrelation", 
                     lambda: self.analyzer.calculate_spatial_autocorrelation(),
                     'spatial_autocorr'),
                    
                    # Clustering
                    ("K-means Clustering", 
                     lambda: self.analyzer.classify_rainfall_regions(n_clusters=5, method='kmeans'),
                     'clustering_kmeans'),
                    ("Hierarchical Clustering", 
                     lambda: self.analyzer.classify_rainfall_regions(n_clusters=5, method='hierarchical'),
                     'clustering_hierarchical'),
                    
                    # Predictions
                    ("Random Forest Prediction", 
                     lambda: self.analyzer.predict_with_random_forest(lag_years=lag),
                     'random_forest'),
                    ("ARIMA Prediction", 
                     lambda: self.analyzer.predict_with_arima(),
                     'arima'),
                    ("LSTM Prediction", 
                     lambda: self.analyzer.predict_with_lstm(lag_years=lag, epochs=50),
                     'lstm'),
                    ("CNN-LSTM Prediction", 
                     lambda: self.analyzer.predict_with_cnn_lstm(lag_years=lag, epochs=30),
                     'cnn_lstm'),
                ]
                
                total = len(analyses)
                successful = 0
                
                for idx, (name, func, result_key) in enumerate(analyses, 1):
                    try:
                        progress_pct = int((idx - 1) / total * 100)
                        self.pre_analyze_status.config(text=f"⏳ Pre-analyzing... {progress_pct}% ({idx-1}/{total})", foreground='#f39c12')
                        
                        self.log(f"\n[{idx}/{total}] {name}...")
                        self.status_label.config(text=f"Pre-analyzing: {name} ({idx}/{total})")
                        
                        # Check if already cached
                        cache_before = len(self.analyzer._cache)
                        
                        result = func()
                        
                        # Store in GUI results for instant access
                        if result is not None:
                            self.results[result_key] = result
                            cache_after = len(self.analyzer._cache)
                            
                            if cache_after > cache_before:
                                self.log(f"    ✓ {name} - Cached successfully! (cache: {cache_before}→{cache_after})")
                            else:
                                self.log(f"    ✓ {name} - Already cached! (using existing)")
                            successful += 1
                        else:
                            self.log(f"    ⚠ {name} - Returned None")
                            
                    except Exception as e:
                        self.log(f"    ✗ {name} - Error: {str(e)}")
                        import traceback
                        self.log(f"    Details: {traceback.format_exc()[:200]}")
                
                # Verify cache is working
                final_cache_size = len(self.analyzer._cache)
                
                # All done
                self.progress.stop()
                self.log("\n" + "="*60)
                self.log("✅ PRE-ANALYSIS COMPLETE!")
                self.log("="*60)
                self.log(f"✓ Successfully cached: {successful}/{total} analyses")
                self.log(f"✓ Cache size: {final_cache_size} items")
                self.log(f"✓ GUI results stored: {len(self.results)} items")
                self.log("✓ All results ready for INSTANT visualization")
                self.log("✓ Click any analysis button for immediate results!")
                self.log("="*60 + "\n")
                
                self.pre_analyze_status.config(
                    text=f"✓ {successful}/{total} cached - instant results!",
                    foreground='#27ae60'
                )
                self.status_label.config(text="Pre-analysis complete - Ready")
                
                messagebox.showinfo(
                    "✅ Pre-Analysis Complete!", 
                    f"Successfully cached {successful}/{total} analyses!\n\n"
                    f"Cache size: {final_cache_size} items\n"
                    "All analysis buttons will now give\n"
                    "INSTANT results with no waiting. 🚀"
                )
                
            except Exception as e:
                import traceback
                error_msg = f"{str(e)}\n\n{traceback.format_exc()}"
                
                self.log("\n" + "="*60)
                self.log("❌ PRE-ANALYSIS FAILED")
                self.log("="*60)
                self.log(f"Error: {error_msg}")
                self.log("="*60 + "\n")
                
                self.progress.stop()
                self.pre_analyze_status.config(
                    text="✗ Pre-analysis failed - see log",
                    foreground='#e74c3c'
                )
                self.status_label.config(text="Pre-analysis failed")
                
                messagebox.showerror(
                    "Pre-Analysis Error", 
                    f"Pre-analysis failed:\n\n{str(e)}\n\nSee log for details."
                )
        
        threading.Thread(target=pre_analyze, daemon=True).start()
    
    def load_shapefile(self):
        """Load shapefile or GeoJSON"""
        filename = filedialog.askopenfilename(
            title="Select Shapefile or GeoJSON",
            filetypes=[("Shapefiles", "*.shp"), 
                      ("GeoJSON", "*.json *.geojson"), 
                      ("All files", "*.*")]
        )
        
        if filename:
            self.shapefile_path = filename
            self.log(f"✓ Selected Shapefile: {filename}")
            
            # Load shapefile into analyzer if already initialized
            if self.analyzer is not None:
                try:
                    import geopandas as gpd
                    self.analyzer.india_gdf = gpd.read_file(filename)
                    self.log(f"✓ Loaded shapefile: {len(self.analyzer.india_gdf)} features")
                except Exception as e:
                    messagebox.showerror("Error", f"Failed to load shapefile:\n{str(e)}")
                    self.log(f"✗ Error loading shapefile: {str(e)}")
            else:
                self.log("ℹ Shapefile will be loaded when NetCDF data is loaded")
    
    def _initialize_analyzer(self):
        """Initialize the RainfallAnalysis object"""
        if not self.nc_file_path:
            messagebox.showwarning("Warning", "Please load NetCDF file first")
            return
        
        def load_data():
            self.status_label.config(text="Loading data...")
            self.progress.start()
            try:
                # Always load without shapefile masking (shapefile only for state-wise analysis)
                self.analyzer = RainfallAnalysis(self.nc_file_path, shapefile_path=None)
                self.log("✓ Data loaded successfully!")
                self.data_status_label.config(
                    text=f"Loaded: {self.analyzer.data.shape[0]} years\n"
                         f"Spatial: {self.analyzer.data.shape[1]}×{self.analyzer.data.shape[2]}"
                )
                self.status_label.config(text="Ready")
            except Exception as e:
                self.log(f"✗ Error loading data: {str(e)}")
                messagebox.showerror("Error", f"Failed to load data:\n{str(e)}")
                self.status_label.config(text="Error")
            finally:
                self.progress.stop()
        
        threading.Thread(target=load_data, daemon=True).start()
    
    # ==================== HELPER METHODS ====================
    
    def update_progress(self, value):
        """Update progress bar and label"""
        self.progress['value'] = value
        self.progress_label.config(text=f"{int(value)}%")
        self.root.update_idletasks()
    
    def cancel_operation(self):
        """Cancel the current operation"""
        if self.analyzer and hasattr(self.analyzer, '_cancel_flag'):
            self.analyzer._cancel_flag = True
            self.status_label.config(text="Cancelling operation...", foreground='orange')
    
    def start_operation(self, operation_name):
        """Start a new operation - show progress and cancel button"""
        self.current_operation = operation_name
        self.operation_start_time = time.time()
        self.update_progress(0)
        self.cancel_button.pack(side=tk.RIGHT, padx=5)
        self.status_label.config(text=f"Running: {operation_name}", foreground='blue')
        if self.analyzer and hasattr(self.analyzer, '_cancel_flag'):
            self.analyzer._cancel_flag = False
    
    def end_operation(self, success=True, message=""):
        """End operation - hide cancel button, show timing"""
        elapsed = time.time() - self.operation_start_time if self.operation_start_time else 0
        self.cancel_button.pack_forget()
        self.update_progress(100 if success else 0)
        
        if success:
            status = f"✓ {self.current_operation} completed in {elapsed:.1f}s"
            if message:
                status += f" - {message}"
            self.status_label.config(text=status, foreground='green')
        else:
            status = f"✗ {self.current_operation} failed"
            if message:
                status += f": {message}"
            self.status_label.config(text=status, foreground='red')
        
        self.current_operation = None
        self.operation_start_time = None
    
    # ==================== TREND ANALYSIS ====================
    
    def run_linear_trend(self):
        """Run linear regression trend analysis"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Linear Trend Analysis")
            try:
                # Set up progress callback
                self.analyzer.progress_callback = self.update_progress
                
                confidence = self.confidence_var.get()
                results = self.analyzer.calculate_linear_trend(confidence_level=confidence)
                
                if results is None:  # Cancelled
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['linear_trend'] = results
                
                self.log(f"\n=== Linear Trend Analysis (CI={confidence}) ===")
                self.log(f"Significant pixels: {np.sum(results['significant_trend'])}")
                self.log(f"Mean slope: {np.nanmean(results['slope']):.4f} mm/year")
                self.log(f"Blue areas: Rainfall increasing (positive slope)")
                self.log(f"Red areas: Rainfall decreasing (negative slope)")
                
                # Use intelligent adaptive range for optimal contrast
                vmin, vmax = self._get_optimal_contrast_range(results['slope'], diverging=True)
                
                self._plot_map(results['slope'], 
                             f"Linear Trend\n(Blue=Increasing, Red=Decreasing)",
                             cmap='RdBu', vmin=vmin, vmax=vmax,
                             colorbar_label='Slope (mm/year)')
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                messagebox.showerror("Error", str(e))
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_theil_sen(self):
        """Run Theil-Sen slope estimation"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Theil-Sen Slope Analysis")
            try:
                # Set up progress callback
                self.analyzer.progress_callback = self.update_progress
                
                slope_map = self.analyzer.calculate_theil_sen_slope()
                
                if slope_map is None:  # Cancelled
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['theil_sen'] = slope_map
                
                self.log(f"\n=== Theil-Sen Slope ===")
                self.log(f"Mean slope: {np.nanmean(slope_map):.4f} mm/year")
                self.log(f"Robust trend estimation resistant to outliers")
                self.log(f"Blue: Increasing rainfall, Red: Decreasing rainfall")
                
                # Use intelligent adaptive range for optimal contrast
                vmin, vmax = self._get_optimal_contrast_range(slope_map, diverging=True)
                
                self._plot_map(slope_map, "Theil-Sen Robust Slope\n(Blue=Increasing, Red=Decreasing)",
                             cmap='RdBu', vmin=vmin, vmax=vmax,
                             colorbar_label='Slope (mm/year)')
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_mann_kendall(self):
        """Run Mann-Kendall trend test - Non-parametric trend detection"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Mann-Kendall Test")
            try:
                self.analyzer.progress_callback = self.update_progress
                results = self.analyzer.mann_kendall_test()
                
                if results is None:
                    self.log("✗ Mann-Kendall test not available (install pymannkendall)")
                    self.end_operation(False, "pymannkendall not installed")
                    return
                
                self.results['mann_kendall'] = results
                
                self.log(f"\n=== Mann-Kendall Test ===")
                self.log(f"Tests for monotonic trends (increasing/decreasing over time)")
                self.log(f"\n📊 What is Tau (τ)?")
                self.log(f"Tau is the Mann-Kendall correlation coefficient:")
                self.log(f"  • Range: -1 to +1")
                self.log(f"  • Positive Tau (BLUE on map): Rainfall INCREASING over time 🌧️")
                self.log(f"  • Negative Tau (RED on map): Rainfall DECREASING over time ☀️")
                self.log(f"  • Close to 0 (WHITE): No clear trend")
                self.log(f"  • Close to ±1: Very strong trend")
                self.log(f"\n📈 Results:")
                self.log(f"Mean Tau: {np.nanmean(results['tau'].astype(float)):.4f}")
                
                # Calculate statistics
                tau_values = results['tau'].astype(float)
                tau_valid = tau_values[~np.isnan(tau_values)]
                if len(tau_valid) > 0:
                    self.log(f"Max Tau (strongest increase): {np.max(tau_valid):.3f}")
                    self.log(f"Min Tau (strongest decrease): {np.min(tau_valid):.3f}")
                    increasing = np.sum(tau_valid > 0)
                    decreasing = np.sum(tau_valid < 0)
                    self.log(f"\nPixels with increasing trend: {increasing} ({increasing/len(tau_valid)*100:.1f}%)")
                    self.log(f"Pixels with decreasing trend: {decreasing} ({decreasing/len(tau_valid)*100:.1f}%)")
                
                self.log(f"Significant trends (p < 0.05): {np.sum(results['p_value'] < 0.05):.0f} pixels")
                self.log(f"\nThis test identifies monotonic trends without assuming linearity")
                
                # Fix colormap direction: Blue for positive (increasing), Red for negative (decreasing)
                self._plot_map(results['tau'].astype(float), 
                             "Mann-Kendall Tau Statistic\n(Blue=Increasing Rainfall, Red=Decreasing Rainfall)",
                             cmap='RdBu', vmin=-1, vmax=1, colorbar_label='Tau (τ)')
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_state_trends(self):
        """Calculate state-wise trends - Regional rainfall analysis"""
        if not self._check_data_loaded():
            return
        
        # Check if shapefile is loaded
        if not self.shapefile_path:
            messagebox.showwarning(
                "Shapefile Required", 
                "Please load a shapefile first.\n\n"
                "Click 'Load Shapefile/GeoJSON' button above to select a shapefile."
            )
            return
        
        # Load shapefile into analyzer if not already loaded
        if self.analyzer.india_gdf is None:
            try:
                import geopandas as gpd
                self.analyzer.india_gdf = gpd.read_file(self.shapefile_path)
                self.log(f"Loaded shapefile: {len(self.analyzer.india_gdf)} features")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load shapefile:\n{str(e)}")
                self.log(f"✗ Error loading shapefile: {str(e)}")
                return
        
        def analyze():
            self.start_operation("State-wise Trends")
            try:
                self.analyzer.progress_callback = self.update_progress
                state_trends = self.analyzer.calculate_state_wise_trends()
                
                if state_trends is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['state_trends'] = state_trends
                
                self.log(f"\n=== State-wise Trends ===")
                self.log(f"Regional analysis - each state's average rainfall trend:")
                from scipy import stats as scipy_stats
                for state, data in state_trends.items():
                    series = data['rainfall_series']
                    if not np.all(np.isnan(series)):
                        # Fix: Use linregress for proper slope calculation
                        valid_mask = ~np.isnan(series)
                        if np.sum(valid_mask) >= 2:
                            x = np.arange(len(series))[valid_mask]
                            y = series[valid_mask]
                            slope, intercept, r_value, p_value, std_err = scipy_stats.linregress(x, y)
                            trend_dir = "increasing" if slope > 0 else "decreasing"
                            self.log(f"{state}: {slope:.2f} mm/year ({trend_dir}, p={p_value:.3f})")
                
                # Plot first state
                if state_trends:
                    first_state = list(state_trends.keys())[0]
                    data = state_trends[first_state]
                    self._plot_time_series(data['rainfall_series'], data['years'],
                                          f"Rainfall Trend - {first_state}")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    # ==================== ANOMALY & PREDICTION ====================
    
    def calculate_anomalies(self):
        """Calculate rainfall anomalies - Identify wet/dry periods"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Anomaly Analysis")
            try:
                self.analyzer.progress_callback = self.update_progress
                results = self.analyzer.calculate_anomalies()
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['anomalies'] = results
                
                self.log(f"\n=== Anomaly Analysis ===")
                self.log(f"Mean rainfall: {np.nanmean(results['mean']):.2f} mm")
                self.log(f"Std deviation: {np.nanmean(results['std']):.2f} mm")
                self.log(f"Anomalies show deviation from normal - positive = wetter, negative = drier")
                
                # Plot first year anomaly with adaptive scaling
                first_anomaly = results['standardized_anomalies'][0]
                # Check if we need tighter bounds
                valid_anom = first_anomaly[~np.isnan(first_anomaly)]
                p95 = np.percentile(np.abs(valid_anom), 95) if len(valid_anom) > 0 else 3
                max_anom = min(3, max(2, p95))  # Between 2 and 3 sigma
                
                self.log(f"Anomaly range: [{np.nanmin(first_anomaly):.2f}, {np.nanmax(first_anomaly):.2f}] σ")
                self.log(f"Using ±{max_anom:.1f}σ for visualization (95th percentile: {p95:.2f})")
                
                self._plot_map(results['standardized_anomalies'][0], 
                             f"Standardized Anomaly - {self.analyzer.years[0]}",
                             cmap='RdBu', vmin=-max_anom, vmax=max_anom, 
                             colorbar_label='Std. Anomaly (σ)')
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_random_forest(self):
        """Run Random Forest prediction - Machine learning ensemble forecasting"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Random Forest Prediction")
            try:
                self.analyzer.progress_callback = self.update_progress
                lag = self.lag_var.get()
                results = self.analyzer.predict_with_random_forest(lag_years=lag)
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['random_forest'] = results
                
                self.log(f"\n=== Random Forest Prediction (lag={lag} years) ===")
                self.log(f"Train RMSE: {results['train_rmse']:.2f} mm")
                self.log(f"Test RMSE: {results['test_rmse']:.2f} mm")
                self.log(f"Test R²: {results['test_r2']:.4f} (higher is better)")
                self.log(f"Uses past {lag} years to predict next year's rainfall")
                
                self._plot_prediction_comparison(results['actual_test'], 
                                                results['predictions_test'],
                                                "Random Forest Predictions")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_arima(self):
        """Run ARIMA prediction - Classical time series forecasting"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("ARIMA Prediction")
            try:
                self.analyzer.progress_callback = self.update_progress
                results = self.analyzer.predict_with_arima()
                
                if results is None:
                    self.end_operation(False, "ARIMA not available (install statsmodels)")
                    return
                
                self.results['arima'] = results
                
                self.log(f"\n=== ARIMA Prediction ===")
                self.log(f"Order: {results['order']}")
                self.log(f"Test RMSE: {results['test_rmse']:.2f} mm")
                self.log(f"Test MAE: {results['test_mae']:.2f} mm")
                self.log(f"ARIMA captures seasonal patterns and trends automatically")
                
                self._plot_prediction_comparison(results['actual'], 
                                                results['forecast'],
                                                "ARIMA Forecast")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_lstm(self):
        """Run LSTM prediction - Deep learning for complex patterns"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("LSTM Prediction (this may take a while)")
            try:
                self.analyzer.progress_callback = self.update_progress
                lag = self.lag_var.get()
                results = self.analyzer.predict_with_lstm(lag_years=lag, epochs=50)
                
                if results is None:
                    self.end_operation(False, "LSTM not available (install TensorFlow) or cancelled")
                    return
                
                self.results['lstm'] = results
                
                self.log(f"\n=== LSTM Prediction (lag={lag} years, 50 epochs) ===")
                self.log(f"Test RMSE: {results['test_rmse']:.2f} mm")
                self.log(f"Test R²: {results['test_r2']:.4f} (higher is better)")
                self.log(f"LSTM learns long-term dependencies in rainfall patterns")
                
                self._plot_prediction_comparison(results['actual_test'], 
                                                results['predictions_test'],
                                                "LSTM Predictions")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_cnn_lstm(self):
        """Run CNN-LSTM spatio-temporal prediction - Spatial + temporal deep learning"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("CNN-LSTM Prediction (this may take a while)")
            try:
                self.analyzer.progress_callback = self.update_progress
                lag = self.lag_var.get()
                results = self.analyzer.predict_with_cnn_lstm(lag_years=lag, epochs=30)
                
                if results is None:
                    self.end_operation(False, "CNN-LSTM not available (install TensorFlow) or cancelled")
                    return
                
                self.results['cnn_lstm'] = results
                
                self.log(f"\n=== CNN-LSTM Prediction (lag={lag} years, 30 epochs) ===")
                self.log(f"Test RMSE: {results['test_rmse']:.2f} mm")
                self.log(f"Test R²: {results['test_r2']:.4f} (higher is better)")
                self.log(f"CNN-LSTM combines spatial patterns with temporal sequences")
                
                self._plot_prediction_comparison(results['actual_test'], 
                                                results['predictions_test'],
                                                "CNN-LSTM Predictions")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    # ==================== CLUSTERING ====================
    
    def run_clustering(self, method):
        """Run clustering analysis - Identify similar rainfall regions"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation(f"{method.capitalize()} Clustering")
            try:
                self.analyzer.progress_callback = self.update_progress
                n_clusters = self.n_clusters_var.get()
                results = self.analyzer.classify_rainfall_regions(n_clusters=n_clusters, method=method)
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results[f'clustering_{method}'] = results
                
                self.log(f"\n=== {method.capitalize()} Clustering (k={n_clusters}) ===")
                for cluster_id, stats in results['cluster_stats'].items():
                    self.log(f"Cluster {cluster_id}: mean={stats['total_mean']:.2f} mm, "
                           f"pixels={stats['n_pixels']}")
                self.log(f"Groups regions with similar rainfall patterns together")
                
                self._plot_cluster_map(results['labels'], n_clusters, 
                                      f"{method.capitalize()} Clustering (k={n_clusters})")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def run_pca(self):
        """Run PCA analysis - Reduce dimensions, find main patterns"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("PCA Analysis")
            try:
                self.analyzer.progress_callback = self.update_progress
                results = self.analyzer.perform_pca(n_components=5)
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['pca'] = results
                
                self.log(f"\n=== PCA Analysis ===")
                for i, var in enumerate(results['explained_variance_ratio']):
                    self.log(f"PC{i+1}: {var*100:.2f}% variance")
                self.log(f"Cumulative: {results['cumulative_variance'][-1]*100:.2f}%")
                self.log(f"Captures main rainfall patterns in fewer dimensions")
                
                # Plot first principal component with symmetric scaling
                pc1 = results['principal_components'][0]
                # Use robust range (remove extreme outliers)
                valid_pc = pc1[~np.isnan(pc1)]
                if len(valid_pc) > 0:
                    p1, p99 = np.percentile(valid_pc, [1, 99])
                    max_abs_pc = max(abs(p1), abs(p99))
                    self.log(f"PC1 range: [{np.nanmin(pc1):.3f}, {np.nanmax(pc1):.3f}]")
                    self.log(f"Using ±{max_abs_pc:.3f} for symmetric scaling (1-99th percentile)")
                else:
                    max_abs_pc = 1.0
                
                self._plot_map(results['principal_components'][0], 
                             f"First Principal Component (explains {results['explained_variance_ratio'][0]*100:.1f}% variance)",
                             cmap='RdBu', vmin=-max_abs_pc, vmax=max_abs_pc,
                             colorbar_label='PC1 Loading')
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    # ==================== EXTREME EVENTS & ADVANCED ====================
    
    def detect_extreme_events(self):
        """Detect extreme rainfall events (droughts and floods)"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Extreme Event Detection")
            try:
                self.analyzer.progress_callback = self.update_progress
                drought_p = self.drought_percentile_var.get()
                flood_p = self.flood_percentile_var.get()
                
                results = self.analyzer.detect_extreme_events(
                    drought_threshold_percentile=drought_p,
                    flood_threshold_percentile=flood_p
                )
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['extreme_events'] = results
                
                self.log(f"\n=== Extreme Event Detection ===")
                self.log(f"Drought threshold: {drought_p}th percentile")
                self.log(f"Flood threshold: {flood_p}th percentile")
                self.log(f"\nDrought Years: {results['extreme_years']['droughts']}")
                self.log(f"Flood Years: {results['extreme_years']['floods']}")
                self.log(f"\nAverage drought frequency: {np.nanmean(results['drought_frequency']):.1f}%")
                self.log(f"Average flood frequency: {np.nanmean(results['flood_frequency']):.1f}%")
                
                # Plot drought frequency map
                self._plot_map(results['drought_frequency'],
                             f"Drought Frequency (<{drought_p}th percentile)",
                             cmap='YlOrRd', vmin=0, vmax=50,
                             colorbar_label='Frequency (%)')
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def calculate_idf_curves(self):
        """Calculate Intensity-Duration-Frequency curves for flood design"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("IDF Curve Calculation")
            try:
                self.analyzer.progress_callback = self.update_progress
                
                results = self.analyzer.calculate_idf_curves(
                    return_periods=[2, 5, 10, 25, 50, 100]
                )
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['idf_curves'] = results
                
                self.log(f"\n=== IDF Curve Analysis ===")
                self.log(f"Return periods analyzed: {results['return_periods']} years")
                self.log(f"\nInterpretation:")
                for period, desc in results['interpretation'].items():
                    self.log(f"  {period}: {desc}")
                
                # Plot 100-year return period map
                rp_100 = results['return_period_maps'][100]
                self._plot_map(rp_100,
                             "100-Year Return Period Rainfall\n(1% annual exceedance probability)",
                             cmap='YlOrRd', colorbar_label='Rainfall (mm)',
                             use_percentiles=True)
                
                self.log(f"\n100-year rainfall range: {np.nanmin(rp_100):.1f} - {np.nanmax(rp_100):.1f} mm")
                self.log(f"Mean 100-year rainfall: {np.nanmean(rp_100):.1f} mm")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    def calculate_spatial_autocorrelation(self):
        """Calculate Moran's I spatial autocorrelation"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Spatial Autocorrelation Analysis")
            try:
                self.analyzer.progress_callback = self.update_progress
                
                # Analyze first year as example
                results = self.analyzer.calculate_spatial_autocorrelation(year_index=0)
                
                if results is None:
                    self.end_operation(False, "Insufficient data or cancelled")
                    return
                
                self.results['spatial_autocorrelation'] = results
                
                self.log(f"\n=== Spatial Autocorrelation (Moran's I) ===")
                self.log(f"Year: {results['year']}")
                self.log(f"Moran's I: {results['morans_i']:.4f}")
                self.log(f"Interpretation: {results['interpretation']}")
                self.log(f"Sample points: {results['n_points']}")
                self.log(f"\nPositive I: Spatial clustering (similar values near each other)")
                self.log(f"Negative I: Spatial dispersion (dissimilar values near each other)")
                self.log(f"I ≈ 0: Random spatial pattern")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    # ==================== ADVANCED VISUALIZATIONS ====================
    
    def create_interactive_map(self):
        """Create interactive HTML map with Plotly or Folium"""
        if not self._check_data_loaded():
            return
        
        def create_map():
            self.start_operation("Creating Interactive Map")
            try:
                stats = self.analyzer.get_summary_statistics()
                spatial_mean = stats['rainfall']['spatial_mean']
                
                output_path = filedialog.asksaveasfilename(
                    title="Save Interactive Map",
                    defaultextension=".html",
                    filetypes=[("HTML files", "*.html"), ("All files", "*.*")]
                )
                
                if not output_path:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                result = self.analyzer.create_interactive_map(
                    spatial_mean,
                    "Mean Annual Rainfall Distribution (1998-2020)",
                    output_html=output_path,
                    colorscale='Blues',
                    use_plotly=True
                )
                
                if result:
                    self.log(f"\n✓ Interactive map created: {result}")
                    self.log(f"Open {result} in your web browser to view")
                    messagebox.showinfo("Success", f"Interactive map saved:\n{result}\n\nOpen in web browser to view.")
                    self.end_operation(True)
                else:
                    self.log("✗ Failed to create map (install plotly or folium)")
                    self.end_operation(False, "Plotly/Folium not available")
                
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=create_map, daemon=True).start()
    
    def create_hovmoller_time_lat(self):
        """Create Time-Latitude Hovmöller diagram"""
        if not self._check_data_loaded():
            return
        
        def create_diagram():
            self.start_operation("Creating Hovmöller Diagram")
            try:
                # Use central India longitude band (75°E - 85°E)
                lon_band = (75, 85)
                
                fig = self.analyzer.create_hovmoller_diagram(
                    lon_band=lon_band,
                    output_path='hovmoller_diagram.png'
                )
                
                if fig:
                    self.log(f"\n✓ Hovmöller diagram created")
                    self.log(f"Saved to: hovmoller_diagram.png")
                    
                    # Display in GUI
                    self.figure.clear()
                    canvas_ax = self.figure.add_subplot(111)
                    
                    # Copy the hovmoller plot to GUI
                    data_to_use = self.analyzer.masked_data if self.analyzer.masked_data is not None else self.analyzer.data
                    lon_mask = (self.analyzer.lon >= lon_band[0]) & (self.analyzer.lon <= lon_band[1])
                    lon_indices = np.where(lon_mask)[0]
                    hovmoller_data = np.nanmean(data_to_use[:, :, lon_indices], axis=2)
                    
                    im = canvas_ax.pcolormesh(self.analyzer.lat, self.analyzer.years, hovmoller_data,
                                             cmap='Blues', shading='auto')
                    canvas_ax.set_xlabel('Latitude', fontsize=11, fontweight='bold')
                    canvas_ax.set_ylabel('Year', fontsize=11, fontweight='bold')
                    canvas_ax.set_title(f'Hovmöller Diagram\\n(Averaged over {lon_band[0]}°-{lon_band[1]}° longitude)',
                                       fontweight='bold')
                    
                    cbar = self.figure.colorbar(im, ax=canvas_ax, label='Rainfall (mm)')
                    self.figure.tight_layout()
                    self.canvas.draw()
                    
                    self.end_operation(True)
                else:
                    self.end_operation(False, "Failed to create diagram")
                
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=create_diagram, daemon=True).start()
    
    def create_animation(self):
        """Create animated GIF of rainfall evolution"""
        if not self._check_data_loaded():
            return
        
        response = messagebox.askyesno(
            "Create Animation",
            "This will create an animated GIF showing rainfall evolution over all years.\n"
            "This may take a few minutes.\n\n"
            "Continue?"
        )
        
        if not response:
            return
        
        def create_anim():
            self.start_operation("Creating Animation (this may take a while)")
            try:
                output_path = filedialog.asksaveasfilename(
                    title="Save Animation",
                    defaultextension=".gif",
                    filetypes=[("GIF files", "*.gif"), ("All files", "*.*")]
                )
                
                if not output_path:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                result = self.analyzer.create_rainfall_animation(
                    output_path=output_path,
                    fps=2,
                    dpi=100
                )
                
                if result:
                    self.log(f"\n✓ Animation created: {result}")
                    self.log(f"  Frames: {len(self.analyzer.years)}")
                    self.log(f"  Duration: ~{len(self.analyzer.years)//2} seconds")
                    messagebox.showinfo("Success", f"Animation saved:\n{result}\n\nOpen to view the rainfall evolution!")
                    self.end_operation(True)
                else:
                    self.log("✗ Failed to create animation (Pillow required)")
                    self.end_operation(False, "Animation library not available")
                
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=create_anim, daemon=True).start()
    
    def create_3d_surface(self):
        """Create 3D rainfall surface plot"""
        if not self._check_data_loaded():
            return
        
        def create_surface():
            self.start_operation("Creating 3D Surface")
            try:
                # Use first year as example
                fig = self.analyzer.plot_3d_rainfall_surface(
                    year_index=0,
                    output_path='rainfall_3d_surface.png',
                    elevation=30,
                    azimuth=45
                )
                
                if fig:
                    self.log(f"\n✓ 3D surface created")
                    self.log(f"Saved to: rainfall_3d_surface.png")
                    self.log(f"Year: {self.analyzer.years[0]}")
                    
                    messagebox.showinfo("Success", "3D surface saved to:\nrainfall_3d_surface.png")
                    self.end_operation(True)
                else:
                    self.end_operation(False, "Failed to create 3D surface")
                
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=create_surface, daemon=True).start()
    
    # ==================== EXPORT & REPORTING ====================
    
    def export_results(self):
        """Export all analysis results to files"""
        if not self.results:
            messagebox.showwarning("Warning", "No results to export. Run some analyses first.")
            return
        
        output_dir = filedialog.askdirectory(title="Select Output Directory")
        if not output_dir:
            return
        
        def export():
            self.start_operation("Exporting Results")
            try:
                saved_files = self.analyzer.export_results(self.results, output_dir)
                
                self.log(f"\n=== Export Complete ===")
                self.log(f"Saved {len(saved_files)} files to: {output_dir}")
                for file in saved_files:
                    self.log(f"  - {os.path.basename(file)}")
                
                messagebox.showinfo("Export Complete", 
                                   f"Successfully exported {len(saved_files)} files to:\n{output_dir}")
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Export error: {str(e)}")
                messagebox.showerror("Export Error", str(e))
                self.end_operation(False, str(e))
        
        threading.Thread(target=export, daemon=True).start()
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        if not self.results:
            messagebox.showwarning("Warning", "No results to report. Run some analyses first.")
            return
        
        output_path = filedialog.asksaveasfilename(
            title="Save Report As",
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if not output_path:
            return
        
        def generate():
            self.start_operation("Generating Report")
            try:
                report_path = self.analyzer.generate_analysis_report(self.results, output_path)
                
                self.log(f"\n=== Report Generated ===")
                self.log(f"Saved to: {report_path}")
                
                messagebox.showinfo("Report Generated", 
                                   f"Analysis report saved to:\n{report_path}")
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Report error: {str(e)}")
                messagebox.showerror("Report Error", str(e))
                self.end_operation(False, str(e))
        
        threading.Thread(target=generate, daemon=True).start()
    
    def run_batch_analysis(self):
        """Run all available analyses in batch"""
        if not self._check_data_loaded():
            return
        
        response = messagebox.askyesno(
            "Batch Analysis",
            "This will run all available analyses sequentially.\n"
            "This may take several minutes to complete.\n\n"
            "Continue?"
        )
        
        if not response:
            return
        
        def batch_run():
            self.start_operation("Batch Analysis (Multiple Operations)")
            self.log("\n" + "="*80)
            self.log("STARTING BATCH ANALYSIS")
            self.log("="*80)
            
            analyses = [
                ("Linear Trend", lambda: self.analyzer.calculate_linear_trend(0.95)),
                ("Theil-Sen Slope", lambda: self.analyzer.calculate_theil_sen_slope()),
                ("Anomalies", lambda: self.analyzer.calculate_anomalies()),
                ("K-means Clustering", lambda: self.analyzer.classify_rainfall_regions(5, 'kmeans')),
                ("PCA", lambda: self.analyzer.perform_pca(5)),
                ("Extreme Events", lambda: self.analyzer.detect_extreme_events()),
            ]
            
            total = len(analyses)
            for i, (name, func) in enumerate(analyses):
                self.log(f"\n[{i+1}/{total}] Running {name}...")
                try:
                    result = func()
                    if result is not None:
                        self.results[name.lower().replace(' ', '_')] = result
                        self.log(f"✓ {name} completed")
                    else:
                        self.log(f"✗ {name} failed or cancelled")
                except Exception as e:
                    self.log(f"✗ {name} error: {str(e)}")
                
                # Update progress
                self.update_progress((i + 1) / total * 100)
            
            self.log("\n" + "="*80)
            self.log("BATCH ANALYSIS COMPLETE")
            self.log(f"Results stored: {len(self.results)} analyses")
            self.log("="*80)
            
            messagebox.showinfo("Batch Complete", 
                               f"Completed {total} analyses.\n"
                               f"Results are ready for export.")
            self.end_operation(True)
        
        threading.Thread(target=batch_run, daemon=True).start()
    
    # ==================== CLIMATE RELATIONSHIPS ====================
    
    def run_climate_analysis(self):
        """Run climate relationship analysis - Link rainfall to climate indices"""
        if not self._check_data_loaded():
            return
        
        def analyze():
            self.start_operation("Climate Relationship Analysis")
            try:
                self.analyzer.progress_callback = self.update_progress
                # Generate sample climate data
                n_years = len(self.analyzer.years)
                climate_indices = generate_sample_climate_data(n_years)
                
                results = self.analyzer.analyze_climate_relationships(climate_indices)
                
                if results is None:
                    self.end_operation(False, "Cancelled by user")
                    return
                
                self.results['climate'] = results
                
                self.log(f"\n=== Climate Relationship Analysis ===")
                self.log(f"Random Forest R²: {results['rf_r2']:.4f}")
                self.log(f"XGBoost R²: {results['xgb_r2']:.4f}")
                self.log("\nRandom Forest Feature Importance:")
                for feature, importance in results['rf_feature_importance'].items():
                    self.log(f"  {feature}: {importance:.4f}")
                self.log(f"Identifies which climate indices most affect rainfall")
                
                # Plot feature importance
                self._plot_feature_importance(results['rf_feature_importance'], 
                                             "Random Forest Feature Importance")
                
                self.end_operation(True)
            except Exception as e:
                self.log(f"✗ Error: {str(e)}")
                self.end_operation(False, str(e))
        
        threading.Thread(target=analyze, daemon=True).start()
    
    # ==================== SUMMARY ====================
    
    def show_summary(self):
        """Show dataset summary statistics"""
        if not self._check_data_loaded():
            return
        
        stats = self.analyzer.get_summary_statistics()
        
        self.log("\n=== Dataset Summary ===")
        self.log(f"Shape: {stats['shape']}")
        self.log(f"Years: {stats['years'][0]} - {stats['years'][1]} ({stats['n_years']} years)")
        self.log(f"Longitude: {stats['spatial_extent']['lon_range']}")
        self.log(f"Latitude: {stats['spatial_extent']['lat_range']}")
        self.log(f"\nRainfall Statistics:")
        self.log(f"  Mean: {stats['rainfall']['overall_mean']:.2f} mm")
        self.log(f"  Std: {stats['rainfall']['overall_std']:.2f} mm")
        self.log(f"  Min: {stats['rainfall']['overall_min']:.2f} mm")
        self.log(f"  Max: {stats['rainfall']['overall_max']:.2f} mm")
    
    def plot_yearly_avg(self):
        """Plot yearly average rainfall"""
        if not self._check_data_loaded():
            return
        
        stats = self.analyzer.get_summary_statistics()
        self._plot_time_series(stats['rainfall']['temporal_mean'], 
                              self.analyzer.years,
                              "Annual Average Rainfall over India")
    
    def plot_spatial_mean(self):
        """Plot spatial mean rainfall"""
        if not self._check_data_loaded():
            return
        
        stats = self.analyzer.get_summary_statistics()
        # Use percentile scaling to handle extreme values better
        self._plot_map(stats['rainfall']['spatial_mean'], 
                      "Mean Annual Rainfall (1998-2020)",
                      cmap='Blues', colorbar_label='Rainfall (mm)',
                      use_percentiles=True, percentile_range=(2, 98))
    
    # ==================== PLOTTING UTILITIES ====================
    
    def _get_optimal_contrast_range(self, data, diverging=True):
        """Intelligently determine optimal color range for maximum contrast
        
        Analyzes data distribution and adaptively selects the best upper/lower limits
        to ensure excellent visual contrast without washing out or over-compressing.
        
        Args:
            data: 2D array of values to analyze
            diverging: If True, use symmetric range centered at 0 (for trends/anomalies)
                      If False, use data-driven range (for sequential data)
        
        Returns:
            (vmin, vmax) tuple with optimal range limits for best contrast
        """
        valid_data = data[~np.isnan(data)]
        
        if len(valid_data) == 0:
            return (-1, 1) if diverging else (0, 1)
        
        # Calculate key statistics
        data_min = np.min(valid_data)
        data_max = np.max(valid_data)
        median = np.median(valid_data)
        std = np.std(valid_data)
        
        # Calculate data spread metrics
        iqr = np.percentile(valid_data, 75) - np.percentile(valid_data, 25)
        data_range = data_max - data_min
        
        if diverging:
            # For diverging colormaps (trends, anomalies) - symmetric around zero
            
            # Adaptive percentile selection based on data concentration
            concentration_ratio = iqr / data_range if data_range > 0 else 1
            
            if concentration_ratio < 0.3:
                # Highly concentrated data with outliers - use tighter range
                percentiles = [10, 90]  # Show detail in main data mass
                strategy = "tight (10-90%)"
            elif concentration_ratio < 0.5:
                # Moderately concentrated - balanced approach
                percentiles = [5, 95]  # Standard robust range
                strategy = "balanced (5-95%)"
            elif concentration_ratio > 0.7:
                # Evenly distributed - use wider range
                percentiles = [2, 98]  # Capture more variation
                strategy = "wide (2-98%)"
            else:
                # Default middle ground
                percentiles = [5, 95]
                strategy = "standard (5-95%)"
            
            p_low, p_high = np.percentile(valid_data, percentiles)
            
            # Make symmetric around zero
            max_abs = max(abs(p_low), abs(p_high))
            
            # Ensure minimum contrast (at least 2*std)
            min_range = 2 * std
            if max_abs < min_range:
                max_abs = min_range
                strategy += " + min contrast boost"
            
            vmin, vmax = -max_abs, max_abs
            
            # Log adaptive decision for transparency
            self.log(f"\n  🎨 Adaptive Contrast Optimization:")
            self.log(f"     Data range: [{data_min:.3f}, {data_max:.3f}]")
            self.log(f"     Concentration: {concentration_ratio:.2f} → Strategy: {strategy}")
            self.log(f"     Display range: [{vmin:.3f}, {vmax:.3f}]")
            self.log(f"     Contrast ratio: {(vmax-vmin)/(data_max-data_min):.1%} of full range")
            
        else:
            # For sequential colormaps (mean rainfall, predictions)
            # Use adaptive percentiles based on data distribution
            
            # Check for skewness
            skewness = (median - data_min) / (data_max - data_min) if data_range > 0 else 0.5
            
            if abs(skewness - 0.5) > 0.3:
                # Highly skewed - use wider range to capture tail
                percentiles = [1, 99]
                strategy = "wide (1-99%, skewed data)"
            else:
                # Relatively symmetric - standard range
                percentiles = [2, 98]
                strategy = "standard (2-98%)"
            
            vmin, vmax = np.percentile(valid_data, percentiles)
            
            self.log(f"\n  🎨 Sequential Range: {strategy}")
            self.log(f"     Range: [{vmin:.3f}, {vmax:.3f}]")
        
        return vmin, vmax
    
    def _plot_map(self, data_2d, title, cmap='Blues', vmin=None, vmax=None, colorbar_label='Rainfall (mm)',
                  use_percentiles=False, percentile_range=(2, 98)):
        """Plot spatial map with improved visual clarity and intelligent scaling
        
        Parameters:
        -----------
        use_percentiles : bool
            If True and vmin/vmax not provided, use percentile-based scaling to avoid outlier compression
        percentile_range : tuple
            (lower, upper) percentiles to use for scaling (default: 2nd to 98th percentile)
        """
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        # Intelligent range detection if not specified
        if vmin is None or vmax is None:
            valid_data = data_2d[~np.isnan(data_2d)]
            if len(valid_data) > 0:
                if use_percentiles:
                    # Use percentiles to avoid outlier compression
                    if vmin is None:
                        vmin = np.percentile(valid_data, percentile_range[0])
                    if vmax is None:
                        vmax = np.percentile(valid_data, percentile_range[1])
                    self.log(f"Using percentile range: [{vmin:.3f}, {vmax:.3f}] for better visualization")
                else:
                    # Use full range but warn if too large
                    data_min, data_max = np.nanmin(valid_data), np.nanmax(valid_data)
                    if vmin is None:
                        vmin = data_min
                    if vmax is None:
                        vmax = data_max
                    # Check if range is suspiciously large
                    if (data_max - data_min) > 1000 and 'Rainfall' in colorbar_label:
                        self.log(f"⚠️ Large data range detected: [{data_min:.1f}, {data_max:.1f}]. Consider using percentile scaling.")
        
        # Enhanced plotting with better interpolation for smoother appearance
        im = ax.pcolormesh(self.analyzer.lon, self.analyzer.lat, data_2d,
                          cmap=cmap, vmin=vmin, vmax=vmax, shading='gouraud')  # Changed to gouraud for smoother gradients
        
        if self.analyzer.india_gdf is not None:
            self.analyzer.india_gdf.boundary.plot(ax=ax, edgecolor='black', linewidth=0.8)
        
        ax.set_xlabel('Longitude', fontsize=11, fontweight='bold')
        ax.set_ylabel('Latitude', fontsize=11, fontweight='bold')
        ax.set_title(title, fontweight='bold', fontsize=12, pad=10)
        
        # Add grid for better coordinate reading
        ax.grid(True, linestyle='--', alpha=0.3, linewidth=0.5)
        
        # Enhanced colorbar with better formatting and triangular pointed ends
        cbar = self.figure.colorbar(im, ax=ax, label=colorbar_label, fraction=0.046, pad=0.04, extend='both')
        cbar.ax.tick_params(labelsize=9)
        # Add more ticks for better readability
        if vmin is not None and vmax is not None:
            import matplotlib.ticker as ticker
            cbar.locator = ticker.MaxNLocator(nbins=8)
            cbar.update_ticks()
        
        self.figure.text(0.99, 0.01, WATERMARK_TEXT, fontsize=8, color='gray',
                          ha='right', va='bottom', alpha=0.7, fontstyle='italic')
        self.figure.tight_layout()
        self.canvas.draw()
    
    def _plot_time_series(self, data_1d, years, title):
        """Plot time series"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        ax.plot(years, data_1d, marker='o', linewidth=2, markersize=5)
        
        # Add trend line
        z = np.polyfit(np.arange(len(data_1d)), data_1d, 1)
        p = np.poly1d(z)
        ax.plot(years, p(np.arange(len(data_1d))), 
               linestyle='--', color='red', linewidth=2, label='Trend')
        
        ax.set_xlabel('Year')
        ax.set_ylabel('Rainfall (mm)')
        ax.set_title(title, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.figure.text(0.99, 0.01, WATERMARK_TEXT, fontsize=8, color='gray',
                          ha='right', va='bottom', alpha=0.7, fontstyle='italic')
        self.figure.tight_layout()
        self.canvas.draw()
    
    def _plot_cluster_map(self, labels, n_clusters, title):
        """Plot cluster map with discrete colors"""
        # Use discrete colormap for categorical data
        cmap = plt.get_cmap('tab10', n_clusters)
        
        # Report cluster distribution
        unique, counts = np.unique(labels[~np.isnan(labels)], return_counts=True)
        self.log(f"\nCluster distribution:")
        for cluster_id, count in zip(unique, counts):
            if cluster_id >= 0:  # Skip -1 (masked areas)
                pct = count / np.sum(counts) * 100
                self.log(f"  Cluster {int(cluster_id)}: {count} pixels ({pct:.1f}%)")
        
        self._plot_map(labels, title, cmap=cmap, vmin=-0.5, vmax=n_clusters-0.5, 
                      colorbar_label='Cluster ID')
    
    def _plot_prediction_comparison(self, actual, predicted, title):
        """Plot actual vs predicted"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        x = np.arange(len(actual))
        ax.plot(x, actual, marker='o', label='Actual', linewidth=2)
        ax.plot(x, predicted, marker='s', label='Predicted', linewidth=2)
        
        ax.set_xlabel('Time Index')
        ax.set_ylabel('Rainfall (mm)')
        ax.set_title(title, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        self.figure.text(0.99, 0.01, WATERMARK_TEXT, fontsize=8, color='gray',
                          ha='right', va='bottom', alpha=0.7, fontstyle='italic')
        self.figure.tight_layout()
        self.canvas.draw()
    
    def _plot_feature_importance(self, importance_dict, title):
        """Plot feature importance"""
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        
        features = list(importance_dict.keys())
        importance = list(importance_dict.values())
        
        ax.barh(features, importance, color='steelblue')
        ax.set_xlabel('Importance')
        ax.set_title(title, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        self.figure.text(0.99, 0.01, WATERMARK_TEXT, fontsize=8, color='gray',
                          ha='right', va='bottom', alpha=0.7, fontstyle='italic')
        self.figure.tight_layout()
        self.canvas.draw()
    
    # ==================== HELPER METHODS ====================
    
    def _check_data_loaded(self):
        """Check if data is loaded"""
        if self.analyzer is None:
            messagebox.showwarning("Warning", "Please load data first")
            return False
        return True
    
    def log(self, message):
        """Log message to console"""
        self.log_text.insert(tk.END, message + '\n')
        self.log_text.see(tk.END)
        print(message)


def main():
    """Main entry point"""
    root = tk.Tk()
    app = RainfallAnalysisGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
