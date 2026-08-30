# 🌧️ IMERG GPM Rainfall Pattern Analysis System for India (1998–2020)

An end-to-end, GPU-accelerated Geospatial & Machine Learning Framework designed to analyze, visualize, and forecast precipitation dynamics across India using NASA GPM IMERG satellite data.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Enabled-green.svg)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-lightgrey.svg)
![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)

---

## 📌 Project Overview

This repository provides a comprehensive platform for high-resolution spatiotemporal rainfall analysis across India's meteorological subdivisions. Combining NetCDF satellite observations from NASA's Integrated Multi-satellitE Retrievals for GPM (IMERG) with modern Machine Learning & Deep Learning architectures, this tool allows researchers, meteorologists, and data scientists to evaluate historical climate patterns, detect precipitation trends, and generate accurate localized forecasts.

---

## ✨ Key Features & Capabilities

- 🛰️ **Satellite Data Processing**: Parses and processes multi-decadal NetCDF/HDF5 satellite datasets (1998–2020) with spatial subsetting and gridded aggregation.
- 🗺️ **Subdivision & Shapefile Integration**: Custom spatial boundary masking utilizing GIS shapefiles (`MeteorologicalSubDivisions.shp` / GeoJSON) tailored for Indian climate subdivisions.
- 🤖 **Machine Learning & Deep Learning Models**:
  - **Scikit-Learn**: Random Forest Regressor & Agglomerative Clustering for regional pattern classification.
  - **XGBoost**: Gradient Boosted Trees optimized for temporal precipitation regression.
  - **TensorFlow / Keras**: Deep Neural Networks with RTX 4070 GPU hardware acceleration, automatic mixed precision (`mixed_float16`), and memory growth configurations.
- 📊 **Interactive GUI Application**: Built with `Tkinter` and `Matplotlib` featuring responsive controls, multithreaded background computation (`loky` / `multiprocessing`), interactive map views, and custom metric plotting.
- 🔍 **Missing Data Diagnostics**: Specialized missing month identification and sequence validation script (`missing_months.py`) for multi-year satellite data integrity checks.
- 📓 **Exploratory Notebooks**: Detailed step-by-step analytical workflow provided in Jupyter Notebook format (`explain.ipynb`).

---

## 🛠️ Architecture & Project Structure

```text
Rainfall Pattern Analysis/
├── Data/                             # Raw & Subsampled IMERG GPM NetCDF/HDF5 Data
├── Missing months finder/
│   └── missing_months.py             # Diagnostic tool for dataset coverage checks
├── Rainfall Pattern Analysis V3/
│   ├── gui.py                        # Desktop GUI frontend application
│   ├── rainfall_analysis.py          # Core ML/DL engine, data pipelines, & model logic
│   └── explain.ipynb                 # Interactive Jupyter notebook analysis
├── Data from 1998 to 2020.jpeg       # Sample output visualization preview
├── sd_boundary.json                  # Subdivision boundary GeoJSON configuration
├── subset_GPM_3IMERGM_...txt        # GPM IMERG subset manifest
├── .gitignore                        # Git exclusion rules for large datasets
└── README.md                         # Project documentation
```

---

## 🚀 Quick Start & Installation

### 1. Prerequisites
Ensure you have **Python 3.9+** installed along with Git.

### 2. Clone the Repository
```bash
git clone https://github.com/AyushTheKingSiddha/Rainfall-Pattern-Analysis.git
cd Rainfall-Pattern-Analysis
```

### 3. Install Dependencies
Create a virtual environment and install the required Python packages:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install numpy pandas netCDF4 matplotlib seaborn scipy scikit-learn xgboost tensorflow
```

---

## 💻 Usage Instructions

### Running the Desktop GUI App
To launch the interactive dashboard:
```bash
cd "Rainfall Pattern Analysis V3"
python gui.py
```

### Running Missing Data Finder
To inspect missing satellite months across custom dataset directories:
```bash
python "Missing months finder/missing_months.py"
```

---

## 📊 Sample Visualizations

The framework exports detailed trend analysis, subdivisional heatmaps, and annual precipitation graphs across India's meteorological boundaries:

| Annual Rainfall Trend Analysis (1998–2020) |
|:---:|
| ![Rainfall Pattern Analysis](Data%20from%201998%20to%202020.jpeg) |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page or submit a pull request.

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more details.
