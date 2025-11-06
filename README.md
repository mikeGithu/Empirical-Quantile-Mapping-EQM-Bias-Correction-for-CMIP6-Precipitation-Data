# Empirical-Quantile-Mapping-EQM-Bias-Correction-for-CMIP6-Precipitation-Data
Empirical Quantile Mapping (EQM) Bias Correction for CMIP6 Precipitation Data
This repository contains Python scripts for performing bias correction on CMIP6 climate model precipitation datasets using the Empirical Quantile Mapping (EQM) method. The workflow compares historical simulated precipitation data from a General Circulation Model (GCM) with observed precipitation and adjusts the model output so that its statistical distribution better matches observed climate conditions.

Key Features
Loads and processes NetCDF rainfall datasets using xarray.

Implements Empirical Cumulative Distribution Function (ECDF) based Quantile Mapping.

Supports grid-wise correction for spatial datasets.

Generates bias-corrected precipitation outputs in NetCDF format.

Includes performance evaluation using:

RMSE

Bias

Correlation (R, R²)

Nash–Sutcliffe Efficiency (NSE)

Percent Bias (PBIAS)

Provides CDF comparison plots for visualizing improvement after correction.

Use Case
This method is useful in climate impact studies, especially for hydrology, agriculture, and water resource analysis, where raw climate model outputs need correction before being used in simulations or decision-making.

Dependencies
numpy

pandas

xarray

scipy

statsmodels

matplotlib

scikit-learn

tqdm 
