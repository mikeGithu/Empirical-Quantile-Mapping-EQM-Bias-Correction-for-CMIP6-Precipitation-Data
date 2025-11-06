#!/usr/bin/env python
# coding: utf-8

# In[71]:


import numpy as np
import pandas as pd
from statsmodels.distributions.empirical_distribution import ECDF
from scipy.stats import gamma, norm
from scipy.signal import detrend
import xarray as xr
import os
import matplotlib.pyplot as plt
from scipy.stats import gamma
from tqdm import tqdm
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr


# In[87]:


os.chdir(r"D:\PAU document\Thesis\Analysis\CMIP6 data\MPI-ESM1-2-LR\Historical\adaptor.esgf_wps.retrieve-1683528325.2682948-24886-15-1b4772a7-d6b0-4f52-9e62-5f25a6f8e7cc")
cwd=os.getcwd()
cwd


# In[88]:


# 3. Define Empirical Quantile Mapping function
def empirical_quantile_mapping(obs, sim):
    """
    Apply Empirical Quantile Mapping (EQM) to match the distribution of sim to obs.
    Returns the corrected simulation values.
    """
    valid_mask = ~np.isnan(obs) & ~np.isnan(sim)
    if np.sum(valid_mask) < 10:
        return sim  # fallback for insufficient data

    obs_clean = obs[valid_mask]
    sim_clean = sim[valid_mask]

    sim_cdf = ECDF(sim_clean)
    sim_probs = sim_cdf(sim) * 100  # percentiles

    obs_quantiles = np.nanpercentile(obs_clean, sim_probs)

    return obs_quantiles


# In[89]:


# 4. Define EQM bias correction procedure
def eqm_bias_correction(obs_ds, gcm_ds, varname="pr"):
    obs = obs_ds[varname]
    sim = gcm_ds[varname]

    if len(sim.shape) == 1 or (sim.shape[1] == 1 and sim.shape[2] == 1):
        corrected = np.full(sim.shape, np.nan)
        for month in range(1, 13):
            month_mask = sim['time.month'] == month
            corrected[month_mask] = empirical_quantile_mapping(
                obs.sel(time=month_mask).values,
                sim.sel(time=month_mask).values
            )
        return xr.Dataset({f"{varname}_corrected": (["time"], corrected)},
                          coords={"time": sim["time"]})
    else:
        time, lat_len, lon_len = sim.shape
        corrected_data = np.full((time, lat_len, lon_len), np.nan)

        print("Applying EQM grid-wise by month...")
        for i in tqdm(range(lat_len)):
            for j in range(lon_len):
                for month in range(1, 13):
                    mask = sim['time.month'] == month
                    obs_series = obs[:, i, j].sel(time=mask).values
                    sim_series = sim[:, i, j].sel(time=mask).values

                    if np.all(np.isnan(obs_series)) or np.all(np.isnan(sim_series)):
                        continue

                    corrected = empirical_quantile_mapping(obs_series, sim_series)
                    corrected_data[mask, i, j] = corrected

        corrected_ds = xr.Dataset(
            {f"{varname}_corrected": (["time", "lat", "lon"], corrected_data)},
            coords={
                "time": sim["time"],
                "lat": sim["lat"],
                "lon": sim["lon"]
            }
        )
        return corrected_ds


# In[90]:


# 2. Load datasets
obs_ds = xr.open_dataset("D:\\PAU document\\Thesis\\Analysis\\Row Data\\pr_Lake_tana_19830101_20131231_month.nc")
gcm_ds = xr.open_dataset("D:\PAU document\\Thesis\\Analysis\\CMIP6 data\\MPI-ESM1-2-LR\\Historical\\adaptor.esgf_wps.retrieve-1683528325.2682948-24886-15-1b4772a7-d6b0-4f52-9e62-5f25a6f8e7cc\\Int_pr_day_MPI-ESM1-2-LR_historical_r1i1p1f1_gn_19500101-20141231_month.nc")


# In[91]:


gcm_ds


# In[92]:


# 3. Select time period: 1983-01-01 to 2013-12-31
start_date = '1983-01-01'
end_date = '2013-12-31'

obs_rain = obs_ds['pr'].sel(time=slice(start_date, end_date))
gcm_rain = gcm_ds['pr_interp'].sel(time=slice(start_date, end_date))


# In[93]:


# 4. Check data dimensions
print("Observed shape:", obs_rain.shape)
print("GCM shape:", gcm_rain.shape)


# In[94]:


if len(gcm_rain.shape) == 1 or (gcm_rain.shape[1] == 1 and gcm_rain.shape[2] == 1):
    obs_vals = obs_rain.values.flatten()
    gcm_vals = gcm_rain.values.flatten()
    corrected_vals = eqm_bias_correction(obs_ds={'pr': obs_rain}, gcm_ds={'pr': gcm_rain})['pr_corrected'].values

    corrected_ds = xr.Dataset({
        'pr_corrected': (['time'], corrected_vals)
    }, coords={'time': gcm_rain['time']})

else:
    corrected_ds = eqm_bias_correction(
        obs_ds={"pr": obs_rain},
        gcm_ds={"pr": gcm_rain},
        varname="pr"
    )

    corrected_data = corrected_ds['pr_corrected'].values


# In[95]:


# Save to NetCDF9
corrected_ds.to_netcdf("corr_Int_pr_MPI-ESM1-2-LR_historical_r1i1p1f1_gn_19500101-20141231_month.nc")
print("corr_Int_pr_MPI-ESM1-2-LR_historical_r1i1p1f1_gn_19500101-20141231_month.nc")


# In[96]:


# 8. Evaluation - CDF Plot
def plot_cdf(obs_ds, gcm_ds, corrected_ds, title="CDF Comparison"):
    plt.figure(figsize=(8, 6))
    obs = obs_ds[~np.isnan(obs_ds)]
    gcm = gcm_ds[~np.isnan(gcm_ds)]
    corrected = corrected_ds[~np.isnan(corrected_ds)]

    obs_sorted = np.sort(obs)
    gcm_sorted = np.sort(gcm)
    corr_sorted = np.sort(corrected)

    cdf_obs = np.linspace(0, 1, len(obs_sorted))
    cdf_gcm = np.linspace(0, 1, len(gcm_sorted))
    cdf_corr = np.linspace(0, 1, len(corr_sorted))

    plt.plot(obs_sorted, cdf_obs, label='Observed', linewidth=2)
    plt.plot(gcm_sorted, cdf_gcm, label='Historical', linestyle='--')
    plt.plot(corr_sorted, cdf_corr, label='Corrected GCM', linestyle=':')
    plt.xlabel("Precipitation (mm/day)")
    plt.ylabel("Cumulative Probability")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# In[97]:


# 9. Evaluation - Metrics
def compute_metrics(obs_ds, gcm_ds, corrected_ds):
    obs = obs_ds[~np.isnan(obs_ds)]
    gcm = gcm_ds[~np.isnan(gcm_ds)]
    corrected = corrected_ds[~np.isnan(corrected_ds)]

    min_len = min(len(obs), len(gcm), len(corrected))
    obs = obs[:min_len]
    gcm = gcm[:min_len]
    corrected = corrected[:min_len]

    def nse(sim, obs):
        return 1 - np.sum((obs - sim)**2) / np.sum((obs - np.mean(obs))**2)

    def pbias(sim, obs):
        return 100.0 * np.sum(sim - obs) / np.sum(obs)

    rmse_raw = np.sqrt(mean_squared_error(obs, gcm))
    rmse_corr = np.sqrt(mean_squared_error(obs, corrected))

    bias_raw = np.mean(gcm - obs)
    bias_corr = np.mean(corrected - obs)

    corr_raw = pearsonr(obs, gcm)[0]
    corr_corr = pearsonr(obs, corrected)[0]

    r2_raw = corr_raw ** 2
    r2_corr = corr_corr ** 2

    nse_raw = nse(gcm, obs)
    nse_corr = nse(corrected, obs)

    pbias_raw = pbias(gcm, obs)
    pbias_corr = pbias(corrected, obs)

    print(f"Raw GCM - RMSE: {rmse_raw:.3f}, Bias: {bias_raw:.3f}, Corr: {corr_raw:.3f}, R²: {r2_raw:.3f}, NSE: {nse_raw:.3f}, PBIAS: {pbias_raw:.2f}%")
    print(f"Corrected - RMSE: {rmse_corr:.3f}, Bias: {bias_corr:.3f}, Corr: {corr_corr:.3f}, R²: {r2_corr:.3f}, NSE: {nse_corr:.3f}, PBIAS: {pbias_corr:.2f}%")


# In[98]:


# 10. Performance Evaluation
if len(gcm_rain.shape) == 1 or (gcm_rain.shape[1] == 1 and gcm_rain.shape[2] == 1):
    compute_metrics(obs_vals, gcm_vals, corrected_vals)
    plot_cdf(obs_vals, gcm_vals, corrected_vals, title="CDF - Single Grid Point")

else:
    print("Evaluating performance on sample grid cell (center)...")
    mid_lat = gcm_rain.shape[1] // 2
    mid_lon = gcm_rain.shape[2] // 2

    obs = obs_rain[:, mid_lat, mid_lon].values
    gcm = gcm_rain[:, mid_lat, mid_lon].values
    corrected = corrected_data[:, mid_lat, mid_lon]

    compute_metrics(obs, gcm, corrected)
    plot_cdf(obs, gcm, corrected, title="CDF - Central Grid Point - MPI-ESM1-2-LR")


# In[ ]:




