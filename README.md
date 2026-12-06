# Code for Hase et al.

This repository contains the main custom code used in the study by Hase et al., submitted to *Global Change Biology*.

The scripts cover the principal analyses used to generate the main results of the study: daily Himawari EVI2 compositing, temporal smoothing, crop phenology and cropping-intensity detection, drought analysis, GPP estimation, counterfactual GPP experiments and Shapley attribution, and the MODIS comparisons used to assess the effect of polar-orbiting sampling.

Figure-formatting and plotting scripts are not included because they do not affect the analytical results.

## Overview of the workflow

The Himawari analysis chain is:

1. Himawari sub-daily observations → daily EVI2 composite (`01`)
2. Daily EVI2 → LOWESS-smoothed EVI2 time series (`02`)
3. Smoothed EVI2 → heading, planting, and harvesting dates (`03`)
4. Phenological dates → annual crop cycles and cropping intensity (`04`)
5. MSWEP precipitation → regional SPI-3 (`05`)
6. EVI2 → FPAR → GPP (`06`)
7. Counterfactual GPP experiments (`07`) → annual regional driver statistics (`08`) → Shapley attribution of GPP variability (`09`, using the counterfactual outputs from `07`)

Three MODIS comparisons are run alongside that chain:

8. MODIS site-level EVI2 → phenology comparison with Himawari (`10`)
9. Region-wide MODIS EVI2 → FPAR → GPP, using `02` and `06` without modification
10. MCD15A2H 8-day FPAR export (`00`) → reprojection and smoothing (`11`) → region-wide MODIS GPP (`12`)

## Scripts

### `00_MCD15_GEE.js`

Google Earth Engine script that exports MCD15A2H 8-day FPAR over the study domain.

One GeoTIFF is exported per 8-day compositing period, named `MCD15_FPAR_<YYYYMMDD>.tif`, where `<YYYYMMDD>` is the start date of the period. This is the naming expected by `11_MCD15_FPAR_preprocess.py`.

Quality screening retains only retrievals from the main radiative-transfer algorithm and discards contaminated pixels:

- `FparLai_QC` bits 5–7 (SCF_QC) must be 0 or 1;
- `FparExtra_QC` flags for snow/ice, cirrus, internal cloud, and cloud shadow must all be clear.

Main settings:

```javascript
var YEAR = 2016;                   // edited once per year
var PRODUCT = 'MCD15A2H';          // 'MCD15A2H' (Terra+Aqua) or 'MOD15A2H' (Terra)
var REGION = ee.Geometry.Rectangle([92.0, -9.0, 127.0, 23.0]);
var SCALE = 500;                   // native FPAR resolution, m
var FPAR_SCALE_FACTOR = 0.01;      // stored integer -> fraction
```

The script is run once per year by editing `YEAR` and starting the tasks from the Earth Engine Tasks tab.

---

### `01_EVI2_composite.py`

Generates daily Himawari EVI2 composites from sub-daily observations.

For each pixel:

- invalid observations are removed using cloud, aerosol, reflectance, and physical-range filters;
- valid observations are ranked by NDVI;
- EVI2 values corresponding to the upper 10% of valid NDVI observations are averaged.

Input daily arrays are assumed to have shape:

```text
(36, 3200, 3500)
```

The output is one daily EVI2 composite with shape:

```text
(3200, 3500)
```

The script processes 2016–2024.

---

### `02_Loess_EVI2.py`

Applies LOWESS smoothing to daily EVI2 time series over cropland pixels.

Main parameter:

```python
LOWESS_SPAN_DAYS = 69
LOWESS_SPAN = LOWESS_SPAN_DAYS / 365
```

The annual 365-day series uses a nominal 69-day span (frac = 69/365), matching the approximate temporal span of the 730-day crop-cycle detection in `03` (frac = 0.095). Missing values are linearly interpolated before smoothing.

The output is an annual smoothed EVI2 time series for each pixel.

---

### `03_Extract_cropping_cycle.py`

Detects crop phenological events from two consecutive years of smoothed EVI2 observations.

The detected events are:

```text
1 = heading date
2 = planting date
3 = harvesting date
```

Two years are analyzed together so that crop cycles close to calendar-year boundaries can be identified with temporal context.

The minimum distances from a heading date depend on the total number of headings detected in the two-year series:

| Headings in two years | Planting: local minimum | Planting: inflection | Harvest: inflection |
|---|---:|---:|---:|
| 1–2 | at least 50 days before | at least 55 days before | at least 25 days after |
| 3–4 | at least 45 days before | at least 50 days before | at least 20 days after |
| 5 or more | at least 40 days before | at least 45 days before | at least 15 days after |

The two-year daily EVI2 series is interpolated and LOWESS-smoothed with frac = 0.095 (approximately 69 days). The heading threshold is the larger of 0.4 and the mean smoothed EVI2 over the two-year series; adjacent candidates less than 60 days apart are merged. The nearest eligible planting candidate is chosen from local minima and inflection points. Harvesting is assigned to the earliest eligible subsequent inflection point, bounded by the planting date preceding the next heading when that planting date occurs after the current heading. The submitted implementation detects changes of sign in the second difference and does not explicitly filter inflection points by the sign of the first difference. These are minimum lags, not maximum search-window lengths. 

---

### `04_Extract_DOY.py`

Extracts annual crop-cycle dates from the two-year phenology-event arrays.

For each heading date, the script identifies the nearest preceding planting date and nearest subsequent harvesting date from the event array generated by `03`. A missing planting date precludes counting a cycle; the original convention of counting a cycle with a planting date but missing harvest is retained.

Crop cycles are assigned to a calendar year according to the planting date.

The first-year layer of each consecutive-year pair is used for annual cropping intensity (e.g., 2023 uses the first layer of the 2023–2024 pair). Pixel-years with zero or at least four detected cycles are excluded from the cropping-intensity analyses.

The script outputs:

```text
Ddate_<year>_<year+1>.flt
Tdate_<year>_<year+1>.flt
Hdate_<year>_<year+1>.flt
Num_<year>_<year+1>.flt
```

`Num` represents annual cropping intensity, i.e., the number of detected crop cycles.

---

### `05_spi3_calculation.py`

Calculates regional 3-month Standardized Precipitation Index (SPI-3) from monthly MSWEP precipitation.

Study period:

```text
1981–2024
```

Reference period:

```text
1991–2020
```

SPI-3 is calculated by:

1. computing 3-month accumulated precipitation;
2. fitting a gamma distribution separately for each calendar month during the reference period;
3. converting cumulative probabilities to the standard normal distribution.

SPI-3 is calculated separately for:

- Irrawaddy
- Chao Phraya
- Mekong
- Java

---

### `06_GPP_calculation.py`

Calculates daily and annual cropland FPAR and GPP from Himawari-derived EVI2.

FPAR is calculated using pixel-wise minimum–maximum scaling of EVI2 over 2016–2023:

```text
FPAR = (EVI2 - EVI2_min) / (EVI2_max - EVI2_min)
```

FPAR is constrained to the range 0–1.

GPP is calculated using a MOD17-type light-use-efficiency model:

```text
GPP = PAR × FPAR × epsilon
```

where:

```text
epsilon = epsilon_max × f(Tmin) × f(VPD)
```

Main cropland parameters:

```python
EPSILON_MAX = 0.001044  # kg C MJ-1
TMIN_MIN = -8.0         # deg C; f(Tmin) = 0 at or below
TMIN_MAX = 12.02        # deg C; f(Tmin) = 1 at or above
VPD_MIN = 650.0         # Pa;    f(VPD)  = 1 at or below
VPD_MAX = 4300.0        # Pa;    f(VPD)  = 0 at or above
PAR_FRACTION = 0.45
```

The analysis period is 2016–2023.

---

### `07_GPP_counterfactual.py`

Performs the counterfactual GPP experiments used to attribute interannual GPP variability and calculates annual regional driver statistics for the Irrawaddy, Chao Phraya, Mekong, and Java study regions.

Both year-specific and climatological EVI2 are converted to FPAR using the same pixel-wise minimum–maximum bounds over 2016–2023 as in `06_GPP_calculation.py`. Existing bounds from `06` can be reused if available and compatible; otherwise, they are calculated from the EVI2 time series.

The four drivers are:

```text
PAR
FPAR
Tmin
VPD
```

For each pixel and day of year, 2016–2023 climatologies of PAR, EVI2, Tmin, and VPD are calculated. The temperature and VPD constraints are derived from the corresponding year-specific or climatological meteorological values using the light-use-efficiency model described under `06`.

For every target year, GPP is then calculated for all:

```text
2^4 = 16
```

combinations in which each driver is either year-specific or fixed to its 2016–2023 day-of-year climatology.

The bitmask is:

```text
PAR  = 1
FPAR = 2
Tmin = 4
VPD  = 8
```

Therefore:

```text
mask 0  = all drivers use climatological values
mask 15 = all drivers use target-year values
mask 13 = only FPAR is fixed to its climatology
```

The individual fixed-driver experiments compare mask 15 with masks 14, 13, 11, and 7 for PAR, FPAR, Tmin, and VPD, respectively.

Within each year, all 16 simulations use the same valid pixel-days. Regional means are weighted by pixel area over cropland pixels with valid annual GPP in all years and simulations. The climatological baseline is evaluated on the matched valid days and may therefore differ among years if data availability differs.

Annual driver means and spatial standard deviations are calculated for the same common pixels. The temperature and VPD constraints are calculated for each valid pixel-day before temporal and spatial averaging.

Usage (run separately for `Irrawaddy`, `ChaoPhraya`, `Mekong`, and `Java`):

```text
python 07_GPP_counterfactual.py Java --indir ./indir --outdir ./outdir
```

The default input directory contains daily smoothed EVI2 (`LOESS_EVI2_<year>.flt`), daily meteorological grids (`<YYYYDDD>.srad.SE.flt`, `<YYYYDDD>.tmp.SE.flt`, and `<YYYYDDD>.vpd.SE.flt`), `SE.tif`, and `<region>_mask.tif`. Separate input directories can be specified using the command-line options.

EVI2 is stored as int16 with a scale factor of 0.0001. The default raw climate readers assume little-endian signed int32 for solar radiation and signed int16 for Tmin and VPD. Confirm the binary data types, byte order, and source grid dimensions against the actual input files before running. The original readers can alternatively be used with `--setting-dir` if `Setting.py` is available. The EVI2 and climate inputs must use consistent day-of-year indexing, including leap-day handling.

Use a new output directory for the pixel-wise minimum–maximum experiment to avoid mixing results from different scaling methods. Existing primary outputs are protected unless `--force` is specified.

Main outputs:

```text
<name>_pixel_counterfactual_fixed.csv          regional annual GPP for all 16 simulations
<name>_FPAR_and_Climate_annual_fixed.csv       annual regional driver statistics
<name>_counterfactual_GPP_<year>.npy          annual pixel-level GPP, shape (16, n_pixels)
<name>_counterfactual_metadata.npz            pixel indices, scaling bounds and validity metadata
```

The CSV and NPY files are used by `08` and `09`, respectively. The counterfactual CSV also includes spatial standard deviations, including the standard deviation of the pixel-wise difference between the all-year-specific and fixed-FPAR simulations.

---

### `08_annual_FPAR_climate.py`

Exports annual regional driver statistics from the results generated by `07_GPP_counterfactual.py`.

The reported variables are:

- FPAR
- PAR (annual mean daily PAR)
- minimum temperature (Tmin)
- VPD (Pa)
- temperature constraint (`TMINscalar`)
- VPD constraint (`VPDscalar`)

The script retains the pixel-wise minimum–maximum FPAR scaling, matched valid pixel-days, and common cropland pixels used in `07`. The constraints have already been calculated daily at the pixel level before averaging.

No raw satellite or meteorological data are reread, and no additional FPAR scaling or GPP simulation is performed.

Usage:

```text
python 08_annual_FPAR_climate.py Java --indir ./outdir --outdir ./outdir
```

Input:

```text
<name>_FPAR_and_Climate_annual_fixed.csv
```

Output:

```text
<name>_annual_drivers.csv
```

The output includes annual regional means, spatial standard deviations, and validity information for 2016–2023.

---

### `09_Shapley_bootstrap.py`

Calculates the Shapley contributions of PAR, FPAR, Tmin, and VPD using the 16 counterfactual GPP simulations generated by `07_GPP_counterfactual.py`.

For each year, the Shapley values are exactly additive:

```text
ΔGPP =
Shapley_PAR +
Shapley_FPAR +
Shapley_Tmin +
Shapley_VPD
```

where:

```text
ΔGPP =
GPP(target-year drivers) -
GPP(all-climatological drivers)
```

Only cropland pixels valid in all years and all 16 simulations are included. Regional means are weighted by pixel area. Because the Shapley operator is linear, the Shapley values of the regional means equal the area-weighted regional means of the pixel-level Shapley values. The contributions are calculated using a fixed Shapley coefficient matrix.

The reported measure of each driver's contribution to interannual variability is the standard deviation (ddof = 1) of its regional-mean Shapley contribution across 2016–2023, in g C m-2 yr-1. These standard deviations do not form an additive decomposition of GPP variance.

A squared-contribution share is also written to the output for reference:

```text
share_i = phi_i^2 / sum(phi^2)
```

This is a descriptive, year-specific measure rather than a share of interannual GPP variance.

Uncertainty is estimated by a paired pixel bootstrap: one pixel resample per replicate is applied to all years and all 16 counterfactuals simultaneously, preserving their dependence across years and simulations.

Usage and defaults:

```text
python 09_Shapley_bootstrap.py --name Java --indir ./outdir --outdir ./outdir

--n_boot    2000   bootstrap replicates
--target_n  0      pixels drawn per replicate; 0 means the full sample size
--seed      0
--ci_low    2.5
--ci_high   97.5
```

Inputs (from `07`):

```text
<name>_counterfactual_GPP_<year>.npy
<name>_counterfactual_metadata.npz
```

Outputs:

```text
<name>_shapley_by_year.csv       phi and share per year, with intervals
<name>_shapley_interannual.csv   SD of phi across years, with intervals
<name>_shapley_boot.npz          bootstrap replicates
```

---

### `10_MODIS_site_analysis.py`

Performs the site-level MODIS analysis used for the phenology comparison with Himawari (Fig. 2a,b).

Daily MODIS Terra and Aqua surface reflectances were processed in Google Earth Engine for the two representative sites, and the exported daily EVI2 time series are used as the input to this script.

Expected CSV columns:

```text
year
doy
evi2
```

The script:

1. reconstructs the daily MODIS EVI2 time series for 2016–2023;
2. interpolates missing observations;
3. applies LOWESS smoothing to two-year windows;
4. applies the same crop-phenology detection procedure used for Himawari;
5. outputs smoothed EVI2 and detected phenological dates.

This script covers the site-level phenology comparison only. The two region-wide MODIS comparisons are described below.

---

### Region-wide MODIS EVI2-based GPP (no separate code)

The region-wide MODIS EVI2-based estimate of FPAR and GPP requires no additional scripts. Daily MOD09GA/MYD09GA EVI2, exported from Google Earth Engine on the analysis grid, is passed through `02_Loess_EVI2.py` and `06_GPP_calculation.py` unchanged, with the same LOWESS span, the same pixel-wise minimum–maximum FPAR scaling, the same light-use-efficiency parameters, and the same daily meteorological forcing as the Himawari estimate.

Using the same processing and LUE framework reduces methodological differences, but the comparison does not isolate temporal sampling from other sensor and input-data differences.

---

### `11_MCD15_FPAR_preprocess.py`

Reprojects the MCD15A2H 8-day FPAR exported by `00_MCD15_GEE.js` onto the AHI analysis grid and applies LOESS smoothing.

Reprojection uses overlap-weighted averaging (`Resampling.average`) of valid 500-m source FPAR pixels contributing to each 0.01° AHI grid cell. Missing and out-of-range source values are excluded before averaging.

Main settings:

```python
NY, NX = 3200, 3500      # analysis grid
RES = 0.01               # degrees
RESAMPLING = Resampling.average
FILL_SINGLE_MISSING_SLOT = True   # interpolate a slot whose neighbours both exist
MIN_FINITE_SLOTS = 3              # pixels with fewer valid slots are excluded
```

Usage:

```text
python 11_MCD15_FPAR_preprocess.py 2018
python 11_MCD15_FPAR_preprocess.py 2018 --frac_days 69 --n_jobs 16
```

The default nominal LOESS span of 69 days matches the nominal temporal span used for the AHI series in `02_Loess_EVI2.py`; the exact number of observations differs with the temporal resolution of each input series.

If an entire 8-day file is missing between two available files, the neighboring values are averaged where both are valid, or the single valid neighbor is used. Remaining pixel-level gaps are linearly interpolated before LOWESS; edge gaps use the nearest valid endpoint. Pixels with fewer than three finite slots are excluded. LOWESS uses no robustifying iterations by default, and smoothed values are clipped to 0–1.

Outputs include reprojected FPAR, gap-filling flags, smoothed 8-day FPAR, and an auxiliary linearly interpolated daily FPAR series. Script `12` uses the smoothed **8-day** array, holding each value constant over its compositing period. Run `11` again with `--force_reproject` after changing the resampling method, and then rerun `12`.

---

### `12_MCD15_GPP_calculation.py`

Calculates daily and annual cropland GPP from the MODIS 8-day FPAR produced by `11_MCD15_FPAR_preprocess.py`.

This is the MODIS counterpart of `06_GPP_calculation.py`. The light-use-efficiency model, its parameters, and the daily meteorological forcing are identical; only the FPAR source differs.

```python
MIN_VALID_DAYS = 330     # below this, the annual total is set to NaN
```

Pixels whose valid-day count falls below this threshold are set to NaN in the annual output, so that partially sampled years are not reported as annual totals.

Usage:

```text
python 12_MCD15_GPP_calculation.py 2018
```

## Spatial aggregation

Regional averages and class fractions are area-weighted, accounting for the latitudinal variation in grid-cell area. The weights are restricted to valid pixels for each analysis. Area fractions use the sum of class-specific pixel areas divided by the sum of all eligible pixel areas; regional GPP totals are calculated by summing GPP per unit area multiplied by pixel area. The regional aggregation and Shapley scripts must use the same weights.

## Input data

The scripts require the datasets described in the Data Availability section of the manuscript.

Major input datasets include:

- Himawari-8/9 AHI surface reflectance products;
- MODIS Terra and Aqua surface reflectance products (MOD09GA and MYD09GA);
- MODIS combined Terra+Aqua FPAR (MCD15A2H, Collection 6.1);
- ERA5 meteorological data;
- MSWEP precipitation;
- land-cover data;
- regional masks used for the four study regions.

Large satellite and climate datasets are not included in this repository.

Derived cropping-intensity products generated in the study are archived separately as described in the manuscript Data Availability statement.

The MODIS daily site-level EVI2 time series were exported from Google Earth Engine and can be provided with the code repository because they are small derived input files.

## File paths

The scripts contain placeholder input/output directories such as:

```python
Path("/path/to/...")
```

These paths should be modified for the user's local environment. In `11_MCD15_FPAR_preprocess.py` and `12_MCD15_GPP_calculation.py` they can also be set through environment variables (`LANDCOVER_PATH`, `OUTDIR`, `SRAD_DIR`, `TMIN_DIR`, `VPD_DIR`).

All scripts assume that input arrays have already been aligned to the common study grid where applicable.

## Python environment

The main Python dependencies are:

```text
numpy
pandas
scipy
statsmodels
rasterio
tifffile
joblib
tqdm
```

These are listed in `requirements.txt`. `00_MCD15_GEE.js` runs in the Google Earth Engine code editor and requires no local Python environment.

## Reproducibility notes

When changing the smoothing span, regenerate the annual smoothed EVI2, the multiyear EVI2 scaling bounds, FPAR and GPP for each sensor, and all counterfactual and Shapley outputs. Use separate output directories or explicitly invalidate old caches. The MCD15A2H preprocessing must likewise be rerun with the selected span before GPP calculation. Do not combine products generated using different smoothing spans.

The repository contains the custom analytical code associated with the main conclusions of the study.

Routine file-format conversion, data-download operations, and figure-formatting scripts are not included unless they directly affect the reported analytical results.

Google Earth Engine was used for all MODIS data preparation. The MCD15A2H export is scripted here as `00_MCD15_GEE.js`. The MOD09GA/MYD09GA EVI2 exports, both site-level and region-wide, were performed in the Earth Engine code editor; the site-level output CSV files are provided as input to `10_MODIS_site_analysis.py`, and the region-wide daily EVI2 is read directly by `02_Loess_EVI2.py`.

No MODIS-specific implementation of the smoothing or light-use-efficiency steps exists, and none is intended: the region-wide MODIS EVI2 estimate reuses `02` and `06` to maintain the same processing framework; differences in the input observations and sensor-specific scaling bounds remain.

## Execution order

Scripts are numbered in the order in which they are run within each analysis chain. Within the Himawari chain, `01` through `04` are sequential, and the GPP analyses run in the order `06` through `09`. The SPI-3 calculation (`05`) is independent of the GPP analyses:

```text
01_EVI2_composite.py
        ↓
02_Loess_EVI2.py
        ↓
03_Extract_cropping_cycle.py
        ↓
04_Extract_DOY.py
```

```text
05_spi3_calculation.py     (independent)

06_GPP_calculation.py
        ↓
07_GPP_counterfactual.py
        ↓
08_annual_FPAR_climate.py
        ↓
09_Shapley_bootstrap.py
```

For each study region, run `07`, `08`, and `09` in that order:

```text
python 07_GPP_counterfactual.py Java --indir ./indir --outdir ./outdir
python 08_annual_FPAR_climate.py Java --indir ./outdir --outdir ./outdir
python 09_Shapley_bootstrap.py --name Java --indir ./outdir --outdir ./outdir
```

Both `08` and `09` read outputs from `07`; `09` does not require the CSV exported by `08`.

The MODIS comparisons run independently of the Himawari chain:

```text
10_MODIS_site_analysis.py   (site-level phenology)
```

```text
MOD09GA/MYD09GA daily EVI2 (Earth Engine export)
        ↓
02_Loess_EVI2.py            (reused unchanged)
        ↓
06_GPP_calculation.py       (reused unchanged)
```

```text
00_MCD15_GEE.js
        ↓
11_MCD15_FPAR_preprocess.py
        ↓
12_MCD15_GPP_calculation.py
```

## Contact

For questions regarding the code or data associated with this study, please contact the corresponding author listed in the manuscript.
