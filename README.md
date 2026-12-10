# Algorithmic Fare Inequality in NYC Ride-Hailing

An end-to-end, self-sufficient empirical analysis of algorithmic pricing and driver pay inequality across New York City ride-hailing trips (Uber and Lyft). Built around a **Robust Probing Framework**, the notebook answers every research question twice—once with a **classical** baseline (OLS, K-Means, classical PCA) and once with a **robust** counterpart (Huber M-estimator, redescending Tukey Biweight M-estimator, Quantile Regression, Robust MCD PCA, trimmed K-Means)—to separate genuine neighborhood income effects from extreme-outlier artifacts.

## Central Research Question

> Ride-hailing platforms (Uber and Lyft) algorithmically set both **driver pay** and **passenger fares**. Do these algorithms treat neighborhoods differently by income, and can classical statistical methods (OLS, K-Means) reliably detect this in heavy-tailed trip data?

## Dataset & Embedded Lookups

The notebook processes 5 months of NYC Taxi & Limousine Commission (TLC) High-Volume For-Hire Vehicle (HVFHV) trip records (`2026-01` through `2026-05`), totaling **105,996,114 trips**:

| File | Total Rows | File Size |
| :--- | ---: | ---: |
| `fhvhv_tripdata_2026-01.parquet` | 20,940,373 | 482.4 MB |
| `fhvhv_tripdata_2026-02.parquet` | 19,875,686 | 454.7 MB |
| `fhvhv_tripdata_2026-03.parquet` | 22,058,358 | 507.9 MB |
| `fhvhv_tripdata_2026-04.parquet` | 20,995,953 | 486.2 MB |
| `fhvhv_tripdata_2026-05.parquet` | 22,125,744 | 512.7 MB |

No external lookup CSVs or R scripts are required. The notebook embeds:
- **TLC Zone to Borough Mapping (`TLC_ZONE_BOROUGH`)**: Official NYC TLC `LocationID` lookup (zones 1–265).
- **Borough Median Income Proxy (`BOROUGH_INCOME`)**: US Census ACS 5-year median household income mapped to Pickup Borough (`PU_Borough`): Bronx (`$48,676`), Brooklyn (`$80,263`), Queens (`$86,136`), Staten Island (`$98,333`), and Manhattan (`$103,931`).

## Requirements

- **Python**: 3.10+
- **Packages**:
  - `numpy`
  - `pandas`
  - `pyarrow`
  - `scipy`
  - `matplotlib`
  - `statsmodels`
  - `scikit-learn`

Install dependencies via `pip`:

```bash
pip install numpy pandas pyarrow scipy matplotlib statsmodels scikit-learn
```

## Setup & Usage

1. Place the five monthly Parquet files (`fhvhv_tripdata_2026-01.parquet` to `fhvhv_tripdata_2026-05.parquet`) in a local data directory.
2. Open `nyc_tlc_algo_fare_inequality(2).ipynb` and update `DATA_DIR` in **Section 1** to point to your Parquet folder:
   ```python
   DATA_DIR = Path(r"C:\Users\JOY\NYC fare inequality proj\Data")
   ```
3. Run all cells sequentially. Each Parquet file is streamed in **500,000-row batches** (reading only the 13 required columns) and binomially sampled at ~20,000 trips/month (`RANDOM_SEED = 42`), keeping memory usage low.

## Pipeline Overview

| Step | Stage | Summary |
| :--- | :--- | :--- |
| **1** | **Setup & Embedded Lookups** | Verify `DATA_DIR`, load packages, and define TLC zone and ACS income tables. |
| **2** | **Pre-Run Volume & NaN Check** | Scan `on_scene_datetime` across all ~106M rows to verify 0.0% NaN rate and enable the `waiting_min >= 0` filter. |
| **3** | **RAM-Safe Sampling & Features** | Stream 500k-row batches, sample 99,745 raw trips, engineer fare/time/delay metrics, and retain 97,668 valid trips without trimming outliers. |
| **4** | **Borough & Platform Medians** | Compute median pay, fare, commission share (`fare_gap_ratio`), per-mile rates, and wait times by borough and platform. |
| **5** | **OLS vs. Huber RLM & Decomposition** | Test uncontrolled and controlled models (`driver_pay` and `base_passenger_fare`) plus Manhattan-vs-Bronx premium shrinkage, access inequality (RQ2), MAD residual uncertainty (RQ5), and monthly stability. |
| **6** | **Surge Anatomy** | Compare normal commission trips (`<= Q75`) against high-commission surge proxies (`> Q75`). |
| **7** | **Robust Modeling & Diagnostics** | Run K-Means vs. Trimmed K-Means (`alpha = 0.05, 0.10, 0.20`), OLS vs. Tukey Biweight M-estimation with weight analysis, Classical vs. Robust MCD PCA, and `hour x platform x is_airport` cell-sparsity checks. |
| **8** | **Controlled Tip Effect** | Test whether tipped trips (`tips > 0`) carry higher commission shares after trip and borough controls. |
| **9** | **Quantile Regression** | Fit `statsmodels.quantreg` across `q = [0.10, 0.25, 0.50, 0.75, 0.90]` for both driver pay and passenger fares. |
| **10** | **End-to-End Synthesis** | Consolidate supported findings alongside negative and mixed results. |

## Key Findings

- **Controls Shrink the Naive Manhattan Premium**: Controlling for trip distance, duration, airport status, hour, and platform yields `OLS R^2 = 0.932` for driver pay and `0.794` for passenger fares. Manhattan's raw dollar premium over the Bronx drops from `$5.57` to `$1.67` (OLS) and `$0.42` (Huber RLM) on the driver side, compared to `$11.73` to `$7.10` (OLS) and `$4.69` (Huber RLM) on the passenger side.
- **Asymmetric Outlier Sensitivity (Tukey Biweight)**: Redescending Tukey Biweight M-estimation shrinks the income coefficient by **37.03x** for driver pay (down-weighting 23.8% of trips, 49.5% of which are in Manhattan) versus **2.18x** for passenger fares (down-weighting 13.4% of trips, 57.5% in Manhattan).
- **Surge Anatomy**: During top-quartile commission periods (`fare_gap_ratio > Q75`), median passenger cost per mile jumps **+74.4%** (`$6.18` to `$10.78`), while median driver pay per mile rises only **+10.5%** (`$5.07` to `$5.61`).
- **Tip Effect**: Tipped trips (19.1% of valid trips) exhibit a **+15.3 percentage-point** higher commission share (`Huber coef = 0.1527`, `p = 0`) even after controls, with tipping rates rising from **8.06%** in the Bronx to **24.49%** in Manhattan.
- **Distributional Heterogeneity**: Quantile regression shows income effects concentrate in upper quantiles (`q = 0.90`: driver coef `0.0000581`, passenger coef `0.0001433`) while vanishing at `q = 0.10` on the driver side (`p = 0.222`).
- **Honest Negative / Mixed Results**: Unsupervised clustering (K-Means `rho = -0.0869`; Trimmed K-Means `rho = 0.0292–0.0313`) and PCA alignments show weak separation by borough income; access inequality models (`waiting_min`, `acceptance_delay_min`) have minimal explanatory power (`R^2 = 0.034–0.036`); residual MAD uncertainty is non-monotonic with income; and `hour x platform x is_airport` contains sparse cells (`n = 16` minimum), explaining rank-deficiency risks in subsampling-based robust estimators.
