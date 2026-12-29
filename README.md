# NHTSA Recall Predictor

Early warning for vehicle recalls, built from public complaints filed with the US National Highway Traffic Safety Administration (NHTSA).

**The question:** at the end of each quarter, using only what NHTSA had received by that day, which vehicles (make, model, year) will get a new recall within 180 days?

This is a learning project. It is not an official safety rating. To check a real vehicle, use [nhtsa.gov/recalls](https://www.nhtsa.gov/recalls).

## Results so far

Scored on validation: 5,646 vehicle rows from Q1 and Q2 2024, of which 12.2% were recalled. The test set has not been scored.

| Model | PR-AUC (95% range) | Precision at 50 | Calibration error |
|---|---|---|---|
| Most complaints first | 0.170 (0.134 to 0.214) | 27% | n/a |
| Newest vehicle first | 0.309 (0.269 to 0.352) | 49% | n/a |
| Logistic regression, history only | 0.451 (0.377 to 0.518) | 70% | 0.040 |
| XGBoost, history only | 0.446 (0.370 to 0.504) | 69% | 0.026 |
| Logistic regression, history and complaints | 0.437 (0.354 to 0.504) | 71% | 0.031 |
| XGBoost, history and complaints | 0.448 (0.364 to 0.514) | 72% | 0.020 |

*History* means vehicle age and past recalls. *Precision at 50* is the share of the 50 highest-ranked vehicles each quarter that were then recalled.

**What this shows**

- Vehicle age and past recalls carry almost all of the signal.
- Complaint counts and rates add no clear improvement. For XGBoost the change in PR-AUC is +0.002, with a 95% range of -0.022 to +0.027.
- Logistic regression does as well as XGBoost, so the extra complexity is not earning its place yet.
- The top 50 list catches about 10% of upcoming recalls. For correct flags, the recall report arrives a median of 58 days later.

The open question for the next step is whether the complaint **text** holds a signal that the counts miss.

## How it works

1. **Clean.** NHTSA repeats a complaint once per component, so 649,809 rows become 443,826 vehicle complaints. Tires, equipment and unknown model years are dropped.
2. **Snapshot.** Each row is one vehicle at one quarter end, for vehicles with at least 3 complaints in the past year. That gives 61,180 rows.
3. **Label.** 1 if NHTSA receives a new recall report for that vehicle in the next 180 days, from the official recalls file.
4. **Split by time.** The gaps between sets stop the 180-day labels from overlapping.

| Set | Snapshots | Rows | Recalled |
|---|---|---|---|
| Train | Dec 2020 to Jun 2023 | 29,440 | 11.9% |
| Validation | Mar 2024 to Jun 2024 | 5,646 | 12.2% |
| Test | Mar 2025 to Mar 2026 | 14,809 | 16.2% |

XGBoost settings are tuned inside the training set. The 95% ranges come from resampling whole make and model families, because related vehicles often share one recall.

## Run it

Tested on Python 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Download these files from NHTSA into `data/raw`, and leave them zipped:

- [COMPLAINTS_RECEIVED_2020-2024.zip](https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2020-2024.zip)
- [COMPLAINTS_RECEIVED_2025-2026.zip](https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2025-2026.zip)
- [FLAT_RCL_POST_2010.zip](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip)

NHTSA updates them daily, so your numbers may differ slightly. These results use files downloaded on December 29, 2026.

```powershell
python -m src.data.local_load_complaints --input data/raw/COMPLAINTS_RECEIVED_2020-2024.zip data/raw/COMPLAINTS_RECEIVED_2025-2026.zip
python -m src.data.load_recalls --input data/raw/FLAT_RCL_POST_2010.zip
python -m src.features.build_snapshots
python -m src.features.snapshot_split
python -m src.models.train_models
```

See the runs at http://localhost:5000, with parameters, metrics, calibration plots, code version and data fingerprints:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Run the tests:

```powershell
python -m pytest
```

## Code

| Path | Purpose |
|---|---|
| `src/data/` | Load the NHTSA complaints and recalls files |
| `src/features/build_snapshots.py` | Features and labels for each vehicle and quarter |
| `src/features/snapshot_split.py` | Train, validation and test split |
| `src/models/train_models.py` | Baselines and MLflow logging |
| `src/evals/metrics.py` | Ranking, calibration and resampling |
| `tests/` | Checks for counting, dates, labels, leakage and metrics |
| `notebooks/` | Early data exploration |

`build_group_labels.py`, `build_features.py` and `time_split.py` are from the first version. It labeled vehicles as risky from their own complaint counts, which made the target circular. Only the name cleaning in `build_group_labels.py` is still used.

## Limitations

- Many recalls have nothing to do with complaints. Some come from a manufacturer's own testing and cover a handful of vehicles.
- Vehicles with fewer than 3 complaints in the past year are not scored.
- Complaints and recalls are joined on make, model and year. Some names differ between the files, such as Civic Si, so a few labels may wrongly say "no recall".
- Validation covers only two quarters, so small differences between models are not reliable.
- Complaints are unverified and depend on how many vehicles are on the road. There is no sales data here to adjust for that.

## Next steps

1. Test whether complaint text adds signal, using a PyTorch model.
2. Pick the final model and score the test set once.
3. Serve it with FastAPI and Docker.
