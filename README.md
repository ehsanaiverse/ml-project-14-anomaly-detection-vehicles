# Project 14: Which Cars Are "Strange"? (Anomaly Detection)

In about 40,000 vehicles from 1990 to 2026, which ones look strange compared with the rest? Some will be really special (hydrogen cars, early hybrids, hypercars), and some might be data entry mistakes. This project compares three **unsupervised anomaly detection** methods: a simple rule, **IsolationForest** and **LocalOutlierFactor (LOF)**. This is **Project 14 of 15** in my Machine Learning portfolio, which uses one dataset throughout.

![Engine size vs MPG with anomalies](results/figures/chart5_displ_vs_mpg_anomalies.png)

## 1. Project Overview

| | |
|---|---|
| **Question** | Which vehicles are anomalies, and are they special cars or data errors? |
| **Type** | Unsupervised learning (anomaly detection) |
| **Methods** | (1) rule: `log(comb08)` regressed on `displ`, anomaly if residual \|z\| > 3; (2) `IsolationForest(contamination=0.01, random_state=42)`; (3) `LocalOutlierFactor(n_neighbors=20, contamination=0.01)` |
| **Scaling** | `StandardScaler` on the 8 features (for IsolationForest and LOF) |
| **Evaluation** | top-100 overlap between methods, Spearman rank correlation (IForest vs LOF), manual review of the top 25 with precision@25 |
| **Split** | No train/test split: there are no labels, so there is no correct answer to test against. |
| **Tools** | Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook |
| **Notebook** | [`notebooks/14_anomaly_detection_vehicles.ipynb`](notebooks/14_anomaly_detection_vehicles.ipynb) |

## 2. Dataset

- **Source:** U.S. EPA and U.S. DOE, [FuelEconomy.gov](https://www.fueleconomy.gov/feg/download.shtml)
- **File:** `vehicles.csv.zip`, downloaded on 28 Nov 2026 (50,744 rows x 84 columns)
- **Used here:** **40,037 vehicles**, model years **1990-2026**, all fuel types **except electric cars** (EVs have no engine data). **2027 is removed** because it is incomplete. After removing exact duplicate rows: **23,576 unique rows**.
- **Features (8):** `displ`, `cylinders`, `comb08`, `city08`, `highway08`, `co2TailpipeGpm`, `year`, and the new `city_hwy_ratio` = `city08 / highway08`
- **Cleaning:**
  - `co2TailpipeGpm = -1` becomes `NaN` and is filled with the median (in this group there are **0** such values).
  - The 44 hydrogen fuel-cell cars have empty `displ` / `cylinders`; they are set to **0** ("no engine").
  - Suspicious values (`displ = 0`, `cylinders = 0`, CO2 = 0: **44 cars each**) are **kept on purpose**, to see whether the models find them.
  - Exact duplicate rows are removed, because identical points break LOF (distance 0, infinite density).
- **License:** public domain (U.S. government data). This project is not endorsed by EPA or DOE.

The full dataset is not stored in this repository. Download it with `python src/download_data.py`. A 500-row sample is included in `data/sample/`. See [`data/README.md`](data/README.md).

## 3. Key Concepts (in simple words)

| Concept | What it means |
|---|---|
| **Outlier** | A single value far from the others (for example an 8-litre engine). |
| **Anomaly** | A car whose **combination** of values does not fit the normal pattern (2.0 litres and 57 MPG). It can be interesting (new technology) or an error; a human must decide. |
| **IsolationForest** | Random trees split the data with random cuts. Strange cars sit alone, so they are **isolated after only a few splits**. Short path = high anomaly score. |
| **LocalOutlierFactor** | Compares how crowded a car's area is with the areas of its 20 nearest neighbours. **Much less crowded than its neighbours** = anomaly. It is **local**, so a small group of similar strange cars can look normal. |
| **`contamination`** | The share of cars we **tell** the model to flag (0.01 = 1%). **Limitation:** we choose it ourselves; the data does not tell us the real share. |
| **Spearman rank correlation** | Compares the **order** of two rankings: +1 = same order, 0 = unrelated. |
| **precision@25** | Of the top 25 flagged cars, the share that are really interesting (not a false alarm), judged by hand. |

## 4. Steps

1. **Load** the data and keep 1990-2026, no EVs.
2. **Clean:** CO2 `-1` to median, hydrogen cars' empty engine to 0, create `city_hwy_ratio`, count the suspicious values.
3. **Remove** exact duplicate rows.
4. **Rule baseline:** `log(comb08)` vs `displ` regression, residual z-score, \|z\| > 3.
5. **IsolationForest** on the scaled features.
6. **LOF** on the scaled features.
7. **Compare:** top-100 overlap and Spearman correlation.
8. **Manual review** of the IsolationForest top 25 (one row per model), with categories and precision@25 (LOF top 25 for comparison).
9. **Scatter** of engine size vs MPG with the anomalies in red.

## 5. Results

### The three methods find different cars

![Method agreement](results/figures/chart3_method_agreement.png)

| | Result |
|---|---|
| Rule anomalies (\|z\| > 3) | 334 (1.4%), 301 of them "too good" (mostly hybrids) |
| IsolationForest / LOF anomalies | 236 each (1%, because contamination = 0.01) |
| Top-100 overlap | Rule & IForest **40**, Rule & LOF **2**, IForest & LOF **4**, all three **1** (Lamborghini Countach 1990) |
| Spearman, IForest vs LOF | **0.21** (weak agreement) |

### Manual review of the top 25

![Manual review](results/figures/chart4_manual_review.png)

| Category | IsolationForest | LOF |
|---|---|---|
| Exotic/performance | 4 (Countach, Bugatti Veyron / Chiron / Mistral) | 4 (Countach, GR Corolla, Panoz, Vector W8) |
| Rare technology (hydrogen, hybrid, plug-in, diesel, CNG, economy special) | 21 | 19 |
| Possible data error | 0 | **1** (Chrysler Sebring 2007: 3.5 litres with 4 cylinders) |
| Ordinary car (false alarm) | 0 | 1 (1990 Chevrolet C1500, 7.4-litre V8) |
| **precision@25** | **1.00** | **0.96** |

### Other charts

| Chart | Shows |
|---|---|
| [Chart 1](results/figures/chart1_rule_baseline.png) | rule baseline: log(MPG) vs engine size with the regression line |
| [Chart 2](results/figures/chart2_isolation_forest_scores.png) | IsolationForest score histogram with the 1% cut-off |

## 6. Key Findings

1. **IsolationForest found the suspicious `displ = 0` group first:** its top 10 are all hydrogen cars (Toyota Mirai, Hyundai Nexo). They are not errors, but a real technology without a piston engine.
2. **The methods disagree a lot** (Spearman 0.21; only 4 common cars in the IForest and LOF top 100). The rule and IsolationForest both flag "high MPG for its engine size" (hybrids); LOF flags cars that are strange compared with their close neighbours (plug-in hybrids, diesel, natural gas).
3. **Almost every anomaly is a real, special car**, not a mistake. Only LOF found one likely **data error**: the 2007 Chrysler Sebring listed with 3.5 litres but 4 cylinders. Each value is normal on its own; only the combination is wrong.
4. **LOF misses a group of similar strange cars:** the Mirai and Nexo appear in many years and are each other's neighbours, so only 3 of 42 hydrogen FCVs were flagged by LOF.

## 7. Conclusion

- Anomaly detection gives a **ranked list of cars to check**, not final answers. In this dataset, the top of the list is mostly real special cars: hydrogen, hybrids and hypercars.
- Different methods answer different questions, so it is useful to run more than one; LOF was the only one to find a likely data error.
- **Limitations:**
  - `contamination = 0.01` is our own choice; a different value flags a different number of cars;
  - no labels exist, so precision@25 depends on our manual judgment;
  - setting the hydrogen cars' empty `displ` to 0 was a choice that makes them look extreme;
  - removing duplicates changes how often a model is counted, and LOF depends on `n_neighbors = 20`;
  - MPG values are laboratory ratings, not real-world MPG.
- **Next:** Project 15.

## 8. How to Run

### Option A: VS Code (on your computer)

```bash
git clone https://github.com/ehsanaiverse/ml-project-14-anomaly-detection-vehicles.git
cd ml-project-14-anomaly-detection-vehicles
python -m venv .venv
.venv\Scripts\activate            # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

Then open `notebooks/14_anomaly_detection_vehicles.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and click **Run All**. It takes under a minute on a laptop CPU.

### Option B: Google Colab

1. In Colab, choose **File -> Open notebook -> GitHub** and open `notebooks/14_anomaly_detection_vehicles.ipynb` from this repository.
2. Insert a new code cell at the very top, paste the following, and run it:

```
!git clone https://github.com/ehsanaiverse/ml-project-14-anomaly-detection-vehicles.git
%cd ml-project-14-anomaly-detection-vehicles
!python src/download_data.py
%cd notebooks
```

3. Choose **Runtime -> Run all**. No GPU is needed.

**Quick test without downloading:** set `USE_SAMPLE = True` in Step 2 of the notebook to use the 500-row sample. The numbers will be rough.

## Repository Structure

```
ml-project-14-anomaly-detection-vehicles/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 14_anomaly_detection_vehicles.ipynb
├── src/
│   └── download_data.py
├── data/
│   ├── README.md
│   ├── raw/                         # full dataset goes here (not uploaded to GitHub)
│   └── sample/
│       └── vehicles_sample_500.csv
└── results/
    └── figures/                     # the 5 charts
```

## Attribution

Data: U.S. EPA / U.S. DOE, FuelEconomy.gov (public domain).
Author: Ehsan Ullah, BS Artificial Intelligence, Machine Learning course project, 2026.
