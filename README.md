

---

## 1. What Is FlightGuard? (Business Problem & Goal)

Airlines and passengers lose billions of dollars and millions of hours every year to flight delays. **FlightGuard** predicts—*before takeoff*—whether a commercial flight will arrive **15 or more minutes late** (the official US DOT delay definition).

* **Dataset:** ASA Data Expo 2009 Airline on-time performance (`2005–2008`, ~29M flights, 29 columns)
* **Core Challenge:** Train, compare, and deploy **8 PySpark MLlib classifiers** on ~29M rows using everyday laptops (**8 GB RAM host / 6 GB Docker limit**) without crashing memory (`Exit Code 137`)
* **Key Business Insight:** *Law of diminishing returns.* Adding more data helps only up to a point; because real delays depend heavily on weather and previous-flight turnaround (absent from this dataset), smart feature engineering and sampling beat blindly throwing 29M rows at a heavy model.
* **No Data Leakage:** We train strictly on the past (`2005–2007`), test on the future (`2008`), and exclude any column only known after takeoff (`DepDelay`, `TaxiOut`, `AirTime`, `*Delay`).



---

## 2. Project Roadmap & Team Roles (5 Branches)

Every teammate owns **one branch** and works against the shared **1% sample** (`data/sample/flights/`) during development so nobody waits 20 minutes per test.

* **Phase 1 — `infra` (Infrastructure & Shared Configs)**
* `docker-compose.yml` (`quay.io/jupyter/pyspark-notebook:spark-3.5.3`, 6 GB RAM, 4 CPUs, spill to `/data/tmp/spark`), `.env.example`, `.gitignore`, `Makefile`, `configs/*.yaml`
* `src/ml_pipeline/config/settings.py` & `spark_session.py` (`local[4]`, `3g` driver memory, AQE, Kryo, checkpoint dir)
* **Done when:** `docker compose up -d` starts `spark-tp` cleanly and `pyspark --version` prints `3.5.3`.


* **Phase 2 — `data` (Ingestion, Cleaning & Quality Gates)**
* Convert raw `csv.bz2` once to Year-partitioned Parquet using an explicit `StructType` (never `inferSchema=True`)
* Drop cancelled/diverted flights, duplicates (7-column key), missing values, and outliers; create binary `label`
* Blocking quality gates (`sys.exit(2)`): `test_year` not in `train_years`, `> 1M` rows/train year, delay rate `10%–35%`, missing `ArrDelay < 5%`
* **Done when:** `tests/test_ingestion.py` and `tests/test_validation.py` pass on the 1% sample.


* **Phase 3 — `features` (Dual-Branch Feature Engineering)**
* `StringIndexer` (`handleInvalid="keep"`) for `UniqueCarrier`, `Origin`, `Dest`
* **Branch A (`features_lin`):** One-Hot Encoding + `MinMaxScaler` (required $\ge 0$ for NaiveBayes) for LR, LinearSVC, NaiveBayes, MLP, FM
* **Branch B (`features_tree`):** Raw indexed categories + numerical/time columns for DecisionTree, RandomForest, GBT
* **Done when:** `tests/test_features.py` passes and handles unseen 2008 airports without errors.


* **Phase 4 — `training` (8 Models, Learning Curve & GBT Tuning)**
* Temporal split (`2005–2007` train / `2008` test); `persist(StorageLevel.MEMORY_AND_DISK)` on the 2% sample only
* Compare 8 MLlib classifiers (`AUC-ROC`, `AUC-PR`, `F1`, runtime) with `maxBins=400`, `maxMemoryInMB=256`, `checkpointInterval=10`
* LogisticRegression learning curve (`0.1%`, `0.5%`, `2%`, `10%`, `30%`)
* Light GBT tuning with `TrainValidationSplit` (`parallelism=1`) + quality gate (`--min-auc 0.60`, else `sys.exit(3)`)
* **Done when:** `tests/test_training.py` passes and saves the winning `PipelineModel` + `metrics.json` under `/models/tp01/`.


* **Phase 5 — `cli-prod` (Production CLI & Batch Inference)**
* `scripts/tp01_pipeline.py` (with `argparse` + logging to `/models/logs/`)
* `scripts/tp01_predict.py` (loads `/models/tp01/latest`, scores a target `--year` and `--month`, writes Parquet partitioned by `Year/Month`)
* **Done when:** `make train` exits `0`, `--min-auc 0.99` exits `3`, `--train-years 2005 --test-year 2005` exits `2`, and `make predict YEAR=2008 MONTH=12` produces output while staying under `6GiB` RAM.





**Merge order:** `infra` $\rightarrow$ `data` $\rightarrow$ `features` $\rightarrow$ `training` $\rightarrow$ `cli-prod`.

---

## 3. Git Workflow Guide (Clone, Branch, Push & Update `main`)

### A. Clone the repo & start your branch (run once)

```bash
git clone https://github.com/zakariya52-ship-it/FlightGuard.git
cd FlightGuard
git checkout main
git pull origin main
git checkout -b <your-branch-name>

```

*(Branch names: `infra`, `data`, `features`, `training`, `cli-prod`.)*

### B. Verify which branch you are on

```bash
git branch

```

Your active branch is marked with `*` in green.

### C. Save & push your work to GitHub

```bash
git status
git add .
git commit -m "short clear description of what you did"
# First time pushing this branch:
git push -u origin <your-branch-name>
# Every time after that:
git push

```

### D. How to update your branch with the latest `main` (*mise à jour de main*)

Run this **before starting new work** or whenever a teammate merges a Pull Request into `main`:

```bash
# 1. Switch to main and download the newest merged code
git checkout main
git pull origin main

# 2. Switch back to your branch and bring those updates in
git checkout <your-branch-name>
git merge main

```

*(If Git says `Already up to date.`, you already have everything. If there's a conflict, open the marked file in VS Code, keep the correct lines, then run `git add . && git commit -m "resolve merge conflict"`.)*

### E. Merge your finished work into `main`

1. Push your branch to GitHub (`git push`).
2. Open `[https://github.com/zakariya52-ship-it/FlightGuard](https://github.com/zakariya52-ship-it/FlightGuard)`.
3. Click **Compare & pull request** (`base: main` $\leftarrow$ `compare: <your-branch-name>`).
4. Add a short summary of what you built and how you tested it, then click **Create pull request**.

---

## 4. Non-Negotiable Team Rules

* **Never push directly to `main`**—always work in your own branch and open a Pull Request.
* **Never commit `data/`, `models/`, or `.env`**—always check `git status` before `git add .`.
* **Never call `toPandas()` or `collect()`** on full DataFrames—always use the 1% sample, `.show(20)`, or aggregations.
* **Always run inside Docker (`spark-tp`)** and keep **only one Spark app running at a time** (shut down Jupyter kernels before running `spark-submit`).