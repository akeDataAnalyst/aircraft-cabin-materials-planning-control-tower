# **Aircraft Cabin Materials Planning & Inventory Control Tower**
[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-brightgreen)](https://aircraft-cabin-materials-planning-control-tower-tu42zs4t857pao.streamlit.app/)

* End-to-end aviation MRO planning, forecasting, inventory optimization, rotable float health, supplier SLA scorecarding, hub-to-outstation pooling, and prioritized action-ranking platform.
* Orchestrates 11 automated notebooks, Parquet data artifacts, YAML policy configs, unit tests, and a Streamlit control tower with All Flows, Inlet (Supply), and Outlet (Demand) controls.

## **Problem**

* Hub-and-spoke cabin MRO operations (e.g., `HUB-MAIN` plus outstations such as `OUT-LHR`, `OUT-SIN`, `OUT-JFK`, `OUT-FRA`, and `OUT-NBO`) struggle with fragmented spreadsheets across rotables, BFE/IFE hardware, expendables, and consumables.
* Unreconciled cycle-count variances (including negative shrinkage), overdue repair work-in-progress (WIP), and upward-biased forecasts cause simultaneous stockouts, overstock tie-ups, and unguarded hub transfers.

## **Solution**

* **Forecasting & Backtesting:** Combines ML (`HistGradientBoosting`), sparsity-gated ETS, seasonal naive, and WMAPE-weighted ensembles, selecting `ml_fcst` as the default replenishment driver.
* **Multi-Echelon Inventory Controls:** Computes EOQ, safety stock, ROP, net/total Months of Coverage (MOC), surplus flags, buyback recovery estimates, and critical discrepancy triggers.
* **Rotable Float & Repair Analytics:** Tracks serviceable float ratios, overdue repair orders, WIP valuation, and outstation pooling candidates.
* **Supplier SLA Scorecarding:** Evaluates grace-window OTD, lead-time/TAT slippage, overdue rates, and composite tiers (`Tier-1 Strategic`, `Tier-2 Watchlist`, `Tier-3 Escalate`) with collision-safe merges.
* **Network Pooling & Action Queue:** Allocates hub-to-outstation transfers under a configurable `HUB-MAIN` reserve floor while accounting for negative shrinkage, then ranks all actions into a single queue.

## **Tech Stack**

* **Languages & Core Data:** Python, pandas, NumPy, SciPy, PyArrow / Parquet, YAML.
* **Modeling & Analytics:** scikit-learn (`HistGradientBoosting`), statsmodels/ETS, rolling-origin backtesting, WMAPE/FVA evaluation.
* **Testing & Automation:** pytest (`tests/test_inventory.py`, `tests/test_replenishment.py`), Jupyter Notebooks (`01`–`11`).
* **Visualization & App:** Streamlit, Plotly Express.

## **Recommendations**

* **Audit Shrinkage Before Pooling:** Reconcile critical book-vs.-count variances (such as negative rotable/BFE-IFE discrepancies) before dispatching transfers or executing buybacks.
* **Enforce Hub Reserve Floors:** Keep `HUB-MAIN` reserve ratios guarded when overdue repairs exist at the hub so outstation pooling does not create AOG exposure.
* **Standardize on `ml_fcst` with Sensitivity Checks:** Use `ml_fcst` for baseline ROP/order sizing while reviewing `ensemble_fcst` deltas during peak retrofit and seasonal windows.
* **Automate Gate Execution:** Run the `pytest` suite and Notebook 11 artifact/null audit before publishing CSV digests or operating `app.py`.

---

## **Developed by Aklilu Abera | Material Planner | Supply Chain Data Analyst**
