# MSME Credit Risk Workbench (local server)
**Run:** Windows - double-click `start.bat`. Mac/Linux - `bash start.sh`. Then open http://127.0.0.1:5000 (needs Python 3.9+).
**Layers:** borrower PD (logistic model) -> industry adjustment -> macro/scenario overlay (`config.json`) -> standards checks (Udyam class, RBI SMA/NPA, current ratio, TOL/TNW, DSCR, collateral/CGTMSE), rating grade, pricing, IFRS 9 stage and ECL.
**Before real use:** put your loan history in `real_loans.csv` (columns listed in `train_model.py` + `default`), delete `model.joblib`, rerun. Calibrate every number in `config.json` and verify limits against current RBI/CGTMSE circulars. Amounts are in ₹ lakh.
