"""Trains the borrower-level PD model. If real_loans.csv exists (FEATS + 'default' 0/1) it is used; otherwise synthetic data."""
import os, joblib, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
FEATS = ["business_age","profit_margin","debt_to_equity","current_ratio","credit_score","payment_history_score",
         "loan_defaults_history","owner_credit_score","num_bounced_checks","loan_to_revenue","collateral_cover"]
real = os.path.exists("real_loans.csv")
if real:
    d = pd.read_csv("real_loans.csv"); y = d.pop("default")
else:
    r = np.random.default_rng(42); n = 8000
    d = pd.DataFrame({"business_age": r.integers(1,30,n), "profit_margin": r.uniform(-10,35,n),
        "debt_to_equity": r.uniform(.1,5,n), "current_ratio": r.uniform(.5,3.5,n),
        "credit_score": r.integers(300,900,n), "payment_history_score": r.uniform(0,100,n),
        "loan_defaults_history": r.integers(0,4,n), "owner_credit_score": r.integers(300,900,n),
        "num_bounced_checks": r.integers(0,10,n), "loan_to_revenue": r.uniform(.05,1.5,n),
        "collateral_cover": r.uniform(0,2,n)})
    z = (-0.004*d.credit_score - 0.015*d.payment_history_score - 0.06*d.profit_margin - 0.35*d.current_ratio
         + 0.35*d.debt_to_equity + 0.5*d.loan_defaults_history + 0.12*d.num_bounced_checks
         - 0.002*d.owner_credit_score - 0.03*d.business_age + 0.8*d.loan_to_revenue
         - 0.4*d.collateral_cover + r.normal(0,1,n))
    y = (z > np.percentile(z, 72)).astype(int)
X = d[FEATS].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
sc = StandardScaler().fit(Xtr)
m = LogisticRegression(max_iter=1000).fit(sc.transform(Xtr), ytr)
auc = roc_auc_score(yte, m.predict_proba(sc.transform(Xte))[:, 1])
joblib.dump({"scaler": sc, "model": m, "feats": FEATS, "auc": round(float(auc),3), "n": int(len(d)),
             "synthetic": not real, "default_rate": round(float(y.mean()),3)}, "model.joblib")
print(f"Saved model.joblib | AUC {auc:.3f} | synthetic={not real}")
