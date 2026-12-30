import json, math, joblib
from flask import Flask, request, jsonify
app = Flask(__name__, static_folder="static", static_url_path="")
CFG = json.load(open("config.json")); M = joblib.load("model.joblib"); S = CFG["standards"]
sig = lambda z: 1 / (1 + math.exp(-z))
c = lambda n, v, r, ok, info=False: {"name": n, "value": v, "rule": r, "ok": bool(ok), "info": info}

def emi(p, rate, yrs):
    i, n = rate / 1200, max(int(yrs * 12), 1)
    return p * i / (1 - (1 + i) ** -n) if i > 0 else p / n

def udyam(inv, rev):  # inputs in Rs lakh; limits in Rs crore
    for k, (i, t) in S["udyam"].items():
        if inv / 100 <= i and rev / 100 <= t: return k
    return "Large"

@app.get("/")
def home(): return app.send_static_file("index.html")

@app.get("/api/config")
def config(): return jsonify({**CFG, "model": {k: M[k] for k in ("auc", "n", "synthetic", "default_rate")}})

@app.post("/api/score")
def score():
    x = request.get_json(); rev, loan = max(x["revenue"], 1e-6), max(x["loan"], 1e-6)
    f = {**x, "loan_to_revenue": loan / rev, "collateral_cover": x["collateral"] / loan}
    sc = M["scaler"].transform([[f[k] for k in M["feats"]]])[0]; mdl = M["model"]
    z0 = float(mdl.decision_function([sc])[0])
    drivers = sorted(zip(M["feats"], (mdl.coef_[0] * sc).tolist()), key=lambda t: -abs(t[1]))[:5]
    ind, mc, m = CFG["industries"][x["industry"]], CFG["macro"], x["macro"]
    rows = [{"factor": k, "current": m[k], "ref": mc["reference"][k], "impact": b * (m[k] - mc["reference"][k])}
            for k, b in mc["beta"].items()]
    scen = CFG["scenarios"][m["scenario"]]; mshift = sum(r["impact"] for r in rows) + scen
    pd0, pd1, pd2 = sig(z0), sig(z0 + ind["adj"]), sig(z0 + ind["adj"] + mshift)
    grade, spread = next((g, s) for lim, g, s in S["grades"] if pd2 <= lim)
    rate = m["repo"] + spread
    ds = 12 * emi(loan, rate, x["tenor"]); dscr = rev * x["profit_margin"] / 100 / ds if ds else 0
    cls = udyam(x["investment"], rev); cg = cls in ("Micro", "Small") and loan <= S["cgtmse_limit_lakh"]
    dpd = x["dpd"]; cover = x["collateral"] / loan
    asset = "Standard" if dpd == 0 else "SMA-0" if dpd <= 30 else "SMA-1" if dpd <= 60 else "SMA-2" if dpd <= 90 else "NPA"
    chk = [c("Udyam size class", cls, "Investment & turnover limits (2025)", True, True),
           c("Current ratio", f"{x['current_ratio']:.2f}", f"≥ {S['min_cr']}", x["current_ratio"] >= S["min_cr"]),
           c("TOL/TNW (D/E proxy)", f"{x['debt_to_equity']:.2f}", f"≤ {S['max_tol_tnw']}", x["debt_to_equity"] <= S["max_tol_tnw"]),
           c("DSCR at indicative rate", f"{dscr:.2f}", f"≥ {S['min_dscr']}", dscr >= S["min_dscr"]),
           c("Collateral cover", f"{cover:.2f}x", f"≥ {S['min_cover']}x or CGTMSE", cover >= S["min_cover"] or cg),
           c("Asset class (RBI SMA/NPA)", f"{asset} ({dpd:.0f} dpd)", "Standard = 0 dpd", dpd == 0),
           c("CGTMSE eligibility", "Eligible" if cg else "Not eligible", f"Micro/Small, loan ≤ ₹{S['cgtmse_limit_lakh']} lakh", True, True)]
    bad = [k for k in chk if not k["ok"] and not k["info"]]
    if dpd > 90 or dscr < 1.0: dec = "REJECT"
    elif pd2 <= S["approve_pd"] and not bad: dec = "APPROVE"
    elif pd2 <= S["refer_pd"] and len(bad) <= 2: dec = "REFER"
    else: dec = "REJECT"
    lgd = max(0.10, S["lgd_unsecured"] * (1 - min(cover / 1.25, 1)))
    stage = 3 if dpd > 90 else 2 if dpd > 30 or pd2 > S["refer_pd"] else 1
    irows = [c("Current ratio", x["current_ratio"], ind["cr"], x["current_ratio"] >= ind["cr"]),
             c("Debt / equity", x["debt_to_equity"], ind["de"], x["debt_to_equity"] <= ind["de"]),
             c("Profit margin %", x["profit_margin"], ind["margin"], x["profit_margin"] >= ind["margin"])]
    return jsonify(decision=dec, pd_model=pd0, pd_industry=pd1, pd_adj=pd2, grade=grade, rate=rate, dscr=dscr,
                   stage=stage, lgd=lgd, ecl=pd2 * lgd * loan, asset=asset, checks=chk, macro=rows,
                   scenario=[m["scenario"], scen], drivers=drivers,
                   industry={"name": x["industry"], "adj": ind["adj"], "outlook": ind["outlook"], "rows": irows})

if __name__ == "__main__": app.run(host="127.0.0.1", port=5000)
