"""Zero-dependency gradient-boosted tree scorer (exported from sklearn HistGradientBoosting)."""
import json, math, os

_M = json.load(open(os.path.join(os.path.dirname(__file__), "model.json")))
FEATURES, BASE, TREES = _M["features"], _M["base"], _M["trees"]


def features(t):
    amt, ob, nb, od, nd = t["amount"], t["oldbalanceOrg"], t["newbalanceOrig"], t["oldbalanceDest"], t["newbalanceDest"]
    f = {
        "isTransfer": 1.0 if t["type"] == "TRANSFER" else 0.0,
        "amount": amt, "oldbalanceOrg": ob, "newbalanceOrig": nb, "oldbalanceDest": od, "newbalanceDest": nd,
        "errorBalanceOrig": nb + amt - ob,   # should be 0 if sender's ledger is consistent
        "errorBalanceDest": od + amt - nd,   # should be 0 if receiver actually got the money
        "hour": float(t.get("step", 1) % 24),
        "origZeroBoth": float(ob == 0 and nb == 0 and amt > 0),
        "destZeroBoth": float(od == 0 and nd == 0 and amt > 0),
    }
    return f, [f[k] for k in FEATURES]


def score(x):
    s = BASE
    for nodes in TREES:
        i = 0
        while not nodes[i][4]:
            fi, th, l, r, _, _, mleft = nodes[i]
            v = x[fi]
            i = (l if mleft else r) if v != v else (l if v <= th else r)
        s += nodes[i][5]
    return 1.0 / (1.0 + math.exp(-s))
