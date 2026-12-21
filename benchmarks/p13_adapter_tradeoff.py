"""P1.3 decision benchmark: what torch/ONNX adapters buy, cost, and lose in accuracy.

Compares the sklearn catalogue (linear/tree/ensemble) with post-training-quantised
torch MLPs on one tabular dataset, measuring per model:
  fit time, compile time, circuit bit-width, p_error, clear accuracy, simulated accuracy.

Writes a JSON snapshot next to the script so the numbers can be cited later.
No encrypted execution here (Tier 2 is slow); simulation only, which is what the
search scores.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from concrete.ml.sklearn import (
    DecisionTreeClassifier,
    LogisticRegression,
    XGBClassifier,
)
from concrete.ml.torch.compile import compile_torch_model
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Kept after the imports: ruff's E402 forbids statements between import blocks, and the
# deprecation noise this suppresses is emitted at *call* time, not at import time.
warnings.filterwarnings("ignore")

OUT = Path(__file__).with_suffix(".json")
RESULTS: list[dict] = []

data = load_breast_cancer()
X, y = data.data.astype(np.float64), data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
scaler = StandardScaler().fit(X_tr)
X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
print(f"dataset: breast_cancer  train={X_tr.shape}  test={X_te.shape}")


def record(name, family, fit_s, comp_s, bits=None, p_error=None, acc_clear=None,
           acc_sim=None, note=""):
    row = {
        "model": name, "family": family, "fit_s": round(fit_s, 3),
        "compile_s": None if comp_s is None else round(comp_s, 3),
        "bits": bits, "p_error": None if p_error is None else float(f"{p_error:.2e}"),
        "acc_clear": None if acc_clear is None else round(float(acc_clear), 4),
        "acc_simulate": None if acc_sim is None else round(float(acc_sim), 4),
        "note": note,
    }
    RESULTS.append(row)
    print(f"{name:34s} fit={row['fit_s']:>7}s compile={str(row['compile_s']):>8} "
          f"bits={str(bits):>3} acc_clear={row['acc_clear']} acc_sim={row['acc_simulate']} {note}")


# ------------------------------------------------------------------ sklearn catalogue
for name, factory in [
    ("LogisticRegression n_bits=4", lambda: LogisticRegression(n_bits=4, max_iter=1000)),
    ("LogisticRegression n_bits=8", lambda: LogisticRegression(n_bits=8, max_iter=1000)),
    ("DecisionTree n_bits=4 d=3", lambda: DecisionTreeClassifier(n_bits=4, max_depth=3)),
    ("XGB n_bits=4 5x3", lambda: XGBClassifier(n_bits=4, n_estimators=5, max_depth=3, n_jobs=1)),
]:
    try:
        model = factory()
        t0 = time.perf_counter()
        model.fit(X_tr_s, y_tr)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        circuit = model.compile(X_tr_s)
        comp_s = time.perf_counter() - t0
        record(name, "sklearn", fit_s, comp_s,
               bits=circuit.graph.maximum_integer_bit_width(), p_error=circuit.p_error,
               acc_clear=accuracy_score(y_te, model.predict(X_te_s, fhe="disable")),
               acc_sim=accuracy_score(y_te, model.predict(X_te_s, fhe="simulate")))
    except Exception as exc:  # noqa: BLE001 - benchmark
        record(
            name,
            "sklearn",
            float("nan"),
            None,
            note=f"FAILED {type(exc).__name__}: {str(exc)[:60]}",
        )


# ------------------------------------------------------- torch MLP (PTQ, P1.3 territory)
class MLP(torch.nn.Module):
    def __init__(self, d_in, hidden=16):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d_in, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 2)
        )

    def forward(self, x):
        return self.net(x)


def train_mlp(epochs=60, lr=0.05, hidden=16, seed=0):
    torch.manual_seed(seed)
    model = MLP(X_tr_s.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()
    xb = torch.tensor(X_tr_s, dtype=torch.float32)
    yb = torch.tensor(y_tr, dtype=torch.long)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
    return model.eval()


t0 = time.perf_counter()
mlp = train_mlp()
mlp_fit_s = time.perf_counter() - t0
print(f"trained float MLP in {mlp_fit_s:.2f}s (60 epochs, 16 hidden)")

xt_te = torch.tensor(X_te_s, dtype=torch.float32)
float_acc = accuracy_score(y_te, mlp(xt_te).argmax(1).numpy())
record("torch MLP 16h (float, no FHE)", "torch", mlp_fit_s, None,
       acc_clear=float_acc, note="upper bound before quantisation")

for nb, rt in [(4, None), (8, None), (4, {"n_bits": 6, "method": "approximate"})]:
    label = f"torch MLP 16h n_bits={nb}" + (f" rt={rt['n_bits']}" if rt else "")
    try:
        t0 = time.perf_counter()
        qmodule = compile_torch_model(
            mlp, torch.tensor(X_tr_s, dtype=torch.float32), n_bits=nb,
            rounding_threshold_bits=rt,
        )
        comp_s = time.perf_counter() - t0
        clear = qmodule.forward(X_te_s, fhe="disable")
        sim = qmodule.forward(X_te_s, fhe="simulate")
        record(label, "torch", mlp_fit_s, comp_s,
               bits=qmodule.fhe_circuit.graph.maximum_integer_bit_width(),
               p_error=qmodule.fhe_circuit.p_error,
               acc_clear=accuracy_score(y_te, np.asarray(clear).argmax(1)),
               acc_sim=accuracy_score(y_te, np.asarray(sim).argmax(1)))
    except Exception as exc:  # noqa: BLE001 - benchmark
        record(
            label,
            "torch",
            mlp_fit_s,
            None,
            note=f"FAILED {type(exc).__name__}: {str(exc)[:60]}",
        )

OUT.write_text(json.dumps({"dataset": "breast_cancer", "results": RESULTS}, indent=2))
print(f"\nwrote {OUT}")
