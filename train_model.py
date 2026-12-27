"""Nivel 3 — ML local em Python puro (stdlib + math), RAM < 150 MB.

1) Ridge (regressao linear multipla regularizada) prevendo o RESIDUO de
   temperatura (temp_real - temp_modelo): predicao final = cru + residuo.
2) Regressao logistica com L2 (gradiente descendente em lote) calibrando a
   probabilidade de chuva, com logit(prob. do modelo) como feature extra.

Leitura em streaming dos CSVs; buffer de treino = ultimos 2000 pares.
Validacao temporal estrita: primeiros 80% (por target_time) treino, 20% teste.
So sobrescreve model_weights.json se N3 bater o cru em temperatura (MAE e
RMSE) E em chuva (Brier) no teste, com >= 30 pares em cada tarefa; senao,
o modelo anterior fica intacto e o motivo e impresso.
Uso:  python train_model.py
"""
import csv
import gzip
import json
import math
import sys
from collections import deque
from datetime import datetime
from pathlib import Path

DIR = Path(__file__).parent
OBS_PATH = DIR / "observations_log.csv"
FC_PATH = DIR / "forecasts_log.csv"
BIAS_PATH = DIR / "bias_stats.json"
OUT_PATH = DIR / "model_weights.json"
MAX_BUFFER = 2000
MIN_PAIRS = 30
RIDGE_ALPHA = 10.0
LOGREG_L2 = 1.0
LOGREG_LR = 0.3
LOGREG_EPOCHS = 300
LOCATIONS = ("centro", "vila_rio_branco")
FEATURES = ["temp_fc", "spread", "pressure_tendency_3h", "humidity", "cloud_cover",
            "cape_norm", "sin_hour", "cos_hour", "sin_doy", "cos_doy", "bairro_flag"]
RAIN_FEATURES = FEATURES + ["logit_precip_prob"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def period_of(hour):
    return ("madrugada", "manha", "tarde", "noite")[hour // 6]


def band_of(lead_h):
    return "curto" if lead_h <= 6 else "medio" if lead_h <= 24 else "longo"


def logit(p):
    p = min(0.999, max(0.001, p))
    return math.log(p / (1.0 - p))


def sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def raw_features(r, target):
    """Features fisicas comuns (None se alguma essencial faltar) + prob. crua."""
    temp = num(r.get("temperature_2m"))
    dew = num(r.get("dew_point_2m"))
    spread = num(r.get("temp_dew_spread_c"))
    if spread is None and temp is not None and dew is not None:
        spread = temp - dew
    tend = num(r.get("pressure_tendency_3h_hpa"))
    hum = num(r.get("relative_humidity_2m"))
    cloud = num(r.get("cloud_cover"))
    cape = num(r.get("cape"))
    prob = num(r.get("precipitation_probability"))
    vals = [temp, spread, tend, hum, cloud,
            None if cape is None else max(0.0, min(cape / 2500.0, 4.0)),
            math.sin(2 * math.pi * target.hour / 24), math.cos(2 * math.pi * target.hour / 24),
            math.sin(2 * math.pi * target.timetuple().tm_yday / 365.25),
            math.cos(2 * math.pi * target.timetuple().tm_yday / 365.25),
            1.0 if r.get("location_id") == "vila_rio_branco" else 0.0]
    if any(v is None for v in vals):
        return None, prob
    return vals, prob


def iter_forecast_rows():
    """Streaming: arquivos mensais .csv.gz + forecasts_log.csv ativo."""
    archive_dir = FC_PATH.parent / "archive"
    if archive_dir.exists():
        for gz_path in sorted(archive_dir.glob("forecasts_log_*.csv.gz")):
            try:
                with gzip.open(gz_path, "rt", newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        yield r
            except (OSError, EOFError):
                continue
    if FC_PATH.exists():
        with FC_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                yield r


def load_pairs():
    """Streaming: obs indexadas por (bairro, hora); previsoes viram pares.

    Buffer circular com os ultimos MAX_BUFFER pares (ordenados depois por
    target_time para o split temporal)."""
    obs = {}
    if OBS_PATH.exists():
        with OBS_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    t = datetime.fromisoformat(r["obs_time"]).replace(minute=0, second=0, microsecond=0)
                except (KeyError, ValueError):
                    continue
                obs[(r["location_id"], t.isoformat(timespec="minutes"))] = (
                    num(r.get("temp_c")), num(r.get("choveu")))
    buf = deque(maxlen=MAX_BUFFER)
    archive_dir = FC_PATH.parent / "archive"
    has_gz = archive_dir.exists() and any(archive_dir.glob("forecasts_log_*.csv.gz"))
    if (not FC_PATH.exists() and not has_gz) or not obs:
        return buf
    for r in iter_forecast_rows():
        loc = r.get("location_id")
        if loc not in LOCATIONS:
            continue
        try:
            target = datetime.fromisoformat(r["target_time"])
        except (KeyError, ValueError):
            continue
        o = obs.get((loc, target.isoformat(timespec="minutes")))
        if o is None or (o[0] is None and o[1] is None):
            continue
        feats, prob = raw_features(r, target)
        if feats is None:
            continue
        lead = num(r.get("lead_time_hours"))
        lead_h = int(lead) if lead is not None else 0
        buf.append({"target": target, "loc": loc, "lead": lead_h, "feats": feats,
                    "temp_fc": feats[0], "prob_fc": prob,
                    "temp_obs": o[0], "choveu": o[1]})
    return buf


def load_bias():
    try:
        with BIAS_PATH.open(encoding="utf-8") as f:
            data = json.load(f)
        return {loc: e.get("combinacoes", {}) for loc, e in data.get("locations", {}).items()}
    except Exception:
        return {}


def n2_temp_pred(rec, bias_by_loc):
    bc = bias_by_loc.get(rec["loc"], {}).get(
        f"{period_of(rec['target'].hour)}|{band_of(rec['lead'])}", {})
    b = bc.get("temp_c_bias_efetivo")
    return rec["temp_fc"] if b is None else rec["temp_fc"] - b


# ---------- matematica pura (sem numpy) ----------
def standardize_fit(X):
    n, d = len(X), len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X) / n
        stds.append(math.sqrt(var) or 1.0)
    return means, stds


def standardize_apply(X, means, stds):
    return [[(row[j] - means[j]) / stds[j] for j in range(len(row))] for row in X]


def solve_linear(A, b):
    """Gauss com pivot parcial (sistema pequeno, d+1 <= 13)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            M[c][c] = 1e-12
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] for i in range(n)]


def fit_ridge(Xs, y, alpha):
    """Xs ja padronizado; intercepto entra sem penalidade. Devolve (w, b)."""
    d = len(Xs[0])
    A = [[0.0] * (d + 1) for _ in range(d + 1)]
    rhs = [0.0] * (d + 1)
    for x, yi in zip(Xs, y):
        xa = [1.0] + x
        for i in range(d + 1):
            rhs[i] += xa[i] * yi
            for j in range(d + 1):
                A[i][j] += xa[i] * xa[j]
    for i in range(1, d + 1):
        A[i][i] += alpha
    sol = solve_linear(A, rhs)
    return sol[1:], sol[0]


def fit_logreg(Xs, y, l2, lr, epochs):
    """Gradiente descendente em lote; L2 nao penaliza o intercepto."""
    n, d = len(Xs), len(Xs[0])
    mean_y = min(0.999, max(0.001, sum(y) / n))
    w = [0.0] * d
    b = math.log(mean_y / (1 - mean_y))
    for _ in range(epochs):
        gw = [0.0] * d
        gb = 0.0
        for x, yi in zip(Xs, y):
            p = sigmoid(b + sum(wj * xj for wj, xj in zip(w, x)))
            e = p - yi
            gb += e
            for j in range(d):
                gw[j] += e * x[j]
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j] / n)
        b -= lr * gb / n
    return w, b


def metrics_temp(pairs, preds):
    mae = sum(abs(p["temp_obs"] - pr) for p, pr in zip(pairs, preds)) / len(pairs)
    rmse = math.sqrt(sum((p["temp_obs"] - pr) ** 2 for p, pr in zip(pairs, preds)) / len(pairs))
    return mae, rmse


def brier(pairs, probs):
    return sum((p - r["choveu"]) ** 2 for p, r in zip(probs, pairs)) / len(pairs)


def rain_feats(rec):
    return rec["feats"] + [logit((rec["prob_fc"] or 0) / 100.0)]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    buf = load_pairs()
    pairs = sorted(buf, key=lambda r: (r["target"], r["loc"], r["lead"]))
    temp_pairs = [r for r in pairs if r["temp_obs"] is not None]
    rain_pairs = [r for r in pairs if r["choveu"] is not None and r["prob_fc"] is not None]
    print(f"Pares no buffer (ultimos {MAX_BUFFER}): {len(pairs)} | "
          f"temperatura: {len(temp_pairs)} | chuva: {len(rain_pairs)}")
    if len(temp_pairs) < MIN_PAIRS or len(rain_pairs) < MIN_PAIRS:
        print(f"RESULTADO: REJEITADO — pares insuficientes (<{MIN_PAIRS} em alguma tarefa).")
        print("Modelo anterior preservado (nada foi sobrescrito).")
        return

    def split(recs):
        k = int(len(recs) * 0.8)
        return recs[:k], recs[k:]
    tr_t, te_t = split(temp_pairs)
    tr_r, te_r = split(rain_pairs)
    bias_by_loc = load_bias()

    # --- Ridge no residuo de temperatura (treino = primeiros 80%) ---
    m_t, s_t = standardize_fit([r["feats"] for r in tr_t])
    Xtr = standardize_apply([r["feats"] for r in tr_t], m_t, s_t)
    w_t, b_t = fit_ridge(Xtr, [r["temp_obs"] - r["temp_fc"] for r in tr_t], RIDGE_ALPHA)
    Xte = standardize_apply([r["feats"] for r in te_t], m_t, s_t)
    pred_n3 = [r["temp_fc"] + b_t + sum(wj * xj for wj, xj in zip(w_t, x)) for r, x in zip(te_t, Xte)]
    mae_raw, rmse_raw = metrics_temp(te_t, [r["temp_fc"] for r in te_t])
    mae_n2, rmse_n2 = metrics_temp(te_t, [n2_temp_pred(r, bias_by_loc) for r in te_t])
    mae_n3, rmse_n3 = metrics_temp(te_t, pred_n3)
    temp_ok = mae_n3 < mae_raw and rmse_n3 < rmse_raw

    # --- Logistica de chuva (treino = primeiros 80%) ---
    m_r, s_r = standardize_fit([rain_feats(r) for r in tr_r])
    Xr_tr = standardize_apply([rain_feats(r) for r in tr_r], m_r, s_r)
    ytr = [r["choveu"] for r in tr_r]
    w_r, b_r = fit_logreg(Xr_tr, ytr, LOGREG_L2, LOGREG_LR, LOGREG_EPOCHS)
    Xr_te = standardize_apply([rain_feats(r) for r in te_r], m_r, s_r)
    prob_n3 = [sigmoid(b_r + sum(wj * xj for wj, xj in zip(w_r, x))) for x in Xr_te]
    brier_raw = brier(te_r, [(r["prob_fc"] or 0) / 100.0 for r in te_r])
    brier_n3 = brier(te_r, prob_n3)
    rain_ok = brier_n3 < brier_raw

    # --- Relatorio de validacao temporal ---
    print(f"\nValidacao temporal estrita (treino {len(tr_t)}/{len(tr_r)} -> teste {len(te_t)}/{len(te_r)}, sem embaralhar)")
    print(f"{'Temperatura (teste)':<26}{'MAE °C':>10}{'RMSE °C':>10}")
    print(f"{'Cru (Nivel 1)':<26}{mae_raw:>10.3f}{rmse_raw:>10.3f}")
    print(f"{'Nivel 2 (vies)':<26}{mae_n2:>10.3f}{rmse_n2:>10.3f}")
    print(f"{'Nivel 3 (Ridge)':<26}{mae_n3:>10.3f}{rmse_n3:>10.3f}  {'<-- MELHOR' if temp_ok else ''}")
    print(f"{'Chuva (teste)':<26}{'Brier':>10}")
    print(f"{'Cru (Nivel 1)':<26}{brier_raw:>10.4f}")
    print(f"{'Nivel 3 (LogReg)':<26}{brier_n3:>10.4f}  {'<-- MELHOR' if rain_ok else ''}")

    if not (temp_ok and rain_ok):
        motivos = []
        if not temp_ok:
            motivos.append(f"temperatura N3 nao bateu o cru (MAE {mae_n3:.3f} vs {mae_raw:.3f})")
        if not rain_ok:
            motivos.append(f"chuva N3 nao bateu o cru (Brier {brier_n3:.4f} vs {brier_raw:.4f})")
        print("RESULTADO: REJEITADO — " + "; ".join(motivos) + ".")
        print("Modelo anterior preservado (nada foi sobrescrito).")
        return

    # --- Aprovado: refit com 100% do buffer e grava pesos + normalizacao ---
    m_tf, s_tf = standardize_fit([r["feats"] for r in temp_pairs])
    w_tf, b_tf = fit_ridge(standardize_apply([r["feats"] for r in temp_pairs], m_tf, s_tf),
                           [r["temp_obs"] - r["temp_fc"] for r in temp_pairs], RIDGE_ALPHA)
    m_rf, s_rf = standardize_fit([rain_feats(r) for r in rain_pairs])
    w_rf, b_rf = fit_logreg(standardize_apply([rain_feats(r) for r in rain_pairs], m_rf, s_rf),
                            [r["choveu"] for r in rain_pairs], LOGREG_L2, LOGREG_LR, LOGREG_EPOCHS)
    model = {
        "version": 3, "trained_at": datetime.now().isoformat(timespec="minutes"),
        "n_buffer": len(pairs), "n_temp": len(temp_pairs), "n_rain": len(rain_pairs),
        "features": FEATURES, "rain_features": RAIN_FEATURES,
        "temp_model": {"intercept": round(b_tf, 6), "weights": [round(v, 6) for v in w_tf],
                       "means": [round(v, 6) for v in m_tf], "stds": [round(v, 6) for v in s_tf],
                       "ridge_alpha": RIDGE_ALPHA,
                       "test": {"mae_raw": round(mae_raw, 4), "rmse_raw": round(rmse_raw, 4),
                                "mae_n2": round(mae_n2, 4), "rmse_n2": round(rmse_n2, 4),
                                "mae_n3": round(mae_n3, 4), "rmse_n3": round(rmse_n3, 4)}},
        "rain_model": {"intercept": round(b_rf, 6), "weights": [round(v, 6) for v in w_rf],
                       "means": [round(v, 6) for v in m_rf], "stds": [round(v, 6) for v in s_rf],
                       "l2": LOGREG_L2, "lr": LOGREG_LR, "epochs": LOGREG_EPOCHS,
                       "test": {"brier_raw": round(brier_raw, 4), "brier_n3": round(brier_n3, 4)}},
    }
    tmp = OUT_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, indent=1)
    tmp.replace(OUT_PATH)
    print(f"RESULTADO: PROMOVIDO — N3 bateu o cru em temperatura e chuva no teste.")
    print(f"Refit com 100% do buffer ({len(pairs)} pares) -> {OUT_PATH.name} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
