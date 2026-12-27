"""Mini forecaster local — Itapetininga/SP (Open-Meteo, somente stdlib).

Meta: < 50 MB RAM, < 20 MB disco. O JSON de ~2 dias é pequeno; o CSV é
gravado em streaming (linha a linha) e nenhum historico fica acumulado.
Nivel 2: se existir bias_stats.json (de bias_corrector.py), o painel exibe
"Modelo cru" x "Ajustado local" (cru menos o vies por periodo/antecedencia).
Nivel 3: se existir model_weights.json (de train_model.py), temperatura e
chuva usam o ML local (Ridge no residuo / Logistica). Fallback por variavel:
N3 -> N2 -> cru (N1). O CSV continua gravando a previsao crua.
Ensemble: a previsao base e a mistura ponderada de 6 modelos gratuitos do
Open-Meteo (pesos pelo MAE recente de 14 dias quando ha historico; senao,
pesos iguais; uso por modelo em model_usage no snapshot), com chuva
calibrada (Platt) e os indices de Raio, Enchente e Neblina. Resumo da
corrida em last_snapshot.json (< 10 KB) e API publica em api/v1/*.json.
Uso:  python forecaster.py
"""
import argparse
import csv
import gzip
import json
import math
import sys
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

SAO_PAULO_TZ = timezone(timedelta(hours=-3), "America/Sao_Paulo")  # fixo UTC-3, sem horario de verao


def to_sao_paulo(dt):
    """Qualquer instante -> naive no fuso fixo de Sao Paulo (UTC-3)."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=SAO_PAULO_TZ)
    return dt.astimezone(SAO_PAULO_TZ).replace(tzinfo=None)


def sao_paulo_now():
    return datetime.now(tz=SAO_PAULO_TZ).replace(tzinfo=None)

# --- Configuracao: os dois pontos (lat/lon) -------------------------------
POINTS = {
    "centro":          {"name": "Centro",          "lat": -23.5894930, "lon": -48.0474542},
    "vila_rio_branco": {"name": "Vila Rio Branco", "lat": -23.5893277, "lon": -48.0682254},
}
CSV_PATH = Path(__file__).with_name("forecasts_log.csv")
OBS_PATH = Path(__file__).with_name("observations_log.csv")
BIAS_PATH = Path(__file__).with_name("bias_stats.json")
MODEL_PATH = Path(__file__).with_name("model_weights.json")
SNAPSHOT_PATH = Path(__file__).with_name("last_snapshot.json")
RIVER_LOG_PATH = Path(__file__).with_name("river_log.csv")
RIVER_FIELDS = ["data_hora", "nivel_m", "fonte"]
PILAR_DO_SUL_COORDS = (-23.8079, -47.7232)  # centro de Pilar do Sul (ponto de referencia, nao bacia inteira)
DISCLAIMER = "Experimental, não é alerta oficial. Defesa Civil 199, Bombeiros 193."
MODELS = ("ecmwf_ifs025", "gfs_seamless", "icon_seamless",
          "gem_seamless", "bom_access_global", "meteofrance_seamless")
HORIZON_HOURS = 24          # painel e log: proximas 24h
API = "https://api.open-meteo.com/v1/forecast"
HOURLY = ("temperature_2m,dew_point_2m,relative_humidity_2m,precipitation,"
          "precipitation_probability,pressure_msl,wind_speed_10m,"
          "wind_direction_10m,wind_gusts_10m,cape,cloud_cover,weather_code")
VARS = HOURLY.split(",")

FIELDS = ["run_timestamp", "location_id", "target_time", "lead_time_hours",
          *VARS, "pressure_tendency_3h_hpa", "temp_dew_spread_c",
          "wind_dir_change_3h_deg", "storm_risk_score", "storm_risk_label",
          "ensemble_temp_spread_c", "ensemble_confidence", "precip_prob_calibrated",
          "calibration_status",
          "lightning_risk_score", "lightning_risk_label", "lightning_reason",
          "flood_risk_score", "flood_risk_label", "flood_reason",
          "flood_precip_3h_mm", "flood_precip_24h_mm",
          "fog_risk_score", "fog_risk_label", "fog_reason",
          *[f"temp_{m}" for m in MODELS]]

WMO = {0: "ceus limpos", 1: "pred. limpo", 2: "parc. nublado", 3: "nublado",
       45: "nevoa", 48: "nevoa c/ geada", 51: "garoa fraca", 53: "garoa",
       55: "garoa forte", 61: "chuva fraca", 63: "chuva", 65: "chuva forte",
       66: "chuva gel. fraca", 67: "chuva gel. forte", 71: "neve fraca",
       73: "neve", 75: "neve forte", 80: "pancada fraca", 81: "pancada",
       82: "pancada forte", 85: "neve/pancada", 86: "neve/pancada forte",
       95: "temporal", 96: "temporal+granizo", 99: "temporal+granizo forte"}


def fetch(lat, lon):
    """Uma requisicao multi-modelo: variaveis vem sufixadas por modelo
    (ex.: temperature_2m_ecmwf_ifs025), para fazermos o blend local."""
    url = (f"{API}?latitude={lat}&longitude={lon}&hourly={HOURLY}"
           f"&models={','.join(MODELS)}"
           "&timezone=America%2FSao_Paulo&past_hours=24&forecast_days=2")
    req = urllib.request.Request(url, headers={"User-Agent": "itape-miniprev/1.0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        return json.load(resp)["hourly"]


def fetch_ensemble(lat, lon, weights):
    """Blend ponderado por hora. Devolve [(t_iso, vars_blend, temps_por_modelo, spread_temp)]."""
    h = fetch(lat, lon)
    cols = {f"{v}_{m}": h[f"{v}_{m}"] for m in MODELS for v in VARS if f"{v}_{m}" in h}
    primary = max(range(len(MODELS)), key=lambda i: weights[i])
    out = []
    for i, t_iso in enumerate(h["time"]):
        blended = {}
        temps = []
        for m_i, m in enumerate(MODELS):
            temps.append(cols.get(f"temperature_2m_{m}", [None] * len(h["time"]))[i])
        present_t = [t for t in temps if t is not None]
        t_spread = 0.0
        if len(present_t) >= 2:
            mu = sum(present_t) / len(present_t)
            t_spread = math.sqrt(sum((t - mu) ** 2 for t in present_t) / len(present_t))
        for var in VARS:
            if var == "weather_code":
                blended[var] = cols.get(f"{var}_{MODELS[primary]}", [None] * len(h["time"]))[i]
                continue
            pairs = [(cols[f"{var}_{m}"][i], weights[m_i]) for m_i, m in enumerate(MODELS)
                     if f"{var}_{m}" in cols and cols[f"{var}_{m}"][i] is not None]
            if not pairs:
                blended[var] = None
            elif var == "wind_direction_10m":      # media circular ponderada
                sx = sum(w * math.sin(math.radians(d)) for d, w in pairs)
                cx = sum(w * math.cos(math.radians(d)) for d, w in pairs)
                blended[var] = (math.degrees(math.atan2(sx, cx)) + 360) % 360
            else:
                blended[var] = sum(v_ * w for v_, w in pairs) / sum(w for _, w in pairs)
                if var == "precipitation":
                    blended[var] = max(0.0, blended[var])
        out.append((t_iso, blended, temps, t_spread))
    return out


def period_of(hour):            # mesmas faixas de bias_corrector.py
    return ("madrugada", "manha", "tarde", "noite")[hour // 6]


def band_of(lead_h):
    return "curto" if lead_h <= 6 else "medio" if lead_h <= 24 else "longo"


def load_bias():
    """bias_stats.json -> dict de combinacoes por bairro (vazio se ausente/invalido)."""
    try:
        with BIAS_PATH.open(encoding="utf-8") as f:
            data = json.load(f)
        return {loc: e.get("combinacoes", {}) for loc, e in data.get("locations", {}).items()}, data
    except Exception:
        return {}, {}


def load_model():
    """model_weights.json (Nivel 3) ou {} se ausente/invalido."""
    try:
        with MODEL_PATH.open(encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_obs_index():
    """(bairro, hora) -> (temp_obs, choveu) a partir de observations_log.csv."""
    idx = {}
    if OBS_PATH.exists():
        with OBS_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    t = datetime.fromisoformat(r["obs_time"]).replace(minute=0, second=0, microsecond=0)
                except (KeyError, ValueError):
                    continue
                idx[(r["location_id"], t.isoformat(timespec="minutes"))] = (
                    num(r.get("temp_c")), num(r.get("choveu")))
    return idx


def iter_forecast_rows():
    """Itera em streaming sobre os arquivos .csv.gz mensais e o forecasts_log.csv ativo."""
    archive_dir = CSV_PATH.parent / "archive"
    if archive_dir.exists():
        for gz_path in sorted(archive_dir.glob("forecasts_log_*.csv.gz")):
            try:
                with gzip.open(gz_path, "rt", newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        yield r
            except (OSError, EOFError):
                continue
    if CSV_PATH.exists():
        with CSV_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                yield r


def ensemble_weights(run_hour):
    """Pesos por modelo pelo MAE de temperatura dos ultimos 14 dias (janela
    movel sobre o historico ja ocorrido). Sem historio suficiente: iguais."""
    equal = ([1.0 / len(MODELS)] * len(MODELS), {m: None for m in MODELS}, {m: 0 for m in MODELS})
    idx = load_obs_index()
    if not idx:
        return equal
    acc = {m: [0.0, 0] for m in MODELS}
    start = run_hour - timedelta(days=14)
    best = {}   # (bairro, hora-alvo) -> linha de menor antecedencia (sem repetir repetições)
    for r in iter_forecast_rows():
        try:
            target = datetime.fromisoformat(r["target_time"])
        except (KeyError, ValueError):
            continue
        if not (start <= target <= run_hour):
            continue
        key = (r.get("location_id"), target.isoformat(timespec="minutes"))
        lead = num(r.get("lead_time_hours"))
        lead = lead if lead is not None else 1e9
        if key not in best or lead < best[key][0]:
            best[key] = (lead, r)
    for (loc, t_iso), (_lead, r) in best.items():
        o = idx.get((loc, t_iso))
        if not o or o[0] is None:
            continue
        for m in MODELS:
            tv = num(r.get(f"temp_{m}"))
            if tv is not None:
                acc[m][0] += abs(tv - o[0])
                acc[m][1] += 1
    maes = {m: (acc[m][0] / acc[m][1] if acc[m][1] >= 10 else None) for m in MODELS}
    have = [v for v in maes.values() if v is not None]
    counts = {m: acc[m][1] for m in MODELS}
    if len(have) < 2:
        return [1.0 / len(MODELS)] * len(MODELS), {m: None for m in MODELS}, counts
    fill = sum(have) / len(have)            # modelo sem historio entra com o MAE medio
    inv = [1.0 / ((maes[m] if maes[m] is not None else fill) + 0.5) for m in MODELS]
    tot = sum(inv)
    return ([v / tot for v in inv],
            {m: (round(maes[m], 3) if maes[m] is not None else None) for m in MODELS}, counts)


def recent_rain_hours(run_hour):
    """Horas com chuva observada por bairro nas ultimas 48h (solo encharcado)."""
    out = {loc: 0 for loc in POINTS}
    start = run_hour - timedelta(hours=48)
    if OBS_PATH.exists():
        with OBS_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("location_id") not in out or num(r.get("choveu")) != 1.0:
                    continue
                try:
                    t = datetime.fromisoformat(r["obs_time"])
                except (KeyError, ValueError):
                    continue
                if start <= t <= run_hour:
                    out[r["location_id"]] += 1
    return out


def _logit(p):
    p = min(0.999, max(0.001, p))
    return math.log(p / (1.0 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def fit_calibration(run_hour):
    """Platt/logistica em (logit prob. ensemble, umidade, spread) -> choveu.
    Avalia Brier (antes/depois) no teste temporal (ultimos 20%) com >= 20 pares;
    aprovada, refaz com tudo. Poucos dados: mantem a prob. do ensemble."""
    res = {"status": "aguardando_dados", "params": None, "n": 0,
           "brier_before": None, "brier_after": None}
    idx = load_obs_index()
    if not idx:
        return res
    best = {}   # (bairro, hora-alvo) -> amostra de menor antecedencia (1 por alvo)
    start = run_hour - timedelta(days=60)
    for r in iter_forecast_rows():
        try:
            target = datetime.fromisoformat(r["target_time"])
        except (KeyError, ValueError):
            continue
        if not (start <= target <= run_hour):
            continue
        key = (r.get("location_id"), target.isoformat(timespec="minutes"))
        o = idx.get(key)
        prob = num(r.get("precipitation_probability"))
        hum = num(r.get("relative_humidity_2m"))
        spread = num(r.get("temp_dew_spread_c"))
        if spread is None and num(r.get("temperature_2m")) is not None and num(r.get("dew_point_2m")) is not None:
            spread = num(r.get("temperature_2m")) - num(r.get("dew_point_2m"))
        if not o or o[1] is None or prob is None or hum is None or spread is None:
            continue
        lead = num(r.get("lead_time_hours"))
        lead = lead if lead is not None else 1e9
        if key not in best or lead < best[key][0]:
            best[key] = (lead, (target, prob / 100.0, hum, spread, o[1]))
    pairs = sorted(v for _lead, v in best.values())[-2000:]   # ultimos 2000 alvos distintos
    res["n"] = len(pairs)
    ys = [p[4] for p in pairs]
    if len(pairs) < 20 or sum(ys) < 3 or sum(ys) > len(ys) - 3:
        return res

    def feats(p):
        return [_logit(p[1]), p[2] / 100.0, p[3] / 5.0]

    def fit(recs):
        w, b = [0.0] * 3, _logit(min(0.999, max(0.001, sum(r[4] for r in recs) / len(recs))))
        for _ in range(250):
            gw, gb = [0.0] * 3, 0.0
            for r in recs:
                x = feats(r)
                e = _sigmoid(b + sum(wj * xj for wj, xj in zip(w, x))) - r[4]
                gb += e
                for j in range(3):
                    gw[j] += e * x[j]
            for j in range(3):
                w[j] -= 0.3 * (gw[j] / len(recs) + 1.0 * w[j] / len(recs))
            b -= 0.3 * gb / len(recs)
        return w, b

    k = int(len(pairs) * 0.8)
    w, b = fit(pairs[:k])
    test = pairs[k:]
    before = sum((r[1] - r[4]) ** 2 for r in test) / len(test)
    after = sum((_sigmoid(b + sum(wj * xj for wj, xj in zip(w, feats(r)))) - r[4]) ** 2 for r in test) / len(test)
    res["brier_before"], res["brier_after"] = round(before, 4), round(after, 4)
    if after >= before:
        res["status"] = "sem_ganho_teste"
        return res
    res["params"] = fit(pairs)
    res["status"] = "calibrada"
    return res


def apply_calibration(calib, prob_pct, hum, spread):
    if not calib or not calib.get("params") or prob_pct is None or hum is None or spread is None:
        return None
    w, b = calib["params"]
    x = [_logit(prob_pct / 100.0), hum / 100.0, spread / 5.0]
    return 100.0 * _sigmoid(b + sum(wj * xj for wj, xj in zip(w, x)))


def risk_level(score):
    return "Baixo" if score < 25 else "Atenção" if score < 50 else "Alto" if score < 75 else "Crítico"


def lightning_risk(cape, prob_cal, tend, cloud, gust):
    """Proxy de ambiente convectivo (NAO e deteccao real de raios/descargas)."""
    comps = []
    if cape is not None:
        comps.append((min(cape / 2500.0, 1.0) * 35, f"CAPE {fmt(cape, 0)} J/kg"))
    if prob_cal is not None:
        comps.append((min(prob_cal / 100.0, 1.0) * 25, f"chuva calibrada {fmt(prob_cal, 0)}%"))
    if tend is not None and tend < 0:
        comps.append((min(-tend / 6.0, 1.0) * 15, f"pressao caindo {fmt(tend)} hPa/3h"))
    if cloud is not None:
        comps.append((cloud / 100.0 * 10, f"nuvens {fmt(cloud, 0)}%"))
    if gust is not None:
        comps.append((min(gust / 80.0, 1.0) * 15, f"rajada {fmt(gust, 0)} km/h"))
    score = round(max(0, min(100, sum(c for c, _ in comps))))
    reason = max(comps)[1] if comps else "dados insuficientes"
    return score, risk_level(score), reason


def flood_risk(precip_h, precip_3h, precip_24h, soil_rain_hours):
    comps = []
    if precip_h is not None:
        comps.append((min(precip_h / 15.0, 1.0) * 30, f"chuva atual {fmt(precip_h, 1)} mm/h"))
    if precip_3h is not None:
        comps.append((min(precip_3h / 30.0, 1.0) * 30, f"acumulado 3h {fmt(precip_3h, 1)} mm"))
    if precip_24h is not None:
        comps.append((min(precip_24h / 60.0, 1.0) * 25, f"acumulado 24h {fmt(precip_24h, 1)} mm"))
    if soil_rain_hours:
        comps.append((min(soil_rain_hours / 12.0, 1.0) * 15,
                      f"solo encharcado ({soil_rain_hours}h de chuva observada/48h)"))
    score = round(max(0, min(100, sum(c for c, _ in comps))))
    reason = max(comps)[1] if comps else "sem precipitacao prevista"
    return score, risk_level(score), reason


def fog_risk(spread, hum, wind, hour):
    parts = []
    s_spread = 0.0
    if spread is not None:
        s_spread = 35.0 if spread <= 1 else 28.0 if spread <= 2 else 15.0 if spread <= 3 else 6.0 if spread <= 4 else 0.0
        if s_spread:
            parts.append("temperatura quase igual ao ponto de orvalho")
    s_hum = min(max((hum - 70) / 30.0, 0.0), 1.0) * 30 if hum is not None else 0.0
    if hum is not None and hum >= 85:
        parts.append(f"umidade {fmt(hum, 0)}%")
    # Vento e horario so contam com saturacao indicada (spread baixo E umidade alta)
    saturated = spread is not None and spread <= 2.0 and hum is not None and hum >= 90
    s_wind = (20.0 if wind is not None and wind <= 3 else 16.0 if wind is not None and wind <= 5
              else 11.0 if wind is not None and wind <= 10 else 4.0 if wind is not None and wind <= 15 else 0.0) \
        if saturated else 0.0
    if saturated and wind is not None and wind <= 10:
        parts.append(f"vento fraco {fmt(wind, 0)} km/h")
    s_period = (15.0 if hour < 6 else 10.0 if hour >= 18 or hour < 8 else 0.0) if saturated else 0.0
    if s_period:
        parts.append("periodo noturno/madrugada")
    score = round(max(0, min(100, s_spread + s_hum + s_wind + s_period)))
    reason = " + ".join(parts) if parts else "condicoes desfavoraveis no momento"
    return score, risk_level(score), reason


def ensure_forecast_header():
    """Migra o cabeçalho do CSV para FIELDS (streaming) se novas colunas
    foram adicionadas; linhas antigas preservadas, campos novos vazios.
    Retorna True se é arquivo novo (cabeçalho deve ser gravado)."""
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        return True
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), [])
    if header == FIELDS:
        return False
    tmp = CSV_PATH.with_suffix(".tmp")
    with CSV_PATH.open(newline="", encoding="utf-8") as src, \
            tmp.open("w", newline="", encoding="utf-8") as dst:
        w = csv.DictWriter(dst, fieldnames=FIELDS)
        w.writeheader()
        for r in csv.DictReader(src):
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(CSV_PATH)
    return False


def _row_key(r):
    return (r.get("run_timestamp", ""), r.get("location_id", ""), r.get("target_time", ""))


def rotate_forecasts_log(run_hour, keep_days=7):
    """Rotacao segura: mantem no CSV ativo apenas os ultimos keep_days (por target_time)
    e arquiva o resto em archive/forecasts_log_YYYY-MM.csv.gz (nada e apagado).
    Cada .csv.gz e regravado em .tmp (com deduplicacao por run/local/alvo) e trocado
    atomicamente ANTES de trocar o CSV ativo — se interromper no meio, a proxima
    execucao reprocessa sem perder nem duplicar linhas."""
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        return False
    cutoff = run_hour - timedelta(days=keep_days)
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        has_expired = False
        for r in csv.DictReader(f):
            try:
                if datetime.fromisoformat(r["target_time"]) < cutoff:
                    has_expired = True
                    break
            except (KeyError, ValueError):
                continue
    if not has_expired:
        return False
    tmp = CSV_PATH.with_suffix(".tmp")
    archive_dir = CSV_PATH.parent / "archive"
    buckets = {}   # ym -> list[dict]
    with CSV_PATH.open(newline="", encoding="utf-8") as src, \
            tmp.open("w", newline="", encoding="utf-8") as dst:
        w = csv.DictWriter(dst, fieldnames=FIELDS)
        w.writeheader()
        for r in csv.DictReader(src):
            clean = {k: r.get(k, "") for k in FIELDS}
            try:
                t_dt = datetime.fromisoformat(r["target_time"])
            except (KeyError, ValueError):
                w.writerow(clean)    # linha sem data legivel: preserva no ativo
                continue
            if t_dt < cutoff:
                buckets.setdefault(t_dt.strftime("%Y-%m"), []).append(clean)
            else:
                w.writerow(clean)
    if buckets:
        archive_dir.mkdir(exist_ok=True)
        for ym, new_rows in buckets.items():
            gz_path = archive_dir / f"forecasts_log_{ym}.csv.gz"
            gz_tmp = archive_dir / f"forecasts_log_{ym}.csv.gz.tmp"
            seen = set()
            with gzip.open(gz_tmp, "wt", newline="", encoding="utf-8") as gf:
                gw = csv.DictWriter(gf, fieldnames=FIELDS)
                gw.writeheader()
                if gz_path.exists() and gz_path.stat().st_size > 0:
                    with gzip.open(gz_path, "rt", newline="", encoding="utf-8") as old_f:
                        for old_r in csv.DictReader(old_f):
                            k = _row_key(old_r)
                            if k not in seen:
                                seen.add(k)
                                gw.writerow({fld: old_r.get(fld, "") for fld in FIELDS})
                for nr in new_rows:
                    k = _row_key(nr)
                    if k not in seen:
                        seen.add(k)
                        gw.writerow(nr)
            gz_tmp.replace(gz_path)
    tmp.replace(CSV_PATH)
    return True


def record_river_reading(nivel_m, fonte, when=None):
    """Registra uma leitura manual do Rio Itapetininga em river_log.csv."""
    when = to_sao_paulo(when) if when is not None else sao_paulo_now()
    fonte_clean = (fonte or "").strip() or "manual"
    is_new = not RIVER_LOG_PATH.exists() or RIVER_LOG_PATH.stat().st_size == 0
    row = {
        "data_hora": when.isoformat(timespec="minutes"),
        "nivel_m": f"{float(nivel_m):.2f}",
        "fonte": fonte_clean,
    }
    with RIVER_LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RIVER_FIELDS)
        if is_new:
            w.writeheader()
        w.writerow(row)
    return row


def read_river_summary(now=None):
    """Resumo do Rio Itapetininga a partir de river_log.csv.
    Sem leitura ha mais de 6h -> 'nível indisponível' (nunca 'normal').
    Tendencia so com >= 2 leituras nas ultimas 24h (|delta| < 0,05 m = estavel).
    Nao define cota de inundacao nem preve hora de cheia."""
    now = to_sao_paulo(now) if now is not None else sao_paulo_now()
    readings = []
    if RIVER_LOG_PATH.exists():
        with RIVER_LOG_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    dt = datetime.fromisoformat(r["data_hora"])
                    lvl = float(r["nivel_m"])
                except (KeyError, ValueError, TypeError):
                    continue
                readings.append((dt, lvl, (r.get("fonte") or "").strip()))
    readings.sort(key=lambda x: x[0])
    if not readings:
        return {"status": "nível indisponível", "available": False, "stale": True,
                "nivel_m": None, "data_hora": None, "fonte": None,
                "tendencia": "indisponível", "delta_m": None}
    last_dt, last_lvl, last_src = readings[-1]
    stale = (now - last_dt) > timedelta(hours=6)
    win24 = [x for x in readings if now - timedelta(hours=24) <= x[0] <= now]
    if len(win24) >= 2:
        delta = round(win24[-1][1] - win24[-2][1], 3)
        tend = "estável" if abs(delta) < 0.05 else ("subindo" if delta > 0 else "baixando")
    else:
        delta = None
        tend = "indisponível"
    return {
        "status": "nível indisponível" if stale else "disponível",
        "available": not stale,
        "stale": stale,
        "nivel_m": None if stale else round(last_lvl, 2),
        "ultimo_nivel_registrado_m": round(last_lvl, 2),
        "data_hora": last_dt.isoformat(timespec="minutes"),
        "fonte": last_src or None,
        "tendencia": tend,
        "delta_m": delta,
    }


def fetch_upstream_rain(lat, lon, now=None):
    """Chuva acumulada em Pilar do Sul (24h, 72h, 7d) via Open-Meteo (past_days=7).
    Sempre marcada como estimativa de modelo."""
    now = to_sao_paulo(now) if now is not None else sao_paulo_now()
    url = (f"{API}?latitude={lat}&longitude={lon}&hourly=precipitation"
           "&timezone=America%2FSao_Paulo&past_days=7&forecast_days=1")
    req = urllib.request.Request(url, headers={"User-Agent": "itape-miniprev/1.0"})
    with urllib.request.urlopen(req, timeout=40) as resp:
        h = json.load(resp)["hourly"]
    times = h.get("time") or []
    precs = h.get("precipitation") or []
    s24 = s72 = s7d = 0.0
    n24 = n72 = n7d = 0
    for t_iso, p in zip(times, precs):
        if p is None:
            continue
        try:
            t_dt = datetime.fromisoformat(t_iso)
        except ValueError:
            continue
        age_h = (now - t_dt).total_seconds() / 3600.0
        if age_h < 0:
            continue
        if age_h <= 24:
            s24 += float(p)
            n24 += 1
        if age_h <= 72:
            s72 += float(p)
            n72 += 1
        if age_h <= 168:
            s7d += float(p)
            n7d += 1
    return {
        "local": "Pilar do Sul (ponto de referência)",
        "available": n7d > 0,
        "is_model_estimate": True,
        "source": "Open-Meteo (estimativa de modelo — ponto de referência Pilar do Sul, não bacia inteira)",
        "24h_mm": round(s24, 1) if n24 else None,
        "72h_mm": round(s72, 1) if n72 else None,
        "7d_mm": round(s7d, 1) if n7d else None,
    }


def upstream_rain_summary(now=None):
    """Retorna chuva rio acima ou 'indisponível' se coordenadas pendentes."""
    if not PILAR_DO_SUL_COORDS:
        return {
            "local": "Pilar do Sul",
            "available": False,
            "is_model_estimate": True,
            "source": "estimativa de modelo (coordenadas de Pilar do Sul pendentes de confirmacao)",
            "24h_mm": None,
            "72h_mm": None,
            "7d_mm": None,
        }
    try:
        return fetch_upstream_rain(PILAR_DO_SUL_COORDS[0], PILAR_DO_SUL_COORDS[1], now=now)
    except Exception as exc:
        return {
            "local": "Pilar do Sul",
            "available": False,
            "is_model_estimate": True,
            "source": f"estimativa de modelo (indisponível: {exc})",
            "24h_mm": None,
            "72h_mm": None,
            "7d_mm": None,
        }


def existing_run_keys(run_hour):
    """Chaves (bairro, alvo) ja gravadas nesta hora de corrida (anti-duplicacao)."""
    keys = set()
    stamp = run_hour.isoformat(timespec="minutes")
    if CSV_PATH.exists():
        with CSV_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("run_timestamp") == stamp:
                    keys.add((r.get("location_id"), r.get("target_time")))
    return keys


def ml_features(v, target, loc_id, tend, spread):
    """Mesmas features de train_model.py (None se alguma essencial faltar)."""
    cape = v["cape"]
    vals = [v["temperature_2m"], spread, tend, v["relative_humidity_2m"],
            v["cloud_cover"], None if cape is None else max(0.0, min(cape / 2500.0, 4.0)),
            math.sin(2 * math.pi * target.hour / 24), math.cos(2 * math.pi * target.hour / 24),
            math.sin(2 * math.pi * target.timetuple().tm_yday / 365.25),
            math.cos(2 * math.pi * target.timetuple().tm_yday / 365.25),
            1.0 if loc_id == "vila_rio_branco" else 0.0]
    return None if any(x is None for x in vals) else vals


def ml_predict(model, feats, prob_pct):
    """(temp_ajustada_N3, prob_chuva_N3_pct), cada uma None se nao aplicavel."""
    temp_out = rain_out = None
    tm = model.get("temp_model") or {}
    if feats is not None and len(tm.get("weights", [])) == len(feats):
        z = [(x - mu) / sd for x, mu, sd in zip(feats, tm["means"], tm["stds"])]
        temp_out = feats[0] + tm["intercept"] + sum(w * x for w, x in zip(tm["weights"], z))
    rm = model.get("rain_model") or {}
    if feats is not None and prob_pct is not None and len(rm.get("weights", [])) == len(feats) + 1:
        p = min(0.999, max(0.001, prob_pct / 100.0))
        rf = feats + [math.log(p / (1.0 - p))]
        z = [(x - mu) / sd for x, mu, sd in zip(rf, rm["means"], rm["stds"])]
        s = rm["intercept"] + sum(w * x for w, x in zip(rm["weights"], z))
        rain_out = 100.0 / (1.0 + math.exp(-s)) if s >= 0 else 100.0 * math.exp(s) / (1.0 + math.exp(s))
    return temp_out, rain_out


def adj_value(raw, bias, lo=None, hi=None):
    if raw is None or bias is None:
        return raw
    v = raw - bias
    if lo is not None:
        v = max(lo, v)
    if hi is not None:
        v = min(hi, v)
    return v


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def storm_risk(cape, gust, tendency, prob):
    """Score 0-100: CAPE 40 + rajada 25 + queda de pressao 20 + prob. chuva 15."""
    s = 0.0
    if cape is not None:
        s += min(cape / 2500.0, 1.0) * 40
    if gust is not None:
        s += min(gust / 90.0, 1.0) * 25
    if tendency is not None and tendency < 0:
        s += min(-tendency / 6.0, 1.0) * 20
    if prob is not None:
        s += prob / 100.0 * 15
    score = round(max(0, min(100, s)))
    label = "Baixo" if score < 25 else "Atenção" if score < 50 else "Alto" if score < 75 else "Crítico"
    return score, label


def fmt(v, nd=1):
    if v is None:
        return ""
    return int(round(v)) if nd == 0 else round(v, nd)


def process(loc_id, cfg, run_hour, writer, bias_combo=None, model=None,
            weights=None, calib=None, soil_rain_hours=0, existing_keys=None):
    """Busca o ensemble, deriva, grava em streaming e devolve o resumo (24h)."""
    weights = weights or [1.0 / len(MODELS)] * len(MODELS)
    series = fetch_ensemble(cfg["lat"], cfg["lon"], weights)
    press_hist, wind_hist = [], []      # ultimas 4h (inclui as 3h do passado)
    precip_hist = deque(maxlen=24)      # acumulados moveis 3h/24h (inclui passado)
    summ = {"name": cfg["name"], "tmin": None, "tmax": None,
            "gust": None, "gust_t": "", "prob": None, "prob_t": "",
            "atmin": None, "atmax": None, "agust": None, "agust_t": "",
            "aprob": None, "aprob_t": "", "adj_used": False, "gust_adj": False,
            "lvl_temp": "N1", "lvl_rain": "N1", "tspread_sum": 0.0, "tspread_n": 0,
            "lightning_score": -1, "lightning_t": "", "lightning_label": "Baixo", "lightning_reason": "",
            "flood_score": -1, "flood_t": "", "flood_label": "Baixo", "flood_reason": "",
            "flood_p3": None, "flood_p24": None,
            "fog_score": -1, "fog_t": "", "fog_label": "Baixo", "fog_reason": "",
            "hourly": [],   # [target_time, temp, prob_crua, prob_cal, rajada, risco] (p/ snapshot estatico)
            "risk": -1, "risk_t": "", "label": "Baixo", "code": None, "code_t": ""}
    bias_combo = bias_combo or {}
    model = model or {}
    existing_keys = existing_keys if existing_keys is not None else set()
    end = run_hour + timedelta(hours=HORIZON_HOURS)

    for t_iso, v, model_temps, t_spread in series:
        target = datetime.fromisoformat(t_iso)
        press_hist.append(v["pressure_msl"])
        wind_hist.append(v["wind_direction_10m"])
        precip_hist.append(v["precipitation"] or 0.0)
        if len(press_hist) > 4:
            press_hist.pop(0)
            wind_hist.pop(0)
        if not (run_hour <= target < end):
            continue                    # passado so alimenta os indicadores

        tend = (v["pressure_msl"] - press_hist[0]
                if len(press_hist) == 4 and v["pressure_msl"] is not None
                and press_hist[0] is not None else None)
        spread = (v["temperature_2m"] - v["dew_point_2m"]
                  if v["temperature_2m"] is not None and v["dew_point_2m"] is not None else None)
        wchange = (ang_diff(v["wind_direction_10m"], wind_hist[0])
                   if len(wind_hist) == 4 and v["wind_direction_10m"] is not None
                   and wind_hist[0] is not None else None)
        lead_h = int((target - run_hour).total_seconds() // 3600)
        # Ajustado: temperatura N3 -> N2 -> ensemble; chuva: Platt -> N3 -> N2 -> ensemble
        bc = bias_combo.get(f"{period_of(target.hour)}|{band_of(lead_h)}", {})
        feats = ml_features(v, target, loc_id, tend, spread) if model else None
        t_n3, p_n3 = ml_predict(model, feats, v["precipitation_probability"]) if model else (None, None)
        p_cal = apply_calibration(calib, v["precipitation_probability"],
                                  v["relative_humidity_2m"], spread)
        rain_cal_value = p_cal if p_cal is not None else v["precipitation_probability"]
        score, label = storm_risk(v["cape"], v["wind_gusts_10m"], tend, rain_cal_value)
        if t_n3 is not None:
            adj_t, summ["lvl_temp"] = t_n3, "N3"
        elif bc.get("temp_c_bias_efetivo") is not None:
            adj_t, summ["lvl_temp"] = adj_value(v["temperature_2m"], bc["temp_c_bias_efetivo"]), "N2"
        else:
            adj_t = v["temperature_2m"]
        adj_g = adj_value(v["wind_gusts_10m"], bc.get("gust_kmh_bias_efetivo"), lo=0)
        if bc.get("gust_kmh_bias_efetivo") is not None:
            summ["gust_adj"] = True
        rb = bc.get("rain_prob_bias_efetivo")
        if p_cal is not None:
            adj_p, summ["lvl_rain"] = p_cal, "Cal"
        elif p_n3 is not None:
            adj_p, summ["lvl_rain"] = p_n3, "N3"
        elif rb is not None:
            adj_p, summ["lvl_rain"] = adj_value(v["precipitation_probability"], rb * 100, 0, 100), "N2"
        else:
            adj_p = v["precipitation_probability"]
        if t_n3 is not None or p_cal is not None or p_n3 is not None or bc.get("temp_c_bias_efetivo") is not None \
                or bc.get("gust_kmh_bias_efetivo") is not None or rb is not None:
            summ["adj_used"] = True

        # Indices locais de risco (0-100) + acumulados de precipitacao
        p3 = sum(list(precip_hist)[-3:])
        p24 = sum(precip_hist)
        lk_s, lk_l, lk_r = lightning_risk(v["cape"], rain_cal_value, tend,
                                          v["cloud_cover"], v["wind_gusts_10m"])
        fl_s, fl_l, fl_r = flood_risk(v["precipitation"], p3, p24, soil_rain_hours)
        fg_s, fg_l, fg_r = fog_risk(spread, v["relative_humidity_2m"],
                                    v["wind_speed_10m"], target.hour)
        conf = "Alta" if t_spread <= 0.8 else "Média" if t_spread <= 1.8 else "Baixa"

        row_key = (loc_id, t_iso)
        if row_key in existing_keys:
            pass    # mesma hora ja gravada — nao duplica linha
        else:
            existing_keys.add(row_key)
            writer.writerow({
            "run_timestamp": run_hour.isoformat(timespec="minutes"),
            "location_id": loc_id,
            "target_time": t_iso,
            "lead_time_hours": lead_h,
            **{k: fmt(v[k], 2 if k == "precipitation" else 1) for k in VARS},
            "pressure_tendency_3h_hpa": fmt(tend),
            "temp_dew_spread_c": fmt(spread),
            "wind_dir_change_3h_deg": fmt(wchange, 0),
            "storm_risk_score": score,
            "storm_risk_label": label,
            "ensemble_temp_spread_c": fmt(t_spread),
            "ensemble_confidence": conf,
            "precip_prob_calibrated": fmt(rain_cal_value, 0),
            "calibration_status": (calib or {}).get("status", "aguardando_dados"),
            "lightning_risk_score": lk_s, "lightning_risk_label": lk_l, "lightning_reason": lk_r,
            "flood_risk_score": fl_s, "flood_risk_label": fl_l, "flood_reason": fl_r,
            "flood_precip_3h_mm": fmt(p3, 1), "flood_precip_24h_mm": fmt(p24, 1),
            "fog_risk_score": fg_s, "fog_risk_label": fg_l, "fog_reason": fg_r,
            **{f"temp_{m}": fmt(model_temps[i]) for i, m in enumerate(MODELS)},
        })

        # Agregados do painel (escalares, sem acumular serie)
        t = v["temperature_2m"]
        if t is not None:
            summ["tmin"] = t if summ["tmin"] is None else min(summ["tmin"], t)
            summ["tmax"] = t if summ["tmax"] is None else max(summ["tmax"], t)
        if v["wind_gusts_10m"] is not None and (summ["gust"] is None or v["wind_gusts_10m"] > summ["gust"]):
            summ["gust"], summ["gust_t"] = v["wind_gusts_10m"], t_iso[11:16]
        if v["precipitation_probability"] is not None and (summ["prob"] is None or v["precipitation_probability"] > summ["prob"]):
            summ["prob"], summ["prob_t"] = v["precipitation_probability"], t_iso[11:16]
        if adj_t is not None:
            summ["atmin"] = adj_t if summ["atmin"] is None else min(summ["atmin"], adj_t)
            summ["atmax"] = adj_t if summ["atmax"] is None else max(summ["atmax"], adj_t)
        if adj_g is not None and (summ["agust"] is None or adj_g > summ["agust"]):
            summ["agust"], summ["agust_t"] = adj_g, t_iso[11:16]
        if adj_p is not None and (summ["aprob"] is None or adj_p > summ["aprob"]):
            summ["aprob"], summ["aprob_t"] = adj_p, t_iso[11:16]
        if score > summ["risk"]:
            summ["risk"], summ["risk_t"], summ["label"] = score, t_iso[11:16], label
        summ["tspread_sum"] += t_spread
        summ["tspread_n"] += 1
        if lk_s > summ["lightning_score"]:
            summ["lightning_score"], summ["lightning_t"] = lk_s, t_iso[11:16]
            summ["lightning_label"], summ["lightning_reason"] = lk_l, lk_r
        if fl_s > summ["flood_score"]:
            summ["flood_score"], summ["flood_t"] = fl_s, t_iso[11:16]
            summ["flood_label"], summ["flood_reason"] = fl_l, fl_r
            summ["flood_p3"], summ["flood_p24"] = round(p3, 1), round(p24, 1)
        if fg_s > summ["fog_score"]:
            summ["fog_score"], summ["fog_t"] = fg_s, t_iso[11:16]
            summ["fog_label"], summ["fog_reason"] = fg_l, fg_r
        if summ["code"] is None:
            summ["code"], summ["code_t"] = v["weather_code"], t_iso[11:16]
        summ["hourly"].append([t_iso, v["temperature_2m"], v["precipitation_probability"],
                               rain_cal_value, v["wind_gusts_10m"], score,
                               spread, v["relative_humidity_2m"], v["cloud_cover"], v["cape"],
                               tend, v["precipitation"], lk_s, fl_s, fg_s,
                               *model_temps])
    return summ


def save_snapshot(summaries, run_hour, weights, maes, calib, model_counts=None,
                  degraded=False, failed_locations=None, river=None):
    """Resumo leve (< 10 KB) da corrida para HUD/bot consumir."""
    def r3(v):
        return None if v is None else round(float(v), 3)

    def conf_of(s):
        if not s["tspread_n"]:
            return "Baixa", None
        mean = s["tspread_sum"] / s["tspread_n"]
        return ("Alta" if mean <= 0.8 else "Média" if mean <= 1.8 else "Baixa"), round(mean, 2)

    locs = {}
    for loc_id, s in summaries.items():
        conf, mean_spread = conf_of(s)
        hh = s.get("hourly") or []
        locs[loc_id] = {
            "name": s["name"], "temp_min": r3(s["tmin"]), "temp_max": r3(s["tmax"]),
            "temp_adj_min": r3(s["atmin"]), "temp_adj_max": r3(s["atmax"]),
            "ensemble_spread_c": mean_spread, "confidence": conf,
            "rain_prob_raw_max": r3(s["prob"]), "rain_prob_adj_max": r3(s["aprob"]),
            "gust_max": r3(s["gust"]),
            "storm_risk": {"score": s["risk"], "label": s["label"], "time": s["risk_t"]},
            "lightning": {"score": s["lightning_score"], "label": s["lightning_label"],
                          "peak_time": s["lightning_t"], "reason": s["lightning_reason"]},
            "flood": {"score": s["flood_score"], "label": s["flood_label"], "peak_time": s["flood_t"],
                      "precip_3h_mm": s["flood_p3"], "precip_24h_mm": s["flood_p24"],
                      "reason": s["flood_reason"]},
            "fog": {"score": s["fog_score"], "label": s["fog_label"],
                    "peak_time": s["fog_t"], "reason": s["fog_reason"]},
            "weather_code": s["code"],
            "hourly": {"time": [h[0] for h in hh], "temp": [r3(h[1]) for h in hh],
                       "prob_raw": [r3(h[2]) for h in hh], "prob_cal": [r3(h[3]) for h in hh],
                       "gust": [r3(h[4]) for h in hh], "risk_score": [h[5] for h in hh],
                       "spread": [r3(h[6]) for h in hh], "hum": [r3(h[7]) for h in hh],
                       "cloud": [r3(h[8]) for h in hh], "cape": [r3(h[9]) for h in hh],
                       "tend": [r3(h[10]) for h in hh], "precip": [r3(h[11]) for h in hh],
                       "raio": [h[12] for h in hh], "ench": [h[13] for h in hh], "nebl": [h[14] for h in hh],
                       "model_temps": {m: [r3(h[15 + i]) for h in hh] for i, m in enumerate(MODELS)}},
        }
    level = "N3" if any(s["lvl_temp"] == "N3" for s in summaries.values()) else \
        "N2" if any(s["adj_used"] for s in summaries.values()) else "N1"
    snap = {"api_version": "1.0.0", "generated_at": run_hour.isoformat(timespec="minutes"), "level": level,
            "disclaimer": DISCLAIMER,
            "degraded": bool(degraded), "failed_locations": list(failed_locations or []),
            "models": list(MODELS),
            "weights": {m: round(weights[i], 3) for i, m in enumerate(MODELS)},
            "model_mae_14d_temp": maes,
            "model_usage": {m: {"weight": round(weights[i], 3), "share_pct": round(weights[i] * 100, 1),
                                "mae14d_temp": maes.get(m), "pairs14d": (model_counts or {}).get(m, 0)}
                            for i, m in enumerate(MODELS)},
            "calibration": {"status": calib.get("status"), "n_pairs": calib.get("n"),
                            "brier_before": calib.get("brier_before"), "brier_after": calib.get("brier_after")},
            "river": river,
            "locations": locs}
    tmp = SNAPSHOT_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))   # compacto (< 10 KB)
    tmp.replace(SNAPSHOT_PATH)
    docs_dir = SNAPSHOT_PATH.parent / "docs"   # pasta publicavel (GitHub Pages)
    docs_dir.mkdir(exist_ok=True)
    (docs_dir / "last_snapshot.json").write_bytes(SNAPSHOT_PATH.read_bytes())
    save_public_api(snap, locs, degraded=degraded, failed_locations=failed_locations,
                    base_dir=SNAPSHOT_PATH.parent)
    return conf_of


def save_public_api(snap, locs, degraded=False, failed_locations=None, base_dir=None):
    """API publica estatica (somente leitura) em api/v1/*.json e docs/api/v1/,
    para publicar junto do index.html (GitHub Pages em /docs). Sobrescreve os
    mesmos arquivos a cada corrida — disco estavel. Nada administrativo aqui."""
    root = Path(base_dir) if base_dir else Path(__file__).parent
    docs_dir = root / "docs"
    docs_dir.mkdir(exist_ok=True)
    index_src = root / "index.html"
    if index_src.exists():
        (docs_dir / "index.html").write_bytes(index_src.read_bytes())

    def write(path, obj):
        t = path.with_suffix(".tmp")
        with t.open("w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        t.replace(path)

    for api_dir in (root / "api" / "v1", docs_dir / "api" / "v1"):
        (api_dir / "forecasts").mkdir(parents=True, exist_ok=True)
        (api_dir / "locations").mkdir(parents=True, exist_ok=True)
        write(api_dir / "health.json", {"status": "degraded" if degraded else "ok",
                                        "degraded": bool(degraded),
                                        "failed_locations": list(failed_locations or []),
                                        "disclaimer": DISCLAIMER,
                                        "api_version": "1.0.0",
                                        "generated_at": snap["generated_at"]})
        write(api_dir / "forecasts" / "latest.json", snap)
        write(api_dir / "status.json", {
            "api_version": "1.0.0", "generated_at": snap["generated_at"], "level": snap["level"],
            "disclaimer": DISCLAIMER,
            "degraded": bool(degraded), "failed_locations": list(failed_locations or []),
            "models": snap["models"], "weights": snap["weights"],
            "model_mae_14d_temp": snap["model_mae_14d_temp"], "model_usage": snap.get("model_usage"),
            "calibration": snap["calibration"], "river": snap.get("river"),
            "locations": list(locs.keys()),
            "endpoints": ["health.json", "status.json", "forecasts/latest.json",
                          "locations/centro.json", "locations/vila_rio_branco.json", "index.json"]})
        for loc_id, data in locs.items():
            write(api_dir / "locations" / f"{loc_id}.json",
                  {"api_version": "1.0.0", "generated_at": snap["generated_at"],
                   "disclaimer": DISCLAIMER, "location_id": loc_id, **data})
        write(api_dir / "index.json", {
            "api_version": "1.0.0", "generated_at": snap["generated_at"],
            "disclaimer": DISCLAIMER,
            "description": "API publica somente leitura do Itape-MiniPrev (Centro e Vila Rio Branco, Itapetininga/SP).",
            "endpoints": {
                "/api/v1/health.json": "situacao do servico de dados",
                "/api/v1/status.json": "nivel do modelo, calibracao e modelos do ensemble",
                "/api/v1/forecasts/latest.json": "ultima previsao completa dos dois bairros (24h, riscos Raio/Enchente/Neblina)",
                "/api/v1/locations/centro.json": "ultima previsao do Centro",
                "/api/v1/locations/vila_rio_branco.json": "ultima previsao da Vila Rio Branco"}})


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows (cp1252)
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--rio", type=float, default=None, help="Registra leitura manual do Rio Itapetininga (m)")
    parser.add_argument("--fonte", type=str, default="manual", help="Fonte da leitura do rio")
    args = parser.parse_args(argv if argv is not None else [])
    if args.rio is not None:
        row = record_river_reading(args.rio, args.fonte)
        print(f"Leitura registrada em {RIVER_LOG_PATH.name}: {row['data_hora']} | {row['nivel_m']} m | {row['fonte']}")
        print(DISCLAIMER)
        return 0
    run_hour = sao_paulo_now().replace(minute=0, second=0, microsecond=0)
    new_file = ensure_forecast_header()
    rotate_forecasts_log(run_hour, keep_days=7)
    seen_keys = existing_run_keys(run_hour)
    bias_by_loc, bias_meta = load_bias()
    model = load_model()
    weights, maes, model_counts = ensemble_weights(run_hour)
    calib = fit_calibration(run_hour)
    soil = recent_rain_hours(run_hour)
    river = read_river_summary(run_hour)
    river["upstream_rain"] = upstream_rain_summary(run_hour)
    summaries = {}
    failed = []

    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for loc_id, cfg in POINTS.items():
            try:
                summaries[loc_id] = process(loc_id, cfg, run_hour, writer,
                                            bias_by_loc.get(loc_id), model,
                                            weights, calib, soil.get(loc_id, 0),
                                            existing_keys=seen_keys)
            except Exception as exc:  # sem rede num ponto nao derruba o outro
                failed.append(loc_id)
                print(f"ERRO em {loc_id}: {exc}", file=sys.stderr)
        f.flush()
    if not summaries:
        print("ERRO: todos os pontos falharam — ultimo snapshot preservado, nada sobrescrito.",
              file=sys.stderr)
        return 1
    degraded = bool(failed)
    if degraded:
        print(f"AVISO: modo degradado — falharam: {', '.join(failed)}", file=sys.stderr)
    conf_of = save_snapshot(summaries, run_hour, weights, maes, calib, model_counts,
                            degraded=degraded, failed_locations=failed, river=river)

    # Painel comparativo (proximas 24h): modelo cru x ajustado local
    print(f"Itape-MiniPrev  {run_hour:%d/%m %H:%M}  (America/Sao_Paulo)  ->  {CSV_PATH.name}")
    print(f"AVISO: {DISCLAIMER}")
    print(f"{'Ponto':<16}{'Ens.temp':>12}{'Conf.':>8}{'Raj.max':>14}{'Chuva crua':>12} | {'Ajust.temp':>12}{'Chuva cal.':>12} | Maior risco")
    for s in summaries.values():
        code = WMO.get(s["code"], "?") if s["code"] is not None else "-"
        conf_label, conf_mean = conf_of(s)

        def rng(a, b):
            return f"{fmt(a)}-{fmt(b)}°C" if b is not None else "-"

        def gust_s(g, t):
            return f"{fmt(g, 0)} km/h {t}" if g is not None else "-"

        def prob_s(p, t):
            return f"{fmt(p, 0)}% {t}" if p is not None else "-"
        risk_s = f"{s['risk']} {s['risk_t']} ({s['label']}) {s['code_t']} {code}"
        print(f"{s['name']:<16}{rng(s['tmin'], s['tmax']):>12}{conf_label:>8} {gust_s(s['gust'], s['gust_t']):>14}"
              f" {prob_s(s['prob'], s['prob_t']):>12} | {rng(s['atmin'], s['atmax']):>12}"
              f" {prob_s(s['aprob'], s['aprob_t']):>12} | {risk_s}")
        print(f"  Raio {s['lightning_score']} {s['lightning_label']} {s['lightning_t']} ({s['lightning_reason']})"
              f" | Enchente {s['flood_score']} {s['flood_label']} {s['flood_t']} "
              f"(3h {fmt(s['flood_p3'])}/24h {fmt(s['flood_p24'])} mm; {s['flood_reason']})"
              f" | Neblina {s['fog_score']} {s['fog_label']} {s['fog_t']} ({s['fog_reason']})")
    def lvl_line(s):
        return (f"{s['name']}: temp {s['lvl_temp']}, chuva {s['lvl_rain']}, "
                f"rajada {'N2' if s['gust_adj'] else 'N1'}")
    if calib["status"] == "calibrada":
        print(f"Calibracao de chuva ativa (Platt): Brier teste {calib['brier_before']} -> {calib['brier_after']} (n={calib['n']}).")
    elif calib["status"] == "aguardando_dados":
        print("Aviso: calibracao aguardando mais historico — probabilidade do modelo mantida.")
    else:
        print("Aviso: calibracao sem ganho no teste — probabilidade do modelo mantida.")
    if any(s["lvl_temp"] == "N3" or s["lvl_rain"] in ("N3", "Cal") for s in summaries.values()):
        print(f"Nivel 3 ativo (model_weights.json {model.get('trained_at', '?')}) — "
              + " | ".join(lvl_line(s) for s in summaries.values())
              + " | CSV segue gravando o cru.")
    elif not bias_meta and not model:
        print("Aviso: sem bias_stats.json/model_weights.json — Ajustado = cru "
              "(rode bias_corrector.py e/ou train_model.py).")
    elif not any(s["adj_used"] for s in summaries.values()):
        print("Aviso: sem correcao valida (modelo/vies insuficientes) — valores = previsao original.")
    else:
        print(f"Nivel 2 ativo (bias_stats.json {bias_meta.get('generated_at', '?')}) — "
              + " | ".join(lvl_line(s) for s in summaries.values())
              + " | CSV segue gravando o cru.")
    up = river.get("upstream_rain") or {}
    up_s = (f"24h {up['24h_mm']} mm / 72h {up['72h_mm']} mm / 7d {up['7d_mm']} mm"
            if up.get("available") else "indisponível")
    lvl_s = f"{river['nivel_m']:.2f} m" if river.get("available") and river.get("nivel_m") is not None else "nível indisponível"
    print(f"Rio Itapetininga: {lvl_s} ({river.get('data_hora') or 'sem leitura'}) | "
          f"tendência: {river.get('tendencia', 'indisponível')} | "
          f"chuva Pilar do Sul ({up.get('source', 'estimativa de modelo')}): {up_s}")
    if len(summaries) == 2:
        a, b = summaries.values()
        if None not in (a["tmax"], b["tmax"], a["gust"], b["gust"]):
            print(f"Dif. Centro x Vila Rio Branco: Tmax {a['tmax'] - b['tmax']:+.1f}°C | "
                  f"rajada {a['gust'] - b['gust']:+.0f} km/h | "
                  f"risco {a['risk'] - b['risk']:+d} pts")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
