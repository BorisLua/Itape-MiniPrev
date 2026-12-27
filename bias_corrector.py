"""Correcao de vies (Nivel 2) — streaming, somente acumuladores soma/contagem.

Le observations_log.csv (indice de busca, 1 entrada/obs registrada manualmente)
e forecasts_log.csv linha a linha via csv.DictReader, sem guardar listas.
Erro medio (vies) = previsao - observado, por bairro x periodo do dia x
faixa de antecedencia, para temperatura, rajada e prob. de chuva.

Saida: bias_stats.json (resumo compacto, poucos KB). Combinacao com < 10 pares
usa o vies geral do bairro (>= 10); sem isso, bias_efetivo = None (cru + aviso).

Uso:  python bias_corrector.py
"""
import csv
import gzip
import json
import sys
from datetime import datetime
from pathlib import Path

DIR = Path(__file__).parent
OBS_PATH = DIR / "observations_log.csv"
FC_PATH = DIR / "forecasts_log.csv"
OUT_PATH = DIR / "bias_stats.json"
MIN_PAIRS = 10
LOCATIONS = ("centro", "vila_rio_branco")
PERIODS = ("madrugada", "manha", "tarde", "noite")       # 00-05, 06-11, 12-17, 18-23
BANDS = ("curto", "medio", "longo")                      # <=6h, 7-24h, >24h
VARS = ("temp_c", "gust_kmh", "rain_prob")


def period_of(hour):
    return PERIODS[hour // 6]


def band_of(lead_h):
    return "curto" if lead_h <= 6 else "medio" if lead_h <= 24 else "longo"


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def new_acc():
    return {v: [0.0, 0] for v in VARS}                   # var -> [soma_erro, n]


def add(acc, var, err):
    if err is not None:
        acc[var][0] += err
        acc[var][1] += 1


def bias_of(acc_var):
    s, n = acc_var
    return round(s / n, 3) if n else None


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


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # 1) Observacoes: indice (local, hora-truncada) -> (temp, choveu, rajada)
    obs = {}
    if OBS_PATH.exists():
        with OBS_PATH.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    t = datetime.fromisoformat(r["obs_time"]).replace(minute=0, second=0, microsecond=0)
                except (KeyError, ValueError):
                    continue
                obs[(r["location_id"], t.isoformat(timespec="minutes"))] = (
                    num(r.get("temp_c")), num(r.get("choveu")), num(r.get("rajada_kmh")))
    else:
        print(f"AVISO: {OBS_PATH.name} nao encontrado — nenhuma correcao gerada.")

    # 2) Previsoes em streaming: so acumuladores (soma/contagem) por combinacao
    geral = {loc: new_acc() for loc in LOCATIONS}
    combo = {(loc, p, b): new_acc() for loc in LOCATIONS for p in PERIODS for b in BANDS}
    pairs = 0
    archive_dir = FC_PATH.parent / "archive"
    has_gz = archive_dir.exists() and any(archive_dir.glob("forecasts_log_*.csv.gz"))
    if FC_PATH.exists() or has_gz:
        for r in iter_forecast_rows():
            try:
                target = datetime.fromisoformat(r["target_time"])
            except (KeyError, ValueError):
                continue
            key = (r.get("location_id"), target.isoformat(timespec="minutes"))
            if key not in obs or key[0] not in geral:
                continue
            o_temp, o_choveu, o_raj = obs[key]
            lead = num(r.get("lead_time_hours"))
            ck = (key[0], period_of(target.hour), band_of(int(lead) if lead is not None else 0))
            pairs += 1
            for acc in (geral[key[0]], combo[ck]):
                add(acc, "temp_c", (num(r.get("temperature_2m")) - o_temp)
                    if o_temp is not None and num(r.get("temperature_2m")) is not None else None)
                add(acc, "gust_kmh", (num(r.get("wind_gusts_10m")) - o_raj)
                    if o_raj is not None and num(r.get("wind_gusts_10m")) is not None else None)
                prob = num(r.get("precipitation_probability"))
                add(acc, "rain_prob", (prob / 100.0 - o_choveu)
                    if o_choveu is not None and prob is not None else None)
    else:
        print(f"AVISO: {FC_PATH.name} nao encontrado.")

    # 3) Resolve fallback e grava resumo compacto
    locations = {}
    for loc in LOCATIONS:
        g = geral[loc]
        entry = {"geral": {v: {"n": g[v][1], "bias": bias_of(g[v])} for v in VARS},
                 "combinacoes": {}}
        for p in PERIODS:
            for b in BANDS:
                c = combo[(loc, p, b)]
                flat = {}
                for v in VARS:
                    if c[v][1] >= MIN_PAIRS:
                        eff, fonte = bias_of(c[v]), "combo"
                    elif g[v][1] >= MIN_PAIRS:
                        eff, fonte = bias_of(g[v]), "geral"
                    else:
                        eff, fonte = None, "sem_correcao"
                    flat[f"{v}_n"] = c[v][1]
                    flat[f"{v}_bias"] = bias_of(c[v])
                    flat[f"{v}_bias_efetivo"] = eff
                    flat[f"{v}_fonte"] = fonte
                entry["combinacoes"][f"{p}|{b}"] = flat
        locations[loc] = entry

    stats = {"generated_at": datetime.now().isoformat(timespec="minutes"),
             "min_pairs": MIN_PAIRS, "pairs_matched": pairs, "locations": locations}
    tmp = OUT_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    tmp.replace(OUT_PATH)

    print(f"Pares comparaveis: {pairs} -> {OUT_PATH.name} ({OUT_PATH.stat().st_size} bytes)")
    for loc in LOCATIONS:
        g = locations[loc]["geral"]
        print(f"{loc:<16} geral: temp {g['temp_c']['bias']}°C (n={g['temp_c']['n']}) | "
              f"rajada {g['gust_kmh']['bias']} km/h (n={g['gust_kmh']['n']}) | "
              f"chuva {g['rain_prob']['bias']} (n={g['rain_prob']['n']})")
    print("Fallback: combo <10 pares -> vies geral do bairro; geral <10 -> cru (sem_correcao).")


if __name__ == "__main__":
    main()
