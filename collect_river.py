"""Coletor automatico do Rio Itapetininga — rota oficial ANA HidroWebService.
Estacao fluviometrica: 64065000 (Itapetininga/SP, Porto Velho; DAEE 5E-006).
Somente biblioteca padrao.

Documentacao oficial: https://www.ana.gov.br/hidrowebservice/api-docs/
- Autenticacao: GET /EstacoesTelemetricas/OAUth/v1
  Headers: Identificador, Senha  ->  items.tokenautenticacao (Bearer, ~60 min)
- Dados: GET /EstacoesTelemetricas/HidroinfoanaSerieTelemetricaAdotada/v1
  Query: CodigoDaEstacao=64065000&TipoFiltroData=DATA_LEITURA&RangeIntervaloDeBusca=DIAS_30
- Credenciais via variaveis de ambiente (nunca hardcoded):
  ANA_IDENTIFICADOR  e  ANA_SENHA
  (solicitacao gratuita: hidro@ana.gov.br ou telemetria@ana.gov.br)
- Unidade de Cota_Adotada na ANA: cm -> convertido para metros (/ 100.0).
- Grava somente novas leituras em river_log.csv (atomic .tmp + replace),
  sem duplicar por data_hora. Dado ausente e ignorado, nunca vira 0.

Uso:  python collect_river.py
"""
import csv
import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

BASE_URL = "https://www.ana.gov.br/hidrowebservice"
AUTH_URL = f"{BASE_URL}/EstacoesTelemetricas/OAUth/v1"
DATA_URL = f"{BASE_URL}/EstacoesTelemetricas/HidroinfoanaSerieTelemetricaAdotada/v1"
STATION_CODE = "64065000"
SOURCE_NAME = "ANA HidroWebService (64065000 / Porto Velho)"
RIVER_LOG_PATH = Path(__file__).with_name("river_log.csv")
RIVER_FIELDS = ["data_hora", "nivel_m", "fonte"]


def get_token(identificador, senha, timeout=25):
    req = urllib.request.Request(
        AUTH_URL,
        headers={
            "Identificador": identificador,
            "Senha": senha,
            "User-Agent": "itape-miniprev/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    items = data.get("items") or {}
    token = items.get("tokenautenticacao") or data.get("tokenautenticacao")
    if not token:
        raise RuntimeError(f"Token nao encontrado na resposta OAUth/v1: {list(data.keys())}")
    return token


def fetch_series(token, station_code=STATION_CODE, range_busca="DIAS_30", timeout=30):
    query = urllib.parse.urlencode({
        "CodigoDaEstacao": station_code,
        "TipoFiltroData": "DATA_LEITURA",
        "RangeIntervaloDeBusca": range_busca,
    })
    req = urllib.request.Request(
        f"{DATA_URL}?{query}",
        headers={
            "Authorization": f"Bearer {token}",
            "User-Agent": "itape-miniprev/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def _parse_dt(raw):
    if not raw:
        return None
    s = str(raw).strip().replace("Z", "")
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def parse_readings(payload):
    """Extrai [(data_hora_iso, nivel_m, fonte)] do JSON da ANA.
    Cota_Adotada vem em cm -> converte para metros (/ 100.0). Null e ignorado."""
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        return []
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_cota = item.get("Cota_Adotada")
        if raw_cota is None or str(raw_cota).strip() == "":
            continue
        try:
            cota_cm = float(str(raw_cota).replace(",", "."))
        except ValueError:
            continue
        dt = _parse_dt(item.get("Data_Hora_Medicao"))
        if dt is None:
            continue
        out.append({
            "data_hora": dt.isoformat(timespec="minutes"),
            "nivel_m": f"{cota_cm / 100.0:.2f}",
            "fonte": SOURCE_NAME,
        })
    out.sort(key=lambda r: r["data_hora"])
    return out


def merge_river_log(new_rows, path=None):
    """Mescla novas leituras em river_log.csv sem duplicar (chave: data_hora).
    Grava em .tmp e troca atomicamente."""
    path = path or RIVER_LOG_PATH
    rows_by_dt = {}
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = (r.get("data_hora") or "").strip()
                if k:
                    rows_by_dt[k] = {fld: r.get(fld, "") for fld in RIVER_FIELDS}

    added = 0
    for r in new_rows:
        k = r["data_hora"]
        if k not in rows_by_dt:
            rows_by_dt[k] = r
            added += 1

    if added == 0 and path.exists():
        return 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RIVER_FIELDS)
        w.writeheader()
        for k in sorted(rows_by_dt):
            w.writerow(rows_by_dt[k])
    tmp.replace(path)
    return added


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    identificador = os.environ.get("ANA_IDENTIFICADOR", "").strip()
    senha = os.environ.get("ANA_SENHA", "").strip()
    if not identificador or not senha:
        print(
            "ERRO ANA: configure as variaveis de ambiente ANA_IDENTIFICADOR e ANA_SENHA "
            "(cadastro gratuito em hidro@ana.gov.br). Nada foi gravado em river_log.csv.",
            file=sys.stderr,
        )
        return 2
    try:
        token = get_token(identificador, senha)
        payload = fetch_series(token, STATION_CODE)
        readings = parse_readings(payload)
        added = merge_river_log(readings)
    except Exception as exc:
        print(f"ERRO ANA ao coletar estacao {STATION_CODE}: {exc}", file=sys.stderr)
        return 1
    print(f"OK ANA {STATION_CODE}: {len(readings)} leituras validas, {added} nova(s) em {RIVER_LOG_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
