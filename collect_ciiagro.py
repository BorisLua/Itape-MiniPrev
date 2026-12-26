"""Coletor CIIAGRO (Janela do Fruticultor) — estacao Itapetininga (id=29).
Somente biblioteca padrao.

Fonte: http://www.ciiagro.org.br/janeladofruticultor/estacao.php?id=29
- Horario da pagina JA e local de Sao Paulo (UTC-3): nao converte.
- Leituras a cada 20 min (3 por hora completa), ultimas ~6h.
- Agrega por hora cheia (YYYY-MM-DDTHH:00): media da temperatura, media da
  umidade, soma da precipitacao. Hora incompleta (< 3 leituras) e marcada
  explicitamente (hora_completa=nao), nunca vira 0.
- Se o layout da pagina mudar, falha com LayoutChangedError sem gravar nada.
- Nota: a pagina exibe "Estação:Itapetininga", mas nao informa o codigo V0390.

Uso:  python collect_ciiagro.py
"""
import csv
import re
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
from pathlib import Path

URL = "http://www.ciiagro.org.br/janeladofruticultor/estacao.php?id=29"
STATION_ID = "ciiagro_id29_itapetininga"
SOURCE_NAME = "CIIAGRO / Janela do Fruticultor (id=29)"
EXPECTED_STATION_RE = re.compile(r"Esta[çc][ãa]o\s*:\s*Itapetininga", re.IGNORECASE)
EXPECTED_SECTION_RE = re.compile(r"Dados\s+meteorol[óo]gicos\s+das\s+[úu]ltimas\s+6\s+horas", re.IGNORECASE)
SAO_PAULO_TZ = timezone(timedelta(hours=-3), "America/Sao_Paulo")
OUT_PATH = Path(__file__).with_name("ciiagro_hourly_log.csv")
FIELDS = [
    "obs_time", "station_id", "temp_c", "umidade_pct", "precip_mm",
    "choveu", "n_leituras", "hora_completa", "fonte", "tipo", "recorded_at",
]


class LayoutChangedError(RuntimeError):
    """Levantada quando o HTML da pagina nao corresponde ao layout esperado."""


class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tables = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cur_table = None
        self._cur_row = None
        self._cur_cell = None
        self._in_thead = False

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "table" and not self._in_table:
            self._in_table = True
            self._cur_table = {"headers": [], "rows": []}
        elif self._in_table and tag == "thead":
            self._in_thead = True
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._cur_row = []
        elif self._in_row and tag in ("td", "th"):
            self._in_cell = True
            self._cur_cell = []

    def handle_endtag(self, tag):
        tag = tag.lower()
        if self._in_cell and tag in ("td", "th"):
            text = re.sub(r"\s+", " ", "".join(self._cur_cell)).strip()
            self._cur_row.append(text)
            self._in_cell = False
        elif self._in_row and tag == "tr":
            if self._cur_row:
                if self._in_thead or (not self._cur_table["headers"] and not self._cur_table["rows"]):
                    self._cur_table["headers"] = self._cur_row
                else:
                    self._cur_table["rows"].append(self._cur_row)
            self._in_row = False
        elif self._in_table and tag == "thead":
            self._in_thead = False
        elif self._in_table and tag == "table":
            self.tables.append(self._cur_table)
            self._in_table = False
            self._cur_table = None

    def handle_data(self, data):
        if self._in_cell:
            self._cur_cell.append(data)


def _parse_num(s):
    if s is None:
        return None
    s = s.strip().replace(",", ".")
    if s == "" or s in ("-", "--", "N/A", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _headers_match(headers):
    if len(headers) != 5:
        return False
    low = [h.lower() for h in headers]
    return (
        "data" in low[0]
        and "temperatura" in low[1]
        and "umidade" in low[2]
        and ("precipita" in low[3] or "chuva" in low[3])
        and "radia" in low[4]
    )


def parse_readings(html):
    """Extrai leituras [(dt_local, temp_c, umid_pct, precip_mm)] da tabela de 6h.
    Lanca LayoutChangedError se qualquer elemento estrutural esperado mudar."""
    if not EXPECTED_STATION_RE.search(html):
        raise LayoutChangedError("Layout alterado: titulo 'Estação:Itapetininga' nao encontrado.")
    if not EXPECTED_SECTION_RE.search(html):
        raise LayoutChangedError("Layout alterado: secao 'Dados meteorológicos das últimas 6 horas' nao encontrada.")

    parser = _TableParser()
    parser.feed(html)
    target = next((t for t in parser.tables if _headers_match(t["headers"])), None)
    if target is None:
        found = [t["headers"] for t in parser.tables]
        raise LayoutChangedError(f"Layout alterado: tabela com 5 colunas esperadas nao encontrada (encontradas: {found}).")
    if not target["rows"]:
        raise LayoutChangedError("Layout alterado: tabela de 6h sem nenhuma linha de dados.")

    readings = []
    for i, row in enumerate(target["rows"], start=1):
        if len(row) != 5:
            raise LayoutChangedError(f"Layout alterado: linha {i} tem {len(row)} colunas (esperado 5): {row!r}")
        try:
            # Horario JA e local de Sao Paulo (UTC-3): nao converter.
            dt = datetime.strptime(row[0].strip(), "%d/%m/%Y %H:%M")
        except ValueError as exc:
            raise LayoutChangedError(f"Layout alterado: data invalida na linha {i}: {row[0]!r}") from exc
        readings.append((dt, _parse_num(row[1]), _parse_num(row[2]), _parse_num(row[3])))
    return readings


def aggregate_hourly(readings, recorded_at=None):
    """Agrega leituras de 20 min por hora cheia (YYYY-MM-DDTHH:00).
    Hora completa exige >= 3 leituras. Dado ausente fica vazio (''), nunca 0."""
    rec_iso = (recorded_at or datetime.now(tz=SAO_PAULO_TZ).replace(tzinfo=None)).isoformat(timespec="minutes")
    buckets = defaultdict(list)
    for dt, temp, umid, precip in readings:
        hour_key = dt.replace(minute=0, second=0, microsecond=0).isoformat(timespec="minutes")
        buckets[hour_key].append((temp, umid, precip))

    out = []
    for hour_key in sorted(buckets):
        items = buckets[hour_key]
        temps = [t for t, _, _ in items if t is not None]
        umids = [u for _, u, _ in items if u is not None]
        precs = [p for _, _, p in items if p is not None]
        n = len(items)
        precip_sum = round(sum(precs), 2) if precs else None
        if precip_sum is None:
            choveu = ""
        else:
            choveu = "1" if precip_sum > 0 else "0"
        out.append({
            "obs_time": hour_key,
            "station_id": STATION_ID,
            "temp_c": f"{sum(temps) / len(temps):.2f}" if temps else "",
            "umidade_pct": f"{sum(umids) / len(umids):.1f}" if umids else "",
            "precip_mm": f"{precip_sum:.2f}" if precip_sum is not None else "",
            "choveu": choveu,
            "n_leituras": str(n),
            "hora_completa": "sim" if n >= 3 else "nao",
            "fonte": SOURCE_NAME,
            "tipo": "medido",
            "recorded_at": rec_iso,
        })
    return out


def upsert_hourly_rows(new_rows, path=None):
    """Grava/atualiza por (obs_time, station_id) usando .tmp + replace atomico.
    So sobrescreve hora existente se a nova tiver >= n_leituras."""
    path = path or OUT_PATH
    existing = {}
    if path.exists() and path.stat().st_size > 0:
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = (r.get("obs_time", ""), r.get("station_id", ""))
                existing[k] = {fld: r.get(fld, "") for fld in FIELDS}

    changed = 0
    for r in new_rows:
        k = (r["obs_time"], r["station_id"])
        old = existing.get(k)
        if old is None:
            existing[k] = r
            changed += 1
        else:
            try:
                old_n = int(old.get("n_leituras") or 0)
            except ValueError:
                old_n = 0
            if int(r["n_leituras"]) > old_n:
                existing[k] = r
                changed += 1

    if changed == 0 and path.exists():
        return 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k in sorted(existing):
            w.writerow(existing[k])
    tmp.replace(path)
    return changed


def fetch_html(url=URL, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "itape-miniprev/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        html = fetch_html()
        readings = parse_readings(html)
        hourly = aggregate_hourly(readings)
        changed = upsert_hourly_rows(hourly)
    except LayoutChangedError as exc:
        print(f"ERRO CIIAGRO (nada gravado): {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERRO CIIAGRO ao coletar {URL}: {exc}", file=sys.stderr)
        return 1
    incompletas = sum(1 for r in hourly if r["hora_completa"] != "sim")
    print(f"OK CIIAGRO: {len(readings)} leituras -> {len(hourly)} horas "
          f"({incompletas} incompleta(s)), {changed} gravada(s)/atualizada(s) em {OUT_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
