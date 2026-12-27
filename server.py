"""Servidor local do Itape-MiniPrev (stdlib apenas, bind 127.0.0.1).

UI:      GET  /  ou  /index.html          (site + painel admin)
API v1:  GET  /api/v1/health
         GET  /api/v1/status                visao geral (arquivos, nivel, modelo)
         GET  /api/v1/forecasts/latest      ultima corrida por bairro + resumo
         GET  /api/v1/forecasts?limit=&location=
         GET  /api/v1/observations?limit=
         POST /api/v1/observations          201 {data}
         DELETE /api/v1/observations?location_id=&obs_time=
         GET  /api/v1/bias | /api/v1/model | /api/v1/launches?limit=
         POST /api/v1/jobs/bias | jobs/train | jobs/learn | jobs/launch
         GET  /api/v1/exports/{forecasts|observations|launches}.csv
         GET  /api/v1/openapi.json | /api/v1/docs
Erros v1: {"error": {"code": "...", "message": "..."}} com status HTTP coerente.
Rotas legadas /api/status, /api/data, /api/obs, /api/bias, /api/train,
/api/launch e /api/download continuam funcionando.

Uso: python server.py   ->  http://127.0.0.1:8000
"""
import csv
import json
import subprocess
import sys
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

DIR = Path(__file__).parent
HOST, PORT = "127.0.0.1", 8000
API_VERSION = "1.0.0"
FILES = {"forecasts": DIR / "forecasts_log.csv", "observations": DIR / "observations_log.csv",
         "launches": DIR / "launches_log.csv", "auto_learn": DIR / "auto_learn_log.csv"}
OBS_FIELDS = ["obs_time", "location_id", "temp_c", "choveu", "rajada_kmh", "recorded_at"]
LAUNCH_FIELDS = ["launched_at", "event_name", "note", "bias_ok", "train_ok",
                 "model_status", "forecast_ok"]
LOCATIONS = ("centro", "vila_rio_branco")


# ---------------- helpers de dados ----------------
def load_json(name):
    try:
        with (DIR / name).open(encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def file_info(path):
    exists = path.exists()
    rows = 0
    if exists:
        with path.open(encoding="utf-8", errors="replace") as f:
            rows = sum(1 for _ in f)
        rows = max(0, rows - 1)
    return {"exists": exists, "rows": rows, "bytes": path.stat().st_size if exists else 0,
            "updated_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes") if exists else None}


def tail_rows(path, limit, location=None):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        buf = deque(maxlen=max(limit, 1))
        for r in csv.DictReader(f):            # filtro ANTES do limit
            if not location or r.get("location_id") == location:
                buf.append(r)
    return list(buf)


def latest_forecasts():
    out = {}
    rows = tail_rows(FILES["forecasts"], 5000)
    for loc in LOCATIONS:
        mine = [r for r in rows if r.get("location_id") == loc]
        if not mine:
            continue
        run = mine[-1]["run_timestamp"]   # ultima coleta appendada no arquivo
        by_target = {r["target_time"]: r for r in mine if r["run_timestamp"] == run}  # duplicadas: ultima vence
        sel = [by_target[k] for k in sorted(by_target)]

        def extremum(key, fn):
            vals = [r for r in sel if r.get(key) not in (None, "")]
            return fn(vals, key=lambda r: float(r[key])) if vals else None
        summ = {"temp_min": extremum("temperature_2m", min), "temp_max": extremum("temperature_2m", max),
                "gust_max": extremum("wind_gusts_10m", max), "precip_prob_max": extremum("precipitation_probability", max),
                "rain_cal_max": extremum("precip_prob_calibrated", max),
                "lightning_max": extremum("lightning_risk_score", max),
                "flood_max": extremum("flood_risk_score", max),
                "fog_max": extremum("fog_risk_score", max),
                "risk_max": extremum("storm_risk_score", max)}
        snap_loc = (load_json("last_snapshot.json") or {}).get("locations", {}).get(loc) or {}
        if snap_loc.get("temp_adj_min") is not None:
            summ["temp_adj_min"] = {"temperature_2m": snap_loc["temp_adj_min"]}
            summ["temp_adj_max"] = {"temperature_2m": snap_loc["temp_adj_max"]}
        out[loc] = {"run_timestamp": run, "count": len(sel), "rows": sel, "summary": summ}
    return out


def run_script(name, timeout=600):
    r = subprocess.run([sys.executable, str(DIR / name)], cwd=DIR,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return {"ok": r.returncode == 0, "returncode": r.returncode, "output": (r.stdout + r.stderr)[-8000:]}


def add_observation(d):
    loc = d.get("location_id")
    if loc not in LOCATIONS:
        raise ValueError("location_id invalido (use centro ou vila_rio_branco)")
    when = datetime.fromisoformat(str(d.get("obs_time", ""))).replace(minute=0, second=0, microsecond=0)
    row = {"obs_time": when.isoformat(timespec="minutes"), "location_id": loc,
           "temp_c": "" if d.get("temp_c") in (None, "") else round(float(d["temp_c"]), 1),
           "choveu": "" if d.get("choveu") in (None, "") else int(d["choveu"]),
           "rajada_kmh": "" if d.get("rajada_kmh") in (None, "") else round(float(d["rajada_kmh"]), 1),
           "recorded_at": datetime.now().isoformat(timespec="minutes")}
    if row["choveu"] not in ("", 0, 1):
        raise ValueError("choveu deve ser 0 ou 1")
    if row["temp_c"] == "" and row["choveu"] == "" and row["rajada_kmh"] == "":
        raise ValueError("informe ao menos uma observacao: temp_c, choveu ou rajada_kmh")
    path = FILES["observations"]
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OBS_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def delete_observation(loc, obs_time):
    when = datetime.fromisoformat(str(obs_time)).isoformat(timespec="minutes")
    path = FILES["observations"]
    removed = 0
    if path.exists():
        tmp = path.with_suffix(".tmp")
        with path.open(newline="", encoding="utf-8") as src, tmp.open("w", newline="", encoding="utf-8") as dst:
            w = csv.DictWriter(dst, fieldnames=OBS_FIELDS)
            w.writeheader()
            for r in csv.DictReader(src):
                if (r.get("location_id"), r.get("obs_time")) == (loc, when):
                    removed += 1
                else:
                    w.writerow({k: r.get(k, "") for k in OBS_FIELDS})
        tmp.replace(path)
    return removed


def do_launch(event, note):
    stages = [{"name": "bias_nivel2", **run_script("bias_corrector.py")}]
    train = run_script("train_model.py")
    stages.append({"name": "treino_nivel3", **train})
    status = ("promovido_novo" if "RESULTADO: PROMOVIDO" in train["output"]
              else "anterior_mantido" if "REJEITADO" in train["output"] else "desconhecido")
    fc = run_script("forecaster.py")
    stages.append({"name": "coleta_especial", **fc})
    row = {"launched_at": datetime.now().isoformat(timespec="minutes"), "event_name": event,
           "note": note, "bias_ok": "sim" if stages[0]["ok"] else "nao",
           "train_ok": "sim" if train["ok"] else "nao", "model_status": status,
           "forecast_ok": "sim" if fc["ok"] else "nao"}
    path = FILES["launches"]
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LAUNCH_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return {"event_name": event, "model_status": status, "launch": row, "stages": stages}


def status_payload():
    bias, model = load_json("bias_stats.json"), load_json("model_weights.json")
    level = "N3" if model else "N2" if bias and bias.get("pairs_matched") else "N1"
    return {"api_version": API_VERSION, "generated_at": datetime.now().isoformat(timespec="minutes"),
            "level": level, "locations": list(LOCATIONS),
            "files": {k: file_info(p) for k, p in FILES.items()},
            "bias": bias, "model": model,
            "schedule": {"forecast": ["07:00", "19:00"], "auto_learn": "20:00"}}


OPENAPI = {
    "openapi": "3.0.0",
    "info": {"title": "Itape-MiniPrev API", "version": API_VERSION,
             "description": "Previsao local (Centro e Vila Rio Branco, Itapetininga/SP), observacoes reais, vies (N2), modelo ML (N3) e jobs de aprendizado. Erros: {\"error\":{\"code\",\"message\"}}."},
    "servers": [{"url": "http://127.0.0.1:8000"}],
    "paths": {
        "/api/v1/health": {"get": {"summary": "Sau de do servico"}},
        "/api/v1/status": {"get": {"summary": "Visao geral: arquivos, nivel ativo, bias e modelo"}},
        "/api/v1/forecasts/latest": {"get": {"summary": "Ultima corrida por bairro com resumo 24h"}},
        "/api/v1/forecasts": {"get": {"summary": "Lista de previsoes (query: limit, location_id)"}},
        "/api/v1/observations": {"get": {"summary": "Ultimas observacoes reais"},
                                 "post": {"summary": "Registrar observacao {location_id, obs_time, temp_c?, choveu?, rajada_kmh?} -> 201"},
                                 "delete": {"summary": "Remover observacao (query: location_id, obs_time)"}},
        "/api/v1/bias": {"get": {"summary": "Estatisticas de vies (Nivel 2)"}},
        "/api/v1/model": {"get": {"summary": "Pesos e metricas do Nivel 3 (404 se ausente)"}},
        "/api/v1/launches": {"get": {"summary": "Historico de Launchs Especiais"}},
        "/api/v1/jobs/bias": {"post": {"summary": "Recalcula o vies (N2)"}},
        "/api/v1/jobs/train": {"post": {"summary": "Treina o N3; promove so se passar na validacao temporal"}},
        "/api/v1/jobs/learn": {"post": {"summary": "Aprendizado automatico: bias + treino (auto_learn.py)"}},
        "/api/v1/jobs/launch": {"post": {"summary": "Launch Especial: bias -> treino -> coleta especial {event_name, note?}"}},
        "/api/v1/exports/{tipo}.csv": {"get": {"summary": "Download CSV (forecasts|observations|launches)"}},
    },
}


# ---------------- HTTP ----------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_error_v1(self, code, message, status=400):
        self.send_json({"error": {"code": code, "message": message}}, status)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n).decode("utf-8-sig", "replace") or "{}")
        except Exception:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        path = u.path.rstrip("/") or "/"
        q = parse_qs(u.query)
        try:
            if path in ("/", "/index.html"):
                body = (DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/admin", "/admin.html"):
                body = (DIR / "admin.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path in ("/last_snapshot.json", "/ciiagro_hourly_log.csv", "/river_log.csv"):
                target = DIR / path.lstrip("/")
                if not target.is_file():
                    return self.send_error_v1("NOT_FOUND", "arquivo nao encontrado", 404)
                body = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8" if path.endswith(".json") else "text/csv; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
            elif path == "/api/v1/health":
                self.send_json({"status": "ok", "api_version": API_VERSION,
                                "time": datetime.now().isoformat(timespec="minutes")})
            elif path == "/api/v1/status":
                self.send_json(status_payload())
            elif path in ("/api/v1/openapi.json", "/api/v1/openapi"):
                self.send_json(OPENAPI)
            elif path == "/api/v1/docs":
                items = "".join(f"<li><code>{m.upper()}</code> {p} — {d}</li>" for p, v in OPENAPI["paths"].items()
                                for m, d in [(k, v[k].get("summary", "")) for k in v])
                html = ("<!doctype html><meta charset=utf-8><title>Itape-MiniPrev API</title>"
                        "<style>body{font-family:system-ui;max-width:820px;margin:40px auto;padding:0 20px;color:#17212b}"
                        "code{background:#eef2f7;padding:2px 6px;border-radius:4px}li{margin:6px 0}</style>"
                        f"<h1>Itape-MiniPrev API <small>v{API_VERSION}</small></h1><ul>{items}</ul>"
                        "<p>Especificacao: <a href='/api/v1/openapi.json'>/api/v1/openapi.json</a></p>").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif path.startswith("/api/v1/") and path.endswith(".json"):
                # Arquivos da API publica estatica gerados pelo forecaster
                rel = Path(path[len("/api/v1/"):])
                target = (DIR / "api" / "v1" / rel).resolve()
                if DIR.resolve() not in target.parents or not target.is_file():
                    return self.send_error_v1("NOT_FOUND", "recurso nao encontrado", 404)
                body = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/v1/forecasts/latest":
                self.send_json({"data": latest_forecasts()})
            elif path == "/api/v1/forecasts":
                limit = min(500, max(1, int((q.get("limit") or ["50"])[0])))
                loc = (q.get("location_id") or [None])[0]
                rows = tail_rows(FILES["forecasts"], limit, loc)[::-1]
                self.send_json({"data": rows, "meta": {"limit": limit, "returned": len(rows),
                                                       "total": file_info(FILES["forecasts"])["rows"]}})
            elif path == "/api/v1/observations":
                limit = min(500, max(1, int((q.get("limit") or ["50"])[0])))
                rows = tail_rows(FILES["observations"], limit)[::-1]
                self.send_json({"data": rows, "meta": {"limit": limit, "returned": len(rows)}})
            elif path == "/api/v1/launches":
                limit = min(500, max(1, int((q.get("limit") or ["20"])[0])))
                rows = tail_rows(FILES["launches"], limit)[::-1]
                self.send_json({"data": rows, "meta": {"limit": limit, "returned": len(rows)}})
            elif path == "/api/v1/bias":
                bias = load_json("bias_stats.json")
                if bias is None:
                    return self.send_error_v1("NOT_FOUND", "bias_stats.json nao encontrado", 404)
                self.send_json({"data": bias})
            elif path == "/api/v1/model":
                model = load_json("model_weights.json")
                if model is None:
                    return self.send_error_v1("NOT_FOUND", "nenhum modelo Nivel 3 em producao", 404)
                self.send_json({"data": model})
            elif path.startswith("/api/v1/exports/") and path.endswith(".csv"):
                kind = path.split("/")[-1][:-4]
                if kind not in ("forecasts", "observations", "launches"):
                    return self.send_error_v1("NOT_FOUND", "exportacao invalida", 404)
                body = FILES[kind].read_bytes() if FILES[kind].exists() else b""
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{FILES[kind].name}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            # ---- legado (compatibilidade) ----
            elif path == "/api/status":
                s = status_payload()
                self.send_json({"files": s["files"], "bias": s["bias"], "model": s["model"], "now": s["generated_at"]})
            elif path == "/api/download":
                kind = (q.get("type") or ["forecasts"])[0]
                if kind not in FILES:
                    return self.send_json({"error": "tipo invalido"}, 400)
                body = FILES[kind].read_bytes() if FILES[kind].exists() else b""
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{FILES[kind].name}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/data":
                kind = (q.get("type") or ["forecasts"])[0]
                limit = min(500, max(1, int((q.get("limit") or ["50"])[0])))
                if kind not in FILES:
                    return self.send_json({"error": "tipo invalido"}, 400)
                self.send_json({"type": kind, "rows": tail_rows(FILES[kind], limit)[::-1]})
            else:
                return self.send_error_v1("NOT_FOUND", "rota nao encontrada", 404)
        except Exception as exc:
            self.send_error_v1("INTERNAL_ERROR", str(exc), 500)

    def do_POST(self):
        path = (urlparse(self.path).path.rstrip("/") or "/")
        v1 = path.startswith("/api/v1/")
        try:
            jobs = {"/api/v1/jobs/bias": "bias_corrector.py", "/api/v1/jobs/train": "train_model.py",
                    "/api/v1/jobs/learn": "auto_learn.py", "/api/bias": "bias_corrector.py",
                    "/api/train": "train_model.py"}
            if path in jobs:
                self.send_json(run_script(jobs[path]))
            elif path in ("/api/v1/jobs/launch", "/api/launch"):
                d = self.read_json()
                event = str(d.get("event_name") or "Launch especial").strip()[:80] or "Launch especial"
                note = str(d.get("note") or "").strip()[:200]
                result = do_launch(event, note)
                self.send_json({"ok": result["stages"][-1]["ok"], **result})
            elif path in ("/api/v1/observations", "/api/obs"):
                row = add_observation(self.read_json())
                self.send_json({"data": row, "row": row, "ok": True}, 201 if v1 else 200)
            else:
                return self.send_error_v1("NOT_FOUND", "rota nao encontrada", 404)
        except ValueError as exc:
            if v1:
                self.send_error_v1("VALIDATION_ERROR", str(exc), 400)
            else:
                self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            if v1:
                self.send_error_v1("INTERNAL_ERROR", str(exc), 500)
            else:
                self.send_json({"error": str(exc)}, 500)

    def do_DELETE(self):
        path = (urlparse(self.path).path.rstrip("/") or "/")
        if path != "/api/v1/observations":
            return self.send_error_v1("NOT_FOUND", "rota nao encontrada", 404)
        q = parse_qs(urlparse(self.path).query)
        try:
            removed = delete_observation((q.get("location_id") or [""])[0],
                                         (q.get("obs_time") or [""])[0])
            self.send_json({"data": {"removed": removed}})
        except Exception as exc:
            self.send_error_v1("VALIDATION_ERROR", str(exc), 400)


if __name__ == "__main__":
    print(f"Itape-MiniPrev API v{API_VERSION}: http://{HOST}:{PORT}  (docs: /api/v1/docs)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
