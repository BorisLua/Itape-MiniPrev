"""Testes de disco (7d + .csv.gz), Rio Itapetininga e aviso — unittest, sem rede."""
import csv
import gzip
import json
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import bias_corrector
import forecaster
import train_model

RUN = datetime(2026, 12, 26, 12, 0)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def mk_row(target, loc="centro", lead=1, temp=22.0, prob=50.0, hum=80.0, spread=2.0):
    r = {k: "" for k in forecaster.FIELDS}
    iso = target.isoformat(timespec="minutes")
    r.update({
        "run_timestamp": (target - timedelta(hours=lead)).isoformat(timespec="minutes"),
        "location_id": loc,
        "target_time": iso,
        "lead_time_hours": lead,
        "temperature_2m": temp,
        "dew_point_2m": temp - spread,
        "temp_dew_spread_c": spread,
        "relative_humidity_2m": hum,
        "pressure_tendency_3h_hpa": 0.0,
        "cloud_cover": 50.0,
        "cape": 200.0,
        "precipitation_probability": prob,
        "wind_gusts_10m": 15.0,
    })
    for m in forecaster.MODELS:
        r[f"temp_{m}"] = temp
    return r


class FakeRainResp:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self._payload).encode()


class DiscoRioAvisoTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.csv_path = self.base / "forecasts_log.csv"
        self.obs_path = self.base / "observations_log.csv"
        self.snap_path = self.base / "last_snapshot.json"
        self.river_path = self.base / "river_log.csv"
        self.bias_out = self.base / "bias_stats.json"
        for mod, name, val in [
            (forecaster, "CSV_PATH", self.csv_path),
            (forecaster, "OBS_PATH", self.obs_path),
            (forecaster, "SNAPSHOT_PATH", self.snap_path),
            (forecaster, "RIVER_LOG_PATH", self.river_path),
            (bias_corrector, "FC_PATH", self.csv_path),
            (bias_corrector, "OBS_PATH", self.obs_path),
            (bias_corrector, "OUT_PATH", self.bias_out),
            (train_model, "FC_PATH", self.csv_path),
            (train_model, "OBS_PATH", self.obs_path),
        ]:
            p = patch.object(mod, name, val)
            p.start()
            self.addCleanup(p.stop)

    # 1a) Rotacao 7 dias -> arquiva em .csv.gz sem perder linhas
    def test_rotate_7_days_archives_to_gz_without_loss(self):
        rows = [
            mk_row(RUN - timedelta(days=35)),
            mk_row(RUN - timedelta(days=10)),
            mk_row(RUN - timedelta(days=7)),
            mk_row(RUN - timedelta(days=1)),
        ]
        write_csv(self.csv_path, forecaster.FIELDS, rows)
        self.assertTrue(forecaster.rotate_forecasts_log(RUN, keep_days=7))
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            active = [r["target_time"] for r in csv.DictReader(f)]
        self.assertEqual(len(active), 2)
        all_archived = []
        for gz in sorted((self.base / "archive").glob("forecasts_log_*.csv.gz")):
            with gzip.open(gz, "rt", newline="", encoding="utf-8") as f:
                all_archived.extend(r["target_time"] for r in csv.DictReader(f))
        self.assertEqual(sorted(active + all_archived), sorted(r["target_time"] for r in rows))

    # 1b) Reexecucao apos interrupcao (gz ja gravado, csv ativo ainda nao trocado): sem perda nem duplicacao
    def test_rotate_interrupted_no_loss_no_dup(self):
        old_t = RUN - timedelta(days=12)
        new_t = RUN - timedelta(days=1)
        old_r = mk_row(old_t)
        new_r = mk_row(new_t)
        # Simula gz ja contendo old_r (execucao anterior morreu antes de trocar CSV)
        arch = self.base / "archive"
        arch.mkdir()
        gz_path = arch / f"forecasts_log_{old_t:%Y-%m}.csv.gz"
        with gzip.open(gz_path, "wt", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=forecaster.FIELDS)
            w.writeheader()
            w.writerow(old_r)
        write_csv(self.csv_path, forecaster.FIELDS, [old_r, new_r])
        self.assertTrue(forecaster.rotate_forecasts_log(RUN, keep_days=7))
        with gzip.open(gz_path, "rt", newline="", encoding="utf-8") as f:
            gz_rows = list(csv.DictReader(f))
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            active_rows = list(csv.DictReader(f))
        self.assertEqual(len(gz_rows), 1)
        self.assertEqual(gz_rows[0]["target_time"], old_r["target_time"])
        self.assertEqual(len(active_rows), 1)
        self.assertEqual(active_rows[0]["target_time"], new_r["target_time"])

    # 1c) Calibracao, pesos, bias_corrector e train_model leem .csv.gz
    def test_consumers_read_gz_archive(self):
        obs_rows = []
        fc_rows = []
        for i in range(25):
            t = RUN - timedelta(days=10) + timedelta(hours=i)
            iso = t.isoformat(timespec="minutes")
            obs_rows.append({"obs_time": iso, "location_id": "centro", "temp_c": 20.0,
                             "choveu": 1 if i % 2 == 0 else 0, "rajada_kmh": 10.0, "recorded_at": iso})
            fc_rows.append(mk_row(t, temp=21.0, prob=80.0 if i % 2 == 0 else 20.0))
        write_csv(self.obs_path, ["obs_time", "location_id", "temp_c", "choveu", "rajada_kmh", "recorded_at"], obs_rows)
        # Somente no .csv.gz; CSV ativo vazio (so cabecalho)
        write_csv(self.csv_path, forecaster.FIELDS, [])
        arch = self.base / "archive"
        arch.mkdir()
        gz_path = arch / f"forecasts_log_{RUN - timedelta(days=10):%Y-%m}.csv.gz"
        with gzip.open(gz_path, "wt", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=forecaster.FIELDS)
            w.writeheader()
            w.writerows(fc_rows)

        calib = forecaster.fit_calibration(RUN)
        self.assertEqual(calib["n"], 25)
        _w, maes, counts = forecaster.ensemble_weights(RUN)
        self.assertTrue(all(c == 25 for c in counts.values()))
        self.assertTrue(all(v == 1.0 for v in maes.values()))
        pairs = train_model.load_pairs()
        self.assertEqual(len(pairs), 25)
        bias_corrector.main()
        stats = json.loads(self.bias_out.read_text(encoding="utf-8"))
        self.assertEqual(stats["pairs_matched"], 25)

    # 2a) CLI --rio grava river_log.csv
    def test_cli_rio_records_reading(self):
        code = forecaster.main(["--rio", "3.45", "--fonte", "Defesa Civil"])
        self.assertEqual(code, 0)
        with self.river_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["nivel_m"], "3.45")
        self.assertEqual(rows[0]["fonte"], "Defesa Civil")

    # 2b) Tendencia e leitura atrasada (> 6h)
    def test_river_tendency_and_stale(self):
        # < 2 leituras nas ultimas 24h -> tendencia indisponivel
        forecaster.record_river_reading(2.10, "DC", when=RUN - timedelta(hours=1))
        r1 = forecaster.read_river_summary(RUN)
        self.assertTrue(r1["available"])
        self.assertEqual(r1["tendencia"], "indisponível")
        # variacao 0.03 < 0.05 -> estavel
        forecaster.record_river_reading(2.13, "DC", when=RUN - timedelta(minutes=30))
        r2 = forecaster.read_river_summary(RUN)
        self.assertEqual(r2["tendencia"], "estável")
        # variacao +0.10 -> subindo
        forecaster.record_river_reading(2.23, "DC", when=RUN)
        r3 = forecaster.read_river_summary(RUN)
        self.assertEqual(r3["tendencia"], "subindo")
        # > 6h sem leitura -> "nível indisponível" (nunca "normal")
        r_stale = forecaster.read_river_summary(RUN + timedelta(hours=7))
        self.assertFalse(r_stale["available"])
        self.assertEqual(r_stale["status"], "nível indisponível")
        self.assertIsNone(r_stale["nivel_m"])

    # 2c) Chuva Pilar do Sul (past_days=7, estimativa de modelo)
    def test_upstream_rain_past_days_7(self):
        times = [(RUN - timedelta(hours=h)).isoformat(timespec="minutes") for h in range(168, -1, -1)]
        precs = [1.0] * len(times)
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            return FakeRainResp({"hourly": {"time": times, "precipitation": precs}})

        with patch.object(forecaster.urllib.request, "urlopen", fake_urlopen):
            res = forecaster.fetch_upstream_rain(-23.81, -47.72, now=RUN)
        self.assertIn("past_days=7", seen["url"])
        self.assertTrue(res["is_model_estimate"])
        self.assertEqual(res["24h_mm"], 25.0)
        self.assertEqual(res["72h_mm"], 73.0)
        self.assertEqual(res["7d_mm"], 169.0)

        # Sem coordenadas confirmadas -> indisponivel, nunca zero
        with patch.object(forecaster, "PILAR_DO_SUL_COORDS", None):
            unconf = forecaster.upstream_rain_summary(RUN)
        self.assertFalse(unconf["available"])
        self.assertIsNone(unconf["24h_mm"])

    # 3) Aviso em API, snapshot e index.html
    def test_disclaimer_in_api_and_html(self):
        expected = "Experimental, não é alerta oficial. Defesa Civil 199, Bombeiros 193."
        summary = {"name": "Centro", "tmin": 20.0, "tmax": 30.0, "atmin": 20.0, "atmax": 30.0,
                   "gust": 10.0, "prob": 10.0, "aprob": 10.0, "risk": 10, "risk_t": "01:00",
                   "label": "Baixo", "code": 3, "code_t": "01:00", "adj_used": False,
                   "lvl_temp": "N1", "lvl_rain": "N1", "tspread_sum": 0.0, "tspread_n": 0,
                   "lightning_score": 0, "lightning_t": "01:00", "lightning_label": "Baixo",
                   "lightning_reason": "x", "flood_score": 0, "flood_t": "01:00",
                   "flood_label": "Baixo", "flood_reason": "y", "flood_p3": 0.0, "flood_p24": 0.0,
                   "fog_score": 0, "fog_t": "01:00", "fog_label": "Baixo", "fog_reason": "z",
                   "hourly": []}
        calib = {"status": "aguardando_dados", "params": None, "n": 0,
                 "brier_before": None, "brier_after": None}
        forecaster.save_snapshot({"centro": summary}, RUN, [1 / 6] * 6,
                                 {m: None for m in forecaster.MODELS}, calib)
        for rel in ["last_snapshot.json", "api/v1/health.json", "api/v1/status.json",
                    "api/v1/forecasts/latest.json", "api/v1/locations/centro.json", "api/v1/index.json"]:
            data = json.loads((self.base / rel).read_text(encoding="utf-8"))
            self.assertEqual(data.get("disclaimer"), expected, rel)
        html = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
        self.assertIn(expected, html)


if __name__ == "__main__":
    unittest.main()
