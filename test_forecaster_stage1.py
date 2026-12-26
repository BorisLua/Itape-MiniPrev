"""Testes da Etapa 1 (bugs) — unittest, sem rede (API simulada).
Rodar: python -m unittest test_forecaster_stage1 -v
"""
import csv
import json
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import forecaster

RUN = datetime(2026, 12, 26, 0, 0)


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def minimal_summary():
    return {"name": "Centro", "tmin": 20.0, "tmax": 30.0, "atmin": 20.0, "atmax": 30.0,
            "gust": 10.0, "prob": 10.0, "aprob": 10.0, "risk": 10, "risk_t": "01:00",
            "label": "Baixo", "code": 3, "code_t": "01:00", "adj_used": False,
            "lvl_temp": "N1", "lvl_rain": "N1", "tspread_sum": 0.0, "tspread_n": 0,
            "lightning_score": 0, "lightning_t": "01:00", "lightning_label": "Baixo",
            "lightning_reason": "x", "flood_score": 0, "flood_t": "01:00",
            "flood_label": "Baixo", "flood_reason": "y", "flood_p3": 0.0, "flood_p24": 0.0,
            "fog_score": 0, "fog_t": "01:00", "fog_label": "Baixo", "fog_reason": "z",
            "hourly": []}


class FakeResp:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps({"hourly": {"time": []}}).encode()


class Stage1Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.csv_path = base / "forecasts_log.csv"
        self.obs_path = base / "observations_log.csv"
        self.snap_path = base / "last_snapshot.json"
        for name, val in [("CSV_PATH", self.csv_path), ("OBS_PATH", self.obs_path),
                          ("SNAPSHOT_PATH", self.snap_path)]:
            p = patch.object(forecaster, name, val)
            p.start()
            self.addCleanup(p.stop)

    # 1a) fit_calibration: uma amostra por (bairro, hora-alvo)
    def test_calibration_one_sample_per_target(self):
        obs_rows, fc_rows = [], []
        for i in range(30):
            t = datetime(2026, 12, 1) + timedelta(hours=i)
            choveu = 1 if i % 3 == 0 else 0
            iso = t.isoformat(timespec="minutes")
            obs_rows.append({"obs_time": iso, "location_id": "centro", "temp_c": 20,
                             "choveu": choveu, "rajada_kmh": "", "recorded_at": iso})
            alinhada = 90 if choveu else 10
            for lead, prob in [(20, 100 - alinhada), (1, alinhada)]:   # duplicada c/ antec. maior primeiro
                fc_rows.append({"run_timestamp": iso, "location_id": "centro", "target_time": iso,
                                "lead_time_hours": lead, "precipitation_probability": prob,
                                "relative_humidity_2m": 80, "temp_dew_spread_c": 2,
                                "temperature_2m": 22, "dew_point_2m": 20})
        write_csv(self.obs_path, ["obs_time", "location_id", "temp_c", "choveu", "rajada_kmh", "recorded_at"], obs_rows)
        write_csv(self.csv_path, list(fc_rows[0].keys()), fc_rows)
        res = forecaster.fit_calibration(RUN)
        self.assertEqual(res["n"], 30)   # 60 linhas -> 30 alvos distintos

    # 1b) ensemble_weights: mesma deduplicacao
    def test_ensemble_weights_dedupes_by_target(self):
        obs_rows, fc_rows = [], []
        for i in range(20):
            t = datetime(2026, 12, 20) + timedelta(hours=i)
            iso = t.isoformat(timespec="minutes")
            obs_rows.append({"obs_time": iso, "location_id": "centro", "temp_c": 20,
                             "choveu": 0, "rajada_kmh": "", "recorded_at": iso})
            for lead, temp in [(20, 35), (1, 21)]:
                row = {"run_timestamp": iso, "location_id": "centro", "target_time": iso,
                       "lead_time_hours": lead}
                row.update({f"temp_{m}": temp for m in forecaster.MODELS})
                fc_rows.append(row)
        write_csv(self.obs_path, ["obs_time", "location_id", "temp_c", "choveu", "rajada_kmh", "recorded_at"], obs_rows)
        write_csv(self.csv_path, list(fc_rows[0].keys()), fc_rows)
        _w, maes, counts = forecaster.ensemble_weights(RUN)
        self.assertTrue(all(c == 20 for c in counts.values()))          # nao 40
        self.assertTrue(all(v == 1.0 for v in maes.values()))           # vale a linha de menor antecedencia

    # 2) past_hours=24 na requisicao
    def test_fetch_uses_past_hours_24(self):
        seen = {}

        def fake_urlopen(req, timeout=None):
            seen["url"] = req.full_url
            return FakeResp()

        with patch.object(forecaster.urllib.request, "urlopen", fake_urlopen):
            forecaster.fetch(-23.59, -48.05)
        self.assertIn("past_hours=24", seen["url"])

    # 3) Falha em todos os pontos: preserva snapshot e retorna erro
    def test_all_points_fail_preserves_snapshot(self):
        self.snap_path.write_text("ORIGINAL", encoding="utf-8")
        calib = {"status": "aguardando_dados", "params": None, "n": 0,
                 "brier_before": None, "brier_after": None}
        with patch.object(forecaster, "process", side_effect=RuntimeError("sem rede")), \
             patch.object(forecaster, "ensemble_weights",
                          return_value=([1 / 6] * 6, {m: None for m in forecaster.MODELS},
                                        {m: 0 for m in forecaster.MODELS})), \
             patch.object(forecaster, "fit_calibration", return_value=calib), \
             patch.object(forecaster, "recent_rain_hours", return_value={"centro": 0, "vila_rio_branco": 0}), \
             patch.object(forecaster, "load_bias", return_value=({}, {})), \
             patch.object(forecaster, "load_model", return_value={}), \
             patch.object(forecaster, "ensure_forecast_header", return_value=True):
            code = forecaster.main()
        self.assertEqual(code, 1)
        self.assertEqual(self.snap_path.read_text(encoding="utf-8"), "ORIGINAL")

    # 3b) Falha parcial: health.json degradado
    def test_partial_failure_marks_degraded(self):
        calib = {"status": "aguardando_dados", "params": None, "n": 0,
                 "brier_before": None, "brier_after": None}
        forecaster.save_snapshot({"centro": minimal_summary()}, RUN, [1 / 6] * 6,
                                 {m: None for m in forecaster.MODELS}, calib,
                                 {m: 0 for m in forecaster.MODELS},
                                 degraded=True, failed_locations=["vila_rio_branco"])
        health = json.loads((self.snap_path.parent / "api" / "v1" / "health.json").read_text(encoding="utf-8"))
        self.assertEqual(health["status"], "degraded")
        self.assertTrue(health["degraded"])
        self.assertEqual(health["failed_locations"], ["vila_rio_branco"])

    # 4) Horario fixo UTC-3 independente da maquina
    def test_sao_paulo_fixed_minus_3(self):
        utc = datetime(2026, 6, 1, 3, 30, tzinfo=timezone.utc)
        self.assertEqual(forecaster.to_sao_paulo(utc), datetime(2026, 6, 1, 0, 30))
        diff = forecaster.sao_paulo_now() - forecaster.to_sao_paulo(datetime.now(timezone.utc))
        self.assertLess(abs(diff.total_seconds()), 2)

    # 5) Neblina: vento/horario so com saturacao
    def test_fog_wind_and_period_require_saturation(self):
        seco = forecaster.fog_risk(spread=3.0, hum=80, wind=2, hour=2)
        self.assertEqual(seco[0], 25)    # so spread(15) + umidade(10); vento/horario zerados
        saturado = forecaster.fog_risk(spread=1.5, hum=95, wind=2, hour=2)
        self.assertEqual(saturado[0], 88)  # 28 + 25 + 20 + 15

    # 6) Rotacao mantendo 60 dias
    def test_rotation_keeps_60_days(self):
        def row(target):
            r = {k: "" for k in forecaster.FIELDS}
            r.update({"run_timestamp": target.isoformat(timespec="minutes"), "location_id": "centro",
                      "target_time": target.isoformat(timespec="minutes")})
            return r
        rows = [row(RUN - timedelta(days=61)), row(RUN - timedelta(days=60)), row(RUN - timedelta(days=1))]
        write_csv(self.csv_path, forecaster.FIELDS, rows)
        self.assertTrue(forecaster.rotate_forecasts_log(RUN, keep_days=60))
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            kept = [r["target_time"] for r in csv.DictReader(f)]
        self.assertEqual(len(kept), 2)
        self.assertNotIn(rows[0]["target_time"], kept)

    # 7) Nao duplicar linhas na mesma hora de corrida
    def test_no_duplicate_rows_same_run_hour(self):
        blended = {"temperature_2m": 25.0, "dew_point_2m": 20.0, "relative_humidity_2m": 80.0,
                   "precipitation": 0.0, "precipitation_probability": 10.0, "pressure_msl": 1015.0,
                   "wind_speed_10m": 8.0, "wind_direction_10m": 90.0, "wind_gusts_10m": 15.0,
                   "cape": 100.0, "cloud_cover": 50.0, "weather_code": 3}
        t1 = RUN.isoformat(timespec="minutes")
        t2 = (RUN + timedelta(hours=1)).isoformat(timespec="minutes")
        series = [(t1, dict(blended), [25.0] * 6, 0.5), (t2, dict(blended), [25.0] * 6, 0.5)]
        existing = {("centro", t1)}
        with self.csv_path.open("w", newline="", encoding="utf-8") as f, \
             patch.object(forecaster, "fetch_ensemble", return_value=series):
            w = csv.DictWriter(f, fieldnames=forecaster.FIELDS)
            w.writeheader()
            forecaster.process("centro", forecaster.POINTS["centro"], RUN, w,
                               existing_keys=existing)
        with self.csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["target_time"] for r in rows], [t2])


if __name__ == "__main__":
    unittest.main()
