"""Testes de collect_river.py (ANA HidroWebService 64065000) — unittest, sem rede."""
import csv
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import collect_river as cr


class CollectRiverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "river_log.csv"

    def test_parse_readings_converts_cm_to_m_and_skips_nulls(self):
        payload = {
            "items": [
                {"Data_Hora_Medicao": "2026-12-26 02:00:00.0", "Cota_Adotada": "245"},
                {"Data_Hora_Medicao": "2026-12-26 03:00:00.0", "Cota_Adotada": None},
                {"Data_Hora_Medicao": "2026-12-26 01:00:00.0", "Cota_Adotada": "240,5"},
                {"Data_Hora_Medicao": "data-invalida", "Cota_Adotada": "250"},
            ]
        }
        rows = cr.parse_readings(payload)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["data_hora"], "2026-12-26T01:00")
        self.assertEqual(rows[0]["nivel_m"], "2.40")
        self.assertEqual(rows[1]["data_hora"], "2026-12-26T02:00")
        self.assertEqual(rows[1]["nivel_m"], "2.45")

    def test_merge_river_log_dedupes(self):
        rows1 = [{"data_hora": "2026-12-26T01:00", "nivel_m": "2.40", "fonte": cr.SOURCE_NAME}]
        self.assertEqual(cr.merge_river_log(rows1, self.out), 1)
        self.assertEqual(cr.merge_river_log(rows1, self.out), 0)
        rows2 = rows1 + [{"data_hora": "2026-12-26T02:00", "nivel_m": "2.45", "fonte": cr.SOURCE_NAME}]
        self.assertEqual(cr.merge_river_log(rows2, self.out), 1)
        with self.out.open(newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        self.assertEqual(len(saved), 2)

    def test_main_without_credentials_fails_cleanly(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(cr, "RIVER_LOG_PATH", self.out):
            code = cr.main()
        self.assertEqual(code, 2)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
