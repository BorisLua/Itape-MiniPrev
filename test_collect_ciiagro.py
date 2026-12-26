"""Testes de collect_ciiagro.py — unittest, sem rede."""
import csv
import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import collect_ciiagro as cii

SAMPLE_HTML = """<!DOCTYPE HTML>
<html><body>
  <h2>Estação:Itapetininga</h2>
  <h3>Dados meteorológicos das últimas 6 horas</h3>
  <table class="tablesorter">
    <thead>
      <tr>
        <th>Data</th>
        <th>Temperatura do ar (&deg; C)</th>
        <th>Umidade relativa do ar (%)</th>
        <th>Precipitação (mm)</th>
        <th>Radiação solar (w/m<sup>2</sup>)</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>26/12/2026 03:00</td><td>20</td><td>96</td><td>0,0</td><td>16</td></tr>
      <tr><td>26/12/2026 02:40</td><td>21</td><td>95</td><td>1,2</td><td>14</td></tr>
      <tr><td>26/12/2026 02:20</td><td>22</td><td>94</td><td>0,8</td><td>13</td></tr>
      <tr><td>26/12/2026 02:00</td><td>23</td><td>92</td><td>0,0</td><td>8</td></tr>
      <tr><td>26/12/2026 01:40</td><td></td><td></td><td></td><td>8</td></tr>
    </tbody>
  </table>
</body></html>
"""


class CiiagroTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name) / "ciiagro_hourly_log.csv"

    def test_parse_and_aggregate_local_time(self):
        readings = cii.parse_readings(SAMPLE_HTML)
        self.assertEqual(len(readings), 5)
        # Horario local preservado (sem conversao UTC-3)
        self.assertEqual(readings[0][0], datetime(2026, 12, 26, 3, 0))
        hourly = {r["obs_time"]: r for r in cii.aggregate_hourly(readings)}
        # 02:00 tem 3 leituras (02:00, 02:20, 02:40) -> completa
        h2 = hourly["2026-12-26T02:00"]
        self.assertEqual(h2["hora_completa"], "sim")
        self.assertEqual(h2["n_leituras"], "3")
        self.assertEqual(h2["temp_c"], "22.00")     # (21+22+23)/3
        self.assertEqual(h2["precip_mm"], "2.00")   # 1.2+0.8+0.0
        self.assertEqual(h2["choveu"], "1")
        # 03:00 tem 1 leitura -> incompleta
        h3 = hourly["2026-12-26T03:00"]
        self.assertEqual(h3["hora_completa"], "nao")
        self.assertEqual(h3["n_leituras"], "1")
        # 01:00 tem celulas vazias -> vazio (''), nunca 0
        h1 = hourly["2026-12-26T01:00"]
        self.assertEqual(h1["hora_completa"], "nao")
        self.assertEqual(h1["temp_c"], "")
        self.assertEqual(h1["precip_mm"], "")
        self.assertEqual(h1["choveu"], "")

    def test_upsert_updates_incomplete_without_duplicating(self):
        r1 = cii.aggregate_hourly([(datetime(2026, 12, 26, 2, 0), 22.0, 90.0, 0.0)])
        self.assertEqual(cii.upsert_hourly_rows(r1, self.out), 1)
        # Reexecutar com mesma contagem nao duplica nem reescreve
        self.assertEqual(cii.upsert_hourly_rows(r1, self.out), 0)
        # Chegam as 3 leituras completas da hora 02:00 -> atualiza
        r3 = cii.aggregate_hourly([
            (datetime(2026, 12, 26, 2, 0), 22.0, 90.0, 0.0),
            (datetime(2026, 12, 26, 2, 20), 21.0, 92.0, 0.5),
            (datetime(2026, 12, 26, 2, 40), 20.0, 94.0, 0.5),
        ])
        self.assertEqual(cii.upsert_hourly_rows(r3, self.out), 1)
        with self.out.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["hora_completa"], "sim")
        self.assertEqual(rows[0]["precip_mm"], "1.00")

    def test_layout_change_fails_clearly(self):
        bad_cases = [
            "<html><body><h2>Outra estacao</h2></body></html>",
            SAMPLE_HTML.replace("Umidade relativa do ar (%)", "Coluna diferente"),
            SAMPLE_HTML.replace("<td>26/12/2026 03:00</td>", "<td>data-invalida</td>"),
            SAMPLE_HTML.replace("<tbody>", "<tbody><!-- ").replace("</tbody>", " --></tbody>"),
        ]
        for html in bad_cases:
            with self.assertRaises(cii.LayoutChangedError):
                cii.parse_readings(html)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
