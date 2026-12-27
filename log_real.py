"""Registra observacao real por bairro -> observations_log.csv (append).

Uso:
  python log_real.py --local centro --hora "2026-12-26 15:00" --temp 28.4 --choveu 1 --rajada 35
  python log_real.py --local vila_rio_branco --hora "2026-12-26 15:00" --temp 27.9 --choveu 0
Somente stdlib. Campos nao informados ficam vazios (o corretor usa o que houver).
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

CSV_PATH = Path(__file__).with_name("observations_log.csv")
FIELDS = ["obs_time", "location_id", "temp_c", "choveu", "rajada_kmh", "recorded_at"]
ALIASES = {"centro": "centro", "vila_rio_branco": "vila_rio_branco",
           "vila": "vila_rio_branco", "vila_rio": "vila_rio_branco"}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Registra observacao real (Itape-MiniPrev)")
    p.add_argument("--local", required=True, help="centro | vila_rio_branco")
    p.add_argument("--hora", required=True, help='ex.: "2026-12-26 15:00"')
    p.add_argument("--temp", type=float, default=None, help="temperatura observada (°C)")
    p.add_argument("--choveu", type=int, choices=[0, 1], default=None, help="1=choveu na hora, 0=nao")
    p.add_argument("--rajada", type=float, default=None, help="rajada observada (km/h)")
    args = p.parse_args()

    loc = ALIASES.get(args.local.strip().lower().replace(" ", "_").replace("-", "_"))
    if loc is None:
        p.error(f"--local invalido: {args.local!r} (use centro ou vila_rio_branco)")
    if args.temp is None and args.choveu is None and args.rajada is None:
        p.error("informe ao menos uma observacao: --temp, --choveu ou --rajada")
    try:
        when = datetime.fromisoformat(args.hora).replace(minute=0, second=0, microsecond=0)
    except ValueError:
        p.error(f"--hora invalida: {args.hora!r} (use \"AAAA-MM-DD HH:MM\")")

    row = {
        "obs_time": when.isoformat(timespec="minutes"),
        "location_id": loc,
        "temp_c": "" if args.temp is None else round(args.temp, 1),
        "choveu": "" if args.choveu is None else args.choveu,
        "rajada_kmh": "" if args.rajada is None else round(args.rajada, 1),
        "recorded_at": datetime.now().isoformat(timespec="minutes"),
    }
    new_file = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    with CSV_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"OK {loc} {row['obs_time']} temp={row['temp_c'] or '-'} "
          f"choveu={row['choveu'] if row['choveu'] != '' else '-'} "
          f"rajada={row['rajada_kmh'] or '-'} -> {CSV_PATH.name}")


if __name__ == "__main__":
    main()
