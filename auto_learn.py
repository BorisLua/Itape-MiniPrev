"""Aprendizado automatico diario (Nivel 2 + Nivel 3) — somente stdlib.

Sequencia: bias_corrector.py (recalcula o vies) -> train_model.py (re-treina;
so promove o novo modelo se ele passar na validacao temporal e houver
>= 30 pares — dados insuficientes ou modelo pior mantem o anterior).
Cada execucao grava uma linha em auto_learn_log.csv.
Agendado pelo agendar.ps1 (tarefa diaria 20:00). Uso manual:
  python auto_learn.py
"""
import csv
import subprocess
import sys
from datetime import datetime
from pathlib import Path

DIR = Path(__file__).parent
LOG_PATH = DIR / "auto_learn_log.csv"
FIELDS = ["run_at", "pairs_matched", "bias_ok", "train_ok", "model_status", "detail"]


def run_stage(script):
    r = subprocess.run([sys.executable, str(DIR / script)], cwd=DIR,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    return r.returncode == 0, (r.stdout + r.stderr)


def parse_pairs(bias_out):
    for line in bias_out.splitlines():
        if line.startswith("Pares comparaveis:"):
            try:
                return int(line.split(":", 1)[1].split()[0])
            except Exception:
                return ""
    return ""


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bias_ok, bias_out = run_stage("bias_corrector.py")
    train_ok, train_out = run_stage("train_model.py")

    detail = ""
    for line in train_out.splitlines():
        if line.startswith("RESULTADO:"):
            detail = line.replace("RESULTADO:", "").strip()[:160]
            break
    if "PROMOVIDO" in train_out:
        status = "promovido_novo"
    elif "pares insuficientes" in train_out:
        status = "dados_insuficientes"
    elif "REJEITADO" in train_out:
        status = "anterior_mantido"
    else:
        status = "desconhecido"

    row = {"run_at": datetime.now().isoformat(timespec="minutes"),
           "pairs_matched": parse_pairs(bias_out),
           "bias_ok": "sim" if bias_ok else "nao",
           "train_ok": "sim" if train_ok else "nao",
           "model_status": status, "detail": detail}
    new = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
    with LOG_PATH.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)

    print(f"AutoLearn {row['run_at']} | pares={row['pairs_matched'] or '-'} | "
          f"bias={'OK' if bias_ok else 'ERRO'} | treino={'OK' if train_ok else 'ERRO'} | {status}")
    if detail:
        print(f"  {detail}")
    print(f"  log: {LOG_PATH.name}")
    return 0 if (bias_ok and train_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
