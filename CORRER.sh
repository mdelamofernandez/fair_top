#!/bin/bash
# Lanza las 6 corridas y guarda un log por script. Fuera de Google Drive.
set -u
python3 verify_bks.py | tail -3
echo "--- si arriba no pone PASS, para aqui ---"
for s in all_instances regulator gerry_detec regulator_coverage pareto_frontier pareto_tmax; do
    echo "[$(date +%H:%M)] $s ..."
    python3 $s.py > log_$s.txt 2>&1 && echo "    ok" || echo "    *** PETO -> mira log_$s.txt"
done
echo "[$(date +%H:%M)] hecho."
