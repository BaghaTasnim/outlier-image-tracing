"""
run_pipeline.py : lance tout le pipeline dans l'ordre, et s'arrête à la première erreur.

Utilisation (depuis la racine du projet, .venv activé) :
    python scripts/run_pipeline.py              # étapes 1 à 7 + figures + tests
    python scripts/run_pipeline.py --from 4     # reprendre à l'étape 04 (ex. images déjà fabriquées)
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ("01", [str(HERE / "01_sample_imagenette.py")]),
    ("02", [str(HERE / "02_simulate_and_inject.py")]),
    ("03", [str(HERE / "03_extract_features.py")]),
    ("04", [str(HERE / "04_embedding.py")]),
    ("06", [str(HERE / "06_freeze_dataset.py")]),
    ("07", [str(HERE / "07_evaluate.py")]),
    ("08", [str(HERE / "08_figures.py")]),
    ("tests", ["-m", "pytest", "tests", "-q"]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="01", help="Étape de départ : 01, 02, 03, 04, 06, 07, 08 ou tests.")
    args = ap.parse_args()
    names = [n for n, _ in STEPS]
    if args.start not in names:
        sys.exit(f"Étape inconnue : {args.start}. Choix : {', '.join(names)}")
    for name, cmd in STEPS[names.index(args.start):]:
        print(f"\n===== Étape {name} =====", flush=True)
        if subprocess.run([sys.executable, *cmd]).returncode != 0:
            sys.exit(f"ÉCHEC à l'étape {name}. Corrige, puis relance avec --from {name}.")
    print("\nPipeline terminé : toutes les étapes ont réussi.")


if __name__ == "__main__":
    main()
