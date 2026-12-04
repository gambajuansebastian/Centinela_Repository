"""Crea una copia de ejecución con las rutas originales, independiente de la evidencia."""
import argparse
import csv
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("fase3-v2", "historico")
INPUTS_V2 = {
    "Fase_3/centinela_recortes_sar_224.npz",
    "Fase_2/centinela_tabla_multimodal_escenas.csv",
}
INPUTS_D2 = {
    "Datos/0026177030-NIVEL_H.csv",
    "Evidencias/temporal_cpu.txt",
    "Evidencias/test_api.txt",
    "requirements.txt",
    "Notebooks/Centinela_Fase3_CORREGIDA_v2.ipynb",
}


def plan(profile):
    with (ROOT / "docs/audit/FILE_ORIGIN_MAP.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            if row["decision"] in {"EXCLUIDO_CACHE", "ALIAS_PARTICION_NPZ"}:
                continue
            origin, relative = row["origen"], row["ruta_compatibilidad"]
            source = ROOT / (row["copia_de_trabajo_git"] or row["destino"])
            if profile == "fase3-v2":
                needed = relative in (INPUTS_V2 if origin == "D1" else INPUTS_D2)
                if not (needed or (origin == "D2" and relative.startswith("Scripts/"))):
                    continue
            yield source, Path(origin) / relative


def materialize(profile, run_name, list_only):
    entries = list(plan(profile))
    missing = [str(source.relative_to(ROOT)) for source, _ in entries if not source.is_file()]
    if missing:
        raise FileNotFoundError("Faltan archivos locales consolidados: " + ", ".join(missing))
    if list_only:
        for _, target in entries:
            print(target.as_posix())
        return

    parent = ROOT / ".runs"
    parent.mkdir(exist_ok=True)
    if parent.resolve().parent != ROOT:
        raise ValueError(".runs debe estar dentro del repositorio")
    output = parent / run_name
    output.mkdir(exist_ok=False)
    for source, target in entries:
        destination = output / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    print(f"{len(entries)} archivos en {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="fase3-v2")
    parser.add_argument("--name", help="Nombre único para la copia nueva en .runs/")
    parser.add_argument("--list", action="store_true", help="Muestra qué archivos se copiarían")
    args = parser.parse_args()
    run_name = args.name or args.profile
    if not run_name or any(not (c.isascii() and (c.isalnum() or c in "-_")) for c in run_name):
        parser.error("--name admite letras ASCII, dígitos, guiones y guiones bajos")
    materialize(args.profile, run_name, args.list)

