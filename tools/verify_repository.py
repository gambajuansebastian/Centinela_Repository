"""Verifica la trazabilidad local del Proyecto Centinela con Python 3.11 o superior."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "docs" / "audit"


def read_csv(name):
    with (AUDIT / name).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(sources):
    inventory = read_csv("INVENTORY.csv")
    mapping = read_csv("FILE_ORIGIN_MAP.csv")
    originals = {(row["origen"], row["ruta"]): row for row in inventory}
    mapped = {(row["origen"], row["ruta_origen"]): row for row in mapping}
    if len(originals) != len(inventory) or len(mapped) != len(mapping) or originals.keys() != mapped.keys():
        raise ValueError("El mapa de origen y el inventario no cubren el mismo conjunto de archivos.")

    canonical = {row["destino"]: row for row in mapping if row["decision"] == "COPIADO"}
    if len(canonical) != sum(row["decision"] == "COPIADO" for row in mapping):
        raise ValueError("Dos archivos de origen reclaman el mismo destino canónico.")
    if len({row["sha256_destino"] for row in canonical.values()}) != len(canonical):
        raise ValueError("Dos destinos canónicos declaran el mismo SHA-256.")

    for key, row in mapped.items():
        original = originals[key]
        if row["sha256_origen"] != original["sha256"]:
            raise ValueError(f"SHA-256 de origen inconsistente: {key}")
        if row["destino"]:
            selected = canonical[row["destino"]]
            if row["sha256_destino"] != selected["sha256_origen"]:
                raise ValueError(f"SHA-256 de destino inconsistente: {key}")
            if row["decision"] == "ALIAS_SHA256" and row["sha256_destino"] != row["sha256_origen"]:
                raise ValueError(f"El alias declarado exacto difiere del canónico: {key}")
        elif row["decision"] != "EXCLUIDO_CACHE":
            raise ValueError(f"No se encontró destino para {key}.")

    for relative, row in canonical.items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file() or sha256(path) != row["sha256_destino"]:
            raise ValueError(f"Falta el archivo consolidado o difiere su contenido: {relative}")
        if row["copia_de_trabajo_git"]:
            cleaned = ROOT / row["copia_de_trabajo_git"]
            reference = json.loads(path.read_text(encoding="utf-8-sig"))["cells"]
            cells = json.loads(cleaned.read_text(encoding="utf-8-sig"))["cells"]
            identity = lambda items: [(cell["cell_type"], cell["source"]) for cell in items]
            if identity(cells) != identity(reference) or any(cell.get("outputs") or cell.get("execution_count") is not None for cell in cells):
                raise ValueError(f"Copia de trabajo inconsistente: {cleaned}")
        if path.suffix == ".py":
            compile(path.read_bytes(), str(path), "exec")

    for origin, folder in sources.items():
        base = Path(folder).resolve()
        expected = {row["ruta"]: row for row in inventory if row["origen"] == origin}
        actual = {path.relative_to(base).as_posix(): path for path in base.rglob("*") if path.is_file()}
        if expected.keys() != actual.keys():
            raise ValueError(f"Cambió el conjunto de archivos en {origin}.")
        for relative, row in expected.items():
            path = actual[relative]
            st = path.stat()
            if st.st_size != int(row["bytes"]) or st.st_mtime_ns != int(row["mtime_ns"]) or sha256(path) != row["sha256"]:
                raise ValueError(f"Cambió el archivo de origen {origin}/{relative}.")

    for row in read_csv("DUPLICATES.csv"):
        key = (row["origen"], row["ruta_origen"])
        if mapped[key]["sha256_origen"] != row["sha256"] or mapped[key]["destino"] != row["destino"]:
            raise ValueError(f"El grupo de duplicados difiere del mapa de origen: {key}")
    for row in read_csv("VERSION_COMPARISON.csv"):
        for side in ("a", "b"):
            key = (row[f"origen_{side}"], row[f"ruta_{side}"])
            if originals[key]["sha256"] != row[f"sha256_{side}"]:
                raise ValueError(f"Comparación de versión inconsistente: {key}")

    print(f"OK | {len(originals)} orígenes, {len(canonical)} archivos copiados, {len(sources)} directorios fuente cotejados.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", nargs=2, action="append", default=[],
                        metavar=("D1_O_D2", "RUTA"), help="Coteja de nuevo un directorio original, con su carpeta envolvente.")
    options = parser.parse_args()
    sources = dict(options.source)
    if sources.keys() - {"D1", "D2"}:
        parser.error("--source solo acepta D1 o D2 como identificador")
    check(sources)

