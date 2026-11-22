"""
get_data_icbhi.py
─────────────────
Descarga (o toma de una carpeta local) ICBHI 2017 y lo reorganiza igual que
SPRSound, con la partición oficial 60/40:

    <out>/train/{wav,txt}/<stem>.wav|.txt
    <out>/test/{wav,txt}/<stem>.wav|.txt
    <out>/patient_diagnosis.csv        (solo para análisis, no es entrada ni objetivo)

Uso:
    python get_data_icbhi.py                              # descarga + organiza
    python get_data_icbhi.py --src ruta/a/ICBHI_final_database   # ya descargado
    python get_data_icbhi.py --src ICBHI_final_database.zip

Luego: python data_config.py --dataset icbhi   (actualiza workflow/config/pipeline.yaml)

Partición: SIEMPRE la oficial del reto (539 grabaciones / 79 pacientes en train, 381 / 49 en test; 4142 y 2756
ciclos), la misma que usa el estado del arte. El archivo `icbhi_official_split.txt` (stem<TAB>train|test) viene
versionado junto a este script, así no depende de la web del reto (su certificado está vencido). Se puede
pasar otro con --split-file. Si falta o no cubre todas las grabaciones, el script FALLA (no hay partición
alternativa silenciosa); solo con --allow-grouped se usa una partición 60/40 agrupada por paciente, que NO es
comparable con la literatura.

Nota: la partición oficial deja 2 pacientes (156 y 218) con grabaciones en train y en test. Se mantiene tal cual
porque es la del benchmark.
"""
from __future__ import annotations

import argparse
import sys

# consolas de Windows (cp1252) no soportan ✓/✗
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

BASE_URL  = "https://bhichallenge.med.auth.gr/sites/default/files/ICBHI_final_database"
ZIP_URL   = f"{BASE_URL}/ICBHI_final_database.zip"
BUNDLED_SPLIT = Path(__file__).resolve().parent / "icbhi_official_split.txt"
# Cifras de la partición oficial (paper de Patch-Mix, Bae et al. 2023): sirven para validar lo que se genera
OFFICIAL_RECORDINGS = {"train": 539, "test": 381}


def download(url: str, dst: Path) -> bool:
    print(f"Descargando {url}")
    try:
        urllib.request.urlretrieve(url, dst)
        return True
    except Exception as exc:                     # red caída, sitio movido, etc.
        print(f"  ✗ falló: {exc}")
        dst.unlink(missing_ok=True)
        return False


def find_source(src: Path | None, work: Path) -> Path:
    """Devuelve una carpeta con los .wav/.txt (descomprime o descarga si hace falta)."""
    if src is None:
        zip_path = work / "ICBHI_final_database.zip"
        if not zip_path.exists() and not download(ZIP_URL, zip_path):
            raise SystemExit(
                "No se pudo descargar ICBHI. Bájalo a mano y pasa --src <carpeta|zip>."
            )
        src = zip_path
    if src.is_file() and src.suffix == ".zip":
        extract = work / "ICBHI_raw"
        if not extract.exists():
            print(f"Descomprimiendo {src} → {extract}")
            with zipfile.ZipFile(src) as zf:
                zf.extractall(extract)
        return extract
    if not src.is_dir():
        raise SystemExit(f"--src no existe: {src}")
    return src


def read_split(path: Path) -> dict[str, str]:
    split = {}
    for line in path.read_text().splitlines():
        cols = line.split()
        if len(cols) >= 2:
            split[cols[0]] = cols[1].lower()
    return split


def patient_of(stem: str) -> str:
    return stem.split("_")[0]


def grouped_split(stems: list[str], test_frac: float = 0.4, seed: int = 42) -> dict[str, str]:
    patients = sorted({patient_of(s) for s in stems})
    random.Random(seed).shuffle(patients)
    test_p = set(patients[: round(len(patients) * test_frac)])
    return {s: ("test" if patient_of(s) in test_p else "train") for s in stems}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--src", type=Path, default=None, help="carpeta o .zip ya descargado")
    ap.add_argument("--split-file", type=Path, default=None,
                    help="archivo stem<TAB>train|test (default: icbhi_official_split.txt junto al script)")
    ap.add_argument("--allow-grouped", action="store_true",
                    help="si no hay partición oficial, usar 60/40 agrupada por paciente (NO comparable con la literatura)")
    ap.add_argument("--out", type=Path, default=Path("./data/icbhi/raw_data"))
    ap.add_argument("--work", type=Path, default=Path("./data/icbhi/_download"),
                    help="carpeta temporal para zip/descomprimido")
    ap.add_argument("--symlinks", action="store_true", help="enlazar en vez de copiar")
    args = ap.parse_args()

    args.work.mkdir(parents=True, exist_ok=True)
    root = find_source(args.src, args.work)

    wavs = {p.stem: p for p in root.rglob("*.wav")}
    txts = {p.stem: p for p in root.rglob("*.txt")}
    stems = sorted(s for s in wavs if s in txts)
    print(f"Grabaciones con wav+txt: {len(stems)}  (wav={len(wavs)})")
    if not stems:
        raise SystemExit(f"No se encontraron pares .wav/.txt bajo {root}")

    # ── Partición oficial ────────────────────────────────────────────────
    split_file = args.split_file or next(iter(root.rglob("ICBHI_challenge_train_test.txt")), None) or BUNDLED_SPLIT
    official = split_file.is_file()
    if official:
        split = read_split(split_file)
        missing = [s for s in stems if s not in split]
        if missing:
            raise SystemExit(f"✗ {len(missing)} grabaciones no están en {split_file}: {missing[:3]}…\n"
                             "  La partición no cubre el dataset; no se genera una parcial.")
        print(f"Partición oficial: {split_file}")
    elif args.allow_grouped:
        print("⚠ Sin archivo de partición oficial → partición 60/40 agrupada por paciente (NO comparable con la literatura)")
        split = grouped_split(stems)
    else:
        raise SystemExit(f"✗ No existe el archivo de partición oficial ({split_file}).\n"
                         "  Restáuralo del repo, pasa --split-file, o usa --allow-grouped (no comparable con la literatura).")

    # ── Verificar que no se compartan pacientes entre train y test ───────
    p_train = {patient_of(s) for s in stems if split[s] == "train"}
    p_test  = {patient_of(s) for s in stems if split[s] == "test"}
    shared  = p_train & p_test
    if shared:
        print(f"⚠ {len(shared)} pacientes aparecen en train Y test: {sorted(shared)[:10]}")
        if official:
            print("  Es una propiedad conocida de la partición oficial; se mantiene tal cual (es la del benchmark).")
        else:
            print("  Revisa la partición: la agrupada por paciente no debería compartir pacientes.")
    else:
        print("✓ Ningún paciente compartido entre train y test")

    # ── Copiar / enlazar ─────────────────────────────────────────────────
    counts = {"train": 0, "test": 0}
    for sub in ("train", "test"):                      # carpetas generadas: se rehacen para no mezclar particiones
        shutil.rmtree(args.out / sub, ignore_errors=True)
    for sub in ("train", "test"):
        (args.out / sub / "wav").mkdir(parents=True, exist_ok=True)
        (args.out / sub / "txt").mkdir(parents=True, exist_ok=True)
    for stem in stems:
        sub = split[stem]
        if sub not in counts:
            continue
        for src, folder, ext in ((wavs[stem], "wav", ".wav"), (txts[stem], "txt", ".txt")):
            dst = args.out / sub / folder / f"{stem}{ext}"
            if dst.exists() or dst.is_symlink():
                continue
            if args.symlinks:
                dst.symlink_to(src.resolve())
            else:
                shutil.copy2(src, dst)
        counts[sub] += 1

    diag = next(iter(root.rglob("patient_diagnosis.csv")), None) or \
           next(iter(root.rglob("ICBHI_Challenge_diagnosis.txt")), None)
    if diag is not None:
        shutil.copy2(diag, args.out / diag.name)

    total = sum(counts.values())
    if official and counts != OFFICIAL_RECORDINGS:
        raise SystemExit(f"✗ La partición no coincide con la oficial: {counts} vs {OFFICIAL_RECORDINGS}")
    print(f"✓ train={counts['train']} ({counts['train']/max(total,1):.0%})  "
          f"test={counts['test']} ({counts['test']/max(total,1):.0%})  → {args.out.resolve()}")


if __name__ == "__main__":
    main()
