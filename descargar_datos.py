"""Descarga el corpus BBC News (Greene y Cunningham, 2006) en data/bbc-datasets."""
import subprocess
from pathlib import Path

from bbc_lsa.datos import REVISION, URL, descargar_corpus


def main():
    try:
        descargar_corpus(Path(__file__).resolve().parent)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(
            f"No se pudo preparar el corpus: {error}\n"
            f"Descarga manual: {URL}/archive/{REVISION}.zip\n"
            "Extraiga el ZIP como data/bbc-datasets/ junto a este script. "
            "Si ya hay una copia incompleta o de otra versión, muévala primero."
        ) from error


if __name__ == "__main__":
    main()
