"""Descarga el corpus BBC News (Greene & Cunningham, 2006) en data/bbc-datasets.

Fuente: repositorio publico del autor del dataset
    https://github.com/derekgreene/bbc-datasets
Pagina original: http://mlg.ucd.ie/datasets/bbc.html

Uso:
    python descargar_datos.py
"""
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/derekgreene/bbc-datasets"
DESTINO = Path(__file__).resolve().parent / "data" / "bbc-datasets"


def main():
    if (DESTINO / "raw" / "bbc").is_dir():
        print(f"Los datos ya estan en {DESTINO}")
        return
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    print(f"Clonando {URL} ...")
    try:
        subprocess.run(["git", "clone", "--depth", "1", URL, str(DESTINO)], check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(
            f"No se pudo clonar ({e}).\n"
            "Alternativa manual: descargue el zip del repositorio desde\n"
            f"  {URL}/archive/refs/heads/main.zip\n"
            f"y descomprimalo de modo que exista la carpeta {DESTINO / 'raw' / 'bbc'}"
        )
    print("Listo.")


if __name__ == "__main__":
    main()
