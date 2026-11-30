#Fuente publica y versión del corpus BBC News usada en el proyecto.

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

URL = "https://github.com/derekgreene/bbc-datasets"
REVISION = "d81c6d9543cb90683b6927f35f6d06ccb4f59b55"
RUTA_CORPUS = Path("data/bbc-datasets/raw/bbc")
RECUENTOS = {"business": 510, "entertainment": 386, "politics": 417, "sport": 511, "tech": 401} # suman el total de archivos
CATEGORIAS = tuple(RECUENTOS)

def validar_corpus(corpus):
    for categoria, esperado in RECUENTOS.items():
        encontrados = sum(archivo.is_file() for archivo in (corpus / categoria).glob("*.txt"))
        if encontrados != esperado:
            raise ValueError(f"Corpus incompleto en {corpus}: {categoria} tiene "
                             f"{encontrados} archivos, se esperaban {esperado}.")

def descargar_corpus(raiz):
    corpus = raiz / RUTA_CORPUS
    destino = corpus.parent.parent
    if destino.exists():
        validar_corpus(corpus)
        if (destino / ".git").exists():
            revision = subprocess.check_output(
                ["git", "-C", str(destino), "rev-parse", "HEAD"], text=True).strip()
            if revision != REVISION:
                raise ValueError(f"{destino} contiene la revisión {revision}; se esperaba {REVISION}.")
        print(f"Los datos ya están en {destino}")
        return corpus

    destino.parent.mkdir(parents=True, exist_ok=True)
    print(f"Descargando BBC News ({REVISION}) ...", flush=True)
    with TemporaryDirectory(dir=destino.parent) as temporal:
        descarga = Path(temporal) / "bbc-datasets"
        subprocess.run(["git", "init", "--quiet", str(descarga)], check=True)
        git = ["git", "-C", str(descarga)]
        subprocess.run([*git, "fetch", "--quiet", "--depth", "1", URL, REVISION], check=True)
        subprocess.run([*git, "checkout", "--quiet", "--detach", "FETCH_HEAD"], check=True)
        validar_corpus(descarga / "raw" / "bbc")
        descarga.rename(destino)
    return corpus
