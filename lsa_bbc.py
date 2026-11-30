#Ejecuta el analisis LSA y guarda figuras y tablas del proyecto

import json
from pathlib import Path
import matplotlib
from bbc_lsa.datos import RUTA_CORPUS
from bbc_lsa.modelo import K_ELEGIDO, calcular_svd, evaluar_dimensiones
from bbc_lsa.semantica import explorar_documentos, explorar_terminos, interpretar_componentes
from bbc_lsa.texto import matriz_textual
from bbc_lsa.visualizaciones import graficar_espectro, graficar_proyecciones

RAIZ = Path(__file__).resolve().parent


def analizar(raiz=RAIZ):
    corpus = raiz / RUTA_CORPUS
    if not corpus.is_dir():
        raise FileNotFoundError(f"No se encuentra {corpus}. Ejecute primero: python descargar_datos.py")
    figuras = raiz / "informe" / "figuras"
    resultados = raiz / "resultados"
    figuras.mkdir(parents=True, exist_ok=True)
    resultados.mkdir(parents=True, exist_ok=True)
    resumen = {}

    docs, A, terminos = matriz_textual(corpus, resultados, resumen)
    U, s, V = calcular_svd(A, resumen)
    temas = docs["categoria"].to_numpy()
    energia, metricas, grupos = evaluar_dimensiones(A, s, V, temas, resultados, resumen)
    graficar_espectro(s, energia, metricas, figuras)
    graficar_proyecciones(A, U, s, V, temas, terminos, figuras)
    interpretar_componentes(U, s, V, temas, terminos, resultados, resumen)

    explorar_terminos(A, U[:, :K_ELEGIDO] * s[:K_ELEGIDO], terminos, resultados)
    explorar_documentos(docs, V[:, :K_ELEGIDO] * s[:K_ELEGIDO], grupos, metricas, resultados, resumen)
    with (resultados / "resumen.json").open("w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=1, ensure_ascii=False)
    print("\nResumen:", json.dumps(resumen, ensure_ascii=False))
    return resumen


if __name__ == "__main__":
    matplotlib.use("Agg")
    try:
        analizar()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
