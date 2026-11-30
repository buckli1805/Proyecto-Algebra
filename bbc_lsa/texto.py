#Carga, deduplicación y matriz término-documento TF-IDF.

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from .datos import CATEGORIAS, validar_corpus

PATRON_TERMINOS = r"(?u)\b[a-zA-Z][a-zA-Z]+\b"
STOP_EXTRA = ["said", "says", "mr", "mrs", "ms", "told", "year", "years", "new",
              "just", "like", "bbc", "news", "also", "would", "could"]


def cargar_documentos(corpus):
    validar_corpus(corpus)
    filas = []
    for categoria in CATEGORIAS:
        for archivo in sorted((corpus / categoria).glob("*.txt")):
            crudo = archivo.read_bytes()
            try:
                texto = crudo.decode("utf-8")
            except UnicodeDecodeError:
                texto = crudo.decode("latin-1")
            filas.append({"id": f"{categoria}/{archivo.stem}", "categoria": categoria,
                          "titulo": texto.strip().split("\n", 1)[0].strip(), "texto": texto})
    return pd.DataFrame(filas)


def matriz_textual(corpus, resultados, resumen):
    docs = cargar_documentos(corpus)
    n_original = len(docs)
    # Una misma secuencia de tokens en minusculas puede tener puntuación o cifras distintas.
    clave = docs["texto"].str.lower().str.findall(r"[a-z]+").str.join(" ")
    docs = docs[~clave.duplicated(keep="first")].reset_index(drop=True)
    n_duplicados = n_original - len(docs)
    print(f"Se eliminan {n_duplicados} noticias repetidas tras normalizar ({n_original} -> {len(docs)})")
    docs["n_palabras"] = docs["texto"].str.split().str.len()

    vectorizador = TfidfVectorizer(
        lowercase=True, token_pattern=PATRON_TERMINOS,
        stop_words=sorted(ENGLISH_STOP_WORDS.union(STOP_EXTRA)),
        min_df=5, max_df=0.5, sublinear_tf=True, norm="l2",
    )
    X = vectorizador.fit_transform(docs["texto"])
    # La segunda pasada elimina vectores TF-IDF iguales a 10 decimales.
    _, primera = np.unique(np.round(X.toarray(), 10), axis=0, return_index=True)
    casi_dup = len(docs) - len(primera)
    if casi_dup:
        docs = docs.iloc[np.sort(primera)].reset_index(drop=True)
        X = vectorizador.fit_transform(docs["texto"])
    print(f"Se eliminan {casi_dup} noticias equivalentes en TF-IDF -> {len(docs)} documentos")

    promedio = round(docs["n_palabras"].mean())
    tabla = (docs.groupby("categoria")["n_palabras"]
             .agg(documentos="count", palabras_promedio="mean").round(0).astype(int))
    tabla.loc["total"] = [len(docs), promedio]
    tabla.to_csv(resultados / "tabla_corpus.csv")
    print("Paso 1 - corpus\n", tabla, "\n")

    vocabulario_bruto = len(TfidfVectorizer(lowercase=True, token_pattern=PATRON_TERMINOS)
                           .fit(docs["texto"]).vocabulary_)
    terminos = vectorizador.get_feature_names_out()
    print(f"Paso 3 - vocabulario: {vocabulario_bruto} tokens distintos -> {len(terminos)} términos")

    # X tiene documentos por fila, A tiene términos por fila.
    A = X.T.toarray()
    m, n = A.shape
    densidad = np.count_nonzero(A) / A.size
    resumen.update(n_original=n_original, n_duplicados=n_duplicados, n_casi_duplicados=casi_dup,
                   n_documentos=n, palabras_promedio=promedio, vocabulario_bruto=vocabulario_bruto,
                   vocabulario_final=m, m=m, n=n, densidad=round(densidad, 4))
    print(f"Paso 4 - A es {m} x {n}, {densidad:.2%} de entradas no nulas\n")
    return docs, A, terminos
