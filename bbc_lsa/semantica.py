#Interpretación de componentes, vecindades y cruce de temas.

import json
import numpy as np
import pandas as pd
from .modelo import K_ELEGIDO, normalizar

CONSULTAS = ["film", "election", "mobile", "oil", "england", "music", "tax", "virus"]
PARES = [("film", "movie"), ("mobile", "phone"), ("election", "poll"), ("car", "vehicle"),
         ("economy", "growth"), ("game", "match")]
EJEMPLOS_DOC = ["tech/001", "business/001", "entertainment/010", "politics/005", "sport/012", "tech/010"]


def interpretar_componentes(U, s, V, temas, terminos, resultados, resumen):
    coordenadas = V[:, :10] * s[:10]
    centroides = (pd.DataFrame(coordenadas, columns=[f"c{i}" for i in range(1, 11)])
                  .assign(categoria=temas).groupby("categoria").mean().round(3))
    centroides.to_csv(resultados / "centroides_por_tema.csv")
    print("\nCentroides por tema (coordenadas de documentos, componentes 1-10):\n", centroides)

    # La no negatividad conjunta se deduce de |Av| ≤ A|v| y σ₁ > σ₂.
    # Que todos los coeficientes sean estrictamente positivos es un dato numérico.
    u1_min, v1_min = float(U[:, 0].min()), float(V[:, 0].min())
    resumen.update(u1_min=u1_min, v1_min=v1_min)
    print(f"\nmin(u1) = {u1_min:.2e}, min(v1) = {v1_min:.2e}")

    filas = []
    for i in range(10):
        orden = np.argsort(U[:, i])
        filas.append({"componente": i + 1, "sigma": round(float(s[i]), 3),
                      "polo_positivo": ", ".join(terminos[orden[::-1][:10]]),
                      "polo_negativo": (", ".join(terminos[orden[:10]]) if i > 0
                                        else "(no hay: u1 >= 0)")})
    pd.DataFrame(filas).to_csv(resultados / "componentes_terminos.csv", index=False)
    print("\nTérminos extremos por componente:")
    for fila in filas:
        print(f"  c{fila['componente']}: + {fila['polo_positivo']}\n       - {fila['polo_negativo']}")


def explorar_terminos(A, coordenadas, terminos, resultados):
    Tn, An = normalizar(coordenadas), normalizar(A)
    indices = {t: i for i, t in enumerate(terminos)}
    vecinos = {}
    for palabra in CONSULTAS:
        if palabra not in indices:
            continue
        i = indices[palabra]
        vecinos[palabra] = {}
        for espacio, matriz in [("lsa_k", Tn), ("tfidf", An)]:
            sim = matriz @ matriz[i]
            orden = [j for j in np.argsort(-sim) if j != i][:8]
            vecinos[palabra][espacio] = [(terminos[j], round(float(sim[j]), 3)) for j in orden]
    with (resultados / "palabras_vecinas.json").open("w", encoding="utf-8") as archivo:
        json.dump(vecinos, archivo, indent=1, ensure_ascii=False)
    print(f"\nPaso 8a - palabras vecinas (LSA k={K_ELEGIDO}):")
    for palabra, espacios in vecinos.items():
        print(f"  {palabra}: " + ", ".join(f"{t} ({v})" for t, v in espacios["lsa_k"]))

    filas = []
    for w1, w2 in PARES:
        if w1 in indices and w2 in indices:
            i, j = indices[w1], indices[w2]
            b1, b2 = A[i] > 0, A[j] > 0
            filas.append({"par": f"{w1} / {w2}",
                          "docs_w1": int(b1.sum()), "docs_w2": int(b2.sum()),
                          "docs_ambos": int((b1 & b2).sum()),
                          "cos_tfidf": round(float(An[i] @ An[j]), 3),
                          "cos_lsa": round(float(Tn[i] @ Tn[j]), 3)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(resultados / "pares_palabras.csv", index=False)
    print("\nPaso 8b - pares de palabras (coseno en TF-IDF vs LSA):\n", tabla)


def explorar_documentos(docs, coordenadas, grupos, metricas, resultados, resumen):
    Dn = normalizar(coordenadas)
    indices = {doc: i for i, doc in enumerate(docs["id"])}
    vecinos = []
    print("\nPaso 8c - documentos vecinos:")
    for doc in EJEMPLOS_DOC:
        i = indices[doc]
        titulo = docs.at[i, "titulo"]
        sim = Dn @ Dn[i]
        orden = [j for j in np.argsort(-sim) if j != i][:3]
        cercanos = [(docs.at[j, "id"], docs.at[j, "titulo"], round(float(sim[j]), 3)) for j in orden]
        vecinos.append({"documento": doc, "titulo": titulo, "vecinos": cercanos})
        print(f"  [{doc}] {titulo}")
        for vecino, titulo_vecino, coseno in cercanos:
            print(f"      -> [{vecino}] {titulo_vecino} ({coseno})")
    with (resultados / "documentos_vecinos.json").open("w", encoding="utf-8") as archivo:
        json.dump(vecinos, archivo, indent=1, ensure_ascii=False)

    temas = docs["categoria"].to_numpy()
    cruce = pd.crosstab(pd.Series(grupos, name="grupo"), pd.Series(temas, name="categoria"))
    cruce.to_csv(resultados / "kmeans_vs_categoria.csv")
    ari = metricas.set_index("k")["ari_kmeans"]
    resumen.update(ari_kmeans_k100=round(float(ari[K_ELEGIDO]), 4), ari_kmeans_k2=round(float(ari[2]), 4))
    print(f"\nPaso 8d - k-means (5 grupos): ARI con k={K_ELEGIDO}: {ari[K_ELEGIDO]:.3f}; "
          f"con k=2: {ari[2]:.3f}")
    print(cruce)

    # Un cruce es una vecindad dirigida: dos vecinos mutuos aportan dos filas.
    similitudes = Dn @ Dn.T
    np.fill_diagonal(similitudes, -np.inf)
    vecino = similitudes.argmax(axis=1)
    distinto = temas != temas[vecino]
    frontera = docs.loc[distinto, ["id", "titulo"]].assign(
        vecino=docs["id"].to_numpy()[vecino[distinto]],
        titulo_vecino=docs["titulo"].to_numpy()[vecino[distinto]],
    )
    frontera.to_csv(resultados / "documentos_frontera.csv", index=False)
    resumen["n_frontera"] = len(frontera)
    print(f"\n{len(frontera)} documentos tienen como vecino más cercano uno de otro tema. Ejemplos:")
    print(frontera.head(12).to_string(index=False))
