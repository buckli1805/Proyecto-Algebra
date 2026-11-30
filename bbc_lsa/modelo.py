#SVD corta, coordenadas de proyección y métricas para elegir dimensión.

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier

SEMILLA = 0
K_ELEGIDO = 100

def calcular_svd(A, resumen):
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    r = len(s)
    # Convención de signo para los pares singulares, no fija bases de subespacios repetidos.
    signo = np.sign(U[np.abs(U).argmax(axis=0), np.arange(r)])
    U, V = U * signo, Vt.T * signo
    identidad = np.eye(r)
    err_rec = np.linalg.norm(A - (U * s) @ V.T) / np.linalg.norm(A)
    err_ort = max(np.abs(U.T @ U - identidad).max(), np.abs(V.T @ V - identidad).max())
    tolerancia = s[0] * max(A.shape) * np.finfo(float).eps
    rango = int((s > tolerancia).sum())
    resumen.update(rango_numerico=rango, r=r, error_reconstruccion=float(err_rec),
                   error_ortogonalidad=float(err_ort))
    print(f"Paso 5 - U {U.shape}, Sigma {r}x{r}, V {V.shape}; rango numérico de A = {rango}")
    print(f"  ||A - U S V^T||_F/||A||_F = {err_rec:.1e}; "f"max|U^TU-I|,|V^TV-I| = {err_ort:.1e}\n")
    return U, s, V

def normalizar(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)

def evaluar_dimensiones(A, s, V, temas, resultados, resumen):
    # Por ortogonalidad de las matrices u_i v_i^T en Frobenius, la energía
    # retenida de la truncación es la suma de los sigma_i^2 retenidos sobre el total.
    energia = np.cumsum(s**2) / np.sum(s**2)
    for k in [1, 2, 5, 10, 50, 100, 200, 500]:
        resumen[f"energia_k{k}"] = round(float(energia[k - 1]), 4)
    resumen["sigma_1_a_5"] = [round(float(x), 3) for x in s[:5]]
    resumen["sigma_1_sobre_sigma_2"] = round(float(s[0] / s[1]), 3)

    # TF-IDF y SVD usan todos los textos. Los folds validan solo el 5-NN en
    # esas coordenadas, como medida descriptiva de separación en este corpus.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
    filas = []
    for k in [2, 3, 5, 10, 20, 50, K_ELEGIDO, 200, 500, len(s)]:
        Dk = V[:, :k] * s[:k]
        exactitud = float(cross_val_score(knn, Dk, temas, cv=cv).mean())
        grupos_k = KMeans(n_clusters=5, n_init=20, random_state=SEMILLA).fit_predict(normalizar(Dk))
        ari = float(adjusted_rand_score(temas, grupos_k))
        filas.append((k, energia[k - 1], exactitud, ari))
        if k == K_ELEGIDO:
            grupos_elegidos = grupos_k

    metricas = pd.DataFrame(filas, columns=["k", "energia", "exactitud_5nn", "ari_kmeans"])
    metricas.to_csv(resultados / "eleccion_k.csv", index=False)
    exactitud_tfidf = float(cross_val_score(knn, A.T, temas, cv=cv).mean())
    exactitud = metricas.set_index("k")["exactitud_5nn"].to_dict()
    ari = metricas.set_index("k")["ari_kmeans"].to_dict()
    print("Paso 6 - exactitud 5-NN por k:",
          {k: round(v, 3) for k, v in exactitud.items()}, f"(TF-IDF completo: {exactitud_tfidf:.3f})")
    print("         ARI k-means por k:", {k: round(v, 3) for k, v in ari.items()})
    resumen.update(k_elegido=K_ELEGIDO,
                   exactitud_5nn={str(k): round(v, 4) for k, v in exactitud.items()},
                   ari_por_k={str(k): round(v, 4) for k, v in ari.items()},
                   exactitud_5nn_tfidf=round(exactitud_tfidf, 4))
    return energia, metricas, grupos_elegidos
