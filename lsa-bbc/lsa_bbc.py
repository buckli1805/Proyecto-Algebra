"""
Proyecto Computacional IMT2230 - Analisis Semantico Latente (LSA) con SVD
Corpus: BBC News (2225 noticias, 5 temas), Greene & Cunningham (2006).

Uso:
    python descargar_datos.py     # una vez
    python lsa_bbc.py             # genera figuras/ y resultados/

Todo el analisis es deterministico (semilla fija), asi que las cifras del
informe se reproducen exactamente.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

SEED = 0
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "data" / "bbc-datasets" / "raw" / "bbc"
FIG = RAIZ / "figuras"
RES = RAIZ / "resultados"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

CATEGORIAS = ["business", "entertainment", "politics", "sport", "tech"]
# Paleta categorica (validada para daltonismo) + forma de marcador como
# codificacion secundaria, para que la categoria no dependa solo del color.
COLORES = {"business": "#257de0", "entertainment": "#f47230", "politics": "#00b894",
           "sport": "#6a4ce2", "tech": "#ee7fac"}
MARCADORES = {"business": "o", "entertainment": "s", "politics": "^",
              "sport": "D", "tech": "v"}
TINTA, TINTA2, GRILLA = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TINTA2, "axes.titlecolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
    "grid.color": GRILLA, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})

resumen = {}  # cifras clave que se citan en el informe

# ---------------------------------------------------------------------------
# Paso 1 - carga y descripcion del corpus
# ---------------------------------------------------------------------------
if not DATOS.is_dir():
    raise SystemExit("No se encuentran los datos. Ejecute primero: python descargar_datos.py")

filas = []
for cat in CATEGORIAS:
    for archivo in sorted((DATOS / cat).glob("*.txt")):
        crudo = archivo.read_bytes()
        try:
            texto = crudo.decode("utf-8")
        except UnicodeDecodeError:
            texto = crudo.decode("latin-1")
        lineas = texto.strip().split("\n")
        filas.append({"id": f"{cat}/{archivo.stem}", "categoria": cat,
                      "titulo": lineas[0].strip(), "texto": texto})
docs = pd.DataFrame(filas)
# El corpus original contiene noticias repetidas (mismo texto con distinto
# archivo, a veces con diferencias solo en numeros o puntuacion). Las
# eliminamos para que no aparezcan como "vecinos perfectos" ni produzcan
# columnas identicas en A (lo que bajaria su rango).
n_original = len(docs)
clave = docs["texto"].str.lower().str.findall(r"[a-z]+").str.join(" ")
docs = docs[~clave.duplicated(keep="first")].reset_index(drop=True)
resumen["n_original"] = n_original
resumen["n_duplicados"] = n_original - len(docs)
print(f"Se eliminan {n_original - len(docs)} noticias duplicadas ({n_original} -> {len(docs)})")
docs["n_palabras"] = docs["texto"].str.split().str.len()


# ---------------------------------------------------------------------------
# Paso 3 - preprocesamiento + TF-IDF
# ---------------------------------------------------------------------------
# - minusculas; tokens = palabras de >= 2 letras (se eliminan numeros y signos)
# - stopwords del ingles (lista de scikit-learn) + palabras propias del medio
# - min_df=5: el termino aparece en al menos 5 noticias (elimina erratas y nombres raros)
# - max_df=0.5: se descartan terminos presentes en mas de la mitad del corpus
# - sublinear_tf: tf -> 1 + log(tf), para que una palabra repetida no domine
# - norm="l2": cada documento (columna de A) queda con norma 1
STOP_EXTRA = ["said", "says", "mr", "mrs", "ms", "told", "year", "years", "new",
              "just", "like", "bbc", "news", "also", "would", "could"]
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
stopwords = sorted(ENGLISH_STOP_WORDS.union(STOP_EXTRA))

vectorizador = TfidfVectorizer(
    lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",
    stop_words=stopwords, min_df=5, max_df=0.5, sublinear_tf=True, norm="l2",
)
X = vectorizador.fit_transform(docs["texto"])       # n x m (documentos en filas)
# Segunda pasada de duplicados: noticias casi identicas (difieren solo en una
# palabra vacia del titulo) quedan como columnas iguales; tambien se eliminan.
_, primera = np.unique(np.round(X.toarray(), 10), axis=0, return_index=True)
casi_dup = len(docs) - len(primera)
if casi_dup:
    docs = docs.iloc[np.sort(primera)].reset_index(drop=True)
    X = vectorizador.fit_transform(docs["texto"])
resumen["n_casi_duplicados"] = casi_dup
resumen["n_documentos"] = len(docs)
print(f"Se eliminan {casi_dup} noticias casi duplicadas -> {len(docs)} documentos")
terminos = vectorizador.get_feature_names_out()
tabla_corpus = (docs.groupby("categoria")["n_palabras"]
                .agg(documentos="count", palabras_promedio="mean").round(0).astype(int))
tabla_corpus.loc["total"] = [len(docs), int(round(docs["n_palabras"].mean()))]
tabla_corpus.to_csv(RES / "tabla_corpus.csv")
print("Paso 1 - corpus\n", tabla_corpus, "\n")
resumen["palabras_promedio"] = int(round(docs["n_palabras"].mean()))

# vocabulario antes de filtrar, para reportar el efecto del preprocesamiento
vocab_bruto = len(TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
                  .fit(docs["texto"]).vocabulary_)
resumen["vocabulario_bruto"] = vocab_bruto
resumen["vocabulario_final"] = len(terminos)
print(f"Paso 3 - vocabulario: {vocab_bruto} tokens distintos -> {len(terminos)} terminos\n")

# ---------------------------------------------------------------------------
# Paso 4 - matriz termino-documento A (m x n)
# ---------------------------------------------------------------------------
A = X.T.toarray()                  # transponemos: filas = terminos, columnas = documentos
m, n = A.shape
densidad = np.count_nonzero(A) / A.size
resumen.update(m=m, n=n, densidad=round(densidad, 4))
print(f"Paso 4 - A es {m} x {n}, {densidad:.2%} de entradas no nulas\n")

# ---------------------------------------------------------------------------
# Paso 5 - SVD: A = U Sigma V^T
# ---------------------------------------------------------------------------
# numpy.linalg.svd con full_matrices=False (SVD "corta"): con r = min(m, n),
#   U: m x r (columnas ortonormales), Sigma: r x r diagonal, V^T: r x n.
U, s, Vt = np.linalg.svd(A, full_matrices=False)
V = Vt.T
r = len(s)

# Los vectores singulares estan definidos salvo signo (u_i, v_i) -> (-u_i, -v_i).
# Fijamos el signo para que la coordenada de mayor modulo de u_i sea positiva.
signo = np.sign(U[np.abs(U).argmax(axis=0), np.arange(r)])
U, V = U * signo, V * signo

# Verificaciones numericas
err_rec = np.linalg.norm(A - (U * s) @ V.T) / np.linalg.norm(A)
err_ortU = np.abs(U.T @ U - np.eye(r)).max()
err_ortV = np.abs(V.T @ V - np.eye(r)).max()
tol = s[0] * max(m, n) * np.finfo(float).eps
resumen["rango_numerico"] = int((s > tol).sum())
resumen.update(r=r, error_reconstruccion=float(err_rec),
               error_ortogonalidad=float(max(err_ortU, err_ortV)))
print(f"Paso 5 - U {U.shape}, Sigma {r}x{r}, V {V.shape}; rango numerico de A = {resumen['rango_numerico']}")
print(f"  ||A - U S V^T||_F/||A||_F = {err_rec:.1e};  max|U^TU-I|,|V^TV-I| = "
      f"{max(err_ortU, err_ortV):.1e}\n")

# ---------------------------------------------------------------------------
# Paso 6 - valores singulares y eleccion de k
# ---------------------------------------------------------------------------
energia = np.cumsum(s**2) / np.sum(s**2)   # ||A_k||_F^2 / ||A||_F^2
# Error relativo de la mejor aproximacion de rango k (Eckart-Young):
#   ||A - A_k||_F / ||A||_F = sqrt(1 - energia_k)
for k in [1, 2, 5, 10, 50, 100, 200, 500]:
    resumen[f"energia_k{k}"] = round(float(energia[k - 1]), 4)
resumen["sigma_1_a_5"] = [round(float(x), 3) for x in s[:5]]
resumen["sigma_1_sobre_sigma_2"] = round(float(s[0] / s[1]), 3)

# Criterio complementario: ?cuanto de la estructura tematica conserva cada k?
# Representamos cada documento por sus k coordenadas (Sigma_k V_k^T, ver Paso 7)
# y medimos la exactitud de un clasificador 5-vecinos (distancia coseno) con
# validacion cruzada estratificada de 5 particiones. Las etiquetas NO se usan
# para construir la SVD; solo para evaluar la representacion.
y = docs["categoria"].to_numpy()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
knn = KNeighborsClassifier(n_neighbors=5, metric="cosine")
ks = [2, 3, 5, 10, 20, 50, 100, 200, 500, r]
exactitud, ari_k = {}, {}
for k in ks:
    Dk = V[:, :k] * s[:k]
    exactitud[k] = float(cross_val_score(knn, Dk, y, cv=cv).mean())
    Dk_n = Dk / (np.linalg.norm(Dk, axis=1, keepdims=True) + 1e-12)
    ari_k[k] = float(adjusted_rand_score(
        y, KMeans(n_clusters=5, n_init=20, random_state=SEED).fit(Dk_n).labels_))
exactitud_tfidf = float(cross_val_score(knn, A.T, y, cv=cv).mean())
pd.DataFrame({"k": ks, "energia": [energia[k - 1] for k in ks],
              "exactitud_5nn": [exactitud[k] for k in ks],
              "ari_kmeans": [ari_k[k] for k in ks]}).to_csv(
    RES / "eleccion_k.csv", index=False)
print("Paso 6 - exactitud 5-NN por k:",
      {k: round(v, 3) for k, v in exactitud.items()}, f"(TF-IDF completo: {exactitud_tfidf:.3f})")
print("         ARI k-means por k:", {k: round(v, 3) for k, v in ari_k.items()})

K = 100   # dimension elegida (justificacion en el informe)
resumen["k_elegido"] = K
resumen["exactitud_5nn"] = {str(k): round(v, 4) for k, v in exactitud.items()}
resumen["ari_por_k"] = {str(k): round(v, 4) for k, v in ari_k.items()}
resumen["exactitud_5nn_tfidf"] = round(exactitud_tfidf, 4)

fig, ejes = plt.subplots(1, 3, figsize=(11, 3.6))
ax = ejes[0]
ax.plot(np.arange(1, r + 1), s, color=COLORES["business"], lw=2)
ax.set_yscale("log")
ax.set_xlabel("índice i")
ax.set_title("Valores singulares σᵢ (escala log)", loc="left")
ax = ejes[1]
ax.plot(np.arange(1, 51), s[:50], color=COLORES["business"], lw=2, marker="o", ms=3)
ax.set_xlabel("índice i")
ax.set_title("Primeros 50 valores singulares", loc="left")
ax.annotate(f"σ₁ = {s[0]:.2f}", (1, s[0]), xytext=(8, -4), textcoords="offset points",
            color=TINTA, fontsize=8)
ax = ejes[2]
ax.plot(np.arange(1, r + 1), energia, color=COLORES["business"], lw=2, label="energía ‖Aₖ‖²/‖A‖²")
ax.plot(ks, [exactitud[k] for k in ks], color=COLORES["entertainment"], lw=2, marker="s", ms=4,
        label="exactitud 5-NN")
ax.plot(ks, [ari_k[k] for k in ks], color=COLORES["politics"], lw=2, marker="^", ms=4,
        label="ARI k-means vs temas")
ax.axvline(K, color=TINTA2, lw=1, ls="--")
ax.text(K * 1.1, 0.05, f"k = {K}", color=TINTA2, fontsize=8)
ax.set_xscale("log")
ax.set_ylim(0, 1.02)
ax.set_xlabel("k (escala log)")
ax.set_title("Energía, exactitud 5-NN y ARI vs k", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=7, handlelength=1.5, columnspacing=1)
fig.tight_layout()
fig.savefig(FIG / "fig1_valores_singulares.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Paso 7 - representaciones 2D
# ---------------------------------------------------------------------------
# Terminos = filas de A, vectores de R^n. Su proyeccion ortogonal en
# Span(v_a, v_b) tiene, en la base ortonormal {v_a, v_b}, coordenadas
#   (<A_t, v_a>, <A_t, v_b>)  ->  matricialmente  A @ [v_a v_b]   (m x 2).
# Documentos = columnas de A, vectores de R^m. Proyeccion en Span(u_a, u_b):
#   (<A^d, u_a>, <A^d, u_b>)  ->  A^T @ [u_a u_b]                 (n x 2).
# Como A v_i = sigma_i u_i y A^T u_i = sigma_i v_i, esto equivale a
# sigma_i * U[:, i] (terminos) y sigma_i * V[:, i] (documentos); lo verificamos.
def coords_terminos(a, b):
    return A @ V[:, [a, b]]


def coords_documentos(a, b):
    return A.T @ U[:, [a, b]]


assert np.allclose(coords_terminos(0, 1), U[:, [0, 1]] * s[[0, 1]])
assert np.allclose(coords_documentos(0, 1), V[:, [0, 1]] * s[[0, 1]])


def grafico_documentos(ax, a, b):
    P = coords_documentos(a, b)
    for cat in CATEGORIAS:
        sel = y == cat
        ax.scatter(P[sel, 0], P[sel, 1], s=14, marker=MARCADORES[cat], c=COLORES[cat],
                   alpha=0.65, linewidths=0.4, edgecolors="white", label=cat)
    ax.set_xlabel(f"coordenada en u{a + 1}")
    ax.set_ylabel(f"coordenada en u{b + 1}")
    ax.set_title(f"Documentos proyectados en Span(u{a + 1}, u{b + 1})", loc="left")


fig, ejes = plt.subplots(1, 2, figsize=(10, 4.3))
grafico_documentos(ejes[0], 0, 1)
grafico_documentos(ejes[1], 1, 2)
ejes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.6)
fig.tight_layout()
fig.savefig(FIG / "fig2_documentos_2d.png")
plt.close(fig)

# Centroides por tema en cada componente (para interpretar los ejes)
Dfull = V[:, :10] * s[:10]
centroides = pd.DataFrame(Dfull, columns=[f"c{i + 1}" for i in range(10)]).assign(
    categoria=y).groupby("categoria").mean().round(3)
centroides.to_csv(RES / "centroides_por_tema.csv")
print("\nCentroides por tema (coordenadas de documentos, componentes 1-10):\n", centroides)

# u1 y v1 son vectores no negativos (A tiene entradas >= 0; teorema de Perron-Frobenius
# aplicado a A A^T y A^T A): la primera componente es una direccion "promedio".
resumen["u1_min"] = float(U[:, 0].min())
resumen["v1_min"] = float(V[:, 0].min())
print(f"\nmin(u1) = {U[:, 0].min():.2e}, min(v1) = {V[:, 0].min():.2e}")

# Terminos con mayor y menor carga en cada componente
filas_comp = []
for i in range(10):
    orden = np.argsort(U[:, i])
    filas_comp.append({"componente": i + 1, "sigma": round(float(s[i]), 3),
                       "polo_positivo": ", ".join(terminos[orden[::-1][:10]]),
                       "polo_negativo": (", ".join(terminos[orden[:10]]) if i > 0
                                         else "(no hay: u1 >= 0)")})
tabla_comp = pd.DataFrame(filas_comp)
tabla_comp.to_csv(RES / "componentes_terminos.csv", index=False)
print("\nTerminos extremos por componente:")
for f in filas_comp:
    print(f"  c{f['componente']}: + {f['polo_positivo']}\n       - {f['polo_negativo']}")

# Terminos: se etiquetan los 6 terminos mas caracteristicos de cada tema
# (mayor TF-IDF promedio dentro del tema), coloreados por ese tema.
media_tema = pd.DataFrame({c: A[:, y == c].mean(axis=1) for c in CATEGORIAS}, index=terminos)
especificidad = media_tema.div(media_tema.sum(axis=1) + 1e-12, axis=0)
destacados = {}
for c in CATEGORIAS:
    cand = media_tema[c][especificidad[c] > 0.5].sort_values(ascending=False)
    destacados[c] = list(cand.index[:6])


def ubicar_etiquetas(ax, etiquetas):
    """Coloca cada etiqueta en el primer desplazamiento que no choca con las ya puestas."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ocupadas = []
    offsets = [(4, 3), (4, -9), (-4, 3), (-4, -9), (4, 10), (4, -16), (-4, 10), (-4, -16),
               (10, -3), (-10, -3), (4, 17), (4, -23)]
    for texto, x, yv in etiquetas:
        for dx, dy in offsets:
            ha = "left" if dx >= 0 else "right"
            ann = ax.annotate(texto, (x, yv), xytext=(dx, dy), textcoords="offset points",
                              fontsize=6.5, color=TINTA, ha=ha)
            caja = ann.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(caja.overlaps(o) for o in ocupadas):
                ocupadas.append(caja)
                break
            ann.remove()
        else:
            ann = ax.annotate(texto, (x, yv), xytext=(4, 3), textcoords="offset points",
                              fontsize=6.5, color=TINTA)
            ocupadas.append(ann.get_window_extent(renderer))


def grafico_terminos(ax, a, b):
    etiquetas = []
    P = coords_terminos(a, b)
    ax.scatter(P[:, 0], P[:, 1], s=3, c="#c2c2c2", alpha=0.5, linewidths=0,
               label="todos los términos")
    idx = {t: i for i, t in enumerate(terminos)}
    for c in CATEGORIAS:
        ii = [idx[t] for t in destacados[c]]
        ax.scatter(P[ii, 0], P[ii, 1], s=22, marker=MARCADORES[c], c=COLORES[c],
                   linewidths=0.5, edgecolors="white", label=f"términos típicos de {c}")
        etiquetas.extend((terminos[i], P[i, 0], P[i, 1]) for i in ii)
    ax.set_xlabel(f"coordenada en v{a + 1}")
    ax.set_ylabel(f"coordenada en v{b + 1}")
    ax.set_title(f"Términos proyectados en Span(v{a + 1}, v{b + 1})", loc="left")
    return etiquetas


fig, ejes = plt.subplots(1, 2, figsize=(12, 5.2))
et0 = grafico_terminos(ejes[0], 0, 1)
et1 = grafico_terminos(ejes[1], 1, 2)
ejes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, markerscale=1.3)
fig.tight_layout()
ubicar_etiquetas(ejes[0], et0)
ubicar_etiquetas(ejes[1], et1)
fig.savefig(FIG / "fig3_terminos_2d.png")
plt.close(fig)

# Par adicional (componentes 4 y 5) para documentos, usado en la exploracion
fig, ax = plt.subplots(figsize=(5.6, 4.3))
grafico_documentos(ax, 3, 4)
ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.6)
fig.tight_layout()
fig.savefig(FIG / "fig4_documentos_u4_u5.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# Paso 8 - exploracion semantica en el espacio reducido de dimension K
# ---------------------------------------------------------------------------
T_k = U[:, :K] * s[:K]        # terminos (filas de A proyectadas en Span(v_1..v_K))
D_k = V[:, :K] * s[:K]        # documentos (columnas de A proyectadas en Span(u_1..u_K))


def normalizar(M):
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)


Tn, Dn = normalizar(T_k), normalizar(D_k)
An = normalizar(A)            # terminos en el espacio TF-IDF original (para comparar)
idx = {t: i for i, t in enumerate(terminos)}

# (a) palabras vecinas por similitud coseno
consultas = ["film", "election", "mobile", "oil", "england", "music", "tax", "virus"]
vecinos = {}
for w in consultas:
    if w not in idx:
        continue
    sim = Tn @ Tn[idx[w]]
    orden = [j for j in np.argsort(-sim) if j != idx[w]][:8]
    sim0 = An @ An[idx[w]]
    orden0 = [j for j in np.argsort(-sim0) if j != idx[w]][:8]
    vecinos[w] = {"lsa_k": [(terminos[j], round(float(sim[j]), 3)) for j in orden],
                  "tfidf": [(terminos[j], round(float(sim0[j]), 3)) for j in orden0]}
with open(RES / "palabras_vecinas.json", "w") as f:
    json.dump(vecinos, f, indent=1, ensure_ascii=False)
print("\nPaso 8a - palabras vecinas (LSA k=%d):" % K)
for w, d in vecinos.items():
    print(f"  {w}: " + ", ".join(f"{t} ({v})" for t, v in d["lsa_k"]))

# (b) sinonimia: pares de palabras que casi no co-ocurren pero LSA acerca
B = (A > 0).astype(float)
def coocurrencia(w1, w2):
    return int(B[idx[w1]] @ B[idx[w2]])
pares = [("film", "movie"), ("mobile", "phone"), ("election", "poll"), ("car", "vehicle"),
         ("economy", "growth"), ("game", "match")]
tabla_pares = []
for w1, w2 in pares:
    if w1 in idx and w2 in idx:
        tabla_pares.append({"par": f"{w1} / {w2}",
                            "docs_w1": int(B[idx[w1]].sum()), "docs_w2": int(B[idx[w2]].sum()),
                            "docs_ambos": coocurrencia(w1, w2),
                            "cos_tfidf": round(float(An[idx[w1]] @ An[idx[w2]]), 3),
                            "cos_lsa": round(float(Tn[idx[w1]] @ Tn[idx[w2]]), 3)})
tabla_pares = pd.DataFrame(tabla_pares)
tabla_pares.to_csv(RES / "pares_palabras.csv", index=False)
print("\nPaso 8b - pares de palabras (coseno en TF-IDF vs LSA):\n", tabla_pares)

# (c) documentos cercanos: para algunas noticias, sus 3 vecinas en LSA
ejemplos_doc = ["tech/001", "business/001", "entertainment/010", "politics/005", "sport/012", "tech/010"]
docs_vecinos = []
for d in ejemplos_doc:
    i = docs.index[docs["id"] == d][0]
    sim = Dn @ Dn[i]
    orden = [j for j in np.argsort(-sim) if j != i][:3]
    docs_vecinos.append({"documento": d, "titulo": docs.at[i, "titulo"],
                         "vecinos": [(docs.at[j, "id"], docs.at[j, "titulo"],
                                      round(float(sim[j]), 3)) for j in orden]})
with open(RES / "documentos_vecinos.json", "w") as f:
    json.dump(docs_vecinos, f, indent=1, ensure_ascii=False)
print("\nPaso 8c - documentos vecinos:")
for e in docs_vecinos:
    print(f"  [{e['documento']}] {e['titulo']}")
    for v in e["vecinos"]:
        print(f"      -> [{v[0]}] {v[1]} ({v[2]})")

# (d) agrupamiento no supervisado: k-means con 5 grupos en el espacio LSA
X_lsa = normalizar(D_k)
km = KMeans(n_clusters=5, n_init=20, random_state=SEED).fit(X_lsa)
ari_lsa = adjusted_rand_score(y, km.labels_)
km2 = KMeans(n_clusters=5, n_init=20, random_state=SEED).fit(normalizar(V[:, :2] * s[:2]))
ari_2 = adjusted_rand_score(y, km2.labels_)
cruce = pd.crosstab(pd.Series(km.labels_, name="grupo"), pd.Series(y, name="categoria"))
cruce.to_csv(RES / "kmeans_vs_categoria.csv")
resumen["ari_kmeans_k100"] = round(float(ari_lsa), 4)
resumen["ari_kmeans_k2"] = round(float(ari_2), 4)
print(f"\nPaso 8d - k-means (5 grupos): ARI con k={K}: {ari_lsa:.3f}; con k=2: {ari_2:.3f}")
print(cruce)

# documentos "frontera": noticias cuya vecina mas cercana es de otro tema
sim_all = Dn @ Dn.T
np.fill_diagonal(sim_all, -1)
nn = sim_all.argmax(axis=1)
frontera = docs.loc[y != y[nn], ["id", "titulo"]].assign(
    vecino=docs["id"].to_numpy()[nn][y != y[nn]],
    titulo_vecino=docs["titulo"].to_numpy()[nn][y != y[nn]])
frontera.to_csv(RES / "documentos_frontera.csv", index=False)
resumen["n_frontera"] = int(len(frontera))
print(f"\n{len(frontera)} documentos tienen como vecino mas cercano uno de otro tema. Ejemplos:")
print(frontera.head(12).to_string(index=False))

with open(RES / "resumen.json", "w") as f:
    json.dump(resumen, f, indent=1, ensure_ascii=False)
print("\nResumen:", json.dumps(resumen, ensure_ascii=False))
