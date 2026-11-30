#Espectro singular y proyecciones 2D de documentos y términos

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .datos import CATEGORIAS
from .modelo import K_ELEGIDO

COLORES = {"business": "#257de0", "entertainment": "#f47230", "politics": "#00b894",
           "sport": "#6a4ce2", "tech": "#ee7fac"}
MARCADORES = dict(zip(CATEGORIAS, ("o", "s", "^", "D", "v")))
TINTA, TINTA2, GRILLA = "#191919", "#666666", "#e7e7e7"
ESTILO = {
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": TINTA2, "axes.titlecolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
    "grid.color": GRILLA, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
}

def graficar_espectro(s, energia, metricas, figuras):
    with plt.rc_context(ESTILO):
        fig, ejes = plt.subplots(1, 3, figsize=(11, 3.6))
        indices = np.arange(1, len(s) + 1)
        ax = ejes[0]
        ax.plot(indices, s, color=COLORES["business"], lw=2)
        ax.set_yscale("log")
        ax.set_xlabel("índice i")
        ax.set_title("Valores singulares σᵢ (escala log)", loc="left")
        ax = ejes[1]
        ax.plot(indices[:50], s[:50], color=COLORES["business"], lw=2, marker="o", ms=3)
        ax.set_xlabel("índice i")
        ax.set_title("Primeros 50 valores singulares", loc="left")
        ax.annotate(f"σ₁ = {s[0]:.2f}", (1, s[0]), xytext=(8, -4), textcoords="offset points",
                    color=TINTA, fontsize=8)
        ax = ejes[2]
        ax.plot(indices, energia, color=COLORES["business"], lw=2, label="energía ‖Aₖ‖²/‖A‖²")
        ax.plot(metricas["k"], metricas["exactitud_5nn"], color=COLORES["entertainment"],
                lw=2, marker="s", ms=4, label="exactitud 5-NN")
        ax.plot(metricas["k"], metricas["ari_kmeans"], color=COLORES["politics"],
                lw=2, marker="^", ms=4, label="ARI k-means vs temas")
        ax.axvline(K_ELEGIDO, color=TINTA2, lw=1, ls="--")
        ax.text(K_ELEGIDO * 1.1, 0.05, f"k = {K_ELEGIDO}", color=TINTA2, fontsize=8)
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("k (escala log)")
        ax.set_title("Energía, exactitud 5-NN y ARI vs k", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=7,
                  handlelength=1.5, columnspacing=1)
        fig.tight_layout()
        fig.savefig(figuras / "fig1_valores_singulares.png")
        plt.close(fig)


def graficar_documentos(ax, coordenadas, temas, a, b):
    for categoria in CATEGORIAS:
        sel = temas == categoria
        ax.scatter(coordenadas[sel, a], coordenadas[sel, b], s=14,
                   marker=MARCADORES[categoria], c=COLORES[categoria], alpha=0.65,
                   linewidths=0.4, edgecolors="white", label=categoria)
    ax.set_xlabel(f"coordenada en u{a + 1}")
    ax.set_ylabel(f"coordenada en u{b + 1}")
    ax.set_title(f"Documentos proyectados en Span(u{a + 1}, u{b + 1})", loc="left")


def ubicar_etiquetas(ax, etiquetas):
    #Coloca cada etiqueta en el primer desplazamiento que no choca con las anteriores.
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ocupadas = []
    offsets = [(4, 3), (4, -9), (-4, 3), (-4, -9), (4, 10), (4, -16), (-4, 10), (-4, -16),
               (10, -3), (-10, -3), (4, 17), (4, -23)]
    for texto, x, y in etiquetas:
        for dx, dy in offsets:
            ha = "left" if dx >= 0 else "right"
            ann = ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points",
                              fontsize=6.5, color=TINTA, ha=ha)
            caja = ann.get_window_extent(renderer).expanded(1.05, 1.15)
            if not any(caja.overlaps(otra) for otra in ocupadas):
                ocupadas.append(caja)
                break
            ann.remove()
        else:
            ann = ax.annotate(texto, (x, y), xytext=(4, 3), textcoords="offset points",
                              fontsize=6.5, color=TINTA)
            ocupadas.append(ann.get_window_extent(renderer))


def graficar_terminos(ax, coordenadas, terminos, destacados, a, b):
    ax.scatter(coordenadas[:, a], coordenadas[:, b], s=3, c="#c2c2c2", alpha=0.5, linewidths=0,
               label="todos los términos")
    etiquetas = []
    for categoria, indices in destacados.items():
        ax.scatter(coordenadas[indices, a], coordenadas[indices, b], s=22,
                   marker=MARCADORES[categoria], c=COLORES[categoria], linewidths=0.5,
                   edgecolors="white", label=f"términos típicos de {categoria}")
        etiquetas.extend((terminos[i], coordenadas[i, a], coordenadas[i, b]) for i in indices)
    ax.set_xlabel(f"coordenada en v{a + 1}")
    ax.set_ylabel(f"coordenada en v{b + 1}")
    ax.set_title(f"Términos proyectados en Span(v{a + 1}, v{b + 1})", loc="left")
    return etiquetas


def graficar_proyecciones(A, U, s, V, temas, terminos, figuras):
    # Coordenadas como productos internos con u_i (documentos) y v_i (términos).
    documentos = A.T @ U[:, :5]
    palabras = A @ V[:, :5]
    np.testing.assert_allclose(documentos, V[:, :5] * s[:5], atol=1e-8)
    np.testing.assert_allclose(palabras, U[:, :5] * s[:5], atol=1e-8)

    media_tema = pd.DataFrame({c: A[:, temas == c].mean(axis=1) for c in CATEGORIAS})
    especificidad = media_tema.div(media_tema.sum(axis=1) + 1e-12, axis=0)
    destacados = {
        c: media_tema[c][especificidad[c] > 0.5].sort_values(ascending=False).index[:6].to_numpy()
        for c in CATEGORIAS
    }

    with plt.rc_context(ESTILO):
        fig, ejes = plt.subplots(1, 2, figsize=(10, 4.3))
        graficar_documentos(ejes[0], documentos, temas, 0, 1)
        graficar_documentos(ejes[1], documentos, temas, 1, 2)
        ejes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.6)
        fig.tight_layout()
        fig.savefig(figuras / "fig2_documentos_2d.png")
        plt.close(fig)

        fig, ejes = plt.subplots(1, 2, figsize=(12, 5.2))
        et0 = graficar_terminos(ejes[0], palabras, terminos, destacados, 0, 1)
        et1 = graficar_terminos(ejes[1], palabras, terminos, destacados, 1, 2)
        ejes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7, markerscale=1.3)
        fig.tight_layout()
        ubicar_etiquetas(ejes[0], et0)
        ubicar_etiquetas(ejes[1], et1)
        fig.savefig(figuras / "fig3_terminos_2d.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(5.6, 4.3))
        graficar_documentos(ax, documentos, temas, 3, 4)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), markerscale=1.6)
        fig.tight_layout()
        fig.savefig(figuras / "fig4_documentos_u4_u5.png")
        plt.close(fig)
