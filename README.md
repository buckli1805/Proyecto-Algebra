# LSA con SVD sobre noticias de la BBC

Proyecto computacional del curso **IMT2230 Álgebra Lineal Avanzada y Modelamiento** (PUC, 2026-2).
Profesor: Alexander Kozachinskiy. Ayudante: Victoria Otárola.

Integrantes: Javier Muñoz Lobos, Benjamín Cid, Thomas Johnson.

Aplicamos análisis semántico latente (LSA) a 2115 noticias de la BBC de cinco temas: construimos la
matriz término-documento TF-IDF `A` (8517 × 2115), calculamos su SVD `A = U Σ Vᵀ` y usamos las
proyecciones sobre pares de vectores singulares para visualizar documentos y términos en 2D y
explorar relaciones semánticas.

**Informe entregable:** [`informe/informe.pdf`](informe/informe.pdf).

## Datos

**BBC News dataset**: 2225 artículos de BBC News (2004-2005) en 5 categorías (business,
entertainment, politics, sport, tech). D. Greene y P. Cunningham, *Practical Solutions to the
Problem of Diagonal Dominance in Kernel Document Clustering*, ICML 2006.

- Repositorio público del autor: https://github.com/derekgreene/bbc-datasets
- Página original: http://mlg.ucd.ie/datasets/bbc.html

Los artículos están disponibles para investigación y uso no comercial; los derechos
del texto pertenecen a la BBC. `descargar_datos.py` obtiene la revisión
[`d81c6d9`](https://github.com/derekgreene/bbc-datasets/tree/d81c6d9543cb90683b6927f35f6d06ccb4f59b55)
del corpus y la guarda en `data/`, fuera de Git. Si no dispone de Git para esa
descarga, [baje el ZIP de la misma revisión](https://github.com/derekgreene/bbc-datasets/archive/d81c6d9543cb90683b6927f35f6d06ccb4f59b55.zip)
y extraiga su contenido como `data/bbc-datasets/`, con los textos en `raw/bbc/`.

## Cómo reproducir

Desde la raíz del repositorio, con **Python 3.13** y Git:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.4.6 pandas==3.0.3 matplotlib==3.11.2 scikit-learn==1.9.1 scipy==1.18.1
python descargar_datos.py
python lsa_bbc.py
```

En Windows, active el entorno con `.venv\Scripts\activate` (CMD) o
`.venv\Scripts\Activate.ps1` (PowerShell). El script guarda las cuatro figuras en
`informe/figuras/` y las tablas CSV/JSON en `resultados/`. Para actualizar también
la captura de consola, ejecute `python lsa_bbc.py > resultados/salida_consola.txt`.

Use el mismo entorno como kernel de Jupyter para abrir `LSA_BBC.ipynb`, o abra el
notebook en Colab con las dependencias indicadas. El notebook reutiliza los módulos
del script. La semilla es 0 para las particiones y k-means; los últimos dígitos de
la SVD y el renderizado pueden variar según la plataforma. La SVD densa puede
tardar algunos minutos.

Para recompilar el PDF, desde `informe/` ejecute `latexmk -pdf informe.tex` con
una distribución LaTeX, o `tectonic informe.tex`. En Overleaf, suba el contenido de
`informe/` conservando la carpeta `figuras/`. Las tablas del LaTeX están escritas en
el informe; ejecutar Python genera los archivos de resultados, no reescribe el `.tex`.

## Estructura

| Archivo | Contenido |
|---|---|
| `descargar_datos.py` | Obtiene el corpus de la revisión fijada. |
| `lsa_bbc.py` | Ejecuta las etapas del análisis en orden. |
| `bbc_lsa/` | Módulos de datos, texto y TF-IDF, SVD y métricas, visualización y exploración semántica. |
| `LSA_BBC.ipynb` | Ejecuta el mismo análisis y muestra sus salidas. |
| `informe/` | PDF entregable, fuente LaTeX y figuras generadas por Python. |
| `resultados/` | CSV y JSON generados por Python y captura `salida_consola.txt`. |

## Resumen del método

1. **Preprocesamiento:** se eliminan 103 repeticiones tras normalizar el texto y 7 vectores TF-IDF
   iguales al redondear a 10 decimales. Se usan tokens de ≥2 letras ASCII en minúsculas,
   stopwords del inglés más palabras del medio, `min_df=5` y `max_df=0.5`;
   TF-IDF con `tf` sublineal y normalización L2 por documento.
2. **Matriz:** `A = X.T`, con términos en las filas y documentos en las columnas (m = 8517, n = 2115).
3. **SVD:** `numpy.linalg.svd(A, full_matrices=False)`, con U de 8517×2115, Σ de 2115×2115 y Vᵀ de 2115×2115.
   Se fija el signo de cada par (uᵢ, vᵢ) mediante la coordenada de mayor módulo de uᵢ.
4. **Proyecciones 2D:** los términos (filas de A, en ℝⁿ) se proyectan en Span(v_a, v_b), con coordenadas
   `A @ V[:, [a, b]]`; los documentos (columnas de A, en ℝᵐ) en Span(u_a, u_b), con coordenadas
   `A.T @ U[:, [a, b]]`. Los índices de Python parten de 0; el código verifica las identidades
   con `σ·U` y `σ·V` en las primeras cinco componentes.
5. **Elección de dimensión y exploración:** se compara el ARI del agrupamiento y la separación
   temática con 5-NN. TF-IDF y SVD se ajustan con todos los textos, sin etiquetas; la validación
   cruzada es solo del 5-NN en esas coordenadas. Con k = 100 se exploran vecindades por coseno.
