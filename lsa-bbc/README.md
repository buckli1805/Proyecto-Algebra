# LSA con SVD sobre noticias de la BBC

Proyecto computacional del curso **IMT2230 Álgebra Lineal Avanzada y Modelamiento** (PUC, 2026-2).
Profesor: Alexander Kozachinskiy. Ayudante: Victoria Otárola.

Integrantes: Javier Muñoz Lobos, Benjamín Cid, Thomas Johnson.

Aplicamos análisis semántico latente (LSA) a 2115 noticias de la BBC de cinco temas: construimos la
matriz término-documento TF-IDF `A` (8517 × 2115), calculamos su SVD `A = U Σ Vᵀ` y usamos las
proyecciones sobre pares de vectores singulares para visualizar documentos y términos en 2D y
explorar relaciones semánticas.

## Datos

**BBC News dataset**: 2225 artículos de BBC News (2004-2005) en 5 categorías (business,
entertainment, politics, sport, tech). D. Greene y P. Cunningham, *Practical Solutions to the
Problem of Diagonal Dominance in Kernel Document Clustering*, ICML 2006.

- Repositorio público del autor: https://github.com/derekgreene/bbc-datasets
- Página original: http://mlg.ucd.ie/datasets/bbc.html

Los datos no se versionan en este repositorio; el script `descargar_datos.py` los clona en `data/`.
Si `git` no está disponible, descargue https://github.com/derekgreene/bbc-datasets/archive/refs/heads/main.zip
y descomprímalo de modo que exista la carpeta `data/bbc-datasets/raw/bbc/`.

## Cómo reproducir

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
python descargar_datos.py    # descarga el corpus (una vez)
python lsa_bbc.py            # ~30 s; genera figuras/ y resultados/
```

También se puede abrir `LSA_BBC.ipynb` en Jupyter o en Google Colab
(Archivo → Subir notebook). Contiene el mismo código dividido por pasos; la primera celda descarga
los datos si no están.

El análisis es determinista (semilla fija `SEED = 0`), así que las cifras del informe se
reproducen exactamente. Probado con Python 3.13, numpy 2.5, pandas 3.0, matplotlib 3.11 y
scikit-learn 1.9.

## Estructura

| Archivo | Contenido |
|---|---|
| `lsa_bbc.py` | Análisis completo (pasos 1-8 del enunciado) |
| `LSA_BBC.ipynb` | El mismo análisis en formato notebook |
| `descargar_datos.py` | Descarga del corpus |
| `figuras/` | Figuras del informe |
| `resultados/` | Tablas (CSV/JSON) con las cifras del informe; `resumen.json` reúne las principales y `salida_consola.txt` la salida completa |

## Resumen del método

1. **Preprocesamiento:** se eliminan 110 noticias duplicadas o casi duplicadas; tokens de ≥2 letras en
   minúsculas; stopwords del inglés más palabras propias del medio; se exige `min_df=5` y `max_df=0.5`;
   TF-IDF con `tf` sublineal y normalización L2 por documento.
2. **Matriz:** `A = X.T`, con términos en las filas y documentos en las columnas (m = 8517, n = 2115).
3. **SVD:** `numpy.linalg.svd(A, full_matrices=False)`, con U de 8517×2115, Σ de 2115×2115 y Vᵀ de 2115×2115.
   Se fija el signo de cada par (uᵢ, vᵢ) para que el resultado sea reproducible.
4. **Proyecciones 2D:** los términos (filas de A, en ℝⁿ) se proyectan en Span(v_a, v_b), con coordenadas
   `A @ V[:, [a, b]]`; los documentos (columnas de A, en ℝᵐ) en Span(u_a, u_b), con coordenadas
   `A.T @ U[:, [a, b]]`. El código verifica que esto coincide con `σ·U` y `σ·V`.
5. **Exploración:** con k = 100 componentes se calculan palabras y documentos vecinos (similitud coseno)
   y un agrupamiento k-means, que se compara con los temas reales.
