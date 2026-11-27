# Proyecto-Algebra

Proyecto computacional de **IMT2230 Álgebra Lineal Avanzada y Modelamiento** (PUC, 2026-2):
análisis semántico latente (LSA) con SVD sobre 2115 noticias de la BBC.

Integrantes: Javier Muñoz Lobos, Benjamín Cid y Thomas Johnson.

- **Informe:** [`informe.pdf`](informe.pdf). La fuente LaTeX está en `lsa-bbc/informe/`.
- **Código:** carpeta [`lsa-bbc/`](lsa-bbc). Las instrucciones de ejecución están en su
  [README](lsa-bbc/README.md).

Para reproducir los resultados:

```bash
cd lsa-bbc
pip install -r requirements.txt
python descargar_datos.py
python lsa_bbc.py
```
