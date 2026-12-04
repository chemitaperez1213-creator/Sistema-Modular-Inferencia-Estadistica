"""
ht_plots.py
-------------
Gráficas del Módulo 3 (solo Matplotlib, sin PyQt):

  - Distribución del estadístico bajo H0 con la región de rechazo
    sombreada, el estadístico calculado y el valor p.
  - Diagramas de caja de los grupos comparados (con los datos).
  - Gráfico Q-Q e histograma (pruebas de normalidad).
  - Barras de frecuencias observadas vs. esperadas (χ²).

`dibujar_prueba(fig, res)` arma la figura según lo que contenga el
`ResultadoPrueba`.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from core.hypothesis import ResultadoPrueba, fmt_p

COLOR_CURVA = "#4C72B0"
COLOR_RECHAZO = "#C44E52"
COLOR_ESTAD = "#DD8452"
COLOR_OBS = "#4C72B0"
COLOR_ESP = "#55A868"


def _panel_dist(ax, res: ResultadoPrueba) -> None:
    dist = res.dist
    x0, x1 = float(dist.ppf(0.0005)), float(dist.ppf(0.9995))
    est = res.estadistico
    # Si el estadístico queda fuera del rango, se amplía un poco (sin aplastar la curva)
    span = x1 - x0
    lo = min(x0, est - 0.05 * span) if est > x0 - 2 * span else x0
    hi = max(x1, est + 0.05 * span) if est < x1 + 2 * span else x1
    xs = np.linspace(lo, hi, 600)
    ys = dist.pdf(xs)
    ax.plot(xs, ys, color=COLOR_CURVA, linewidth=2)
    ax.fill_between(xs, ys, color=COLOR_CURVA, alpha=0.10)
    # Densidades que se disparan en 0 (χ² con pocos gl, F) aplastarían la gráfica: se recorta la altura
    tipico = float(np.nanmax(dist.pdf(dist.ppf(np.linspace(0.25, 0.95, 60)))))
    if np.isfinite(tipico) and tipico > 0 and (not np.isfinite(ys).all() or ys.max() > 2.5 * tipico):
        ax.set_ylim(0, 1.4 * tipico)

    crit = res.valor_critico
    if crit is not None:
        if isinstance(crit, tuple):
            regiones = [(lo, crit[0]), (crit[1], hi)]
            marcas = list(crit)
        elif res.alternativa == "cola izquierda":
            regiones, marcas = [(lo, crit)], [crit]
        else:
            regiones, marcas = [(crit, hi)], [crit]
        for a, b in regiones:
            m = (xs >= a) & (xs <= b)
            if m.any():
                ax.fill_between(xs[m], ys[m], color=COLOR_RECHAZO, alpha=0.45)
        for c in marcas:
            ax.axvline(c, color=COLOR_RECHAZO, linestyle="--", linewidth=1.2)
            ax.annotate(f"{c:.3f}", (c, 0), xytext=(0, -14), textcoords="offset points", ha="center",
                        fontsize=8, color=COLOR_RECHAZO)

    pos = min(max(est, lo), hi)
    ax.axvline(pos, color=COLOR_ESTAD, linewidth=2)
    ax.annotate(f"{res.estadistico_nombre} = {est:.4f}", (pos, ax.get_ylim()[1] * 0.92),
                xytext=(6 if pos < (lo + hi) / 2 else -6, 0), textcoords="offset points",
                ha="left" if pos < (lo + hi) / 2 else "right", fontsize=9, color=COLOR_ESTAD, fontweight="bold")
    estado = "se rechaza H0" if res.rechaza else "no se rechaza H0"
    ax.set_title(f"Distribución bajo H0: {res.dist_etiqueta}   |   p = {fmt_p(res.valor_p)}  →  {estado}",
                 fontsize=10)
    ax.set_ylabel("Densidad")
    ax.set_ylim(bottom=0)


def _panel_cajas(ax, grupos: dict) -> None:
    nombres = list(grupos.keys())
    datos = [np.asarray(v, dtype=float) for v in grupos.values()]
    ax.boxplot(datos, widths=0.5, showmeans=True,
               meanprops=dict(marker="D", markerfacecolor=COLOR_ESP, markeredgecolor=COLOR_ESP, markersize=5))
    ax.set_xticks(range(1, len(nombres) + 1))
    ax.set_xticklabels(nombres, rotation=0 if len(nombres) <= 6 else 30)
    rng = np.random.default_rng(0)
    for i, d in enumerate(datos, start=1):
        if d.size <= 300:
            ax.scatter(i + rng.uniform(-0.12, 0.12, d.size), d, s=12, alpha=0.5, color=COLOR_CURVA, zorder=3)
    ax.set_title("Comparación de grupos (rombo verde = media)", fontsize=10)
    ax.set_ylabel("Valores")


def _panel_barras(ax, etiquetas, obs, esp) -> None:
    x = np.arange(len(etiquetas))
    w = 0.4
    ax.bar(x - w / 2, obs, w, label="Observada", color=COLOR_OBS)
    ax.bar(x + w / 2, esp, w, label="Esperada", color=COLOR_ESP)
    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, rotation=0 if len(etiquetas) <= 6 else 40,
                       ha="center" if len(etiquetas) <= 6 else "right", fontsize=8)
    ax.set_title("Frecuencias observadas vs. esperadas", fontsize=10)
    ax.set_ylabel("Frecuencia")
    ax.legend(fontsize=8)


def _panel_qq(ax, x: np.ndarray) -> None:
    sp_stats.probplot(x, dist="norm", plot=ax)
    ax.get_lines()[0].set_markerfacecolor(COLOR_CURVA)
    ax.get_lines()[0].set_markeredgecolor(COLOR_CURVA)
    ax.get_lines()[1].set_color(COLOR_RECHAZO)
    ax.set_title("Gráfico Q-Q normal", fontsize=10)
    ax.set_xlabel("Cuantiles teóricos")
    ax.set_ylabel("Valores ordenados")


def _panel_hist(ax, x: np.ndarray) -> None:
    ax.hist(x, bins="auto", density=True, color=COLOR_CURVA, alpha=0.5, edgecolor="white")
    xs = np.linspace(x.min() - x.std(), x.max() + x.std(), 300)
    ax.plot(xs, sp_stats.norm.pdf(xs, x.mean(), x.std(ddof=1)), color=COLOR_RECHAZO, linewidth=2,
            label="Normal ajustada")
    ax.set_title("Histograma", fontsize=10)
    ax.set_ylabel("Densidad")
    ax.legend(fontsize=8)


def _panel_discreta(ax, res: ResultadoPrueba) -> None:
    valores, probs = res.discreta
    lo, hi = res.valor_critico if isinstance(res.valor_critico, tuple) else (-np.inf, np.inf)
    colores = [COLOR_RECHAZO if (v <= lo or v >= hi) else COLOR_CURVA for v in valores]
    ax.bar(valores, probs, color=colores, alpha=0.8)
    ax.axvline(res.estadistico, color=COLOR_ESTAD, linewidth=2)
    ax.annotate(f"R = {res.estadistico:g}", (res.estadistico, max(probs) * 0.95), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=COLOR_ESTAD, fontweight="bold")
    estado = "se rechaza H0" if res.rechaza else "no se rechaza H0"
    ax.set_title(f"Distribución exacta de R bajo H0   |   p = {fmt_p(res.valor_p)}  →  {estado}", fontsize=10)
    ax.set_xlabel("Número de rachas R")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Probabilidad")


def lista_paneles(res: ResultadoPrueba) -> list:
    """
    Paneles gráficos que corresponden al resultado: lista de
    (título de figura en formato APA, nota de la figura, función que dibuja en un eje).
    Se usa tanto para la pantalla (todos apilados) como para el PDF (una figura por panel).
    """
    paneles = []
    if res.dist is not None:
        nota = (f"La región sombreada en rojo es la región de rechazo (α = {res.alfa:g}); la línea naranja marca el "
                f"valor del estadístico observado ({res.estadistico_nombre} = {res.estadistico:.2f}). "
                f"Distribución de referencia: {res.dist_etiqueta}.")
        paneles.append(("Distribución del Estadístico de Prueba bajo la Hipótesis Nula", nota,
                        lambda ax: _panel_dist(ax, res)))
    if res.discreta is not None:
        paneles.append(("Distribución Exacta del Número de Rachas bajo la Hipótesis Nula",
                        f"Las barras rojas forman la región de rechazo ({res.regla}; α = {res.alfa:g}); la línea naranja "
                        f"marca el número de rachas observado (R = {res.estadistico:g}).",
                        lambda ax: _panel_discreta(ax, res)))
    if res.barras is not None:
        paneles.append(("Frecuencias Observadas y Esperadas",
                        "Las frecuencias esperadas se calcularon bajo la hipótesis nula.",
                        lambda ax: _panel_barras(ax, *res.barras)))
    if res.grupos:
        paneles.append(("Diagramas de Caja de los Grupos Comparados",
                        "El rombo verde indica la media de cada grupo y los puntos azules son las observaciones individuales.",
                        lambda ax: _panel_cajas(ax, res.grupos)))
    if res.qq is not None:
        paneles.append(("Gráfico Q-Q Normal",
                        "Si los puntos siguen la línea roja, los datos son compatibles con una distribución normal.",
                        lambda ax: _panel_qq(ax, res.qq)))
        paneles.append(("Histograma con Curva Normal Ajustada",
                        "La curva roja es la densidad normal con la media y la desviación estándar de la muestra.",
                        lambda ax: _panel_hist(ax, res.qq)))
    return paneles


def dibujar_prueba(fig, res: ResultadoPrueba) -> None:
    """Dibuja en `fig` los paneles que correspondan a `res` (distribución, cajas, barras, Q-Q)."""
    fig.clear()
    paneles = lista_paneles(res)
    if not paneles:
        ax = fig.add_subplot(111)
        ax.axis("off")
        return
    for i, (_, _, fn) in enumerate(paneles, start=1):
        fn(fig.add_subplot(len(paneles), 1, i))
