"""
ci_plots.py
-------------
Funciones de dibujo (solo Matplotlib, sin PyQt) para el Módulo 2:

  - dibujar_intervalo(): distribución pivote (Z / t / χ² / F) con las
    zonas críticas sombreadas, y debajo el intervalo de confianza con su
    estimación puntual.
  - dibujar_curva_tamano(): tamaño de muestra requerido en función del
    error máximo, para varios niveles de confianza.

Al no depender de Qt, se pueden probar por separado con cualquier Figure.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import numpy as np
from scipy import stats as sp_stats

COLOR_CURVA = "#4C72B0"
COLOR_CRITICO = "#C44E52"
COLOR_IC = "#55A868"


def _distribucion_pivote(res):
    """Devuelve (distribución congelada de SciPy, etiqueta) según el método del resultado."""
    metodo = res.metodo
    gl = res.grados_libertad
    if metodo.startswith("Z") or metodo.startswith("Wald") or metodo.startswith("Wilson"):
        return sp_stats.norm(), "Z"
    if metodo.startswith("t "):
        return sp_stats.t(df=gl), f"t({gl:.2f})" if isinstance(gl, float) and gl != int(gl) else f"t({int(gl)})"
    if metodo.startswith("Chi"):
        return sp_stats.chi2(df=gl), f"χ²({gl})"
    if metodo.startswith("F"):
        return sp_stats.f(dfn=gl[0], dfd=gl[1]), f"F({gl[0]}, {gl[1]})"
    return None, ""


def _rango_x(dist) -> tuple:
    return float(dist.ppf(0.0005)), float(dist.ppf(0.9995))


def dibujar_intervalo(fig, res) -> None:
    """Dibuja la distribución pivote con zonas críticas y el IC resultante."""
    fig.clear()
    dist, etiqueta = _distribucion_pivote(res)
    ax_top = fig.add_subplot(211)
    ax_bot = fig.add_subplot(212)

    # ---- Arriba: distribución pivote ------------------------------------
    if dist is not None:
        x0, x1 = _rango_x(dist)
        xs = np.linspace(x0, x1, 500)
        ys = dist.pdf(xs)
        ax_top.plot(xs, ys, color=COLOR_CURVA, linewidth=2)
        ax_top.fill_between(xs, ys, color=COLOR_CURVA, alpha=0.12)

        crit = res.valor_critico
        simetrica = res.metodo.startswith(("Z", "t ", "Wald", "Wilson"))
        regiones = []   # lista de (desde, hasta)
        if isinstance(crit, tuple):
            regiones = [(x0, crit[0]), (crit[1], x1)]
            marcas = list(crit)
        elif simetrica:
            if res.tipo == "bilateral":
                regiones = [(x0, -crit), (crit, x1)]
                marcas = [-crit, crit]
            else:
                regiones = [(crit, x1)]
                marcas = [crit]
        else:
            if res.tipo == "cota inferior":
                regiones = [(crit, x1)]
            else:
                regiones = [(x0, crit)]
            marcas = [crit]

        for a, b in regiones:
            m = (xs >= a) & (xs <= b)
            ax_top.fill_between(xs[m], dist.pdf(xs[m]), color=COLOR_CRITICO, alpha=0.45)
        for c in marcas:
            ax_top.axvline(c, color=COLOR_CRITICO, linestyle="--", linewidth=1.2)
            ax_top.annotate(f"{c:.3f}", (c, 0), textcoords="offset points", xytext=(0, 4),
                            ha="center", fontsize=8, color=COLOR_CRITICO)
        alfa = (1 - res.confianza) * 100
        ax_top.set_title(f"Distribución pivote {etiqueta}  —  zonas críticas (α = {alfa:.2f} % en total)")
        ax_top.set_yticks([])
    else:
        ax_top.axis("off")

    # ---- Abajo: el intervalo --------------------------------------------
    est, lo, hi = res.estimacion_puntual, res.inferior, res.superior
    finitos = [v for v in (est, lo, hi) if math.isfinite(v)]
    ancho_ref = (max(finitos) - min(finitos)) if len(finitos) > 1 else (abs(est) or 1.0)
    ancho_ref = ancho_ref or 1.0
    izq = lo if math.isfinite(lo) else est - 0.6 * ancho_ref
    der = hi if math.isfinite(hi) else est + 0.6 * ancho_ref
    pad = 0.25 * (der - izq or 1.0)

    ax_bot.hlines(0, izq, der, color=COLOR_IC, linewidth=6)
    if math.isfinite(lo):
        ax_bot.plot([lo], [0], marker="|", markersize=22, color=COLOR_IC)
        ax_bot.annotate(f"{lo:.4f}", (lo, 0), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9)
    else:
        ax_bot.annotate("", xy=(izq - pad * 0.6, 0), xytext=(izq, 0),
                        arrowprops=dict(arrowstyle="->", color=COLOR_IC, linewidth=3))
        ax_bot.annotate("-∞", (izq - pad * 0.6, 0), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9)
    if math.isfinite(hi):
        ax_bot.plot([hi], [0], marker="|", markersize=22, color=COLOR_IC)
        ax_bot.annotate(f"{hi:.4f}", (hi, 0), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9)
    else:
        ax_bot.annotate("", xy=(der + pad * 0.6, 0), xytext=(der, 0),
                        arrowprops=dict(arrowstyle="->", color=COLOR_IC, linewidth=3))
        ax_bot.annotate("+∞", (der + pad * 0.6, 0), textcoords="offset points", xytext=(0, 14), ha="center", fontsize=9)

    ax_bot.plot([est], [0], marker="o", markersize=9, color="#222222", zorder=5)
    ax_bot.annotate(f"estimación\n{est:.4f}", (est, 0), textcoords="offset points",
                    xytext=(0, -30), ha="center", fontsize=9)
    ax_bot.set_xlim(izq - pad, der + pad)
    ax_bot.set_ylim(-1, 1)
    ax_bot.set_yticks([])
    ax_bot.set_title(f"IC al {res.confianza * 100:.1f} % ({res.tipo}) para {res.parametro}")


def dibujar_curva_tamano(fig, funcion_n: Callable[[float, float], int], error_actual: float,
                          confianza_actual: float, n_actual: int, etiqueta_error: str = "E") -> None:
    """
    Dibuja n vs. error máximo para 90/95/99 % (y el nivel actual si es otro).
    `funcion_n(confianza, error)` debe devolver el n requerido.
    """
    fig.clear()
    ax = fig.add_subplot(111)
    errores = np.linspace(error_actual * 0.4, error_actual * 2.5, 80)

    niveles = sorted({0.90, 0.95, 0.99, round(confianza_actual, 4)})
    for nivel in niveles:
        ns = [funcion_n(nivel, e) for e in errores]
        destacado = abs(nivel - confianza_actual) < 1e-9
        ax.plot(errores, ns, linewidth=2.6 if destacado else 1.3,
                label=f"{nivel * 100:g} % de confianza", alpha=1 if destacado else 0.75)

    ax.plot([error_actual], [n_actual], "o", color=COLOR_CRITICO, markersize=9, zorder=5)
    ax.annotate(f"n = {n_actual}", (error_actual, n_actual), textcoords="offset points",
                xytext=(10, 10), color=COLOR_CRITICO, fontsize=10, fontweight="bold")
    ax.set_xlabel(f"Error máximo admitido ({etiqueta_error})")
    ax.set_ylabel("Tamaño de muestra requerido (por grupo)")
    ax.set_title("Más precisión (error menor) o más confianza exigen una muestra mayor")
    ax.legend()
