"""
reg_plots.py
--------------
Gráficas del Módulo 4 (solo Matplotlib, sin PyQt):

  Regresión lineal      dispersión con recta, banda de confianza y de predicción,
                        residuos vs. ajustados, Q-Q e histograma de residuos.
  Logística binaria     curva logística (o distribución de probabilidades), curva ROC,
                        matriz de confusión y razones de momios con su IC.
  Multinomial           probabilidades estimadas por categoría, matriz de confusión
                        y métricas por categoría.

`paneles(res, pred)` devuelve la lista de paneles individuales (la usa también el
reporte en PDF) y `dibujar_regresion(fig, res, pred)` los acomoda en una sola figura.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import NullFormatter, ScalarFormatter
from scipy import stats as sp_stats

from core import regression as rg

C_AZUL = "#4C72B0"
C_ROJO = "#C44E52"
C_VERDE = "#55A868"
C_NARANJA = "#DD8452"
C_MORADO = "#8172B3"
C_CAFE = "#937860"
PALETA = [C_AZUL, C_NARANJA, C_VERDE, C_ROJO, C_MORADO, C_CAFE, "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD"]

Panel = Tuple[str, str, Callable]      # (título, nota para el reporte, función que dibuja en un eje)


# ======================================================================
# Lineal
# ======================================================================

def _panel_dispersion(res, pred=None) -> Callable:
    def f(ax):
        g, p = res.graf, res.params
        x, y = g["x"], g["y"]
        marg = 0.08 * (x.max() - x.min())
        xs = np.linspace(x.min() - marg, x.max() + marg, 200)
        yh, (cl, cu), (pl, pu) = rg.bandas_lineal(res, xs)
        nivel = (1 - res.alfa) * 100
        ax.fill_between(xs, pl, pu, color=C_NARANJA, alpha=0.12, label=f"Predicción {nivel:g} %")
        ax.fill_between(xs, cl, cu, color=C_AZUL, alpha=0.25, label=f"Confianza {nivel:g} % (media)")
        ax.plot(xs, yh, color=C_ROJO, linewidth=2, label=f"ŷ = {p['b0']:.3g} {'+' if p['b1'] >= 0 else '−'} {abs(p['b1']):.3g}x")
        ax.scatter(x, y, s=28, color=C_AZUL, edgecolor="white", linewidth=0.5, zorder=3, label="Datos")
        if pred is not None:
            x0 = pred["x0"]
            ax.errorbar([x0], [pred["yhat"]], yerr=[[pred["yhat"] - pred["ic_pred"][0]],
                                                    [pred["ic_pred"][1] - pred["yhat"]]],
                        fmt="D", color=C_VERDE, ecolor=C_VERDE, capsize=5, markersize=7, zorder=4,
                        label=f"Predicción en x₀ = {x0:g}")
        ax.set_xlabel(g["nombre_x"])
        ax.set_ylabel(g["nombre_y"])
        ax.set_title(f"Regresión lineal (R² = {p['r2']:.3f})")
        ax.legend(fontsize=8, loc="best")
    return f


def _panel_resid_ajust(res) -> Callable:
    def f(ax):
        g = res.graf
        infl = np.nan_to_num(g["cook"]) > 4.0 / res.n
        ax.scatter(g["yhat"][~infl], g["resid"][~infl], s=26, color=C_AZUL, edgecolor="white", linewidth=0.5)
        if infl.any():
            ax.scatter(g["yhat"][infl], g["resid"][infl], s=40, color=C_ROJO, edgecolor="white", linewidth=0.5,
                       label="Influyentes (Cook > 4/n)")
            ax.legend(fontsize=8)
        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Valores ajustados ŷ")
        ax.set_ylabel("Residuos")
        ax.set_title("Residuos vs. ajustados")
    return f


def _panel_qq(res) -> Callable:
    def f(ax):
        e = res.graf["resid"]
        (osm, osr), (pend, inter, r) = sp_stats.probplot(e, dist="norm")
        ax.scatter(osm, osr, s=26, color=C_AZUL, edgecolor="white", linewidth=0.5)
        ax.plot(osm, pend * osm + inter, color=C_ROJO, linewidth=1.8)
        ax.set_xlabel("Cuantiles teóricos (normal)")
        ax.set_ylabel("Cuantiles de los residuos")
        ax.set_title("Gráfico Q-Q de los residuos")
    return f


def _panel_hist_resid(res) -> Callable:
    def f(ax):
        e = res.graf["resid"]
        bins = max(5, min(20, int(np.ceil(np.sqrt(e.size)))))
        ax.hist(e, bins=bins, density=True, color=C_AZUL, alpha=0.65, edgecolor="white")
        sd = float(e.std(ddof=1))
        if sd > 0:
            xs = np.linspace(e.min() - sd, e.max() + sd, 200)
            ax.plot(xs, sp_stats.norm.pdf(xs, e.mean(), sd), color=C_ROJO, linewidth=2, label="Normal ajustada")
            ax.legend(fontsize=8)
        ax.set_xlabel("Residuos")
        ax.set_ylabel("Densidad")
        ax.set_title("Histograma de los residuos")
    return f


# ======================================================================
# Logística binaria
# ======================================================================

def _panel_logistica_curva(res) -> Callable:
    def f(ax):
        g = res.graf
        y, X, prob = g["y"], g["X"], g["prob"]
        if X.shape[1] == 1:
            x = X[:, 0]
            b = g["b"]
            marg = 0.1 * (x.max() - x.min())
            xs = np.linspace(x.min() - marg, x.max() + marg, 300)
            ys = 1 / (1 + np.exp(-(b[0] + b[1] * xs)))
            rng = np.random.default_rng(0)
            ax.scatter(x, y + rng.uniform(-0.03, 0.03, y.size), s=22, color=C_AZUL, alpha=0.55,
                       edgecolor="white", linewidth=0.4, label="Datos (con leve dispersión vertical)")
            ax.plot(xs, ys, color=C_ROJO, linewidth=2.2, label="P(éxito) estimada")
            ax.axhline(g["umbral"], color="gray", linestyle="--", linewidth=1, label=f"Umbral = {g['umbral']:g}")
            ax.set_xlabel(g["nombres"][0])
            ax.set_ylabel(f"P({g['nombre_y']} = {g['exito']})")
            ax.set_title("Curva logística ajustada")
        else:
            bins = np.linspace(0, 1, 21)
            ax.hist(prob[y == 0], bins=bins, color=C_AZUL, alpha=0.6, label=f"Real = {g['fracaso']}", edgecolor="white")
            ax.hist(prob[y == 1], bins=bins, color=C_NARANJA, alpha=0.6, label=f"Real = {g['exito']}", edgecolor="white")
            ax.axvline(g["umbral"], color="gray", linestyle="--", linewidth=1.2, label=f"Umbral = {g['umbral']:g}")
            ax.set_xlabel(f"Probabilidad estimada de {g['exito']}")
            ax.set_ylabel("Frecuencia")
            ax.set_title("Probabilidades estimadas según la categoría real")
        ax.legend(fontsize=8)
    return f


def _panel_roc(res) -> Callable:
    def f(ax):
        g = res.graf
        fpr, tpr, thr = g["fpr"], g["tpr"], g["thr"]
        ax.fill_between(fpr, tpr, color=C_AZUL, alpha=0.12)
        ax.plot(fpr, tpr, color=C_AZUL, linewidth=2, label=f"Modelo (AUC = {g['auc']:.3f})")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Azar (AUC = 0.5)")
        m = g["met"]
        ax.scatter([1 - m["especificidad"]], [m["sensibilidad"]], s=60, color=C_ROJO, zorder=4,
                   label=f"Umbral {g['umbral']:g}")
        ax.set_xlabel("1 − Especificidad (falsos positivos)")
        ax.set_ylabel("Sensibilidad (verdaderos positivos)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_title("Curva ROC")
        ax.legend(fontsize=8, loc="lower right")
    return f


def _dibujar_matriz(ax, conf: np.ndarray, etiquetas: List[str], titulo: str, xlabel: str = "Clase predicha") -> None:
    conf = np.asarray(conf)
    tot = conf.sum(axis=1, keepdims=True)
    frac = np.divide(conf, tot, out=np.zeros(conf.shape, dtype=float), where=tot > 0)
    ax.imshow(frac, cmap="Blues", vmin=0, vmax=1)
    for i in range(conf.shape[0]):
        for j in range(conf.shape[1]):
            ax.text(j, i, f"{conf[i, j]}\n({frac[i, j] * 100:.0f} %)", ha="center", va="center", fontsize=9,
                    color="white" if frac[i, j] > 0.55 else "#222222")
    ax.set_xticks(range(len(etiquetas)))
    ax.set_yticks(range(len(etiquetas)))
    ax.set_xticklabels(etiquetas)
    ax.set_yticklabels(etiquetas)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Clase real")
    ax.set_title(titulo)
    ax.grid(False)


def _panel_confusion_bin(res) -> Callable:
    def f(ax):
        g = res.graf
        m = g["met"]
        conf = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        _dibujar_matriz(ax, conf, [str(g["fracaso"]), str(g["exito"])],
                        f"Matriz de confusión (umbral {g['umbral']:g})",
                        f"Clase predicha — exactitud {m['exactitud'] * 100:.1f} %")
    return f


def _panel_or(res) -> Callable:
    def f(ax):
        g = res.graf
        k = len(g["nombres"])
        ys = np.arange(k)[::-1]
        orr, lo, hi = g["or"][1:], g["or_lo"][1:], g["or_hi"][1:]
        sig = g["p_coef"][1:] < res.alfa
        for i in range(k):
            col = C_ROJO if sig[i] else C_AZUL
            ax.plot([lo[i], hi[i]], [ys[i], ys[i]], color=col, linewidth=2)
            ax.scatter([orr[i]], [ys[i]], color=col, s=50, zorder=3)
        ax.axvline(1, color="gray", linestyle="--", linewidth=1)
        ax.set_yticks(ys)
        ax.set_yticklabels(g["nombres"])
        ax.set_xscale("log")
        lo_v, hi_v = float(np.min(lo)), float(np.max(hi))
        marco = 10 ** (0.08 * max(np.log10(hi_v) - np.log10(lo_v), 0.3))
        ax.set_xlim(min(lo_v / marco, 0.8), max(hi_v * marco, 1.25))
        xa, xb = ax.get_xlim()
        for mults in ((1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 7), (1, 2, 5)):
            buenos = [m * 10.0 ** e for e in range(-4, 5) for m in mults] + [0.8, 0.9]
            marcas = sorted({round(t, 6) for t in buenos if xa <= t <= xb})
            if len(marcas) <= 8:
                break
        ax.set_xticks(marcas)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(-0.6, k - 0.4)
        ax.set_xlabel(f"Razón de momios (OR), IC {(1 - res.alfa) * 100:g} % [log]")
        ax.set_title("Razones de momios (rojo = signif.)")
    return f


# ======================================================================
# Multinomial
# ======================================================================

def _panel_multi_probs(res) -> Callable:
    def f(ax):
        g, p = res.graf, res.params
        X = g["X"]
        x = X[:, 0]
        marg = 0.05 * (x.max() - x.min())
        xs = np.linspace(x.min() - marg, x.max() + marg, 250)
        base = np.tile(p["xmedia"], (xs.size, 1))
        base[:, 0] = xs
        pr = rg.probabilidades_multinomial(res, base)
        for j, c in enumerate(g["orden"]):
            ax.plot(xs, pr[:, j], color=PALETA[j % len(PALETA)], linewidth=2.2, label=f"{g['nombre_y']} = {c}")
        # marcas en el eje (rug) por categoría real
        for j in range(len(g["orden"])):
            xx = x[g["y"] == j]
            ax.scatter(xx, np.full(xx.size, -0.03), marker="|", s=60, color=PALETA[j % len(PALETA)], alpha=0.6,
                       clip_on=False)
        ax.set_ylim(-0.06, 1.03)
        ax.set_xlabel(g["nombres"][0])
        ax.set_ylabel("Probabilidad estimada")
        extra = "" if X.shape[1] == 1 else " (demás predictores en su media)"
        ax.set_title(f"Probabilidades estimadas por categoría{extra}")
        ax.legend(fontsize=8)
    return f


def _panel_confusion_multi(res) -> Callable:
    def f(ax):
        g = res.graf
        _dibujar_matriz(ax, g["conf"], [str(c) for c in g["orden"]], "Matriz de confusión",
                        f"Clase predicha — exactitud {g['exactitud'] * 100:.1f} %")
    return f


def _panel_metricas_multi(res) -> Callable:
    def f(ax):
        g = res.graf
        J = len(g["orden"])
        pos = np.arange(J)
        w = 0.26
        for i, (clave, nombre, col) in enumerate((("prec", "Precisión", C_AZUL), ("rec", "Sensibilidad", C_NARANJA),
                                                  ("f1", "F1", C_VERDE))):
            ax.bar(pos + (i - 1) * w, np.nan_to_num(g[clave]), w, label=nombre, color=col, alpha=0.85)
        ax.set_xticks(pos)
        ax.set_xticklabels([str(c) for c in g["orden"]])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Valor")
        ax.set_xlabel(g["nombre_y"])
        ax.set_title("Métricas por categoría")
        ax.legend(fontsize=8)
    return f


# ======================================================================
# Ensamble
# ======================================================================

def paneles(res: rg.ResultadoRegresion, pred: Optional[dict] = None) -> List[Panel]:
    """Lista de (título, nota, función(ax)) con los paneles gráficos del modelo."""
    if res.tipo == "lineal":
        return [
            ("Diagrama de dispersión con la recta de regresión",
             "La banda azul es el intervalo de confianza de la respuesta media y la naranja el intervalo de "
             "predicción de una observación individual.", _panel_dispersion(res, pred)),
            ("Residuos frente a los valores ajustados",
             "Una nube sin patrón alrededor de cero respalda la linealidad y la varianza constante.",
             _panel_resid_ajust(res)),
            ("Gráfico Q-Q de los residuos",
             "Los puntos cercanos a la recta respaldan la normalidad de los residuos.", _panel_qq(res)),
            ("Histograma de los residuos", "Se compara con la curva normal ajustada.", _panel_hist_resid(res)),
        ]
    if res.tipo == "logistica":
        return [
            ("Curva logística ajustada" if len(res.variables_x) == 1 else "Probabilidades estimadas por categoría real",
             "Muestra cómo cambia la probabilidad de «éxito» según el predictor.", _panel_logistica_curva(res)),
            ("Curva ROC", "Cuanto más se acerca a la esquina superior izquierda, mejor discrimina el modelo.",
             _panel_roc(res)),
            ("Matriz de confusión", "Frecuencias reales frente a las predichas con el umbral elegido.",
             _panel_confusion_bin(res)),
            ("Razones de momios", "Los intervalos que no cruzan 1 corresponden a efectos significativos.",
             _panel_or(res)),
        ]
    if res.tipo == "multinomial":
        return [
            ("Probabilidades estimadas por categoría", "Se grafican frente al primer predictor.",
             _panel_multi_probs(res)),
            ("Matriz de confusión", "Cada celda muestra la frecuencia y el porcentaje de la fila.",
             _panel_confusion_multi(res)),
            ("Métricas por categoría", "Precisión, sensibilidad y F1 de cada categoría.", _panel_metricas_multi(res)),
        ]
    return []


def dibujar_regresion(fig: Figure, res: rg.ResultadoRegresion, pred: Optional[dict] = None) -> None:
    """Dibuja todos los paneles del modelo en `fig` (la limpia antes)."""
    fig.clear()
    pans = paneles(res, pred)
    n = len(pans)
    if n == 0:
        return
    nrows = (n + 1) // 2
    # Letra más pequeña que la de las gráficas individuales: aquí caben 3-4 paneles en una sola figura
    with rc_context({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7}):
        gs = fig.add_gridspec(nrows, 2)
        for i, (_t, _n, fn) in enumerate(pans):
            if n % 2 == 1 and i == 0:
                ax = fig.add_subplot(gs[0, :])
            else:
                k = i + (1 if n % 2 == 1 else 0)
                ax = fig.add_subplot(gs[k // 2, k % 2])
            fn(ax)
