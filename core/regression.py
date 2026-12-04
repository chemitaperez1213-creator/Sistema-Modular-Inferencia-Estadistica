"""
regression.py
---------------
Motor de modelos de regresión (Módulo 4). Sin dependencias de GUI.

Regresión lineal simple
    Mínimos cuadrados (fórmulas cerradas con Sxx, Sxy, Syy), errores estándar,
    pruebas t de β₀ y β₁, intervalos de confianza de los coeficientes, tabla
    ANOVA (F), R², R² ajustado, r de Pearson, diagnóstico de residuos
    (Shapiro-Wilk, Breusch-Pagan, Durbin-Watson, apalancamiento y distancia
    de Cook) e intervalos de confianza / de predicción para cualquier x₀.

Regresión logística binaria (uno o varios predictores numéricos)
    Máxima verosimilitud (statsmodels), coeficientes con prueba de Wald,
    razones de momios (odds ratios) con IC, prueba de razón de verosimilitud,
    pseudo-R² (McFadden, Cox-Snell, Nagelkerke), Hosmer-Lemeshow, matriz de
    confusión con umbral ajustable, sensibilidad, especificidad, curva ROC y AUC.

Regresión logística multinomial (variable respuesta con 3 o más categorías)
    Una ecuación por categoría contra una categoría de referencia, razones
    de momios con IC, razón de verosimilitud, pseudo-R², matriz de confusión
    y métricas por categoría.

Todas devuelven un `ResultadoRegresion` con ecuación, resumen, tablas,
interpretación en español y los datos necesarios para graficar.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp

from core.hypothesis import _num, _tabla_texto, fmt_p


class RegresionError(ValueError):
    """Entradas inválidas o modelo que no se puede estimar con esos datos."""


TIPOS = ("lineal", "logistica", "multinomial")


# ======================================================================
# Resultado
# ======================================================================

@dataclass
class ResultadoRegresion:
    tipo: str                                   # 'lineal' | 'logistica' | 'multinomial'
    modelo: str                                 # nombre legible del modelo
    alfa: float
    n: int
    variable_y: str
    variables_x: List[str]
    ecuacion: str = ""
    resumen: Dict[str, object] = field(default_factory=dict)
    tablas: List[Tuple[str, List[str], List[List]]] = field(default_factory=list)
    interpretacion: List[str] = field(default_factory=list)
    advertencias: List[str] = field(default_factory=list)
    graf: Dict[str, object] = field(default_factory=dict)      # datos para las gráficas
    params: Dict[str, object] = field(default_factory=dict)    # datos para predecir
    resumen_corto: str = ""

    def a_texto(self, dec: int = 4) -> str:
        L = [
            f"MODELO: {self.modelo}",
            f"Variable respuesta (Y): {self.variable_y}",
            f"Variable(s) predictora(s): {', '.join(self.variables_x)}",
            f"Observaciones utilizadas: n = {self.n}    Nivel de confianza: {(1 - self.alfa) * 100:g} % (α = {self.alfa:g})",
            "",
            "ECUACIÓN DEL MODELO",
            self.ecuacion,
            "",
            "RESUMEN",
        ]
        for k, v in self.resumen.items():
            L.append(f"{k}: {_num(v, dec) if not isinstance(v, str) else v}")
        for titulo, enc, filas in self.tablas:
            L.append("")
            L.append(titulo)
            L.extend(_tabla_texto(enc, filas, dec))
        if self.interpretacion:
            L.append("")
            L.append("INTERPRETACIÓN")
            for s in self.interpretacion:
                L.append(f"• {s}")
        for a in self.advertencias:
            L.append(f"\n⚠️ {a}")
        return "\n".join(L)

    def resumen_historial(self) -> str:
        return self.resumen_corto


# ======================================================================
# Utilidades
# ======================================================================

def _chk_alfa(alfa: float) -> None:
    if not (0 < alfa < 1):
        raise RegresionError("El nivel de significancia α debe estar entre 0 y 1 (ej. 0.05).")


def _etq(v) -> str:
    """Etiqueta de texto de una categoría (1.0 → '1')."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    if isinstance(v, (bool, np.bool_)):
        return str(int(v))
    return str(v).strip()


def _signo(x: float, dec: int = 4) -> str:
    return f"{'+' if x >= 0 else '−'} {abs(x):.{dec}f}"


def _fuerza_r2(r2: float) -> str:
    if r2 < 0.30:
        return "débil"
    if r2 < 0.70:
        return "moderado"
    return "fuerte"


def _fuerza_auc(auc: float) -> str:
    if auc < 0.6:
        return "pobre (casi sin capacidad de discriminar)"
    if auc < 0.7:
        return "limitada"
    if auc < 0.8:
        return "aceptable"
    if auc < 0.9:
        return "excelente"
    return "sobresaliente"


def _matriz_x(X, nombres: Optional[Sequence[str]]) -> Tuple[pd.DataFrame, List[str]]:
    """Convierte los predictores a DataFrame float con nombres."""
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        if nombres is None:
            nombres = [str(c) for c in df.columns]
    else:
        try:
            arr = np.asarray(X, dtype=float)
        except (ValueError, TypeError):
            raise RegresionError("Los predictores deben ser numéricos (la regresión logística de este sistema "
                                 "usa predictores cuantitativos).") from None
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise RegresionError("Los predictores deben ser una columna o una tabla de columnas.")
        df = pd.DataFrame(arr)
    k = df.shape[1]
    if k == 0:
        raise RegresionError("Seleccione al menos una variable predictora.")
    nombres = [str(n) for n in nombres] if nombres is not None else [f"X{i + 1}" for i in range(k)]
    if len(nombres) != k:
        raise RegresionError("El número de nombres no coincide con el número de predictores.")
    if len(set(nombres)) != k:
        raise RegresionError("Los nombres de los predictores deben ser distintos.")
    try:
        df = df.apply(pd.to_numeric, errors="raise").astype(float)
    except (ValueError, TypeError):
        raise RegresionError("Los predictores deben ser numéricos (la regresión logística de este sistema "
                             "usa predictores cuantitativos).") from None
    df.columns = nombres
    df = df.reset_index(drop=True)
    return df, list(nombres)


def _preparar_clasificacion(X, y, nombres_x) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    df, nombres = _matriz_x(X, nombres_x)
    ys = pd.Series(list(y))
    if len(ys) != len(df):
        raise RegresionError(f"X tiene {len(df)} filas y Y tiene {len(ys)}: deben coincidir.")
    ok = ~(df.isna().any(axis=1) | ys.isna() | np.isinf(df.to_numpy(float)).any(axis=1))
    df, ys = df[ok].reset_index(drop=True), ys[ok].reset_index(drop=True)
    ys = ys.map(_etq)
    return df, ys, nombres


def _validar_diseno(df: pd.DataFrame, n_extra: int = 2) -> None:
    k = df.shape[1]
    if len(df) < k + n_extra:
        raise RegresionError(f"Se necesitan más observaciones: n = {len(df)} para {k} predictor(es).")
    for c in df.columns:
        if float(df[c].std(ddof=0)) == 0:
            raise RegresionError(f"El predictor «{c}» es constante: no aporta información al modelo.")
    Xc = np.column_stack([np.ones(len(df)), df.to_numpy(float)])
    if np.linalg.matrix_rank(Xc) < Xc.shape[1]:
        raise RegresionError("Los predictores son linealmente dependientes (colinealidad perfecta). "
                             "Elimine alguna variable redundante.")


# ======================================================================
# Lectura de texto pegado
# ======================================================================

_SEP = re.compile(r"[,;\s]+")


def parsear_regresion(texto: str) -> Tuple[np.ndarray, List[str], List[str], str]:
    """
    Lee datos pegados: una observación por línea, columnas separadas por comas,
    espacios o tabuladores; la ÚLTIMA columna es la respuesta Y y las anteriores los
    predictores. La primera línea puede ser un encabezado con los nombres.

    Devuelve (X como arreglo float, y como lista de textos, nombres de X, nombre de Y).
    """
    lineas = [l.strip() for l in texto.strip().splitlines() if l.strip()]
    if len(lineas) < 2:
        raise RegresionError("Escriba al menos dos líneas de datos (una observación por línea).")
    filas = [[t for t in _SEP.split(l) if t] for l in lineas]
    ncol = len(filas[0])
    if ncol < 2:
        raise RegresionError("Cada línea necesita al menos dos columnas: predictor(es) y respuesta (al final).")
    nombres_x = [f"X{i + 1}" if ncol > 2 else "X" for i in range(ncol - 1)]
    nombre_y = "Y"

    def _es_numero(t: str) -> bool:
        try:
            float(t)
            return True
        except ValueError:
            return False

    if not all(_es_numero(t) for t in filas[0][:-1]):      # encabezado
        nombres = filas[0]
        nombres_x, nombre_y = nombres[:-1], nombres[-1]
        filas = filas[1:]
    for i, f in enumerate(filas, start=1):
        if len(f) != ncol:
            raise RegresionError(f"La línea de datos {i} tiene {len(f)} columnas; se esperaban {ncol}.")
    try:
        X = np.array([[float(t) for t in f[:-1]] for f in filas], dtype=float)
    except ValueError as e:
        raise RegresionError(f"No se pudo leer un número en los predictores: {e}. Use punto decimal.") from None
    y = [f[-1] for f in filas]
    return X, y, nombres_x, nombre_y


def y_a_numerica(y: Sequence) -> np.ndarray:
    try:
        return np.array([float(v) for v in y], dtype=float)
    except (ValueError, TypeError):
        raise RegresionError("La variable respuesta de la regresión lineal debe ser numérica.") from None


# ======================================================================
# 1) Regresión lineal simple
# ======================================================================

def regresion_lineal(x: Sequence[float], y: Sequence[float], alfa: float = 0.05,
                     nombre_x: str = "X", nombre_y: str = "Y") -> ResultadoRegresion:
    """Regresión lineal simple ŷ = b₀ + b₁·x por mínimos cuadrados."""
    _chk_alfa(alfa)
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size != y.size:
        raise RegresionError(f"X tiene {x.size} datos y Y tiene {y.size}: deben ser el mismo número de pares.")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)
    if n < 3:
        raise RegresionError("Se necesitan al menos 3 pares (x, y) para ajustar una recta con pruebas de significancia.")

    xbar, ybar = float(x.mean()), float(y.mean())
    sxx = float(np.sum((x - xbar) ** 2))
    syy = float(np.sum((y - ybar) ** 2))
    if sxx == 0:
        raise RegresionError(f"«{nombre_x}» no varía (todos los valores son iguales): no se puede ajustar una recta.")
    if syy == 0:
        raise RegresionError(f"«{nombre_y}» es constante: no hay variabilidad que explicar.")
    sxy = float(np.sum((x - xbar) * (y - ybar)))

    b1 = sxy / sxx
    b0 = ybar - b1 * xbar
    yhat = b0 + b1 * x
    e = y - yhat
    gl = n - 2
    sse = float(np.sum(e ** 2))
    sst = syy
    ssr = max(sst - sse, 0.0)
    mse = sse / gl
    s = math.sqrt(mse)
    msr = ssr
    advertencias: List[str] = []

    perfecto = mse < 1e-24 * max(1.0, syy)
    if perfecto:
        advertencias.append("El ajuste es prácticamente perfecto (residuos ≈ 0): los errores estándar son cero y "
                            "las pruebas t y F no son informativas.")
        se_b1 = se_b0 = 0.0
        t1 = math.copysign(math.inf, b1) if b1 != 0 else 0.0
        t0 = math.copysign(math.inf, b0) if b0 != 0 else 0.0
        p1 = p0 = 0.0
        F, pF = math.inf, 0.0
    else:
        se_b1 = math.sqrt(mse / sxx)
        se_b0 = math.sqrt(mse * (1.0 / n + xbar ** 2 / sxx))
        t1, t0 = b1 / se_b1, b0 / se_b0
        p1 = float(2 * sp.t.sf(abs(t1), gl))
        p0 = float(2 * sp.t.sf(abs(t0), gl))
        F = msr / mse
        pF = float(sp.f.sf(F, 1, gl))
    tcrit = float(sp.t.ppf(1 - alfa / 2, gl))
    ic0 = (b0 - tcrit * se_b0, b0 + tcrit * se_b0)
    ic1 = (b1 - tcrit * se_b1, b1 + tcrit * se_b1)

    r2 = 1.0 - sse / sst
    r2aj = 1.0 - (sse / gl) / (sst / (n - 1))
    r = sxy / math.sqrt(sxx * syy)

    # --- diagnóstico de residuos ---
    h = 1.0 / n + (x - xbar) ** 2 / sxx
    with np.errstate(divide="ignore", invalid="ignore"):
        est = e / (s * np.sqrt(1 - h)) if s > 0 else np.zeros(n)
        cook = np.where(h < 1, (e ** 2 / (2 * mse)) * h / (1 - h) ** 2, np.nan) if mse > 0 else np.zeros(n)
    diag_filas: List[List] = []
    if 3 <= n <= 5000 and sse > 0:
        try:
            W, pW = sp.shapiro(e)
            diag_filas.append(["Normalidad de los residuos", "Shapiro-Wilk", float(W), float(pW),
                               "se cumple" if pW >= alfa else "no se cumple"])
        except Exception:  # noqa: BLE001
            pass
    if n >= 5 and sse > 0:
        try:
            from statsmodels.stats.diagnostic import het_breuschpagan
            lm, lm_p, _f, _fp = het_breuschpagan(e, np.column_stack([np.ones(n), x]))
            diag_filas.append(["Varianza constante (homocedasticidad)", "Breusch-Pagan", float(lm), float(lm_p),
                               "se cumple" if lm_p >= alfa else "no se cumple"])
        except Exception:  # noqa: BLE001
            pass
    dw = float(np.sum(np.diff(e) ** 2) / sse) if sse > 0 else float("nan")
    if sse > 0:
        interp_dw = ("sin autocorrelación evidente" if 1.5 <= dw <= 2.5 else
                     "posible autocorrelación positiva" if dw < 1.5 else "posible autocorrelación negativa")
        diag_filas.append(["Independencia de los residuos (en el orden de los datos)", "Durbin-Watson", dw,
                           "—", interp_dw])
    umbral_cook = 4.0 / n
    inf_idx = [int(i) + 1 for i in np.where(np.nan_to_num(cook) > umbral_cook)[0]]
    atip_idx = [int(i) + 1 for i in np.where(np.abs(est) > 2)[0]]
    if inf_idx:
        txt = ", ".join(f"#{i}" for i in inf_idx[:12]) + (" …" if len(inf_idx) > 12 else "")
        advertencias.append(f"Observaciones influyentes (distancia de Cook > 4/n = {umbral_cook:.3f}): {txt} "
                            f"(posición en los datos). Revise si cambian mucho la recta.")
    if atip_idx:
        txt = ", ".join(f"#{i}" for i in atip_idx[:12]) + (" …" if len(atip_idx) > 12 else "")
        advertencias.append(f"Posibles valores atípicos (|residuo estandarizado| > 2): {txt}.")
    if any(f[4] == "no se cumple" for f in diag_filas):
        advertencias.append("Algún supuesto de los residuos no se cumple; interprete los intervalos y valores p con "
                            "cautela o considere transformar las variables.")
    if n < 10:
        advertencias.append(f"Con solo n = {n} pares, las conclusiones son poco fiables.")

    # --- tablas ---
    tabla_coef = ("Coeficientes estimados",
                  ["Parámetro", "Estimación", "Error est.", "t", "Valor p",
                   f"IC {(1 - alfa) * 100:g} % inf.", f"IC {(1 - alfa) * 100:g} % sup."],
                  [["β₀ (intercepto)", b0, se_b0, t0, p0, ic0[0], ic0[1]],
                   [f"β₁ (pendiente de {nombre_x})", b1, se_b1, t1, p1, ic1[0], ic1[1]]])
    tabla_anova = ("Análisis de varianza (ANOVA) de la regresión",
                   ["Fuente", "Suma de cuadrados", "gl", "Cuadrado medio", "F", "Valor p"],
                   [["Regresión", ssr, 1, msr, F, pF],
                    ["Error (residual)", sse, gl, mse, "", ""],
                    ["Total", sst, n - 1, "", "", ""]])
    mostrar = min(n, 15)
    tabla_res = (f"Valores ajustados y residuos (primeras {mostrar} de {n} observaciones)",
                 ["#", nombre_x, nombre_y, "ŷ", "Residuo", "Resid. estand."],
                 [[i + 1, float(x[i]), float(y[i]), float(yhat[i]), float(e[i]), float(est[i])]
                  for i in range(mostrar)])
    tablas = [tabla_coef, tabla_anova]
    if diag_filas:
        tablas.append(("Diagnóstico de los supuestos del modelo",
                       ["Supuesto", "Prueba", "Estadístico", "Valor p", "Resultado"], diag_filas))
    tablas.append(tabla_res)

    # --- interpretación ---
    interp: List[str] = []
    sentido = "aumenta" if b1 > 0 else "disminuye"
    if b1 == 0:
        interp.append(f"La pendiente estimada es 0: {nombre_y} no cambia linealmente con {nombre_x}.")
    else:
        interp.append(f"Por cada unidad adicional de {nombre_x}, {nombre_y} {sentido} en promedio "
                      f"{abs(b1):.4f} unidades (IC {(1 - alfa) * 100:g} %: {ic1[0]:.4f} a {ic1[1]:.4f}).")
    if p1 < alfa:
        interp.append(f"La pendiente es estadísticamente significativa (p = {fmt_p(p1)} < α = {alfa:g}): hay evidencia "
                      f"de una relación lineal entre {nombre_x} y {nombre_y} (se rechaza H0: β₁ = 0).")
    else:
        interp.append(f"La pendiente NO es estadísticamente significativa (p = {fmt_p(p1)} ≥ α = {alfa:g}): no hay "
                      f"evidencia suficiente de relación lineal entre {nombre_x} y {nombre_y} (no se rechaza H0: β₁ = 0).")
    interp.append(f"R² = {r2:.4f}: el modelo explica el {r2 * 100:.2f} % de la variabilidad de {nombre_y}; el ajuste es "
                  f"{_fuerza_r2(r2)} (criterio orientativo). El coeficiente de correlación es r = {r:.4f} "
                  f"({'positiva' if r > 0 else 'negativa' if r < 0 else 'nula'}).")
    interp.append(f"El error estándar residual es s = {s:.4f}: en promedio, los valores observados de {nombre_y} se "
                  f"alejan unas {s:.4f} unidades de la recta.")
    if x.min() > 0 or x.max() < 0:
        interp.append(f"El intercepto (β₀ = {b0:.4f}) es el valor esperado de {nombre_y} cuando {nombre_x} = 0, "
                      f"fuera del rango observado [{x.min():g}, {x.max():g}]; puede no tener interpretación práctica.")
    else:
        interp.append(f"El intercepto (β₀ = {b0:.4f}) es el valor esperado de {nombre_y} cuando {nombre_x} = 0.")

    resumen = {
        "Coeficiente de correlación r": r,
        "Coeficiente de determinación R²": r2,
        "R² ajustado": r2aj,
        "Error estándar residual s": s,
        "Estadístico F (1 y %d gl)" % gl: F,
        "Valor p de F": fmt_p(pF),
        "Media de x̄ / ȳ": f"{xbar:.4f} / {ybar:.4f}",
    }
    ecuacion = (f"ŷ = {b0:.4f} {_signo(b1)}·{nombre_x}\n"
                f"Modelo poblacional: {nombre_y} = β₀ + β₁·{nombre_x} + ε,   ε ~ N(0, σ²)")
    corto = (f"ŷ = {b0:.4f} {_signo(b1)}·x; R²={r2:.4f}, r={r:.4f}, F={F:.4g}, p={fmt_p(pF)}, n={n}")
    return ResultadoRegresion(
        tipo="lineal", modelo="Regresión lineal simple", alfa=alfa, n=n, variable_y=nombre_y, variables_x=[nombre_x],
        ecuacion=ecuacion, resumen=resumen, tablas=tablas, interpretacion=interp, advertencias=advertencias,
        graf={"x": x, "y": y, "yhat": yhat, "resid": e, "estand": est, "h": h, "cook": cook,
              "nombre_x": nombre_x, "nombre_y": nombre_y},
        params={"b0": b0, "b1": b1, "xbar": xbar, "sxx": sxx, "mse": mse, "gl": gl, "n": n,
                "xmin": float(x.min()), "xmax": float(x.max()), "r2": r2, "p_pendiente": p1},
        resumen_corto=corto)


def predecir_lineal(res: ResultadoRegresion, x0: float, alfa: Optional[float] = None) -> Dict[str, object]:
    """Estimación puntual, IC de la respuesta media e IC de predicción (valor individual) en x = x₀."""
    if res.tipo != "lineal":
        raise RegresionError("Este resultado no es de regresión lineal.")
    p = res.params
    a = res.alfa if alfa is None else alfa
    _chk_alfa(a)
    x0 = float(x0)
    if not math.isfinite(x0):
        raise RegresionError("x₀ debe ser un número.")
    yhat = p["b0"] + p["b1"] * x0
    d = 1.0 / p["n"] + (x0 - p["xbar"]) ** 2 / p["sxx"]
    se_m = math.sqrt(p["mse"] * d)
    se_p = math.sqrt(p["mse"] * (1 + d))
    tc = float(sp.t.ppf(1 - a / 2, p["gl"]))
    return {"x0": x0, "yhat": yhat, "se_media": se_m, "ic_media": (yhat - tc * se_m, yhat + tc * se_m),
            "se_pred": se_p, "ic_pred": (yhat - tc * se_p, yhat + tc * se_p), "alfa": a, "tcrit": tc,
            "extrapolacion": bool(x0 < p["xmin"] or x0 > p["xmax"])}


def bandas_lineal(res: ResultadoRegresion, xs: Sequence[float], alfa: Optional[float] = None):
    """Recta y bandas de confianza (media) y de predicción para un vector de valores x."""
    p = res.params
    a = res.alfa if alfa is None else alfa
    xs = np.asarray(xs, dtype=float)
    yh = p["b0"] + p["b1"] * xs
    d = 1.0 / p["n"] + (xs - p["xbar"]) ** 2 / p["sxx"]
    tc = float(sp.t.ppf(1 - a / 2, p["gl"]))
    sm = np.sqrt(p["mse"] * d)
    spd = np.sqrt(p["mse"] * (1 + d))
    return yh, (yh - tc * sm, yh + tc * sm), (yh - tc * spd, yh + tc * spd)


def texto_prediccion_lineal(d: Dict[str, object], nombre_x: str, nombre_y: str) -> str:
    nivel = (1 - d["alfa"]) * 100
    L = [f"PREDICCIÓN para {nombre_x} = {d['x0']:g}",
         f"Estimación puntual: ŷ = {d['yhat']:.4f}",
         f"IC {nivel:g} % para la respuesta MEDIA de {nombre_y}: [{d['ic_media'][0]:.4f}, {d['ic_media'][1]:.4f}]",
         f"Intervalo de PREDICCIÓN {nivel:g} % para un valor INDIVIDUAL de {nombre_y}: "
         f"[{d['ic_pred'][0]:.4f}, {d['ic_pred'][1]:.4f}]",
         "(El intervalo de predicción es siempre más ancho: incluye la variabilidad de una observación individual.)"]
    if d["extrapolacion"]:
        L.append(f"⚠️ x₀ = {d['x0']:g} está fuera del rango de datos observado: es una extrapolación y no es fiable.")
    return "\n".join(L)


# ======================================================================
# 2) Curva ROC y clasificación
# ======================================================================

def curva_roc(y: Sequence[int], p: Sequence[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Devuelve (fpr, tpr, umbrales, AUC) para etiquetas 0/1 y probabilidades predichas."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        raise RegresionError("Se necesitan observaciones de ambas categorías para la curva ROC.")
    orden = np.argsort(-p, kind="mergesort")
    ps, ys = p[orden], y[orden]
    tps, fps = np.cumsum(ys), np.cumsum(1 - ys)
    distintos = np.where(np.diff(ps) != 0)[0]
    idx = np.r_[distintos, ys.size - 1]
    tpr = np.r_[0.0, tps[idx] / n1]
    fpr = np.r_[0.0, fps[idx] / n0]
    umbrales = np.r_[np.inf, ps[idx]]
    # AUC por la relación con U de Mann-Whitney (maneja empates)
    ranks = sp.rankdata(p)
    auc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return fpr, tpr, umbrales, auc


def _metricas_binarias(y: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    n = tp + tn + fp + fn
    nan = float("nan")
    sens = tp / (tp + fn) if tp + fn else nan
    espec = tn / (tn + fp) if tn + fp else nan
    prec = tp / (tp + fp) if tp + fp else nan
    f1 = 2 * prec * sens / (prec + sens) if (prec == prec and sens == sens and prec + sens > 0) else nan
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "exactitud": (tp + tn) / n, "sensibilidad": sens,
            "especificidad": espec, "precision": prec, "f1": f1}


def metricas_umbral(res: ResultadoRegresion, umbral: float) -> Dict[str, float]:
    """Recalcula la matriz de confusión y las métricas con otro umbral de clasificación."""
    if res.tipo != "logistica":
        raise RegresionError("El umbral solo aplica a la regresión logística binaria.")
    if not (0 < umbral < 1):
        raise RegresionError("El umbral debe estar entre 0 y 1.")
    y, p = res.graf["y"], res.graf["prob"]
    return _metricas_binarias(y, (p >= umbral).astype(int))


def _hosmer_lemeshow(y: np.ndarray, p: np.ndarray, g: int = 10) -> Optional[Tuple[float, int, float]]:
    if len(y) < 20:
        return None
    orden = np.argsort(p, kind="mergesort")
    chi2, usados = 0.0, 0
    for idx in np.array_split(orden, g):
        if idx.size == 0:
            continue
        o, e, ng = float(y[idx].sum()), float(p[idx].sum()), idx.size
        den = e * (1 - e / ng)
        if den <= 1e-12:
            continue
        chi2 += (o - e) ** 2 / den
        usados += 1
    gl = usados - 2
    if gl < 1:
        return None
    return float(chi2), gl, float(sp.chi2.sf(chi2, gl))


def _ajustar(modelo_fn, **kw):
    """Ajusta un modelo de statsmodels capturando la separación perfecta y la singularidad."""
    from numpy.linalg import LinAlgError
    try:
        from statsmodels.tools.sm_exceptions import PerfectSeparationError
    except Exception:  # noqa: BLE001
        PerfectSeparationError = ()  # type: ignore[assignment]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = modelo_fn(**kw)
        except LinAlgError:
            raise RegresionError("No se pudo estimar el modelo (matriz singular): revise colinealidad o categorías "
                                 "con muy pocos datos.") from None
        except PerfectSeparationError:
            raise RegresionError("Separación perfecta: los predictores separan exactamente las categorías, por lo que "
                                 "la máxima verosimilitud no existe (los coeficientes divergen). Use menos predictores "
                                 "o más datos.") from None
    nombres = " ".join(f"{type(x.message).__name__} {x.message}" for x in w).lower()
    if "separation" in nombres:
        raise RegresionError("Separación perfecta o casi perfecta: los predictores separan las categorías y los "
                             "coeficientes divergen. Use menos predictores o más datos.")
    conv = True
    try:
        conv = bool(r.mle_retvals.get("converged", True))
    except Exception:  # noqa: BLE001
        pass
    return r, conv


# ======================================================================
# 3) Regresión logística binaria
# ======================================================================

def regresion_logistica(X, y, nombres_x: Optional[Sequence[str]] = None, nombre_y: str = "Y",
                        exito=None, alfa: float = 0.05, umbral: float = 0.5) -> ResultadoRegresion:
    """
    Regresión logística binaria: logit(P(Y = éxito)) = β₀ + β₁X₁ + … + βₖXₖ.

    `exito` es la categoría de Y que se modela como «éxito» (por defecto 1 si Y es 0/1;
    si no, la segunda en orden alfabético).
    """
    import statsmodels.api as sm
    _chk_alfa(alfa)
    if not (0 < umbral < 1):
        raise RegresionError("El umbral de clasificación debe estar entre 0 y 1.")
    df, ys, nombres = _preparar_clasificacion(X, y, nombres_x)
    cats = sorted(ys.unique(), key=lambda s: (len(s), s)) if all(c.lstrip("-").isdigit() for c in ys.unique()) \
        else sorted(ys.unique())
    if len(cats) != 2:
        raise RegresionError(f"La variable respuesta debe tener exactamente 2 categorías y «{nombre_y}» tiene "
                             f"{len(cats)}. Para 3 o más categorías use la regresión multinomial.")
    if exito is None:
        exito_s = "1" if "1" in cats and "0" in cats else cats[1]
    else:
        exito_s = _etq(exito)
        if exito_s not in cats:
            raise RegresionError(f"La categoría «{exito_s}» no aparece en «{nombre_y}» (categorías: {', '.join(cats)}).")
    fracaso_s = cats[0] if cats[1] == exito_s else cats[1]
    yb = (ys == exito_s).astype(int).to_numpy()
    n, k = len(df), df.shape[1]
    n1, n0 = int(yb.sum()), int(n - yb.sum())
    if min(n1, n0) < 2:
        raise RegresionError("Cada categoría necesita al menos 2 observaciones.")
    _validar_diseno(df, 3)

    Xc = sm.add_constant(df, has_constant="add")
    m, conv = _ajustar(lambda: sm.Logit(yb, Xc).fit(disp=0, maxiter=300))
    advertencias: List[str] = []
    if not conv:
        advertencias.append("El algoritmo de máxima verosimilitud no convergió del todo; use los resultados con cautela.")
    b = np.asarray(m.params, dtype=float)
    se = np.asarray(m.bse, dtype=float)
    if not np.all(np.isfinite(b)) or np.any(np.abs(b) > 40):
        raise RegresionError("Los coeficientes divergen (separación casi perfecta). Use menos predictores o más datos.")
    z = b / se
    pv = 2 * sp.norm.sf(np.abs(z))
    zc = float(sp.norm.ppf(1 - alfa / 2))
    lo, hi = b - zc * se, b + zc * se
    nom_coef = ["β₀ (intercepto)"] + [f"β{i + 1} ({nm})" for i, nm in enumerate(nombres)]

    llf, ll0 = float(m.llf), float(m.llnull)
    chi2_lr = 2 * (llf - ll0)
    p_lr = float(sp.chi2.sf(chi2_lr, k))
    mcf = 1 - llf / ll0
    cs = 1 - math.exp(2 * (ll0 - llf) / n)
    nag = cs / (1 - math.exp(2 * ll0 / n))
    prob = np.asarray(m.predict(Xc), dtype=float)
    pred = (prob >= umbral).astype(int)
    met = _metricas_binarias(yb, pred)
    fpr, tpr, thr, auc = curva_roc(yb, prob)
    j = int(np.argmax(tpr - fpr))
    umbral_opt = float(thr[j]) if np.isfinite(thr[j]) else float("nan")
    hl = _hosmer_lemeshow(yb, prob)

    if min(n1, n0) / k < 10:
        advertencias.append(f"Pocos eventos por predictor ({min(n1, n0)} observaciones de la categoría menos "
                            f"frecuente para {k} predictor(es)); se recomienda al menos 10 por predictor.")
    if abs(n1 - n0) / n > 0.6:
        advertencias.append("Las categorías están muy desbalanceadas: la exactitud puede ser engañosa; revise "
                            "sensibilidad, especificidad y AUC.")
    if p_lr >= alfa:
        advertencias.append("El modelo en conjunto no es significativo frente al modelo sin predictores.")

    tabla_coef = ("Coeficientes (escala logit) y razones de momios (odds ratios)",
                  ["Parámetro", "β", "Error est.", "z (Wald)", "Valor p", "OR = e^β",
                   f"IC {(1 - alfa) * 100:g} % OR inf.", f"IC {(1 - alfa) * 100:g} % OR sup."],
                  [[nom_coef[i], float(b[i]), float(se[i]), float(z[i]), float(pv[i]), float(math.exp(b[i])),
                    float(math.exp(lo[i])), float(math.exp(hi[i]))] for i in range(k + 1)])
    tabla_conf = (f"Matriz de confusión (umbral = {umbral:g})",
                  ["Real \\ Predicho", f"{fracaso_s} (0)", f"{exito_s} (1)", "Total"],
                  [[f"{fracaso_s} (0)", met["tn"], met["fp"], met["tn"] + met["fp"]],
                   [f"{exito_s} (1)", met["fn"], met["tp"], met["fn"] + met["tp"]]])
    tabla_met = ("Métricas de clasificación",
                 ["Métrica", "Valor"],
                 [["Exactitud (accuracy)", met["exactitud"]], ["Sensibilidad (recall)", met["sensibilidad"]],
                  ["Especificidad", met["especificidad"]], ["Precisión (VPP)", met["precision"]],
                  ["Puntuación F1", met["f1"]], ["AUC (área bajo la curva ROC)", auc]])
    tablas = [tabla_coef, tabla_conf, tabla_met]

    resumen = {
        f"Categoría modelada como «éxito» (Y = 1)": exito_s,
        f"Categoría de referencia (Y = 0)": fracaso_s,
        "Casos éxito / no éxito": f"{n1} / {n0}",
        "Devianza residual (−2·log-verosimilitud)": -2 * llf,
        "Devianza del modelo nulo": -2 * ll0,
        f"Prueba de razón de verosimilitud χ² ({k} gl)": chi2_lr,
        "Valor p de la razón de verosimilitud": fmt_p(p_lr),
        "Pseudo-R² de McFadden": mcf,
        "Pseudo-R² de Cox-Snell": cs,
        "Pseudo-R² de Nagelkerke": nag,
        "AIC": float(m.aic),
        "BIC": float(m.bic),
    }
    if hl:
        resumen[f"Hosmer-Lemeshow χ² ({hl[1]} gl)"] = hl[0]
        resumen["Valor p de Hosmer-Lemeshow"] = fmt_p(hl[2])
    resumen["Umbral óptimo de Youden"] = umbral_opt

    # --- interpretación ---
    interp: List[str] = []
    for i, nm in enumerate(nombres, start=1):
        orr = math.exp(b[i])
        cambio = (orr - 1) * 100
        sig = "significativo" if pv[i] < alfa else "NO significativo"
        direc = f"aumentan en {cambio:.1f} %" if orr >= 1 else f"disminuyen en {abs(cambio):.1f} %"
        interp.append(f"{nm}: OR = {orr:.4f}. Por cada unidad adicional de {nm} (con los demás predictores fijos), los "
                      f"momios de {nombre_y} = «{exito_s}» {direc}. El efecto es {sig} (p = {fmt_p(pv[i])}).")
    if p_lr < alfa:
        interp.append(f"El modelo es globalmente significativo (razón de verosimilitud χ² = {chi2_lr:.3f}, "
                      f"p = {fmt_p(p_lr)} < α = {alfa:g}): mejora el ajuste respecto de un modelo sin predictores.")
    interp.append(f"Pseudo-R² de McFadden = {mcf:.4f} (valores de 0.2 a 0.4 suelen indicar un buen ajuste en logística).")
    interp.append(f"AUC = {auc:.4f}: capacidad de discriminación {_fuerza_auc(auc)}. Con el umbral {umbral:g}, la "
                  f"exactitud es {met['exactitud'] * 100:.1f} %, la sensibilidad {_pct(met['sensibilidad'])} y la "
                  f"especificidad {_pct(met['especificidad'])}.")
    if hl:
        interp.append(f"Hosmer-Lemeshow: p = {fmt_p(hl[2])} → " +
                      ("no hay evidencia de mal ajuste (calibración adecuada)." if hl[2] >= alfa
                       else "evidencia de falta de ajuste (el modelo está mal calibrado)."))

    if k == 1:
        ec_lin = f"logit(p) = ln[p / (1 − p)] = {b[0]:.4f} {_signo(b[1])}·{nombres[0]}"
    else:
        ec_lin = "logit(p) = ln[p / (1 − p)] = " + f"{b[0]:.4f} " + " ".join(
            f"{_signo(b[i + 1])}·{nombres[i]}" for i in range(k))
    ecuacion = (f"{ec_lin}\n"
                f"donde p = P({nombre_y} = «{exito_s}»);   p = 1 / (1 + e^(−logit))")
    corto = (f"Logística binaria: χ²(LR)={chi2_lr:.4g}, p={fmt_p(p_lr)}, McFadden={mcf:.4f}, AUC={auc:.4f}, "
             f"exactitud={met['exactitud']:.4f}, n={n}")
    return ResultadoRegresion(
        tipo="logistica", modelo="Regresión logística binaria", alfa=alfa, n=n, variable_y=nombre_y,
        variables_x=nombres, ecuacion=ecuacion, resumen=resumen, tablas=tablas, interpretacion=interp,
        advertencias=advertencias,
        graf={"y": yb, "prob": prob, "X": df.to_numpy(float), "nombres": nombres, "fpr": fpr, "tpr": tpr, "thr": thr,
              "auc": auc, "umbral": umbral, "exito": exito_s, "fracaso": fracaso_s, "met": met,
              "or": np.exp(b), "or_lo": np.exp(lo), "or_hi": np.exp(hi), "nom_coef": nom_coef, "b": b,
              "nombre_y": nombre_y, "p_coef": pv},
        params={"b": b, "cov": np.asarray(m.cov_params(), dtype=float), "nombres": nombres, "exito": exito_s,
                "fracaso": fracaso_s, "umbral": umbral, "alfa": alfa,
                "xmin": df.min().to_numpy(float), "xmax": df.max().to_numpy(float), "xmedia": df.mean().to_numpy(float)},
        resumen_corto=corto)


def _pct(v: float) -> str:
    return "n/d" if v != v else f"{v * 100:.1f} %"


def predecir_logistica(res: ResultadoRegresion, valores: Sequence[float], umbral: Optional[float] = None,
                       alfa: Optional[float] = None) -> Dict[str, object]:
    """Probabilidad de «éxito» (con IC por el método delta), momios y clase predicha."""
    if res.tipo != "logistica":
        raise RegresionError("Este resultado no es de regresión logística binaria.")
    p = res.params
    v = np.asarray(valores, dtype=float).ravel()
    if v.size != len(p["nombres"]):
        raise RegresionError(f"Se esperan {len(p['nombres'])} valor(es): {', '.join(p['nombres'])}.")
    if not np.all(np.isfinite(v)):
        raise RegresionError("Los valores de los predictores deben ser números.")
    a = p["alfa"] if alfa is None else alfa
    u = p["umbral"] if umbral is None else umbral
    x = np.r_[1.0, v]
    eta = float(x @ p["b"])
    se = math.sqrt(max(float(x @ p["cov"] @ x), 0.0))
    zc = float(sp.norm.ppf(1 - a / 2))
    f = lambda t: 1.0 / (1.0 + math.exp(-t))  # noqa: E731
    prob = f(eta)
    return {"valores": v, "logit": eta, "prob": prob, "odds": math.exp(eta) if eta < 700 else math.inf,
            "ic_prob": (f(eta - zc * se), f(eta + zc * se)), "clase": p["exito"] if prob >= u else p["fracaso"],
            "umbral": u, "alfa": a, "exito": p["exito"],
            "extrapolacion": bool(np.any(v < p["xmin"]) or np.any(v > p["xmax"]))}


def texto_prediccion_logistica(d: Dict[str, object], nombres: Sequence[str], nombre_y: str) -> str:
    nivel = (1 - d["alfa"]) * 100
    ent = ", ".join(f"{n} = {v:g}" for n, v in zip(nombres, d["valores"]))
    L = [f"PREDICCIÓN para {ent}",
         f"Probabilidad estimada de {nombre_y} = «{d['exito']}»: {d['prob']:.4f} ({d['prob'] * 100:.2f} %)",
         f"IC {nivel:g} % de la probabilidad: [{d['ic_prob'][0]:.4f}, {d['ic_prob'][1]:.4f}]",
         f"Momios (odds) = {d['odds']:.4f};  logit = {d['logit']:.4f}",
         f"Clasificación con umbral {d['umbral']:g}: «{d['clase']}»"]
    if d["extrapolacion"]:
        L.append("⚠️ Algún valor está fuera del rango observado de los datos: la predicción es una extrapolación.")
    return "\n".join(L)


# ======================================================================
# 4) Regresión logística multinomial
# ======================================================================

def regresion_multinomial(X, y, nombres_x: Optional[Sequence[str]] = None, nombre_y: str = "Y",
                          referencia=None, alfa: float = 0.05) -> ResultadoRegresion:
    """
    Regresión logística multinomial: ln[P(Y = j) / P(Y = ref)] = β₀ⱼ + β₁ⱼX₁ + … + βₖⱼXₖ
    para cada categoría j distinta de la de referencia.
    """
    import statsmodels.api as sm
    _chk_alfa(alfa)
    df, ys, nombres = _preparar_clasificacion(X, y, nombres_x)
    cats = sorted(ys.unique(), key=lambda s: (len(s), s)) if all(c.lstrip("-").isdigit() for c in ys.unique()) \
        else sorted(ys.unique())
    J = len(cats)
    if J < 3:
        raise RegresionError(f"La regresión multinomial necesita 3 o más categorías y «{nombre_y}» tiene {J}. "
                             f"Para 2 categorías use la regresión logística binaria.")
    if J > 12:
        raise RegresionError(f"«{nombre_y}» tiene {J} categorías; use una variable con 12 o menos.")
    if referencia is None:
        ref = cats[0]
    else:
        ref = _etq(referencia)
        if ref not in cats:
            raise RegresionError(f"La categoría de referencia «{ref}» no aparece en «{nombre_y}».")
    orden = [ref] + [c for c in cats if c != ref]
    codigos = ys.map({c: i for i, c in enumerate(orden)}).to_numpy(int)
    n, k = len(df), df.shape[1]
    conteos = np.bincount(codigos, minlength=J)
    if conteos.min() < 2:
        raros = [orden[i] for i in range(J) if conteos[i] < 2]
        raise RegresionError(f"Cada categoría necesita al menos 2 observaciones (revise: {', '.join(raros)}).")
    _validar_diseno(df, J + 1)

    Xc = sm.add_constant(df, has_constant="add")
    m, conv = _ajustar(lambda: sm.MNLogit(codigos, Xc).fit(method="newton", disp=0, maxiter=300))
    advertencias: List[str] = []
    if not conv:
        advertencias.append("El algoritmo de máxima verosimilitud no convergió del todo; use los resultados con cautela.")
    B = np.asarray(m.params, dtype=float)          # (k+1) × (J−1)
    SE = np.asarray(m.bse, dtype=float)
    if not np.all(np.isfinite(B)) or np.any(np.abs(B) > 40):
        raise RegresionError("Los coeficientes divergen (separación casi perfecta). Use menos predictores o más datos.")
    Z = B / SE
    PV = 2 * sp.norm.sf(np.abs(Z))
    zc = float(sp.norm.ppf(1 - alfa / 2))
    LO, HI = B - zc * SE, B + zc * SE
    nom_var = ["Intercepto"] + list(nombres)

    llf, ll0 = float(m.llf), float(m.llnull)
    gl_lr = (J - 1) * k
    chi2_lr = 2 * (llf - ll0)
    p_lr = float(sp.chi2.sf(chi2_lr, gl_lr))
    mcf = 1 - llf / ll0
    cs = 1 - math.exp(2 * (ll0 - llf) / n)
    nag = cs / (1 - math.exp(2 * ll0 / n))
    probs = np.asarray(m.predict(Xc), dtype=float)          # n × J
    pred = probs.argmax(axis=1)
    conf = np.zeros((J, J), dtype=int)
    for real, pr in zip(codigos, pred):
        conf[real, pr] += 1
    exactitud = float(np.trace(conf) / n)
    base = float(conteos.max() / n)
    prec, rec, f1 = [], [], []
    for i in range(J):
        tp = conf[i, i]
        p_ = tp / conf[:, i].sum() if conf[:, i].sum() else float("nan")
        r_ = tp / conf[i, :].sum() if conf[i, :].sum() else float("nan")
        prec.append(p_)
        rec.append(r_)
        f1.append(2 * p_ * r_ / (p_ + r_) if (p_ == p_ and r_ == r_ and p_ + r_ > 0) else float("nan"))

    tablas: List[Tuple[str, List[str], List[List]]] = []
    for j in range(1, J):
        filas = [[nom_var[i], float(B[i, j - 1]), float(SE[i, j - 1]), float(Z[i, j - 1]), float(PV[i, j - 1]),
                  float(math.exp(B[i, j - 1])), float(math.exp(LO[i, j - 1])), float(math.exp(HI[i, j - 1]))]
                 for i in range(k + 1)]
        tablas.append((f"Categoría «{orden[j]}» frente a la referencia «{ref}»",
                       ["Variable", "β", "Error est.", "z (Wald)", "Valor p", "OR = e^β",
                        f"IC {(1 - alfa) * 100:g} % OR inf.", f"IC {(1 - alfa) * 100:g} % OR sup."], filas))
    cab = ["Real \\ Predicho"] + [str(c) for c in orden] + ["Total"]
    tablas.append(("Matriz de confusión (clase predicha = la de mayor probabilidad)", cab,
                   [[str(orden[i])] + [int(v) for v in conf[i]] + [int(conf[i].sum())] for i in range(J)]))
    tablas.append(("Métricas por categoría", ["Categoría", "n", "Precisión", "Sensibilidad (recall)", "F1"],
                   [[str(orden[i]), int(conteos[i]), float(prec[i]), float(rec[i]), float(f1[i])] for i in range(J)]))

    if n / (J * (k + 1)) < 10:
        advertencias.append("Hay pocas observaciones para el número de parámetros estimados "
                            f"({(J - 1) * (k + 1)} parámetros, n = {n}); los resultados pueden ser inestables.")
    if p_lr >= alfa:
        advertencias.append("El modelo en conjunto no es significativo frente al modelo sin predictores.")

    interp: List[str] = []
    for j in range(1, J):
        for i, nm in enumerate(nombres, start=1):
            orr = math.exp(B[i, j - 1])
            cambio = (orr - 1) * 100
            direc = f"aumentan en {cambio:.1f} %" if orr >= 1 else f"disminuyen en {abs(cambio):.1f} %"
            sig = "significativo" if PV[i, j - 1] < alfa else "no significativo"
            interp.append(f"«{orden[j]}» vs «{ref}», {nm}: OR = {orr:.4f}; por cada unidad adicional de {nm}, los "
                          f"momios de «{orden[j]}» frente a «{ref}» {direc} (efecto {sig}, p = {fmt_p(PV[i, j - 1])}).")
    interp.append(f"{'El modelo es globalmente significativo' if p_lr < alfa else 'El modelo NO es globalmente significativo'} "
                  f"(razón de verosimilitud χ² = {chi2_lr:.3f}, {gl_lr} gl, p = {fmt_p(p_lr)}). "
                  f"Pseudo-R² de McFadden = {mcf:.4f}.")
    interp.append(f"Exactitud global = {exactitud * 100:.1f} %, frente a {base * 100:.1f} % que se lograría "
                  f"prediciendo siempre la categoría más frecuente.")

    ecs = []
    for j in range(1, J):
        partes = f"{B[0, j - 1]:.4f} " + " ".join(f"{_signo(B[i + 1, j - 1])}·{nombres[i]}" for i in range(k))
        ecs.append(f"ln[ P({nombre_y}=«{orden[j]}») / P({nombre_y}=«{ref}») ] = {partes}")
    ecuacion = "\n".join(ecs) + "\nP(Y = j) = e^(ηⱼ) / (1 + Σ e^(ηₗ)),  con ηⱼ el lado derecho de cada ecuación (η_ref = 0)"
    resumen = {
        "Categorías (referencia primero)": ", ".join(f"{c} (n={conteos[i]})" for i, c in enumerate(orden)),
        "Devianza residual (−2·log-verosimilitud)": -2 * llf,
        "Devianza del modelo nulo": -2 * ll0,
        f"Prueba de razón de verosimilitud χ² ({gl_lr} gl)": chi2_lr,
        "Valor p de la razón de verosimilitud": fmt_p(p_lr),
        "Pseudo-R² de McFadden": mcf,
        "Pseudo-R² de Cox-Snell": cs,
        "Pseudo-R² de Nagelkerke": nag,
        "AIC": float(m.aic),
        "BIC": float(m.bic),
        "Exactitud global": exactitud,
        "Exactitud de la clase mayoritaria (referencia)": base,
    }
    corto = (f"Multinomial ({J} categorías): χ²(LR)={chi2_lr:.4g}, p={fmt_p(p_lr)}, McFadden={mcf:.4f}, "
             f"exactitud={exactitud:.4f}, n={n}")
    return ResultadoRegresion(
        tipo="multinomial", modelo="Regresión logística multinomial", alfa=alfa, n=n, variable_y=nombre_y,
        variables_x=nombres, ecuacion=ecuacion, resumen=resumen, tablas=tablas, interpretacion=interp,
        advertencias=advertencias,
        graf={"y": codigos, "probs": probs, "pred": pred, "X": df.to_numpy(float), "nombres": nombres, "orden": orden,
              "conf": conf, "prec": np.array(prec), "rec": np.array(rec), "f1": np.array(f1), "B": B,
              "exactitud": exactitud, "base": base, "nombre_y": nombre_y},
        params={"B": B, "nombres": nombres, "orden": orden, "xmin": df.min().to_numpy(float),
                "xmax": df.max().to_numpy(float), "xmedia": df.mean().to_numpy(float)},
        resumen_corto=corto)


def probabilidades_multinomial(res: ResultadoRegresion, X) -> np.ndarray:
    """Probabilidades de cada categoría (columnas, en el orden de `params['orden']`) para filas de X."""
    p = res.params
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != len(p["nombres"]):
        raise RegresionError(f"Se esperan {len(p['nombres'])} valor(es) por fila.")
    eta = np.column_stack([np.zeros(len(X)), np.column_stack([np.ones(len(X)), X]) @ p["B"]])
    eta -= eta.max(axis=1, keepdims=True)
    ex = np.exp(eta)
    return ex / ex.sum(axis=1, keepdims=True)


def predecir_multinomial(res: ResultadoRegresion, valores: Sequence[float]) -> Dict[str, object]:
    if res.tipo != "multinomial":
        raise RegresionError("Este resultado no es de regresión multinomial.")
    p = res.params
    v = np.asarray(valores, dtype=float).ravel()
    if v.size != len(p["nombres"]):
        raise RegresionError(f"Se esperan {len(p['nombres'])} valor(es): {', '.join(p['nombres'])}.")
    if not np.all(np.isfinite(v)):
        raise RegresionError("Los valores de los predictores deben ser números.")
    pr = probabilidades_multinomial(res, v)[0]
    return {"valores": v, "orden": p["orden"], "probs": pr, "clase": p["orden"][int(pr.argmax())],
            "extrapolacion": bool(np.any(v < p["xmin"]) or np.any(v > p["xmax"]))}


def texto_prediccion_multinomial(d: Dict[str, object], nombres: Sequence[str], nombre_y: str) -> str:
    ent = ", ".join(f"{n} = {v:g}" for n, v in zip(nombres, d["valores"]))
    L = [f"PREDICCIÓN para {ent}", "Probabilidad estimada de cada categoría:"]
    for c, p in zip(d["orden"], d["probs"]):
        L.append(f"   {nombre_y} = «{c}»: {p:.4f} ({p * 100:.2f} %)")
    L.append(f"Categoría predicha (mayor probabilidad): «{d['clase']}»")
    if d["extrapolacion"]:
        L.append("⚠️ Algún valor está fuera del rango observado de los datos: la predicción es una extrapolación.")
    return "\n".join(L)
