"""
hypothesis.py
---------------
Motor de pruebas de hipótesis (Módulo 3). Sin dependencias de GUI.

Pruebas paramétricas
    Una población : media (Z / t), proporción (Z + binomial exacta), varianza (χ²)
    Dos poblaciones: diferencia de medias (Z, t agrupada, t de Welch),
                     muestras pareadas (t), diferencia de proporciones (Z),
                     razón de varianzas (F)
    Más de dos     : ANOVA de un factor (con Tukey HSD),
                     homogeneidad de varianzas (Levene y Bartlett)

Pruebas categóricas
    Independencia (χ² sobre tabla de contingencia, V de Cramér, Fisher en 2×2)
    Bondad de ajuste (χ² con frecuencias esperadas) y ajuste a una
    distribución continua (normal / exponencial / uniforme)
    Normalidad (Shapiro-Wilk, D'Agostino-Pearson, Kolmogorov-Smirnov)

Pruebas no paramétricas
    Mann-Whitney U, Wilcoxon (pareada o de una muestra), signos,
    Kruskal-Wallis, Friedman y rachas de Wald-Wolfowitz (aleatoriedad)

Todas devuelven un `ResultadoPrueba` con hipótesis, estadístico, valor p,
valor(es) crítico(s), decisión y conclusión.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp


class PruebaError(ValueError):
    """Entradas inválidas para una prueba de hipótesis."""


ALTERNATIVAS = ("bilateral", "cola izquierda", "cola derecha")
_ALT_SCIPY = {"bilateral": "two-sided", "cola izquierda": "less", "cola derecha": "greater"}
_SIM_H1 = {"bilateral": "≠", "cola izquierda": "<", "cola derecha": ">"}
_SIM_H0 = {"bilateral": "=", "cola izquierda": "≥", "cola derecha": "≤"}


# ======================================================================
# Resultado
# ======================================================================

def fmt_p(p: float) -> str:
    """Formatea un valor p (notación científica si es muy pequeño)."""
    if p != p:  # NaN
        return "nan"
    return f"{p:.3e}" if p < 1e-4 else f"{p:.6f}"


def _num(x, dec: int = 4) -> str:
    if isinstance(x, (bool, np.bool_)):
        return "sí" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        if x == math.inf:
            return "+∞"
        if x == -math.inf:
            return "-∞"
        if x != 0 and abs(x) < 10 ** -dec:
            return f"{x:.3e}"
        return f"{x:.{dec}f}"
    return str(x)


@dataclass
class ResultadoPrueba:
    prueba: str
    h0: str
    h1: str
    estadistico_nombre: str
    estadistico: float
    valor_p: float
    alfa: float
    alternativa: str = "bilateral"
    grados_libertad: object = None            # número o tupla (gl1, gl2)
    valor_critico: object = None              # número (una cola) o tupla (dos colas)
    dist: object = None                       # distribución congelada de SciPy (para graficar)
    dist_etiqueta: str = ""
    simetrica: bool = True                    # ¿la distribución es simétrica? (Z, t)
    detalle: Dict[str, object] = field(default_factory=dict)
    tablas: List[Tuple[str, List[str], List[List]]] = field(default_factory=list)
    advertencias: List[str] = field(default_factory=list)
    grupos: Optional[Dict[str, np.ndarray]] = None      # para boxplot
    barras: Optional[Tuple[List[str], List[float], List[float]]] = None  # etiquetas, observado, esperado
    qq: Optional[np.ndarray] = None                     # muestra para gráfico Q-Q
    regla: str = ""                                      # regla de decisión en texto (pruebas discretas)
    discreta: Optional[Tuple[List[int], List[float]]] = None   # (valores, probabilidades) de una distribución discreta

    # ---- decisión ----
    @property
    def rechaza(self) -> bool:
        return bool(self.valor_p < self.alfa)

    @property
    def decision(self) -> str:
        return "Se RECHAZA H0" if self.rechaza else "NO se rechaza H0"

    @property
    def conclusion(self) -> str:
        nivel = f"{self.alfa * 100:g} %"
        if self.rechaza:
            return (f"Con un nivel de significancia de {nivel} (p = {fmt_p(self.valor_p)} < α = {self.alfa:g}) "
                    f"hay evidencia suficiente para rechazar H0 y respaldar H1: {self.h1}.")
        return (f"Con un nivel de significancia de {nivel} (p = {fmt_p(self.valor_p)} ≥ α = {self.alfa:g}) "
                f"no hay evidencia suficiente para rechazar H0: {self.h0}.")

    # ---- texto ----
    def a_texto(self, dec: int = 4) -> str:
        L = [
            f"PRUEBA: {self.prueba}",
            f"H0: {self.h0}",
            f"H1: {self.h1}",
            f"α = {self.alfa:g}    Tipo de contraste: {self.alternativa}",
            "",
            f"Estadístico {self.estadistico_nombre} = {_num(self.estadistico, 6)}",
        ]
        gl = self.grados_libertad
        if gl is not None:
            L.append("Grados de libertad: " + (f"{_num(gl[0])} y {_num(gl[1])}" if isinstance(gl, tuple) else _num(gl, 4)))
        vc = self.valor_critico
        if vc is not None:
            L.append("Valor(es) crítico(s): " + (", ".join(_num(c, dec) for c in vc) if isinstance(vc, tuple) else _num(vc, dec)))
        if self.regla:
            L.append(f"Región de rechazo: {self.regla}")
        L.append(f"Valor p = {fmt_p(self.valor_p)}")
        L.append("")
        L.append(f"DECISIÓN: {self.decision}")
        L.append(self.conclusion)
        if self.detalle:
            L.append("")
            for k, v in self.detalle.items():
                L.append(f"{k}: {_num(v, dec)}")
        for titulo, enc, filas in self.tablas:
            L.append("")
            L.append(titulo)
            L.extend(_tabla_texto(enc, filas, dec))
        for a in self.advertencias:
            L.append(f"\n⚠️ {a}")
        return "\n".join(L)

    def resumen_historial(self) -> str:
        return (f"{self.estadistico_nombre}={self.estadistico:.6g}, p={fmt_p(self.valor_p)}, "
                f"α={self.alfa:g} → {self.decision}")


def _tabla_texto(enc: Sequence[str], filas: Sequence[Sequence], dec: int) -> List[str]:
    celdas = [[str(c) for c in enc]] + [[_num(c, dec) if not isinstance(c, str) else c for c in f] for f in filas]
    ancho = [max(len(r[i]) for r in celdas) for i in range(len(enc))]
    out = []
    for j, r in enumerate(celdas):
        out.append("  ".join(c.ljust(ancho[i]) if i == 0 else c.rjust(ancho[i]) for i, c in enumerate(r)))
        if j == 0:
            out.append("  ".join("-" * a for a in ancho))
    return out


# ======================================================================
# Utilidades
# ======================================================================

def _chk_alfa(alfa: float) -> None:
    if not (0 < alfa < 1):
        raise PruebaError("El nivel de significancia α debe estar entre 0 y 1 (ej. 0.05).")


def _chk_alt(alt: str) -> None:
    if alt not in ALTERNATIVAS:
        raise PruebaError(f"Tipo de contraste no válido: {alt!r}.")


def _chk_n(n: float, minimo: int, nombre: str = "n") -> None:
    if n < minimo:
        raise PruebaError(f"{nombre} debe ser al menos {minimo}.")


def _chk_pos(x: float, nombre: str) -> None:
    if not (x > 0):
        raise PruebaError(f"{nombre} debe ser positiva.")


def _hipotesis(parametro: str, valor, alt: str) -> Tuple[str, str]:
    v = f"{valor:g}" if isinstance(valor, (int, float)) else str(valor)
    return f"{parametro} {_SIM_H0[alt]} {v}", f"{parametro} {_SIM_H1[alt]} {v}"


def _evaluar(estad: float, dist, alt: str, alfa: float, simetrica: bool):
    """Valor p y valor(es) crítico(s) de un estadístico con distribución `dist`."""
    if alt == "cola derecha":
        return float(dist.sf(estad)), float(dist.isf(alfa))
    if alt == "cola izquierda":
        return float(dist.cdf(estad)), float(dist.ppf(alfa))
    if simetrica:
        c = float(dist.isf(alfa / 2))
        return float(min(1.0, 2 * dist.sf(abs(estad)))), (-c, c)
    p = min(1.0, 2 * min(float(dist.cdf(estad)), float(dist.sf(estad))))
    return p, (float(dist.ppf(alfa / 2)), float(dist.isf(alfa / 2)))


def _resultado_dist(prueba, h0, h1, nombre, estad, dist, etiqueta, gl, alt, alfa, simetrica, detalle=None,
                    advertencias=None) -> ResultadoPrueba:
    p, crit = _evaluar(estad, dist, alt, alfa, simetrica)
    return ResultadoPrueba(prueba, h0, h1, nombre, float(estad), p, alfa, alt, gl, crit, dist, etiqueta,
                           simetrica, detalle or {}, advertencias=advertencias or [])


def _ent(x):
    """Entero si el valor es entero (frecuencias), si no float."""
    x = float(x)
    return int(x) if x.is_integer() else x


def _arr(x, nombre: str = "datos", minimo: int = 1) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    a = a[~np.isnan(a)]
    if a.size < minimo:
        raise PruebaError(f"{nombre}: se necesitan al menos {minimo} valores numéricos.")
    return a


def _grupos(grupos: Dict[str, Sequence[float]], minimo_grupos: int = 2, minimo_n: int = 2) -> Dict[str, np.ndarray]:
    if len(grupos) < minimo_grupos:
        raise PruebaError(f"Se necesitan al menos {minimo_grupos} grupos.")
    out = {str(k): _arr(v, f"Grupo «{k}»", minimo_n) for k, v in grupos.items()}
    return out


# ======================================================================
# Lectura de texto pegado (captura manual de datos)
# ======================================================================

_SEP = re.compile(r"[,\s;]+")


def parsear_numeros(texto: str) -> np.ndarray:
    """Convierte «1, 2.5; 3 4» en un arreglo. Use punto como separador decimal."""
    partes = [p for p in _SEP.split(texto.strip()) if p]
    try:
        return np.array([float(p) for p in partes], dtype=float)
    except ValueError as e:
        raise PruebaError(f"No se pudo leer un número: {e}. Separe con comas, espacios o saltos de línea "
                          f"y use punto decimal.") from None


def parsear_grupos(texto: str) -> Dict[str, np.ndarray]:
    """Un grupo por línea (opcionalmente «Nombre: v1 v2 v3»). Devuelve {nombre: datos}."""
    grupos: Dict[str, np.ndarray] = {}
    for i, linea in enumerate([l for l in texto.splitlines() if l.strip()], start=1):
        nombre = f"Grupo {i}"
        if ":" in linea:
            nombre, linea = linea.split(":", 1)
            nombre = nombre.strip() or f"Grupo {i}"
        grupos[nombre] = parsear_numeros(linea)
    if not grupos:
        raise PruebaError("Escriba los datos: un grupo por línea.")
    return grupos


def parsear_tabla(texto: str) -> np.ndarray:
    """Tabla de frecuencias: una fila por línea, columnas separadas por comas/espacios."""
    filas = [parsear_numeros(l) for l in texto.splitlines() if l.strip()]
    if not filas:
        raise PruebaError("Escriba la tabla de frecuencias (una fila por línea).")
    if len({len(f) for f in filas}) != 1:
        raise PruebaError("Todas las filas de la tabla deben tener el mismo número de columnas.")
    return np.array(filas, dtype=float)


# ======================================================================
# UNA POBLACIÓN
# ======================================================================

def z_media(xbar: float, n: int, mu0: float, sigma: float, alternativa: str = "bilateral",
            alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba Z para la media con σ conocida."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n, 1); _chk_pos(sigma, "σ")
    ee = sigma / math.sqrt(n)
    z = (xbar - mu0) / ee
    h0, h1 = _hipotesis("μ", mu0, alternativa)
    return _resultado_dist("Z para la media (σ conocida)", h0, h1, "Z", z, sp.norm(), "Z", None,
                           alternativa, alfa, True,
                           {"Media muestral x̄": xbar, "n": n, "Error estándar": ee})


def t_media(xbar: float, s: float, n: int, mu0: float, alternativa: str = "bilateral",
            alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba t de Student para la media con σ desconocida."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n, 2)
    _chk_pos(s, "s")
    ee = s / math.sqrt(n)
    t = (xbar - mu0) / ee
    gl = n - 1
    h0, h1 = _hipotesis("μ", mu0, alternativa)
    return _resultado_dist("t de Student para la media (σ desconocida)", h0, h1, "t", t, sp.t(gl), f"t({gl})", gl,
                           alternativa, alfa, True,
                           {"Media muestral x̄": xbar, "Desv. estándar s": s, "n": n, "Error estándar": ee})


def z_proporcion(x: int, n: int, p0: float, alternativa: str = "bilateral",
                 alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba Z para una proporción (bajo H0: error estándar con p0). Incluye p exacto binomial."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n, 1)
    if not (0 < p0 < 1):
        raise PruebaError("p₀ debe estar entre 0 y 1 (sin incluirlos).")
    if not (0 <= x <= n):
        raise PruebaError("El número de éxitos debe estar entre 0 y n.")
    x, n = int(round(x)), int(n)
    phat = x / n
    ee = math.sqrt(p0 * (1 - p0) / n)
    z = (phat - p0) / ee
    h0, h1 = _hipotesis("p", p0, alternativa)
    adv = []
    if n * p0 < 5 or n * (1 - p0) < 5:
        adv.append("No se cumple n·p₀ ≥ 5 y n·(1-p₀) ≥ 5: la aproximación normal puede ser pobre; "
                   "use el valor p exacto binomial que se muestra abajo.")
    p_exacto = float(sp.binomtest(x, n, p0, alternative=_ALT_SCIPY[alternativa]).pvalue)
    return _resultado_dist("Z para una proporción", h0, h1, "Z", z, sp.norm(), "Z", None, alternativa, alfa, True,
                           {"Éxitos x": x, "n": n, "Proporción muestral p̂": phat, "Error estándar (bajo H0)": ee,
                            "Valor p exacto (binomial)": p_exacto}, adv)


def chi2_varianza(s2: float, n: int, sigma2_0: float, alternativa: str = "bilateral",
                  alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba χ² para la varianza de una población normal."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n, 2)
    _chk_pos(sigma2_0, "σ₀²")
    if s2 < 0:
        raise PruebaError("s² no puede ser negativa.")
    gl = n - 1
    chi = gl * s2 / sigma2_0
    h0, h1 = _hipotesis("σ²", sigma2_0, alternativa)
    return _resultado_dist("χ² para la varianza", h0, h1, "χ²", chi, sp.chi2(gl), f"χ²({gl})", gl, alternativa,
                           alfa, False, {"Varianza muestral s²": s2, "n": n},
                           ["Esta prueba supone que la población es normal; es sensible a desviaciones de ella."])


# ======================================================================
# DOS POBLACIONES
# ======================================================================

def z_dos_medias(x1: float, n1: int, x2: float, n2: int, sigma1: float, sigma2: float,
                 delta0: float = 0.0, alternativa: str = "bilateral", alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba Z para μ1 - μ2 con σ1 y σ2 conocidas."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n1, 1, "n₁"); _chk_n(n2, 1, "n₂")
    _chk_pos(sigma1, "σ₁"); _chk_pos(sigma2, "σ₂")
    ee = math.sqrt(sigma1 ** 2 / n1 + sigma2 ** 2 / n2)
    z = (x1 - x2 - delta0) / ee
    h0, h1 = _hipotesis("μ₁ - μ₂", delta0, alternativa)
    return _resultado_dist("Z para diferencia de medias (σ conocidas)", h0, h1, "Z", z, sp.norm(), "Z", None,
                           alternativa, alfa, True,
                           {"x̄₁ - x̄₂": x1 - x2, "n₁": n1, "n₂": n2, "Error estándar": ee})


def t_dos_medias(x1: float, s1: float, n1: int, x2: float, s2: float, n2: int, delta0: float = 0.0,
                 varianzas_iguales: bool = True, alternativa: str = "bilateral",
                 alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba t para μ1 - μ2: varianza agrupada (iguales) o Welch (distintas)."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n1, 2, "n₁"); _chk_n(n2, 2, "n₂")
    if s1 < 0 or s2 < 0 or (s1 == 0 and s2 == 0):
        raise PruebaError("Las desviaciones estándar deben ser no negativas y no ambas cero.")
    detalle = {"x̄₁ - x̄₂": x1 - x2, "n₁": n1, "n₂": n2}
    if varianzas_iguales:
        gl = n1 + n2 - 2
        sp2 = ((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / gl
        ee = math.sqrt(sp2 * (1 / n1 + 1 / n2))
        nombre = "t de Student (varianzas iguales, varianza agrupada)"
        detalle["Varianza agrupada sp²"] = sp2
        detalle["d de Cohen"] = (x1 - x2) / math.sqrt(sp2) if sp2 > 0 else float("nan")
    else:
        a, b = s1 ** 2 / n1, s2 ** 2 / n2
        ee = math.sqrt(a + b)
        gl = (a + b) ** 2 / (a ** 2 / (n1 - 1) + b ** 2 / (n2 - 1))
        nombre = "t de Welch (varianzas distintas)"
    detalle["Error estándar"] = ee
    t = (x1 - x2 - delta0) / ee
    h0, h1 = _hipotesis("μ₁ - μ₂", delta0, alternativa)
    etiqueta = f"t({gl:.2f})" if not float(gl).is_integer() else f"t({int(gl)})"
    return _resultado_dist(f"Diferencia de medias — {nombre}", h0, h1, "t", t, sp.t(gl), etiqueta, gl,
                           alternativa, alfa, True, detalle)


def t_pareadas(dbar: float, sd: float, n: int, delta0: float = 0.0, alternativa: str = "bilateral",
               alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba t para muestras pareadas a partir de las diferencias d = antes - después."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n, 2); _chk_pos(sd, "s_d")
    ee = sd / math.sqrt(n)
    t = (dbar - delta0) / ee
    gl = n - 1
    h0, h1 = _hipotesis("μ_d", delta0, alternativa)
    return _resultado_dist("t para muestras pareadas", h0, h1, "t", t, sp.t(gl), f"t({gl})", gl, alternativa,
                           alfa, True, {"Media de diferencias d̄": dbar, "s_d": sd, "n (pares)": n,
                                        "Error estándar": ee})


def z_dos_proporciones(x1: int, n1: int, x2: int, n2: int, delta0: float = 0.0,
                       alternativa: str = "bilateral", alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba Z para p1 - p2 (proporción combinada si Δ₀ = 0; si no, errores estándar separados)."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n1, 1, "n₁"); _chk_n(n2, 1, "n₂")
    if not (0 <= x1 <= n1 and 0 <= x2 <= n2):
        raise PruebaError("Los éxitos deben estar entre 0 y el tamaño de cada muestra.")
    p1, p2 = x1 / n1, x2 / n2
    detalle = {"p̂₁": p1, "p̂₂": p2, "p̂₁ - p̂₂": p1 - p2}
    adv = []
    if delta0 == 0:
        pc = (x1 + x2) / (n1 + n2)
        ee = math.sqrt(pc * (1 - pc) * (1 / n1 + 1 / n2))
        detalle["Proporción combinada p̂"] = pc
        pn = [n1 * pc, n1 * (1 - pc), n2 * pc, n2 * (1 - pc)]
    else:
        ee = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        pn = [n1 * p1, n1 * (1 - p1), n2 * p2, n2 * (1 - p2)]
    if ee == 0:
        raise PruebaError("El error estándar es 0 (ambas proporciones son 0 o 1): no se puede calcular Z.")
    if min(pn) < 5:
        adv.append("Alguna frecuencia esperada de éxitos/fracasos es menor que 5: la aproximación normal puede ser pobre.")
    detalle["Error estándar"] = ee
    z = (p1 - p2 - delta0) / ee
    h0, h1 = _hipotesis("p₁ - p₂", delta0, alternativa)
    return _resultado_dist("Z para diferencia de proporciones", h0, h1, "Z", z, sp.norm(), "Z", None,
                           alternativa, alfa, True, detalle, adv)


def f_varianzas(s2_1: float, n1: int, s2_2: float, n2: int, razon0: float = 1.0,
                alternativa: str = "bilateral", alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba F para la razón de varianzas σ1²/σ2²."""
    _chk_alfa(alfa); _chk_alt(alternativa); _chk_n(n1, 2, "n₁"); _chk_n(n2, 2, "n₂")
    _chk_pos(s2_2, "s₂²"); _chk_pos(razon0, "La razón hipotética")
    if s2_1 < 0:
        raise PruebaError("s₁² no puede ser negativa.")
    gl = (n1 - 1, n2 - 1)
    f = (s2_1 / s2_2) / razon0
    h0, h1 = _hipotesis("σ₁²/σ₂²", razon0, alternativa)
    return _resultado_dist("F para la razón de varianzas", h0, h1, "F", f, sp.f(*gl), f"F({gl[0]}, {gl[1]})", gl,
                           alternativa, alfa, False,
                           {"s₁²": s2_1, "s₂²": s2_2, "s₁²/s₂²": s2_1 / s2_2},
                           ["Esta prueba supone poblaciones normales; es sensible a la falta de normalidad "
                            "(considere Levene)."])


# ======================================================================
# MÁS DE DOS POBLACIONES
# ======================================================================

def anova_una_via(grupos: Dict[str, Sequence[float]], alfa: float = 0.05,
                  post_hoc: bool = True) -> ResultadoPrueba:
    """ANOVA de un factor con tabla ANOVA, η² y comparaciones múltiples de Tukey HSD."""
    _chk_alfa(alfa)
    g = _grupos(grupos, 2, 2)
    k = len(g)
    datos = np.concatenate(list(g.values()))
    N = datos.size
    if N <= k:
        raise PruebaError("No hay grados de libertad suficientes dentro de los grupos.")
    gran = datos.mean()
    ssb = float(sum(a.size * (a.mean() - gran) ** 2 for a in g.values()))
    ssw = float(sum(((a - a.mean()) ** 2).sum() for a in g.values()))
    if ssw == 0:
        raise PruebaError("Todos los datos dentro de cada grupo son idénticos (SC dentro = 0).")
    glb, glw = k - 1, N - k
    msb, msw = ssb / glb, ssw / glw
    F = msb / msw
    dist = sp.f(glb, glw)
    p = float(dist.sf(F))
    sst = ssb + ssw
    res = ResultadoPrueba(
        "ANOVA de un factor", "μ₁ = μ₂ = … = μₖ (todas las medias son iguales)",
        "Al menos una media es distinta", "F", float(F), p, alfa, "cola derecha", (glb, glw),
        float(dist.isf(alfa)), dist, f"F({glb}, {glw})", False,
        {"Número de grupos k": k, "N total": N, "Media global": float(gran), "η² (tamaño de efecto)": ssb / sst},
        grupos=g)
    res.tablas.append(("Tabla ANOVA", ["Fuente", "SC", "gl", "CM", "F", "Valor p"], [
        ["Entre grupos", ssb, glb, msb, float(F), p],
        ["Dentro de grupos", ssw, glw, msw, "", ""],
        ["Total", sst, N - 1, "", "", ""],
    ]))
    res.tablas.append(("Medias por grupo", ["Grupo", "n", "Media", "Desv. est."],
                       [[n, a.size, float(a.mean()), float(a.std(ddof=1))] for n, a in g.items()]))
    if post_hoc:
        try:
            th = sp.tukey_hsd(*g.values())
            ci = th.confidence_interval(confidence_level=1 - alfa)
            nombres = list(g.keys())
            filas = []
            for i in range(k):
                for j in range(i + 1, k):
                    filas.append([f"{nombres[i]} vs {nombres[j]}", float(th.statistic[i, j]),
                                  float(ci.low[i, j]), float(ci.high[i, j]), float(th.pvalue[i, j]),
                                  "sí" if th.pvalue[i, j] < alfa else "no"])
            res.tablas.append((f"Comparaciones múltiples de Tukey HSD (α = {alfa:g})",
                               ["Comparación", "Dif. medias", "IC inf.", "IC sup.", "Valor p", "¿Difieren?"], filas))
        except Exception as e:  # noqa: BLE001 — scipy antiguo o datos degenerados
            res.advertencias.append(f"No se pudo calcular Tukey HSD: {e}")
    if min(a.size for a in g.values()) < 5:
        res.advertencias.append("Algún grupo tiene menos de 5 observaciones; los supuestos (normalidad, "
                                "varianzas iguales) son difíciles de verificar. Revise Levene/Bartlett.")
    return res


def levene(grupos: Dict[str, Sequence[float]], centro: str = "mediana", alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba de Levene (centro = 'mediana' → Brown-Forsythe, o 'media')."""
    _chk_alfa(alfa)
    g = _grupos(grupos, 2, 2)
    if centro not in ("mediana", "media"):
        raise PruebaError("El centro de Levene debe ser 'mediana' o 'media'.")
    W, p = sp.levene(*g.values(), center="median" if centro == "mediana" else "mean")
    k, N = len(g), sum(a.size for a in g.values())
    dist = sp.f(k - 1, N - k)
    return ResultadoPrueba(
        f"Levene (centro: {centro})", "σ₁² = σ₂² = … = σₖ² (varianzas homogéneas)",
        "Al menos una varianza es distinta", "W", float(W), float(p), alfa, "cola derecha", (k - 1, N - k),
        float(dist.isf(alfa)), dist, f"F({k - 1}, {N - k})", False,
        {"Número de grupos k": k, "N total": N},
        tablas=[("Varianzas por grupo", ["Grupo", "n", "Varianza"],
                 [[n, a.size, float(a.var(ddof=1))] for n, a in g.items()])], grupos=g)


def bartlett(grupos: Dict[str, Sequence[float]], alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba de Bartlett de homogeneidad de varianzas (supone normalidad)."""
    _chk_alfa(alfa)
    g = _grupos(grupos, 2, 2)
    T, p = sp.bartlett(*g.values())
    k = len(g)
    dist = sp.chi2(k - 1)
    return ResultadoPrueba(
        "Bartlett", "σ₁² = σ₂² = … = σₖ² (varianzas homogéneas)", "Al menos una varianza es distinta",
        "χ²", float(T), float(p), alfa, "cola derecha", k - 1, float(dist.isf(alfa)), dist, f"χ²({k - 1})", False,
        {"Número de grupos k": k},
        tablas=[("Varianzas por grupo", ["Grupo", "n", "Varianza"],
                 [[n, a.size, float(a.var(ddof=1))] for n, a in g.items()])],
        advertencias=["Bartlett es muy sensible a la falta de normalidad; si los datos no son normales use Levene."],
        grupos=g)


# ======================================================================
# CATEGÓRICAS: INDEPENDENCIA Y BONDAD DE AJUSTE
# ======================================================================

def chi2_independencia(tabla, alfa: float = 0.05, filas: Optional[Sequence[str]] = None,
                       columnas: Optional[Sequence[str]] = None, yates: bool = False) -> ResultadoPrueba:
    """χ² de independencia sobre una tabla de contingencia r×c de frecuencias observadas."""
    _chk_alfa(alfa)
    obs = np.asarray(tabla, dtype=float)
    if obs.ndim != 2 or obs.shape[0] < 2 or obs.shape[1] < 2:
        raise PruebaError("La tabla de contingencia debe tener al menos 2 filas y 2 columnas.")
    if (obs < 0).any():
        raise PruebaError("Las frecuencias no pueden ser negativas.")
    if (obs.sum(axis=0) == 0).any() or (obs.sum(axis=1) == 0).any():
        raise PruebaError("Hay una fila o columna con total 0; elimínela de la tabla.")
    r, c = obs.shape
    filas = list(filas) if filas is not None else [f"Fila {i + 1}" for i in range(r)]
    columnas = list(columnas) if columnas is not None else [f"Col. {j + 1}" for j in range(c)]
    chi, p, gl, esp = sp.chi2_contingency(obs, correction=bool(yates and r == 2 and c == 2))
    N = obs.sum()
    v = math.sqrt(chi / (N * (min(r, c) - 1)))
    dist = sp.chi2(gl)
    detalle = {"N total": _ent(N), "V de Cramér": v}
    adv = []
    if (esp < 5).any():
        adv.append(f"{int((esp < 5).sum())} de {esp.size} frecuencias esperadas son menores que 5; la aproximación χ² "
                   f"puede no ser fiable (agrupe categorías o, en 2×2, use la prueba exacta de Fisher).")
    if r == 2 and c == 2:
        detalle["Valor p exacto de Fisher"] = float(sp.fisher_exact(obs)[1])
        detalle["Razón de momios (odds ratio)"] = float(sp.fisher_exact(obs)[0])
    res = ResultadoPrueba(
        "χ² de independencia" + (" (corrección de Yates)" if yates and r == 2 and c == 2 else ""),
        "Las dos variables son independientes", "Las dos variables están asociadas",
        "χ²", float(chi), float(p), alfa, "cola derecha", int(gl), float(dist.isf(alfa)), dist, f"χ²({gl})", False,
        detalle, advertencias=adv)
    res.tablas.append(("Frecuencias observadas", [""] + columnas + ["Total"],
                       [[filas[i]] + [_ent(obs[i, j]) for j in range(c)] + [_ent(obs[i].sum())] for i in range(r)]
                       + [["Total"] + [_ent(obs[:, j].sum()) for j in range(c)] + [_ent(N)]]))
    res.tablas.append(("Frecuencias esperadas", [""] + columnas,
                       [[filas[i]] + [float(esp[i, j]) for j in range(c)] for i in range(r)]))
    res.barras = ([f"{filas[i]} / {columnas[j]}" for i in range(r) for j in range(c)],
                  [float(obs[i, j]) for i in range(r) for j in range(c)],
                  [float(esp[i, j]) for i in range(r) for j in range(c)])
    return res


def chi2_bondad_ajuste(observadas: Sequence[float], proporciones: Optional[Sequence[float]] = None,
                       categorias: Optional[Sequence[str]] = None, parametros_estimados: int = 0,
                       alfa: float = 0.05) -> ResultadoPrueba:
    """χ² de bondad de ajuste con frecuencias esperadas (uniformes si no se dan proporciones)."""
    _chk_alfa(alfa)
    o = np.asarray(observadas, dtype=float).ravel()
    k = o.size
    if k < 2:
        raise PruebaError("Se necesitan al menos 2 categorías.")
    if (o < 0).any():
        raise PruebaError("Las frecuencias observadas no pueden ser negativas.")
    N = o.sum()
    if N <= 0:
        raise PruebaError("El total de observaciones es 0.")
    adv = []
    if proporciones is None or len(proporciones) == 0:
        pr = np.full(k, 1.0 / k)
        h0 = "Los datos siguen una distribución uniforme (todas las categorías igual de probables)"
    else:
        pr = np.asarray(proporciones, dtype=float).ravel()
        if pr.size != k:
            raise PruebaError(f"Hay {k} categorías observadas pero {pr.size} proporciones esperadas.")
        if (pr <= 0).any():
            raise PruebaError("Las proporciones esperadas deben ser positivas.")
        if abs(pr.sum() - 1) > 1e-6:
            adv.append(f"Las proporciones sumaban {pr.sum():g}; se normalizaron para que sumen 1.")
            pr = pr / pr.sum()
        h0 = "Los datos siguen las proporciones esperadas indicadas"
    esp = N * pr
    gl = k - 1 - parametros_estimados
    if gl < 1:
        raise PruebaError("Los grados de libertad (k - 1 - parámetros estimados) deben ser al menos 1.")
    chi = float(((o - esp) ** 2 / esp).sum())
    dist = sp.chi2(gl)
    if (esp < 5).any():
        adv.append(f"{int((esp < 5).sum())} frecuencias esperadas son menores que 5; considere agrupar categorías.")
    etiquetas = list(categorias) if categorias is not None else [f"Cat. {i + 1}" for i in range(k)]
    res = ResultadoPrueba(
        "χ² de bondad de ajuste", h0, "Los datos NO siguen la distribución especificada", "χ²", chi,
        float(dist.sf(chi)), alfa, "cola derecha", gl, float(dist.isf(alfa)), dist, f"χ²({gl})", False,
        {"N total": _ent(N), "Categorías k": k}, advertencias=adv)
    res.tablas.append(("Observadas vs. esperadas", ["Categoría", "Observada", "Proporción esp.", "Esperada",
                                                     "(O-E)²/E"],
                       [[etiquetas[i], _ent(o[i]), float(pr[i]), float(esp[i]), float((o[i] - esp[i]) ** 2 / esp[i])]
                        for i in range(k)]))
    res.barras = (etiquetas, [float(x) for x in o], [float(x) for x in esp])
    return res


def ajuste_distribucion(datos: Sequence[float], distribucion: str = "normal", clases: Optional[int] = None,
                        alfa: float = 0.05) -> ResultadoPrueba:
    """
    χ² de bondad de ajuste de datos continuos a una distribución (normal, exponencial o uniforme) con
    parámetros estimados de la muestra y clases equiprobables.
    """
    _chk_alfa(alfa)
    x = _arr(datos, "Datos", 20)
    n = x.size
    if distribucion == "normal":
        dist, m = sp.norm(x.mean(), x.std(ddof=1)), 2
        parametros = {"media estimada": float(x.mean()), "desv. estándar estimada": float(x.std(ddof=1))}
    elif distribucion == "exponencial":
        if (x < 0).any():
            raise PruebaError("La distribución exponencial requiere datos no negativos.")
        dist, m = sp.expon(scale=x.mean()), 1
        parametros = {"media estimada (1/λ)": float(x.mean())}
    elif distribucion == "uniforme":
        dist, m = sp.uniform(x.min(), x.max() - x.min()), 2
        parametros = {"a estimado (mín.)": float(x.min()), "b estimado (máx.)": float(x.max())}
    else:
        raise PruebaError("Distribución no válida (normal, exponencial o uniforme).")
    k = clases if clases else max(m + 2, min(int(round(2 * n ** 0.4)), n // 5))
    if k > n // 5:
        raise PruebaError(f"Con n = {n} no se pueden usar {k} clases equiprobables (esperada ≥ 5 por clase): "
                          f"máximo {n // 5}.")
    if k - 1 - m < 1:
        raise PruebaError(f"Se necesitan al menos {m + 2} clases para estimar {m} parámetros.")
    bordes = dist.ppf(np.arange(1, k) / k)
    obs = np.bincount(np.searchsorted(bordes, x, side="right"), minlength=k).astype(float)
    esp = np.full(k, n / k)
    chi = float(((obs - esp) ** 2 / esp).sum())
    gl = k - 1 - m
    d = sp.chi2(gl)
    etiquetas = [f"Clase {i + 1}" for i in range(k)]
    res = ResultadoPrueba(
        f"χ² de ajuste a la distribución {distribucion}", f"Los datos provienen de una distribución {distribucion}",
        f"Los datos NO provienen de una distribución {distribucion}", "χ²", chi, float(d.sf(chi)), alfa,
        "cola derecha", gl, float(d.isf(alfa)), d, f"χ²({gl})", False,
        {"n": n, "Clases equiprobables k": k, "Parámetros estimados": m, **parametros})
    res.tablas.append(("Clases equiprobables", ["Clase", "Observada", "Esperada"],
                       [[etiquetas[i], _ent(obs[i]), float(esp[i])] for i in range(k)]))
    res.barras = (etiquetas, [float(v) for v in obs], [float(v) for v in esp])
    return res


def normalidad(datos: Sequence[float], metodo: str = "Shapiro-Wilk", alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba de normalidad: 'Shapiro-Wilk', "D'Agostino-Pearson" o 'Kolmogorov-Smirnov'."""
    _chk_alfa(alfa)
    x = _arr(datos, "Datos", 3)
    n = x.size
    adv = []
    detalle = {"n": n, "Media": float(x.mean()), "Desv. estándar": float(x.std(ddof=1)),
               "Asimetría": float(sp.skew(x)), "Curtosis (exceso)": float(sp.kurtosis(x))}
    if x.std(ddof=1) == 0:
        raise PruebaError("Todos los datos son idénticos.")
    if metodo == "Shapiro-Wilk":
        est, p = sp.shapiro(x)
        nombre, gl, dist, etq = "W", None, None, ""
        if n > 5000:
            adv.append("Con n > 5000 el valor p de Shapiro-Wilk no es fiable.")
    elif metodo == "D'Agostino-Pearson":
        if n < 8:
            raise PruebaError("D'Agostino-Pearson requiere al menos 8 datos.")
        est, p = sp.normaltest(x)
        nombre, gl, dist, etq = "K²", 2, sp.chi2(2), "χ²(2)"
    elif metodo == "Kolmogorov-Smirnov":
        r = sp.kstest(x, "norm", args=(x.mean(), x.std(ddof=1)))
        est, p = r.statistic, r.pvalue
        nombre, gl, dist, etq = "D", None, None, ""
        adv.append("Como μ y σ se estimaron con la misma muestra, este valor p es conservador (tiende a ser "
                   "demasiado grande); la corrección de Lilliefors o Shapiro-Wilk son más potentes.")
    else:
        raise PruebaError("Método de normalidad no válido.")
    if n >= 300:
        adv.append("Con muestras grandes estas pruebas detectan desviaciones triviales; complemente con el gráfico Q-Q.")
    res = ResultadoPrueba(f"Normalidad — {metodo}", "Los datos provienen de una población normal",
                          "Los datos NO provienen de una población normal", nombre, float(est), float(p), alfa,
                          "cola derecha", gl, float(dist.isf(alfa)) if dist is not None else None, dist, etq,
                          False, detalle, advertencias=adv)
    res.qq = x
    return res


# ======================================================================
# NO PARAMÉTRICAS
# ======================================================================

def mann_whitney(a: Sequence[float], b: Sequence[float], alternativa: str = "bilateral",
                 alfa: float = 0.05) -> ResultadoPrueba:
    """U de Mann-Whitney (dos muestras independientes)."""
    _chk_alfa(alfa); _chk_alt(alternativa)
    x, y = _arr(a, "Muestra 1", 2), _arr(b, "Muestra 2", 2)
    u, p = sp.mannwhitneyu(x, y, alternative=_ALT_SCIPY[alternativa])
    h0 = "Las dos poblaciones tienen la misma distribución"
    h1 = {"bilateral": "Las distribuciones difieren (desplazamiento de localización)",
          "cola izquierda": "La población 1 tiende a tomar valores menores que la 2",
          "cola derecha": "La población 1 tiende a tomar valores mayores que la 2"}[alternativa]
    return ResultadoPrueba("U de Mann-Whitney", h0, h1, "U", float(u), float(p), alfa, alternativa,
                           detalle={"n₁": x.size, "n₂": y.size, "Mediana 1": float(np.median(x)),
                                    "Mediana 2": float(np.median(y)),
                                    "Correlación biserial de rangos": float(2 * u / (x.size * y.size) - 1)},
                           grupos={"Muestra 1": x, "Muestra 2": y},
                           advertencias=["Alternativa a la t de dos muestras cuando no se cumple la normalidad."])


def wilcoxon(x: Sequence[float], y: Optional[Sequence[float]] = None, mediana0: float = 0.0,
             alternativa: str = "bilateral", alfa: float = 0.05) -> ResultadoPrueba:
    """Wilcoxon de rangos con signo: pareada (si hay `y`, con d = x - y) o de una muestra (vs. `mediana0`)."""
    _chk_alfa(alfa); _chk_alt(alternativa)
    a = np.asarray(x, dtype=float).ravel()
    if y is not None:
        b = np.asarray(y, dtype=float).ravel()
        if a.size != b.size:
            raise PruebaError("Las muestras pareadas deben tener el mismo número de datos.")
        ok = ~(np.isnan(a) | np.isnan(b))
        d = (a - b)[ok]
        nombre, par, ref = "Wilcoxon de rangos con signo (pareada)", "mediana de las diferencias", 0.0
        grupos = {"Muestra 1": a[ok], "Muestra 2": b[ok]}
    else:
        d = _arr(a, "Datos", 1) - mediana0
        nombre, par, ref = "Wilcoxon de rangos con signo (una muestra)", "mediana", mediana0
        grupos = {"Datos": a[~np.isnan(a)]}
    nz = d[d != 0]
    if nz.size < 1:
        raise PruebaError("Todas las diferencias son 0; no hay nada que contrastar.")
    r = sp.wilcoxon(nz, alternative=_ALT_SCIPY[alternativa])
    h0, h1 = _hipotesis(par, ref, alternativa)
    adv = []
    if nz.size < d.size:
        adv.append(f"Se descartaron {d.size - nz.size} diferencias iguales a 0.")
    return ResultadoPrueba(nombre, h0, h1, "W", float(r.statistic), float(r.pvalue), alfa, alternativa,
                           detalle={"n efectivo": nz.size, "Mediana de diferencias": float(np.median(d))},
                           grupos=grupos, advertencias=adv)


def signos(x: Sequence[float], mediana0: float, alternativa: str = "bilateral",
           alfa: float = 0.05) -> ResultadoPrueba:
    """Prueba de los signos para la mediana (binomial exacta con p = 0.5)."""
    _chk_alfa(alfa); _chk_alt(alternativa)
    a = _arr(x, "Datos", 1)
    pos, neg = int((a > mediana0).sum()), int((a < mediana0).sum())
    n = pos + neg
    if n < 1:
        raise PruebaError("Todos los datos son iguales a la mediana hipotética.")
    p = float(sp.binomtest(pos, n, 0.5, alternative=_ALT_SCIPY[alternativa]).pvalue)
    h0, h1 = _hipotesis("mediana", mediana0, alternativa)
    adv = [f"Se descartaron {a.size - n} datos iguales a la mediana hipotética."] if n < a.size else []
    return ResultadoPrueba("Prueba de los signos", h0, h1, "S (n.º de signos +)", float(pos), p, alfa, alternativa,
                           detalle={"Signos positivos": pos, "Signos negativos": neg, "n efectivo": n,
                                    "Mediana muestral": float(np.median(a))},
                           grupos={"Datos": a}, advertencias=adv)


def kruskal_wallis(grupos: Dict[str, Sequence[float]], alfa: float = 0.05) -> ResultadoPrueba:
    """Kruskal-Wallis: alternativa no paramétrica al ANOVA de un factor."""
    _chk_alfa(alfa)
    g = _grupos(grupos, 2, 1)
    H, p = sp.kruskal(*g.values())
    k = len(g)
    dist = sp.chi2(k - 1)
    adv = []
    if min(a.size for a in g.values()) < 5:
        adv.append("Algún grupo tiene menos de 5 datos; la aproximación χ² puede ser imprecisa.")
    return ResultadoPrueba("Kruskal-Wallis", "Todas las poblaciones tienen la misma distribución",
                           "Al menos una población tiende a valores distintos", "H", float(H), float(p), alfa,
                           "cola derecha", k - 1, float(dist.isf(alfa)), dist, f"χ²({k - 1})", False,
                           {"Número de grupos k": k, "N total": sum(a.size for a in g.values())},
                           tablas=[("Medianas por grupo", ["Grupo", "n", "Mediana"],
                                    [[n, a.size, float(np.median(a))] for n, a in g.items()])],
                           advertencias=adv, grupos=g)


def friedman(grupos: Dict[str, Sequence[float]], alfa: float = 0.05) -> ResultadoPrueba:
    """Friedman: k muestras relacionadas (mismos sujetos medidos en k condiciones)."""
    _chk_alfa(alfa)
    g = _grupos(grupos, 3, 2)
    if len({a.size for a in g.values()}) != 1:
        raise PruebaError("Friedman requiere el mismo número de observaciones en cada condición "
                          "(una fila por sujeto, sin datos faltantes).")
    chi, p = sp.friedmanchisquare(*g.values())
    k = len(g)
    dist = sp.chi2(k - 1)
    return ResultadoPrueba("Friedman", "Las k condiciones tienen la misma distribución",
                           "Al menos una condición tiende a valores distintos", "χ²", float(chi), float(p), alfa,
                           "cola derecha", k - 1, float(dist.isf(alfa)), dist, f"χ²({k - 1})", False,
                           {"Condiciones k": k, "Sujetos": next(iter(g.values())).size},
                           tablas=[("Medianas por condición", ["Condición", "Mediana"],
                                    [[n, float(np.median(a))] for n, a in g.items()])], grupos=g)


# ----------------------------------------------------------------------
# Rachas (aleatoriedad)
# ----------------------------------------------------------------------

def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def distribucion_rachas(n1: int, n2: int) -> Dict[int, float]:
    """Distribución exacta del número de rachas R con n1 y n2 elementos de cada tipo (bajo aleatoriedad)."""
    total = math.comb(n1 + n2, n1)
    d: Dict[int, float] = {}
    for r in range(2, 2 * min(n1, n2) + 2):
        if r % 2 == 0:
            k = r // 2
            c = 2 * _comb(n1 - 1, k - 1) * _comb(n2 - 1, k - 1)
        else:
            k = (r - 1) // 2
            c = _comb(n1 - 1, k - 1) * _comb(n2 - 1, k) + _comb(n1 - 1, k) * _comb(n2 - 1, k - 1)
        if c:
            d[r] = c / total
    return d


def rachas(secuencia: Sequence, alfa: float = 0.05) -> ResultadoPrueba:
    """
    Prueba de rachas de Wald-Wolfowitz: ¿la secuencia (en orden) es aleatoria?
    Admite símbolos de dos tipos (P/I, D/F, 0/1...). Si hay más de dos valores y todos son numéricos, se
    dicotomiza respecto a la mediana (los valores iguales a la mediana se descartan). Valor p exacto.
    """
    _chk_alfa(alfa)
    seq = [str(x).strip() for x in secuencia if str(x).strip() not in ("", "nan", "None")]
    adv: List[str] = []
    distintos = list(dict.fromkeys(seq))
    if len(distintos) > 2:
        try:
            v = np.array([float(x) for x in seq])
        except ValueError:
            raise PruebaError("La secuencia debe tener solo dos tipos de símbolos (por ejemplo P/I, D/F, 0/1).") from None
        med = float(np.median(v))
        usados = [x for x in v if x != med]
        if len(usados) < len(v):
            adv.append(f"Se descartaron {len(v) - len(usados)} valores iguales a la mediana ({med:g}).")
        adv.append(f"Los datos numéricos se dicotomizaron respecto a la mediana ({med:g}): «arriba» y «abajo».")
        seq = ["arriba" if x > med else "abajo" for x in usados]
        distintos = list(dict.fromkeys(seq))
    if len(distintos) != 2:
        raise PruebaError("La secuencia debe contener los dos tipos de símbolos (al menos uno de cada uno).")
    n1, n2 = seq.count(distintos[0]), seq.count(distintos[1])
    N = n1 + n2
    if N < 4:
        raise PruebaError("Se necesitan al menos 4 observaciones.")
    R = 1 + sum(1 for a, b in zip(seq, seq[1:]) if a != b)
    dist = distribucion_rachas(n1, n2)
    cdf = float(sum(p for r, p in dist.items() if r <= R))
    sf = float(sum(p for r, p in dist.items() if r >= R))
    p = min(1.0, 2 * min(cdf, sf))
    mu = 2 * n1 * n2 / N + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - N) / (N ** 2 * (N - 1))
    z = (R - mu) / math.sqrt(var) if var > 0 else float("nan")
    # Valores críticos exactos (cada cola ≤ α/2)
    bajo = [r for r in sorted(dist) if sum(q for t, q in dist.items() if t <= r) <= alfa / 2]
    alto = [r for r in sorted(dist) if sum(q for t, q in dist.items() if t >= r) <= alfa / 2]
    r_bajo = max(bajo) if bajo else -math.inf
    r_alto = min(alto) if alto else math.inf
    partes = ([f"R ≤ {int(r_bajo)}"] if bajo else []) + ([f"R ≥ {int(r_alto)}"] if alto else [])
    regla = " o ".join(partes) if partes else "ningún valor de R (la muestra es muy pequeña para rechazar con este α)"
    if n1 > 20 or n2 > 20:
        adv.append("Con n₁ o n₂ mayores que 20 suele usarse la aproximación normal (Z), que se muestra en el detalle.")
    res = ResultadoPrueba(
        "Prueba de rachas de Wald-Wolfowitz", "La secuencia es aleatoria", "La secuencia NO es aleatoria",
        "R (n.º de rachas)", float(R), p, alfa, "bilateral", None, (r_bajo, r_alto),
        detalle={f"n₁ ({distintos[0]})": n1, f"n₂ ({distintos[1]})": n2, "N total": N,
                 "Rachas esperadas E(R)": mu, "Desviación estándar de R": math.sqrt(var),
                 "Z (aprox. normal)": z, "Valor p (aprox. normal)": float(2 * sp.norm.sf(abs(z))) if z == z else float("nan")},
        advertencias=adv, regla=regla,
        discreta=(sorted(dist), [dist[r] for r in sorted(dist)]))
    return res
