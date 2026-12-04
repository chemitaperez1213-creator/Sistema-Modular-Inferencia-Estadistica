"""
distributions.py
------------------
Motor de distribuciones muestrales. Cubre:

  - Las 4 distribuciones base: Z, t de Student, Chi-cuadrada y F de Fisher
    (probabilidad puntual, por rango, y valores críticos).
  - Distribución muestral de la diferencia de medias (Z o t, según se
    conozcan o no las varianzas poblacionales).
  - Distribución muestral de una proporción y de la diferencia de dos
    proporciones.
  - Distribución muestral de la varianza (Chi-cuadrada) y de la razón de
    varianzas de dos muestras (F).
  - Determinación del tamaño de muestra necesario para estimar una media
    o una proporción con un error máximo dado.
  - Interpolación lineal de valores críticos, replicando el método
    clásico de tablas impresas para quienes no tienen todos los grados de
    libertad tabulados.

Todo el cálculo numérico se apoya en SciPy; la representación simbólica
de las fórmulas y su integración vive en `symbolic_engine.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
from scipy import stats as sp_stats


# ======================================================================
# Distribuciones base: Z, t, Chi-cuadrada, F
# ======================================================================

@dataclass
class ProbabilityResult:
    distribucion: str
    parametros: dict
    valor_x: Optional[float]
    p_menor_igual: Optional[float]      # P(X <= x)
    p_mayor: Optional[float]            # P(X > x)


@dataclass
class RangeProbabilityResult:
    distribucion: str
    parametros: dict
    a: float
    b: float
    p_entre: float                      # P(a <= X <= b)


class SamplingDistributions:
    """
    Cálculo de probabilidades y valores críticos para las distribuciones
    muestrales más comunes en inferencia estadística, más un conjunto de
    calculadoras de inferencia (diferencia de medias, proporciones,
    varianza, tamaño de muestra) construidas sobre ellas.
    """

    # ------------------------------ Z --------------------------------- #
    @staticmethod
    def z_dist(mu: float = 0.0, sigma: float = 1.0):
        return sp_stats.norm(loc=mu, scale=sigma)

    @classmethod
    def z_probability(cls, x: float, mu: float = 0.0, sigma: float = 1.0) -> ProbabilityResult:
        dist = cls.z_dist(mu, sigma)
        p_menor = float(dist.cdf(x))
        return ProbabilityResult(
            distribucion="Z (Normal estándar)", parametros={"mu": mu, "sigma": sigma},
            valor_x=x, p_menor_igual=p_menor, p_mayor=1 - p_menor,
        )

    @classmethod
    def z_critical(cls, alpha: float, two_tailed: bool = True,
                    mu: float = 0.0, sigma: float = 1.0) -> float:
        dist = cls.z_dist(mu, sigma)
        return float(dist.ppf(1 - alpha / 2)) if two_tailed else float(dist.ppf(1 - alpha))

    # ------------------------------ t ---------------------------------- #
    @staticmethod
    def t_dist(df: float):
        return sp_stats.t(df=df)

    @classmethod
    def t_probability(cls, x: float, df: float) -> ProbabilityResult:
        dist = cls.t_dist(df)
        p_menor = float(dist.cdf(x))
        return ProbabilityResult(
            distribucion="t de Student", parametros={"df": df},
            valor_x=x, p_menor_igual=p_menor, p_mayor=1 - p_menor,
        )

    @classmethod
    def t_critical(cls, alpha: float, df: float, two_tailed: bool = True) -> float:
        dist = cls.t_dist(df)
        return float(dist.ppf(1 - alpha / 2)) if two_tailed else float(dist.ppf(1 - alpha))

    # --------------------------- Chi² ----------------------------------- #
    @staticmethod
    def chi2_dist(df: float):
        return sp_stats.chi2(df=df)

    @classmethod
    def chi2_probability(cls, x: float, df: float) -> ProbabilityResult:
        dist = cls.chi2_dist(df)
        p_menor = float(dist.cdf(x))
        return ProbabilityResult(
            distribucion="Chi-cuadrada", parametros={"df": df},
            valor_x=x, p_menor_igual=p_menor, p_mayor=1 - p_menor,
        )

    @classmethod
    def chi2_critical(cls, alpha: float, df: float, lower_tail: bool = False) -> float:
        dist = cls.chi2_dist(df)
        return float(dist.ppf(alpha if lower_tail else 1 - alpha))

    # ------------------------------ F ------------------------------------ #
    @staticmethod
    def f_dist(df1: float, df2: float):
        return sp_stats.f(dfn=df1, dfd=df2)

    @classmethod
    def f_probability(cls, x: float, df1: float, df2: float) -> ProbabilityResult:
        dist = cls.f_dist(df1, df2)
        p_menor = float(dist.cdf(x))
        return ProbabilityResult(
            distribucion="F de Fisher", parametros={"df1": df1, "df2": df2},
            valor_x=x, p_menor_igual=p_menor, p_mayor=1 - p_menor,
        )

    @classmethod
    def f_critical(cls, alpha: float, df1: float, df2: float) -> float:
        dist = cls.f_dist(df1, df2)
        return float(dist.ppf(1 - alpha))

    # ------------------------ utilidades comunes -------------------------- #
    @staticmethod
    def pdf_curve(dist, x_min: float, x_max: float, n_points: int = 400) -> Tuple[np.ndarray, np.ndarray]:
        """Devuelve (x, pdf(x)) para graficar la curva de densidad."""
        xs = np.linspace(x_min, x_max, n_points)
        ys = dist.pdf(xs)
        return xs, ys

    @staticmethod
    def probability_between(dist, a: float, b: float) -> float:
        """P(a <= X <= b) — área de probabilidad entre dos valores, para
        cualquier distribución 'congelada' de SciPy (norm, t, chi2, f)."""
        if a > b:
            a, b = b, a
        return float(dist.cdf(b) - dist.cdf(a))


# ======================================================================
# Diferencia de medias
# ======================================================================

@dataclass
class ResultadoDiferenciaMedias:
    metodo: str
    diferencia_medias: float
    error_estandar: float
    grados_libertad: Optional[float]
    valor_hipotetico: float
    estadistico: float
    p_menor_igual: float
    p_mayor: float


def mean_difference(x1: float, n1: int, s1: float,
                     x2: float, n2: int, s2: float,
                     sigma1: Optional[float] = None, sigma2: Optional[float] = None,
                     varianzas_iguales: bool = True,
                     valor_hipotetico: float = 0.0) -> ResultadoDiferenciaMedias:
    """
    Distribución muestral de (X̄1 - X̄2).

    - Si se dan sigma1 y sigma2 (varianzas poblacionales conocidas):
      distribución Z, EE = sqrt(sigma1²/n1 + sigma2²/n2).
    - Si no se dan, se usan las varianzas muestrales s1², s2² y:
        * varianzas_iguales=True  -> t con varianza combinada (pooled),
          df = n1 + n2 - 2.
        * varianzas_iguales=False -> t de Welch, df por Welch-Satterthwaite.
    """
    diferencia = x1 - x2

    if sigma1 is not None and sigma2 is not None:
        ee = math.sqrt(sigma1 ** 2 / n1 + sigma2 ** 2 / n2)
        estadistico = (diferencia - valor_hipotetico) / ee
        p_menor = float(sp_stats.norm.cdf(estadistico))
        return ResultadoDiferenciaMedias(
            "Z (varianzas poblacionales conocidas)", diferencia, ee, None,
            valor_hipotetico, estadistico, p_menor, 1 - p_menor,
        )

    if varianzas_iguales:
        sp2 = ((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2)
        ee = math.sqrt(sp2 * (1 / n1 + 1 / n2))
        df = n1 + n2 - 2
        metodo = "t de Student (varianzas iguales, agrupada / pooled)"
    else:
        ee = math.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)
        df = (s1 ** 2 / n1 + s2 ** 2 / n2) ** 2 / (
            (s1 ** 2 / n1) ** 2 / (n1 - 1) + (s2 ** 2 / n2) ** 2 / (n2 - 1)
        )
        metodo = "t de Welch (varianzas distintas)"

    estadistico = (diferencia - valor_hipotetico) / ee
    p_menor = float(sp_stats.t(df=df).cdf(estadistico))
    return ResultadoDiferenciaMedias(metodo, diferencia, ee, df, valor_hipotetico,
                                      estadistico, p_menor, 1 - p_menor)


# ======================================================================
# Proporción y diferencia de proporciones
# ======================================================================

@dataclass
class ResultadoProporcion:
    p: float
    n: int
    media: float
    error_estandar: float
    cumple_aproximacion_normal: bool
    p_hat: Optional[float]
    p_menor_igual: Optional[float]
    p_mayor: Optional[float]


def proportion(p: float, n: int, p_hat: Optional[float] = None) -> ResultadoProporcion:
    """Distribución muestral de p̂ (proporción muestral), aproximada por Normal(p, sqrt(p(1-p)/n))."""
    ee = math.sqrt(p * (1 - p) / n)
    cumple = (n * p >= 5) and (n * (1 - p) >= 5)
    p_menor = p_mayor = None
    if p_hat is not None:
        z = (p_hat - p) / ee
        p_menor = float(sp_stats.norm.cdf(z))
        p_mayor = 1 - p_menor
    return ResultadoProporcion(p, n, p, ee, cumple, p_hat, p_menor, p_mayor)


@dataclass
class ResultadoDiferenciaProporciones:
    p1: float
    n1: int
    p2: float
    n2: int
    diferencia: float
    error_estandar: float
    diferencia_hat: Optional[float]
    p_menor_igual: Optional[float]
    p_mayor: Optional[float]


def proportion_difference(p1: float, n1: int, p2: float, n2: int,
                           diferencia_hat: Optional[float] = None) -> ResultadoDiferenciaProporciones:
    """Distribución muestral de (p̂1 - p̂2), aproximada por Normal."""
    diferencia = p1 - p2
    ee = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    p_menor = p_mayor = None
    if diferencia_hat is not None:
        z = (diferencia_hat - diferencia) / ee
        p_menor = float(sp_stats.norm.cdf(z))
        p_mayor = 1 - p_menor
    return ResultadoDiferenciaProporciones(p1, n1, p2, n2, diferencia, ee, diferencia_hat, p_menor, p_mayor)


# ======================================================================
# Varianza muestral y razón de varianzas
# ======================================================================

@dataclass
class ResultadoVarianzaMuestral:
    n: int
    varianza_muestral: float
    varianza_poblacional: float
    grados_libertad: int
    estadistico_chi2: float
    p_menor_igual: float
    p_mayor: float


def sample_variance_distribution(n: int, s2: float, sigma2: float) -> ResultadoVarianzaMuestral:
    """Distribución muestral de la varianza: (n-1)s²/σ² ~ Chi-cuadrada(df=n-1)."""
    df = n - 1
    estadistico = (n - 1) * s2 / sigma2
    p_menor = float(sp_stats.chi2(df=df).cdf(estadistico))
    return ResultadoVarianzaMuestral(n, s2, sigma2, df, estadistico, p_menor, 1 - p_menor)


@dataclass
class ResultadoRazonVarianzas:
    s1_2: float
    n1: int
    s2_2: float
    n2: int
    grados_libertad1: int
    grados_libertad2: int
    estadistico_f: float
    p_menor_igual: float
    p_mayor: float


def variance_ratio(s1_2: float, n1: int, s2_2: float, n2: int) -> ResultadoRazonVarianzas:
    """Razón de varianzas de dos muestras: s1²/s2² ~ F(df1=n1-1, df2=n2-1) bajo H0: σ1²=σ2²."""
    df1, df2 = n1 - 1, n2 - 1
    estadistico = s1_2 / s2_2
    p_menor = float(sp_stats.f(dfn=df1, dfd=df2).cdf(estadistico))
    return ResultadoRazonVarianzas(s1_2, n1, s2_2, n2, df1, df2, estadistico, p_menor, 1 - p_menor)


# ======================================================================
# Tamaño de muestra
# ======================================================================

@dataclass
class ResultadoTamanoMuestra:
    objetivo: str          # 'media' | 'proporcion'
    confianza: float
    z: float
    error_maximo: float
    n_requerido: int
    detalle: dict


def sample_size_for_mean(confianza: float, sigma: float, error_maximo: float) -> ResultadoTamanoMuestra:
    """n necesario para estimar una media con un error máximo E, dado sigma (conocida o estimada)."""
    alpha = 1 - confianza
    z = float(sp_stats.norm.ppf(1 - alpha / 2))
    n = (z * sigma / error_maximo) ** 2
    return ResultadoTamanoMuestra("media", confianza, z, error_maximo, math.ceil(n),
                                   {"sigma": sigma, "n_exacto": n})


def sample_size_for_proportion(confianza: float, error_maximo: float,
                                p: float = 0.5) -> ResultadoTamanoMuestra:
    """n necesario para estimar una proporción con error máximo E. p=0.5 es el caso conservador
    (máxima varianza posible) cuando no se tiene una estimación previa de p."""
    alpha = 1 - confianza
    z = float(sp_stats.norm.ppf(1 - alpha / 2))
    n = (z ** 2 * p * (1 - p)) / error_maximo ** 2
    return ResultadoTamanoMuestra("proporcion", confianza, z, error_maximo, math.ceil(n),
                                   {"p": p, "n_exacto": n})


# ======================================================================
# Interpolación de valores críticos (método clásico de tablas impresas)
# ======================================================================

# Grados de libertad "estándar" que traen las tablas impresas de t y Chi²;
# para un df que no aparece exactamente, se interpola entre sus vecinos.
DF_TABLA_ESTANDAR: List[int] = list(range(1, 31)) + [40, 60, 120]


def interpolar_valor_critico(x0: float, y0: float, x1: float, y1: float, x_objetivo: float) -> float:
    """Interpolación lineal simple: dado (x0,y0) y (x1,y1), estima y en x_objetivo."""
    if x1 == x0:
        raise ValueError("x0 y x1 no pueden ser iguales para interpolar.")
    return y0 + (x_objetivo - x0) * (y1 - y0) / (x1 - x0)


@dataclass
class ResultadoInterpolacion:
    df_objetivo: float
    df_inferior: int
    valor_inferior: float
    df_superior: int
    valor_superior: float
    valor_interpolado: float
    valor_exacto: float  # calculado directamente con SciPy, para comparar


def interpolar_t_critico(df_objetivo: float, alpha: float, two_tailed: bool = True) -> ResultadoInterpolacion:
    """
    Replica el método clásico de leer una tabla t impresa: si df_objetivo no
    es uno de los grados de libertad tabulados, se toman el inmediato
    inferior y superior de DF_TABLA_ESTANDAR y se interpola linealmente.
    Se incluye también el valor exacto (SciPy) para contrastar el error
    de la interpolación.
    """
    inferiores = [d for d in DF_TABLA_ESTANDAR if d <= df_objetivo]
    superiores = [d for d in DF_TABLA_ESTANDAR if d >= df_objetivo]
    df_inf = max(inferiores) if inferiores else min(DF_TABLA_ESTANDAR)
    df_sup = min(superiores) if superiores else max(DF_TABLA_ESTANDAR)

    val_inf = SamplingDistributions.t_critical(alpha, df_inf, two_tailed)
    val_sup = SamplingDistributions.t_critical(alpha, df_sup, two_tailed)

    if df_inf == df_sup:
        interpolado = val_inf
    else:
        interpolado = interpolar_valor_critico(df_inf, val_inf, df_sup, val_sup, df_objetivo)

    exacto = SamplingDistributions.t_critical(alpha, df_objetivo, two_tailed)

    return ResultadoInterpolacion(df_objetivo, df_inf, val_inf, df_sup, val_sup, interpolado, exacto)
