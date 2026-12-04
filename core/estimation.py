"""
estimation.py
---------------
Motor de estimación de parámetros (Módulo 2). Sin dependencias de GUI.

Cubre estimación puntual e intervalos de confianza (bilateral, cota
inferior o cota superior) para:

  - Media (σ conocida -> Z;  σ desconocida -> t de Student)
  - Diferencia de medias (Z, t con varianza agrupada, t de Welch)
  - Proporción (Wald y Wilson)
  - Diferencia de proporciones (Wald)
  - Varianza y desviación estándar (Chi-cuadrada)
  - Razón de varianzas (F de Fisher)

Y el cálculo del tamaño de muestra óptimo para estimar:

  - Una media, una proporción, una diferencia de medias y una
    diferencia de proporciones, con corrección opcional por población
    finita.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from scipy import stats as sp_stats


class EstimacionError(ValueError):
    """Entradas inválidas para un cálculo de estimación."""


TIPOS_INTERVALO = ("bilateral", "cota inferior", "cota superior")


# ======================================================================
# Utilidades
# ======================================================================

def _validar_confianza(confianza: float) -> None:
    if not (0 < confianza < 1):
        raise EstimacionError("El nivel de confianza debe estar entre 0 y 1 (ej. 0.95).")


def _validar_tipo(tipo: str) -> None:
    if tipo not in TIPOS_INTERVALO:
        raise EstimacionError(f"Tipo de intervalo no válido: {tipo!r}.")


def _cola(confianza: float, tipo: str) -> float:
    """Probabilidad que se deja en la cola usada para el valor crítico."""
    alpha = 1 - confianza
    return alpha / 2 if tipo == "bilateral" else alpha


def _ensamblar(centro: float, margen: float, tipo: str) -> Tuple[float, float]:
    """Arma (inferior, superior) a partir de estimador ± margen según el tipo."""
    if tipo == "bilateral":
        return centro - margen, centro + margen
    if tipo == "cota inferior":
        return centro - margen, math.inf
    return -math.inf, centro + margen


def _validar_n(n: float, minimo: int, nombre: str = "n") -> None:
    if n < minimo:
        raise EstimacionError(f"{nombre} debe ser al menos {minimo}.")


@dataclass
class ResultadoIC:
    """Resultado genérico de un intervalo de confianza."""
    parametro: str
    metodo: str
    confianza: float
    tipo: str
    estimacion_puntual: float
    inferior: float
    superior: float
    error_estandar: Optional[float] = None
    valor_critico: Optional[object] = None      # float o tupla (inf, sup)
    margen_error: Optional[float] = None
    grados_libertad: Optional[object] = None
    detalle: Dict[str, float] = field(default_factory=dict)

    def intervalo_texto(self, decimales: int = 4) -> str:
        def f(x):
            if x == math.inf:
                return "+∞"
            if x == -math.inf:
                return "-∞"
            return f"{x:.{decimales}f}"
        izq = "(" if self.inferior == -math.inf else "["
        der = ")" if self.superior == math.inf else "]"
        return f"{izq}{f(self.inferior)} ; {f(self.superior)}{der}"


# ======================================================================
# Media
# ======================================================================

def ic_media(media: float, n: int, confianza: float = 0.95, tipo: str = "bilateral",
             sigma: Optional[float] = None, s: Optional[float] = None) -> ResultadoIC:
    """
    IC para la media poblacional μ.
      - Con `sigma` (σ conocida): Z,  x̄ ± z·σ/√n
      - Con `s` (σ desconocida):  t,  x̄ ± t(n-1)·s/√n
    """
    _validar_confianza(confianza)
    _validar_tipo(tipo)
    _validar_n(n, 2, "n")
    cola = _cola(confianza, tipo)

    if sigma is not None:
        if sigma <= 0:
            raise EstimacionError("σ debe ser positiva.")
        ee = sigma / math.sqrt(n)
        crit = float(sp_stats.norm.ppf(1 - cola))
        metodo, gl = "Z (σ conocida)", None
    else:
        if s is None or s < 0:
            raise EstimacionError("Indique σ (conocida) o la desviación estándar muestral s ≥ 0.")
        ee = s / math.sqrt(n)
        gl = n - 1
        crit = float(sp_stats.t.ppf(1 - cola, gl))
        metodo = "t de Student (σ desconocida)"

    margen = crit * ee
    inf, sup = _ensamblar(media, margen, tipo)
    return ResultadoIC("Media (μ)", metodo, confianza, tipo, media, inf, sup,
                       ee, crit, margen, gl, {"n": n})


# ======================================================================
# Diferencia de medias
# ======================================================================

def ic_diferencia_medias(x1: float, n1: int, x2: float, n2: int,
                          confianza: float = 0.95, tipo: str = "bilateral",
                          sigma1: Optional[float] = None, sigma2: Optional[float] = None,
                          s1: Optional[float] = None, s2: Optional[float] = None,
                          varianzas_iguales: bool = True) -> ResultadoIC:
    """
    IC para μ1 - μ2.
      - σ1 y σ2 conocidas: Z
      - Desconocidas e iguales: t con varianza agrupada (gl = n1+n2-2)
      - Desconocidas y distintas: t de Welch (gl de Welch-Satterthwaite)
    """
    _validar_confianza(confianza)
    _validar_tipo(tipo)
    _validar_n(n1, 2, "n1")
    _validar_n(n2, 2, "n2")
    cola = _cola(confianza, tipo)
    dif = x1 - x2

    if sigma1 is not None and sigma2 is not None:
        if sigma1 <= 0 or sigma2 <= 0:
            raise EstimacionError("σ1 y σ2 deben ser positivas.")
        ee = math.sqrt(sigma1 ** 2 / n1 + sigma2 ** 2 / n2)
        crit = float(sp_stats.norm.ppf(1 - cola))
        metodo, gl = "Z (σ1 y σ2 conocidas)", None
    else:
        if s1 is None or s2 is None or s1 < 0 or s2 < 0:
            raise EstimacionError("Indique σ1 y σ2 (conocidas) o s1 y s2 (muestrales).")
        if varianzas_iguales:
            sp2 = ((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2)
            ee = math.sqrt(sp2 * (1 / n1 + 1 / n2))
            gl = n1 + n2 - 2
            metodo = "t de Student (varianzas iguales, agrupada)"
        else:
            v1, v2 = s1 ** 2 / n1, s2 ** 2 / n2
            ee = math.sqrt(v1 + v2)
            if ee == 0:
                raise EstimacionError("Ambas desviaciones son 0: no se puede estimar el error estándar.")
            gl = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
            metodo = "t de Welch (varianzas distintas)"
        crit = float(sp_stats.t.ppf(1 - cola, gl))

    margen = crit * ee
    inf, sup = _ensamblar(dif, margen, tipo)
    return ResultadoIC("Diferencia de medias (μ1 - μ2)", metodo, confianza, tipo, dif,
                       inf, sup, ee, crit, margen, gl, {"n1": n1, "n2": n2, "x1": x1, "x2": x2})


# ======================================================================
# Proporción
# ======================================================================

def ic_proporcion(x: int, n: int, confianza: float = 0.95, tipo: str = "bilateral",
                  metodo: str = "wald") -> ResultadoIC:
    """
    IC para una proporción p, con x éxitos en n ensayos.
      - 'wald':   p̂ ± z·√(p̂(1-p̂)/n)   (método clásico de libro)
      - 'wilson': intervalo de Wilson (mejor cobertura con n pequeño o p̂ extremo)
    """
    _validar_confianza(confianza)
    _validar_tipo(tipo)
    _validar_n(n, 1, "n")
    if not (0 <= x <= n):
        raise EstimacionError("El número de éxitos x debe estar entre 0 y n.")
    if metodo not in ("wald", "wilson"):
        raise EstimacionError("Método debe ser 'wald' o 'wilson'.")

    p_hat = x / n
    z = float(sp_stats.norm.ppf(1 - _cola(confianza, tipo)))
    ee = math.sqrt(p_hat * (1 - p_hat) / n)
    cumple = (n * p_hat >= 5) and (n * (1 - p_hat) >= 5)

    if metodo == "wald":
        margen = z * ee
        inf, sup = _ensamblar(p_hat, margen, tipo)
        inf, sup = max(inf, 0.0), min(sup, 1.0)
        nombre = "Wald (aproximación normal)"
    else:
        denom = 1 + z ** 2 / n
        centro = (p_hat + z ** 2 / (2 * n)) / denom
        margen = z * math.sqrt(p_hat * (1 - p_hat) / n + z ** 2 / (4 * n ** 2)) / denom
        inf, sup = _ensamblar(centro, margen, tipo)
        inf, sup = max(inf, 0.0), min(sup, 1.0)
        nombre = "Wilson"

    # Para cotas unilaterales, el extremo "libre" es 0 o 1, no ∓∞
    if tipo == "cota inferior":
        sup = 1.0
    elif tipo == "cota superior":
        inf = 0.0

    return ResultadoIC("Proporción (p)", nombre, confianza, tipo, p_hat, inf, sup,
                       ee, z, margen, None,
                       {"x": x, "n": n, "aprox_normal_valida": float(cumple)})


# ======================================================================
# Diferencia de proporciones
# ======================================================================

def ic_diferencia_proporciones(x1: int, n1: int, x2: int, n2: int,
                                confianza: float = 0.95, tipo: str = "bilateral") -> ResultadoIC:
    """IC (Wald) para p1 - p2."""
    _validar_confianza(confianza)
    _validar_tipo(tipo)
    _validar_n(n1, 1, "n1")
    _validar_n(n2, 1, "n2")
    if not (0 <= x1 <= n1) or not (0 <= x2 <= n2):
        raise EstimacionError("Los éxitos deben estar entre 0 y el tamaño de su muestra.")

    p1, p2 = x1 / n1, x2 / n2
    dif = p1 - p2
    ee = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = float(sp_stats.norm.ppf(1 - _cola(confianza, tipo)))
    margen = z * ee
    inf, sup = _ensamblar(dif, margen, tipo)
    inf, sup = (max(inf, -1.0), min(sup, 1.0))
    cumple = all(v >= 5 for v in (n1 * p1, n1 * (1 - p1), n2 * p2, n2 * (1 - p2)))
    return ResultadoIC("Diferencia de proporciones (p1 - p2)", "Wald (aproximación normal)",
                       confianza, tipo, dif, inf, sup, ee, z, margen, None,
                       {"p1": p1, "p2": p2, "aprox_normal_valida": float(cumple)})


# ======================================================================
# Varianza y desviación estándar
# ======================================================================

def ic_varianza(s2: float, n: int, confianza: float = 0.95, tipo: str = "bilateral") -> ResultadoIC:
    """
    IC para σ² usando (n-1)s²/σ² ~ χ²(n-1):
        [ (n-1)s²/χ²_{α/2} ;  (n-1)s²/χ²_{1-α/2} ]
    La desviación estándar se obtiene sacando raíz a los extremos.
    """
    _validar_confianza(confianza)
    _validar_tipo(tipo)
    _validar_n(n, 2, "n")
    if s2 <= 0:
        raise EstimacionError("La varianza muestral debe ser positiva.")

    gl = n - 1
    cola = _cola(confianza, tipo)
    chi_sup = float(sp_stats.chi2.ppf(1 - cola, gl))   # valor que deja `cola` a la derecha
    chi_inf = float(sp_stats.chi2.ppf(cola, gl))       # valor que deja `cola` a la izquierda

    if tipo == "bilateral":
        inf, sup = gl * s2 / chi_sup, gl * s2 / chi_inf
        crit = (chi_inf, chi_sup)
    elif tipo == "cota inferior":
        inf, sup = gl * s2 / chi_sup, math.inf
        crit = chi_sup
    else:
        inf, sup = 0.0, gl * s2 / chi_inf
        crit = chi_inf

    res = ResultadoIC("Varianza (σ²)", "Chi-cuadrada", confianza, tipo, s2, inf, sup,
                      None, crit, None, gl,
                      {"n": n, "s": math.sqrt(s2),
                       "sd_inferior": math.sqrt(inf), "sd_superior": math.sqrt(sup) if sup != math.inf else math.inf})
    return res


# ======================================================================
# Razón de varianzas
# ======================================================================

def ic_razon_varianzas(s1_2: float, n1: int, s2_2: float, n2: int,
                        confianza: float = 0.95, tipo: str = "bilateral") -> ResultadoIC:
    """
    IC para σ1²/σ2² usando (s1²/s2²)·(σ2²/σ1²) ~ F(n1-1, n2-1):
        [ (s1²/s2²)/F_{α/2}(n1-1,n2-1) ;  (s1²/s2²)·F_{α/2}(n2-1,n1-1) ]
    """
    _validar_confianza(confianza)
    _validar_tipo(tipo)
    _validar_n(n1, 2, "n1")
    _validar_n(n2, 2, "n2")
    if s1_2 <= 0 or s2_2 <= 0:
        raise EstimacionError("Ambas varianzas muestrales deben ser positivas.")

    g1, g2 = n1 - 1, n2 - 1
    razon = s1_2 / s2_2
    cola = _cola(confianza, tipo)
    f_g1_g2 = float(sp_stats.f.ppf(1 - cola, g1, g2))   # F_{cola}(g1, g2)
    f_g2_g1 = float(sp_stats.f.ppf(1 - cola, g2, g1))   # F_{cola}(g2, g1)

    if tipo == "bilateral":
        inf, sup = razon / f_g1_g2, razon * f_g2_g1
        crit = (1 / f_g2_g1, f_g1_g2)
    elif tipo == "cota inferior":
        inf, sup = razon / f_g1_g2, math.inf
        crit = f_g1_g2
    else:
        inf, sup = 0.0, razon * f_g2_g1
        crit = 1 / f_g2_g1          # valor crítico inferior de F(g1, g2)

    return ResultadoIC("Razón de varianzas (σ1²/σ2²)", "F de Fisher", confianza, tipo, razon,
                       inf, sup, None, crit, None, (g1, g2),
                       {"n1": n1, "n2": n2, "s1_2": s1_2, "s2_2": s2_2})


# ======================================================================
# Tamaño de muestra óptimo
# ======================================================================

@dataclass
class ResultadoTamano:
    objetivo: str
    confianza: float
    z: float
    error_maximo: float
    n_exacto: float
    n_requerido: int                 # por grupo
    n_total: int                     # n_requerido * número de grupos
    n_corregido_finita: Optional[int] = None
    poblacion: Optional[int] = None
    supuestos: Dict[str, float] = field(default_factory=dict)
    formula: str = ""


def _z_bilateral(confianza: float) -> float:
    _validar_confianza(confianza)
    return float(sp_stats.norm.ppf(1 - (1 - confianza) / 2))


def _validar_error(e: float) -> None:
    if e <= 0:
        raise EstimacionError("El error máximo (E) debe ser positivo.")


def _aplicar_finita(n0: float, N: Optional[int]) -> Optional[int]:
    """Corrección por población finita: n = n0 / (1 + (n0-1)/N)."""
    if N is None:
        return None
    if N < 2:
        raise EstimacionError("El tamaño de población N debe ser al menos 2.")
    return math.ceil(n0 / (1 + (n0 - 1) / N))


def tamano_media(confianza: float, sigma: float, error: float,
                 poblacion: Optional[int] = None) -> ResultadoTamano:
    """n = (z·σ / E)²"""
    _validar_error(error)
    if sigma <= 0:
        raise EstimacionError("σ debe ser positiva.")
    z = _z_bilateral(confianza)
    n0 = (z * sigma / error) ** 2
    n = math.ceil(n0)
    return ResultadoTamano("Media", confianza, z, error, n0, n, n,
                           _aplicar_finita(n0, poblacion), poblacion, {"sigma": sigma},
                           "n = (z·σ / E)²")


def tamano_proporcion(confianza: float, error: float, p: float = 0.5,
                      poblacion: Optional[int] = None) -> ResultadoTamano:
    """n = z²·p(1-p) / E²  (p = 0.5 es el caso conservador)."""
    _validar_error(error)
    if not (0 < p < 1):
        raise EstimacionError("p debe estar entre 0 y 1 (excluidos).")
    z = _z_bilateral(confianza)
    n0 = z ** 2 * p * (1 - p) / error ** 2
    n = math.ceil(n0)
    return ResultadoTamano("Proporción", confianza, z, error, n0, n, n,
                           _aplicar_finita(n0, poblacion), poblacion, {"p": p},
                           "n = z²·p(1-p) / E²")


def tamano_diferencia_medias(confianza: float, sigma1: float, sigma2: float, error: float) -> ResultadoTamano:
    """Muestras iguales n1 = n2 = n:  n = z²(σ1² + σ2²) / E²"""
    _validar_error(error)
    if sigma1 <= 0 or sigma2 <= 0:
        raise EstimacionError("σ1 y σ2 deben ser positivas.")
    z = _z_bilateral(confianza)
    n0 = z ** 2 * (sigma1 ** 2 + sigma2 ** 2) / error ** 2
    n = math.ceil(n0)
    return ResultadoTamano("Diferencia de medias", confianza, z, error, n0, n, 2 * n,
                           None, None, {"sigma1": sigma1, "sigma2": sigma2},
                           "n1 = n2 = z²(σ1² + σ2²) / E²")


def tamano_diferencia_proporciones(confianza: float, error: float,
                                    p1: float = 0.5, p2: float = 0.5) -> ResultadoTamano:
    """Muestras iguales n1 = n2 = n:  n = z²[p1(1-p1) + p2(1-p2)] / E²"""
    _validar_error(error)
    if not (0 < p1 < 1) or not (0 < p2 < 1):
        raise EstimacionError("p1 y p2 deben estar entre 0 y 1 (excluidos).")
    z = _z_bilateral(confianza)
    n0 = z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / error ** 2
    n = math.ceil(n0)
    return ResultadoTamano("Diferencia de proporciones", confianza, z, error, n0, n, 2 * n,
                           None, None, {"p1": p1, "p2": p2},
                           "n1 = n2 = z²[p1(1-p1) + p2(1-p2)] / E²")
