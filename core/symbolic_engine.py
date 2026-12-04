"""
symbolic_engine.py
--------------------
Representación simbólica (SymPy) de las funciones de densidad de las
distribuciones muestrales del sistema, y planteamiento + resolución de la
integral definida que representa una probabilidad como área bajo la
curva:

    P(a <= X <= b) = ∫[a, b] f(x) dx

Para la distribución Normal se intenta además la forma cerrada (vía la
función error, erf), que SymPy resuelve con rapidez. Para t, Chi-cuadrada
y F —cuya forma cerrada no es elemental y puede ser costosa o no converger
al resolverla simbólicamente— se muestra la integral planteada y su valor
numérico por cuadratura, que es exacto para fines prácticos y coincide
con el resultado de SciPy (ver core/distributions.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp

x = sp.symbols("x", real=True)
mu, sigma = sp.symbols("mu sigma", real=True)


@dataclass
class ResultadoSimbolico:
    distribucion: str
    formula_fx: str            # f(x) en notación de texto
    formula_fx_latex: str      # f(x) en LaTeX (para mostrarla formateada)
    integral_planteada: str    # la integral definida, sin resolver
    resultado_simbolico: Optional[str]  # forma cerrada, si se pudo obtener
    resultado_numerico: float  # valor numérico de la integral (siempre disponible)


class SymbolicDistributions:
    """Construye f(x) simbólicamente para cada distribución y la integra entre dos límites."""

    @staticmethod
    def _pdf_normal() -> sp.Expr:
        return (1 / (sigma * sp.sqrt(2 * sp.pi))) * sp.exp(-((x - mu) ** 2) / (2 * sigma ** 2))

    @staticmethod
    def _pdf_t(df: int) -> sp.Expr:
        nu = sp.Integer(df)
        coef = sp.gamma((nu + 1) / 2) / (sp.sqrt(nu * sp.pi) * sp.gamma(nu / 2))
        return coef * (1 + x ** 2 / nu) ** (-(nu + 1) / 2)

    @staticmethod
    def _pdf_chi2(df: int) -> sp.Expr:
        k = sp.Integer(df)
        return (1 / (2 ** (k / 2) * sp.gamma(k / 2))) * x ** (k / 2 - 1) * sp.exp(-x / 2)

    @staticmethod
    def _pdf_f(df1: int, df2: int) -> sp.Expr:
        d1, d2 = sp.Integer(df1), sp.Integer(df2)
        num = sp.sqrt((d1 * x) ** d1 * d2 ** d2 / (d1 * x + d2) ** (d1 + d2))
        return num / (x * sp.beta(d1 / 2, d2 / 2))

    @classmethod
    def integrar(cls, distribucion: str, a: float, b: float, **params) -> ResultadoSimbolico:
        """
        distribucion: 'z' | 't' | 'chi2' | 'f'
        params: mu, sigma (para 'z'); df (para 't'/'chi2'); df1, df2 (para 'f')
        """
        if distribucion == "z":
            expr = cls._pdf_normal().subs({mu: params.get("mu", 0), sigma: params.get("sigma", 1)})
            nombre = "Normal estándar (Z)"
        elif distribucion == "t":
            expr = cls._pdf_t(params["df"])
            nombre = f"t de Student (df={params['df']})"
        elif distribucion == "chi2":
            expr = cls._pdf_chi2(params["df"])
            nombre = f"Chi-cuadrada (df={params['df']})"
        elif distribucion == "f":
            expr = cls._pdf_f(params["df1"], params["df2"])
            nombre = f"F de Fisher (df1={params['df1']}, df2={params['df2']})"
        else:
            raise ValueError(f"Distribución '{distribucion}' no reconocida.")

        integral = sp.Integral(expr, (x, a, b))
        resultado_numerico = float(integral.evalf())

        resultado_simbolico: Optional[str] = None
        if distribucion == "z":
            # Solo la Normal tiene forma cerrada elemental (erf) y se resuelve
            # rápido; en t/chi2/F se evita .doit() porque puede ser muy lento.
            try:
                resultado_simbolico = str(integral.doit())
            except Exception:
                resultado_simbolico = None

        return ResultadoSimbolico(
            distribucion=nombre,
            formula_fx=str(expr),
            formula_fx_latex=sp.latex(expr),
            integral_planteada=str(integral),
            resultado_simbolico=resultado_simbolico,
            resultado_numerico=resultado_numerico,
        )
