"""
clt_simulation.py
-------------------
Simulación y verificación del Teorema del Límite Central (TLC): se genera
una población con una distribución arbitraria (uniforme, exponencial,
binomial, log-normal, o una columna real de los datos cargados por el
usuario) y se extraen repetidamente muestras de tamaño n, calculando su
estadístico (media, suma o proporción) para observar cómo la distribución
muestral tiende a la normalidad a medida que n crece.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import stats as sp_stats


@dataclass
class CLTResult:
    poblacion: np.ndarray
    muestras_estadistico: np.ndarray
    media_poblacional: float
    desv_poblacional: float
    media_muestral_teorica: float
    error_estandar_teorico: float
    media_muestral_empirica: float
    error_estandar_empirico: float
    shapiro_stat: float
    shapiro_p: float


class CLTSimulator:
    """Genera poblaciones sintéticas y simula el Teorema del Límite Central."""

    @staticmethod
    def generate_population(
        distribution: str = "uniforme",
        size: int = 100_000,
        random_state: Optional[int] = None,
        **params,
    ) -> np.ndarray:
        """
        Genera una población sintética con una distribución claramente NO
        normal, para evidenciar el efecto del TLC sobre la media muestral.

        distribution : 'uniforme' | 'exponencial' | 'binomial' | 'sesgada'
        """
        rng = np.random.default_rng(random_state)

        if distribution == "uniforme":
            low = params.get("low", 0.0)
            high = params.get("high", 10.0)
            return rng.uniform(low, high, size)

        elif distribution == "exponencial":
            scale = params.get("scale", 2.0)
            return rng.exponential(scale, size)

        elif distribution == "binomial":
            n = params.get("n", 10)
            p = params.get("p", 0.3)
            return rng.binomial(n, p, size).astype(float)

        elif distribution == "sesgada":
            # Log-normal: distribución claramente asimétrica ("de la vida real")
            sigma = params.get("sigma", 0.8)
            return rng.lognormal(mean=0.0, sigma=sigma, size=size)

        else:
            raise ValueError(f"Distribución '{distribution}' no reconocida.")

    @staticmethod
    def from_data(column) -> np.ndarray:
        """Usa una columna real de los datos cargados como 'población'."""
        return np.asarray(column, dtype=float)

    @classmethod
    def simulate(
        cls,
        population: np.ndarray,
        sample_size: int,
        n_samples: int = 1000,
        statistic: str = "media",  # 'media' | 'suma' | 'proporcion'
        random_state: Optional[int] = None,
    ) -> CLTResult:
        """
        Extrae 'n_samples' muestras (con reemplazo) de tamaño 'sample_size'
        desde 'population', calcula el estadístico elegido en cada una, y
        compara los resultados empíricos contra lo esperado por teoría.
        """
        if sample_size < 1:
            raise ValueError("sample_size debe ser >= 1.")

        rng = np.random.default_rng(random_state)
        N = len(population)

        muestras_stat = np.empty(n_samples)
        umbral = np.median(population) if statistic == "proporcion" else None

        for i in range(n_samples):
            idx = rng.integers(0, N, size=sample_size)
            muestra = population[idx]
            if statistic == "media":
                muestras_stat[i] = muestra.mean()
            elif statistic == "suma":
                muestras_stat[i] = muestra.sum()
            elif statistic == "proporcion":
                muestras_stat[i] = (muestra >= umbral).mean()
            else:
                raise ValueError(f"Estadístico '{statistic}' no reconocido.")

        media_pob = population.mean()
        desv_pob = population.std(ddof=0)

        if statistic == "media":
            media_teorica = media_pob
            ee_teorico = desv_pob / np.sqrt(sample_size)
        elif statistic == "suma":
            media_teorica = media_pob * sample_size
            ee_teorico = desv_pob * np.sqrt(sample_size)
        else:
            p_teorico = (population >= umbral).mean()
            media_teorica = p_teorico
            ee_teorico = np.sqrt(p_teorico * (1 - p_teorico) / sample_size)

        muestra_shapiro = muestras_stat if n_samples <= 5000 else \
            rng.choice(muestras_stat, 5000, replace=False)
        shapiro_stat, shapiro_p = sp_stats.shapiro(muestra_shapiro)

        return CLTResult(
            poblacion=population,
            muestras_estadistico=muestras_stat,
            media_poblacional=media_pob,
            desv_poblacional=desv_pob,
            media_muestral_teorica=media_teorica,
            error_estandar_teorico=ee_teorico,
            media_muestral_empirica=muestras_stat.mean(),
            error_estandar_empirico=muestras_stat.std(ddof=1),
            shapiro_stat=float(shapiro_stat),
            shapiro_p=float(shapiro_p),
        )
