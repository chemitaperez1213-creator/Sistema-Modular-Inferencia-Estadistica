"""
sampling.py
------------
Algoritmos de muestreo sobre un DataFrame de Pandas.

Probabilístico:
    - Aleatorio simple
    - Sistemático
    - Estratificado
    - Por conglomerados

No probabilístico:
    - Por conveniencia
    - Por cuotas
"""

from __future__ import annotations

from typing import Optional, Dict

import numpy as np
import pandas as pd


class SamplingError(Exception):
    """Errores relacionados con parámetros de muestreo inválidos."""


# Tamaño máximo permitido para una muestra (y para el total de filas de todas las réplicas).
MAX_TAMANO_MUESTRA = 1_000_000
MAX_FILAS_TOTALES = 20_000_000


class SamplingEngine:
    """Implementa los distintos métodos de muestreo sobre un DataFrame."""

    # ========================= PROBABILÍSTICO ========================= #

    @staticmethod
    def simple_random(df: pd.DataFrame, n: Optional[int] = None,
                       frac: Optional[float] = None,
                       replace: bool = False,
                       random_state: Optional[int] = None) -> pd.DataFrame:
        """Muestreo aleatorio simple: cada elemento tiene igual probabilidad de selección."""
        if n is None and frac is None:
            raise SamplingError("Debe especificarse 'n' o 'frac'.")
        if n is not None and n > MAX_TAMANO_MUESTRA:
            raise SamplingError(f"n={n} excede el máximo permitido ({MAX_TAMANO_MUESTRA:,}).")
        if n is not None and n > len(df) and not replace:
            raise SamplingError(
                f"n={n} excede el tamaño de la población ({len(df)}) sin reemplazo. "
                "Active «Expandir con reemplazo» para generar una muestra mayor que la población."
            )
        muestra = df.sample(n=n, frac=frac, replace=replace, random_state=random_state)
        return muestra.reset_index(drop=False).rename(columns={"index": "indice_original"})

    @staticmethod
    def systematic(df: pd.DataFrame, n: int,
                    random_state: Optional[int] = None,
                    expandir: bool = False) -> pd.DataFrame:
        """
        Muestreo sistemático: se calcula un intervalo k = N/n, se elige un
        punto de inicio aleatorio dentro del primer intervalo, y luego se
        seleccionan elementos cada k posiciones.
        """
        N = len(df)
        limite = MAX_TAMANO_MUESTRA if expandir else N
        if n <= 0 or n > limite:
            raise SamplingError(f"n debe estar entre 1 y {limite:,}.")

        # Con expandir=True y n > N el intervalo k = N/n es < 1: el recorrido
        # sistemático vuelve a pasar por los mismos elementos (muestra expandida).
        k = N / n
        if k < 1 and not expandir:
            raise SamplingError("El tamaño de muestra solicitado supera el intervalo posible.")

        rng = np.random.default_rng(random_state)
        inicio = rng.uniform(0, k)
        indices = np.minimum((inicio + np.arange(n) * k).astype(np.int64), N - 1)  # protección de límite

        muestra = df.iloc[indices].copy()
        muestra.insert(0, "indice_original", indices)
        return muestra.reset_index(drop=True)

    @staticmethod
    def stratified(df: pd.DataFrame, strata_column: str,
                    n: Optional[int] = None, frac: Optional[float] = None,
                    allocation: str = "proportional",  # 'proportional' | 'equal'
                    random_state: Optional[int] = None,
                    expandir: bool = False) -> pd.DataFrame:
        """
        Muestreo estratificado: divide la población en estratos según
        'strata_column' y extrae una submuestra de cada estrato.

        allocation='proportional' -> cada estrato aporta una muestra
            proporcional a su tamaño relativo en la población.
        allocation='equal' -> se extrae (aprox.) el mismo número de
            elementos de cada estrato.
        """
        if strata_column not in df.columns:
            raise SamplingError(f"La columna '{strata_column}' no existe en el DataFrame.")
        if n is None and frac is None:
            raise SamplingError("Debe especificarse 'n' (tamaño total) o 'frac'.")

        if n is not None and n > MAX_TAMANO_MUESTRA:
            raise SamplingError(f"n={n} excede el máximo permitido ({MAX_TAMANO_MUESTRA:,}).")
        N = len(df)
        grupos = df.groupby(strata_column, group_keys=False)
        estratos = list(grupos.groups.keys())

        if frac is not None:
            partes = [g.sample(frac=frac, random_state=random_state) for _, g in grupos]
            muestra = pd.concat(partes)
        else:
            if allocation == "proportional":
                partes = []
                for _, g in grupos:
                    n_estrato = max(1, round(n * len(g) / N))
                    if not expandir:
                        n_estrato = min(n_estrato, len(g))
                    partes.append(g.sample(n=n_estrato, replace=expandir and n_estrato > len(g),
                                           random_state=random_state))
                muestra = pd.concat(partes)
            elif allocation == "equal":
                n_por_estrato = max(1, n // len(estratos))
                partes = []
                for _, g in grupos:
                    n_estrato = n_por_estrato if expandir else min(n_por_estrato, len(g))
                    partes.append(g.sample(n=n_estrato, replace=expandir and n_estrato > len(g),
                                           random_state=random_state))
                muestra = pd.concat(partes)
            else:
                raise SamplingError("allocation debe ser 'proportional' o 'equal'.")

        return muestra.reset_index(drop=False).rename(columns={"index": "indice_original"})

    @staticmethod
    def cluster(df: pd.DataFrame, cluster_column: str, n_clusters: int,
                sub_sample_frac: Optional[float] = None,
                random_state: Optional[int] = None) -> pd.DataFrame:
        """
        Muestreo por conglomerados: se seleccionan aleatoriamente
        'n_clusters' grupos (conglomerados) definidos por 'cluster_column'.
        Por defecto se incluyen TODOS los elementos de los conglomerados
        elegidos (una etapa). Si se especifica 'sub_sample_frac', se extrae
        además una submuestra dentro de cada conglomerado (dos etapas).
        """
        if cluster_column not in df.columns:
            raise SamplingError(f"La columna '{cluster_column}' no existe en el DataFrame.")

        conglomerados = df[cluster_column].dropna().unique().tolist()
        if n_clusters <= 0 or n_clusters > len(conglomerados):
            raise SamplingError(f"n_clusters debe estar entre 1 y {len(conglomerados)}.")

        rng = np.random.default_rng(random_state)
        seleccionados = rng.choice(conglomerados, size=n_clusters, replace=False)

        muestra = df[df[cluster_column].isin(seleccionados)].copy()

        if sub_sample_frac is not None:
            muestra = muestra.groupby(cluster_column, group_keys=False).apply(
                lambda g: g.sample(frac=sub_sample_frac, random_state=random_state)
            )

        return muestra.reset_index(drop=False).rename(columns={"index": "indice_original"})

    # ======================= NO PROBABILÍSTICO ======================== #

    @staticmethod
    def convenience(df: pd.DataFrame, n: int, expandir: bool = False) -> pd.DataFrame:
        """
        Muestreo por conveniencia: se seleccionan los primeros 'n'
        elementos disponibles, sin aleatorización. Sirve como referencia
        académica de muestreo NO probabilístico (mayor riesgo de sesgo).
        """
        limite = MAX_TAMANO_MUESTRA if expandir else len(df)
        if n <= 0 or n > limite:
            raise SamplingError(f"n debe estar entre 1 y {limite:,}.")
        if n <= len(df):
            muestra = df.head(n).copy()
            muestra.insert(0, "indice_original", muestra.index)
            return muestra.reset_index(drop=True)
        # Expansión: se recorre la población en orden, repitiéndola cíclicamente.
        posiciones = np.arange(n) % len(df)
        muestra = df.iloc[posiciones].copy()
        muestra.insert(0, "indice_original", df.index[posiciones])
        return muestra.reset_index(drop=True)

    @staticmethod
    def quota(df: pd.DataFrame, quota_column: str, quotas: Dict[str, int],
               random_state: Optional[int] = None,
               expandir: bool = False) -> pd.DataFrame:
        """
        Muestreo por cuotas: el investigador fija cuántos elementos tomar
        de cada categoría de 'quota_column', vía el diccionario 'quotas'
        (ej. {"Norte": 20, "Sur": 15}). La selección dentro de cada cuota
        es aleatoria, pero el criterio de cuánto tomar de cada grupo es
        subjetivo/no probabilístico por diseño.
        """
        if quota_column not in df.columns:
            raise SamplingError(f"La columna '{quota_column}' no existe en el DataFrame.")

        partes = []
        for categoria, cantidad in quotas.items():
            subgrupo = df[df[quota_column] == categoria]
            if not expandir:
                cantidad = min(cantidad, len(subgrupo))
            if cantidad > 0 and len(subgrupo) > 0:
                partes.append(subgrupo.sample(n=cantidad, replace=expandir and cantidad > len(subgrupo),
                                              random_state=random_state))
        if not partes:
            raise SamplingError("Ninguna cuota pudo satisfacerse con los datos disponibles.")

        muestra = pd.concat(partes)
        return muestra.reset_index(drop=False).rename(columns={"index": "indice_original"})

    # ===================== MÚLTIPLES MUESTRAS (réplicas) ==================== #

    METODOS_DISPONIBLES = (
        "aleatorio_simple", "sistematico", "estratificado",
        "conglomerados", "conveniencia", "cuotas",
    )

    @classmethod
    def generar_multiples_muestras(
        cls, metodo: str, df: pd.DataFrame, num_muestras: int,
        base_random_state: int = 42, **kwargs,
    ) -> pd.DataFrame:
        """
        Ejecuta el método de muestreo indicado 'num_muestras' veces sobre
        la misma población, usando una semilla distinta y determinista en
        cada repetición (base_random_state + i), y devuelve todas las
        réplicas concatenadas en un único DataFrame con una columna
        adicional 'muestra_n' (1..num_muestras) que identifica a cuál
        repetición pertenece cada fila. Esto permite, además de fijar el
        tamaño de cada muestra (parámetro 'n' dentro de kwargs), controlar
        cuántas muestras independientes se desean generar.

        metodo : uno de METODOS_DISPONIBLES.
        kwargs : parámetros propios del método elegido (n, strata_column,
                 allocation, cluster_column, n_clusters, quota_column,
                 quotas, etc.), sin incluir 'random_state' (se genera
                 automáticamente para cada réplica).
        """
        if num_muestras < 1:
            raise SamplingError("num_muestras debe ser >= 1.")
        if metodo not in cls.METODOS_DISPONIBLES:
            raise SamplingError(
                f"Método '{metodo}' no reconocido. Opciones: {cls.METODOS_DISPONIBLES}"
            )
        n_pedido = kwargs.get("n")
        if n_pedido is not None and n_pedido > MAX_TAMANO_MUESTRA:
            raise SamplingError(f"n={n_pedido:,} excede el máximo permitido ({MAX_TAMANO_MUESTRA:,}).")
        if n_pedido is not None and n_pedido * num_muestras > MAX_FILAS_TOTALES:
            raise SamplingError(
                f"{num_muestras} muestras de n={n_pedido:,} sumarían {n_pedido * num_muestras:,} filas; "
                f"el máximo total es {MAX_FILAS_TOTALES:,}. Reduzca n o el número de muestras."
            )

        despachador = {
            "aleatorio_simple": cls.simple_random,
            "sistematico": cls.systematic,
            "estratificado": cls.stratified,
            "conglomerados": cls.cluster,
            "conveniencia": lambda df, **kw: cls.convenience(df, kw.get("n"), expandir=kw.get("expandir", False)),
            "cuotas": cls.quota,
        }
        funcion = despachador[metodo]

        # Camino rápido (vectorizado) para el aleatorio simple con n fijo:
        # mismos índices que df.sample(random_state=base+i), sin crear un
        # DataFrame por réplica (imprescindible con cientos de miles de muestras).
        if metodo == "aleatorio_simple" and kwargs.get("n") is not None and kwargs.get("frac") is None:
            n_f = int(kwargs["n"]); replace = bool(kwargs.get("replace", False))
            if n_f > len(df) and not replace:
                raise SamplingError(
                    f"n={n_f} excede el tamaño de la población ({len(df)}) sin reemplazo. "
                    "Active «Expandir con reemplazo» para generar una muestra mayor que la población."
                )
            N = len(df)
            pos = np.empty(num_muestras * n_f, dtype=np.int64)
            for i in range(num_muestras):
                rs = np.random.RandomState(base_random_state + i)
                pos[i * n_f:(i + 1) * n_f] = rs.choice(N, size=n_f, replace=replace)
            out = df.iloc[pos].reset_index(drop=False).rename(columns={"index": "indice_original"})
            out.insert(0, "muestra_n", np.repeat(np.arange(1, num_muestras + 1), n_f))
            return out

        replicas = []
        for i in range(num_muestras):
            if metodo == "conveniencia":
                # La conveniencia es determinista (siempre toma los primeros
                # n); no acepta random_state.
                muestra_i = funcion(df, **kwargs)
            else:
                muestra_i = funcion(df, random_state=base_random_state + i, **kwargs)
            muestra_i = muestra_i.copy()
            muestra_i.insert(0, "muestra_n", i + 1)
            replicas.append(muestra_i)

        return pd.concat(replicas, ignore_index=True)
