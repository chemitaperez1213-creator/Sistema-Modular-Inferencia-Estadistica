"""
app_state.py
-------------
Estado compartido de la aplicación: mantiene el DataFrame actualmente
cargado y el historial de operaciones realizadas sobre él, y emite
señales cada vez que cualquiera de los dos cambia, para que todas las
pestañas de la GUI se actualicen automáticamente (patrón Observer vía
señales de Qt). Esto es lo que permite que el sistema sea *modular*: cada
pestaña se suscribe a los cambios sin conocer a las demás.

También centraliza el guardado y la carga de "sesiones" (los datos
activos + el historial completo de lo que se hizo con ellos), delegando
la serialización a core.session_manager.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from datetime import datetime
from typing import Optional, List

import pandas as pd
from PyQt6.QtCore import QObject, pyqtSignal

from core.session_manager import guardar_sesion, cargar_sesion, SessionError


@dataclass
class EntradaHistorial:
    categoria: str               # ej. 'Datos', 'Estadística descriptiva', 'Muestreo', ...
    operacion: str                # ej. 'Cargar archivo', 'Diferencia de medias', ...
    detalle: str = ""
    marca_tiempo: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


class AppState(QObject):
    """Estado global compartido entre las pestañas de la GUI."""

    # Se emite cada vez que el DataFrame activo cambia (carga, limpieza o
    # restauración desde una sesión guardada)
    datos_actualizados = pyqtSignal(pd.DataFrame)
    # Se emite cada vez que se agrega una entrada al historial, o se
    # reemplaza por completo (al cargar una sesión)
    historial_actualizado = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._df: Optional[pd.DataFrame] = None
        self._ruta: Optional[str] = None
        self.historial: List[EntradaHistorial] = []

    # ------------------------------------------------------------------ #
    # Datos activos
    # ------------------------------------------------------------------ #
    @property
    def df(self) -> Optional[pd.DataFrame]:
        return self._df

    @property
    def ruta(self) -> Optional[str]:
        return self._ruta

    def set_data(self, df: pd.DataFrame, ruta: Optional[str] = None) -> None:
        self._df = df
        self._ruta = ruta
        self.datos_actualizados.emit(df)

    def has_data(self) -> bool:
        return self._df is not None and not self._df.empty

    # ------------------------------------------------------------------ #
    # Historial de operaciones
    # ------------------------------------------------------------------ #
    def log_operacion(self, categoria: str, operacion: str, detalle: str = "") -> None:
        """Registra una operación realizada (llamado desde cualquier pestaña)."""
        self.historial.append(EntradaHistorial(categoria=categoria, operacion=operacion, detalle=detalle))
        self.historial_actualizado.emit()

    def limpiar_historial(self) -> None:
        self.historial.clear()
        self.historial_actualizado.emit()

    # ------------------------------------------------------------------ #
    # Guardar / cargar sesión completa (datos + historial)
    # ------------------------------------------------------------------ #
    def guardar_sesion(self, path: str) -> None:
        if not self.has_data() and not self.historial:
            raise SessionError("No hay datos ni historial; no hay nada que guardar todavía.")
        # Los módulos de estimación pueden usarse con datos capturados a mano (sin dataset
        # cargado): en ese caso se guarda un DataFrame vacío junto con el historial.
        df = self._df if self.has_data() else pd.DataFrame()
        historial_dicts = [asdict(e) for e in self.historial]
        guardar_sesion(path, df, historial_dicts, ruta_origen=self._ruta)

    def cargar_sesion(self, path: str) -> None:
        sesion = cargar_sesion(path)
        self._ruta = sesion.ruta_origen
        self.historial = [EntradaHistorial(**e) for e in sesion.historial]
        self._df = sesion.dataframe
        self.datos_actualizados.emit(self._df)
        self.historial_actualizado.emit()
