"""
historial_tab.py
-------------------
Pestaña de historial: muestra, en orden cronológico, cada operación
realizada sobre los datos en la sesión actual (cargas, limpiezas,
cálculos estadísticos, muestreos, cálculos de distribuciones,
simulaciones del TLC...). Se actualiza automáticamente cada vez que
cualquier otra pestaña registra una operación en `AppState`, y es lo que
se guarda —junto con los datos— al usar "Guardar sesión".
"""

from __future__ import annotations

import pandas as pd

from PyQt6.QtWidgets import QWidget, QVBoxLayout, QLabel, QTableView, QPushButton, QHBoxLayout, QMessageBox

from gui.app_state import AppState
from gui.widgets.pandas_model import PandasModel


class HistorialTab(QWidget):
    """Quinta/sexta pestaña: bitácora de todo lo realizado con los datos."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self.app_state.historial_actualizado.connect(self._refrescar)
        self._build_ui()
        self._refrescar()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        barra = QHBoxLayout()
        barra.addWidget(QLabel(
            "Registro de todas las operaciones realizadas en esta sesión. "
            "Se guarda junto con los datos al usar Archivo → Guardar sesión."
        ))
        barra.addStretch()
        self.btn_limpiar = QPushButton("🗑️ Limpiar historial")
        self.btn_limpiar.clicked.connect(self._on_limpiar)
        barra.addWidget(self.btn_limpiar)
        layout.addLayout(barra)

        self.tabla = QTableView()
        self.modelo = PandasModel()
        self.tabla.setModel(self.modelo)
        layout.addWidget(self.tabla, stretch=1)

        self.lbl_resumen = QLabel("0 operaciones registradas.")
        layout.addWidget(self.lbl_resumen)

    def _refrescar(self) -> None:
        filas = [
            {
                "marca_tiempo": e.marca_tiempo,
                "categoria": e.categoria,
                "operacion": e.operacion,
                "detalle": e.detalle,
            }
            for e in self.app_state.historial
        ]
        df = pd.DataFrame(filas, columns=["marca_tiempo", "categoria", "operacion", "detalle"])
        self.modelo.set_dataframe(df)
        self.lbl_resumen.setText(f"{len(df)} operación(es) registrada(s).")

    def _on_limpiar(self) -> None:
        if not self.app_state.historial:
            return
        respuesta = QMessageBox.question(
            self, "Limpiar historial",
            "¿Borrar todo el historial de operaciones de esta sesión? "
            "Los datos cargados no se ven afectados.",
        )
        if respuesta == QMessageBox.StandardButton.Yes:
            self.app_state.limpiar_historial()
