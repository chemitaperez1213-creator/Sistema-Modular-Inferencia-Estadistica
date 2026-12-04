"""
distributions_tab.py
----------------------
Pestaña de distribuciones muestrales. Reúne, bajo un selector de
"herramienta", todas las calculadoras de inferencia construidas sobre
las distribuciones Z, t, Chi-cuadrada y F:

  1. Distribución individual (Z / t / Chi² / F) — punto, rango y crítico
  2. Diferencia de medias
  3. Proporción muestral
  4. Diferencia de proporciones
  5. Varianza muestral (Chi²)
  6. Razón de varianzas (F)
  7. Tamaño de muestra
  8. Fórmula e integración simbólica (SymPy)
  9. Interpolación de valores críticos

El panel izquierdo cambia según la herramienta elegida; el resultado de
texto y el gráfico de la derecha son compartidos por todas ellas.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QFormLayout, QPushButton, QLabel, QComboBox,
    QDoubleSpinBox, QSpinBox, QSplitter, QGroupBox, QTextEdit, QStackedWidget,
    QCheckBox
)
from PyQt6.QtCore import Qt

from core.distributions import (
    SamplingDistributions, mean_difference, proportion, proportion_difference,
    sample_variance_distribution, variance_ratio, sample_size_for_mean,
    sample_size_for_proportion, interpolar_t_critico,
)
from core.symbolic_engine import SymbolicDistributions
from gui.app_state import AppState
from gui.widgets.mpl_canvas import MplCanvas
from gui.theme import theme


def _fmt(v: float) -> str:
    """Valor de corte con precisión suficiente para considerarlo exacto (10 decimales)."""
    return f"{float(v):.10f}"


HERRAMIENTAS = [
    "Distribución individual (Z / t / χ² / F)",
    "Diferencia de medias",
    "Proporción muestral",
    "Diferencia de proporciones",
    "Varianza muestral (χ²)",
    "Razón de varianzas (F)",
    "Tamaño de muestra",
    "Fórmula e integración simbólica",
    "Interpolación de valores críticos",
]


class DistributionsTab(QWidget):
    """Cuarta pestaña: distribuciones muestrales y calculadoras de inferencia."""

    def __init__(self, app_state: AppState, parent=None):
        super().__init__(parent)
        self.app_state = app_state
        self._build_ui()

    # ================================================================== #
    # Construcción general
    # ================================================================== #
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        panel_izq = QWidget()
        v = QVBoxLayout(panel_izq)
        v.addWidget(QLabel("Herramienta:"))
        self.combo_herramienta = QComboBox()
        self.combo_herramienta.addItems(HERRAMIENTAS)
        self.combo_herramienta.currentIndexChanged.connect(self._on_herramienta_cambiada)
        v.addWidget(self.combo_herramienta)

        self.stack_herramientas = QStackedWidget()
        self.stack_herramientas.addWidget(self._build_panel_individual())
        self.stack_herramientas.addWidget(self._build_panel_diferencia_medias())
        self.stack_herramientas.addWidget(self._build_panel_proporcion())
        self.stack_herramientas.addWidget(self._build_panel_diferencia_proporciones())
        self.stack_herramientas.addWidget(self._build_panel_varianza_muestral())
        self.stack_herramientas.addWidget(self._build_panel_razon_varianzas())
        self.stack_herramientas.addWidget(self._build_panel_tamano_muestra())
        self.stack_herramientas.addWidget(self._build_panel_simbolico())
        self.stack_herramientas.addWidget(self._build_panel_interpolacion())
        v.addWidget(self.stack_herramientas)
        v.addStretch()
        splitter.addWidget(panel_izq)

        panel_der = QWidget()
        v2 = QVBoxLayout(panel_der)
        self.txt_resultado = QTextEdit()
        self.txt_resultado.setReadOnly(True)
        self.txt_resultado.setMaximumHeight(200)
        v2.addWidget(self.txt_resultado)
        self.canvas = MplCanvas(self, width=6, height=4)
        v2.addWidget(self.canvas, stretch=1)
        splitter.addWidget(panel_der)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        layout.addWidget(splitter)

    def _on_herramienta_cambiada(self, idx: int) -> None:
        self.stack_herramientas.setCurrentIndex(idx)
        self.txt_resultado.clear()
        self.canvas.clear()
        self.canvas.redraw()

    def _log(self, herramienta: str, detalle: str) -> None:
        self.app_state.log_operacion("Distribuciones muestrales", herramienta, detalle)

    # ================================================================== #
    # 1. Distribución individual (Z / t / Chi² / F)
    # ================================================================== #
    def _build_panel_individual(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        v.addWidget(QLabel("Distribución:"))
        self.combo_dist = QComboBox()
        self.combo_dist.addItems(["Z (Normal estándar)", "t de Student", "Chi-cuadrada", "F de Fisher"])
        self.combo_dist.currentIndexChanged.connect(self._actualizar_parametros_visibles)
        v.addWidget(self.combo_dist)

        self.stack_parametros = QStackedWidget()

        w_z = QWidget(); f_z = QFormLayout(w_z)
        self.spin_mu = QDoubleSpinBox(); self.spin_mu.setRange(-1e6, 1e6); self.spin_mu.setValue(0.0)
        self.spin_sigma = QDoubleSpinBox(); self.spin_sigma.setRange(1e-6, 1e6); self.spin_sigma.setValue(1.0)
        f_z.addRow("μ (media):", self.spin_mu)
        f_z.addRow("σ (desviación estándar):", self.spin_sigma)
        self.stack_parametros.addWidget(w_z)

        w_t = QWidget(); f_t = QFormLayout(w_t)
        self.spin_df_t = QSpinBox(); self.spin_df_t.setRange(1, 100000); self.spin_df_t.setValue(10)
        f_t.addRow("Grados de libertad:", self.spin_df_t)
        self.stack_parametros.addWidget(w_t)

        w_chi2 = QWidget(); f_chi2 = QFormLayout(w_chi2)
        self.spin_df_chi2 = QSpinBox(); self.spin_df_chi2.setRange(1, 100000); self.spin_df_chi2.setValue(5)
        f_chi2.addRow("Grados de libertad:", self.spin_df_chi2)
        self.stack_parametros.addWidget(w_chi2)

        w_f = QWidget(); f_f = QFormLayout(w_f)
        self.spin_df1_f = QSpinBox(); self.spin_df1_f.setRange(1, 100000); self.spin_df1_f.setValue(5)
        self.spin_df2_f = QSpinBox(); self.spin_df2_f.setRange(1, 100000); self.spin_df2_f.setValue(10)
        f_f.addRow("gl numerador (df1):", self.spin_df1_f)
        f_f.addRow("gl denominador (df2):", self.spin_df2_f)
        self.stack_parametros.addWidget(w_f)

        v.addWidget(self.stack_parametros)

        grupo_calc = QGroupBox("Probabilidad puntual")
        form_calc = QFormLayout()
        self.spin_x = QDoubleSpinBox(); self.spin_x.setRange(-1e6, 1e6); self.spin_x.setValue(1.96)
        form_calc.addRow("Valor x:", self.spin_x)
        self.btn_calcular = QPushButton("Σ Calcular P(X ≤ x)")
        self.btn_calcular.clicked.connect(self._on_calcular_puntual)
        form_calc.addRow(self.btn_calcular)
        grupo_calc.setLayout(form_calc)
        v.addWidget(grupo_calc)

        grupo_rango = QGroupBox("Probabilidad en un rango")
        form_rango = QFormLayout()
        self.spin_a = QDoubleSpinBox(); self.spin_a.setRange(-1e6, 1e6); self.spin_a.setValue(-1.0)
        self.spin_b = QDoubleSpinBox(); self.spin_b.setRange(-1e6, 1e6); self.spin_b.setValue(1.0)
        form_rango.addRow("Límite inferior (a):", self.spin_a)
        form_rango.addRow("Límite superior (b):", self.spin_b)
        self.btn_calcular_rango = QPushButton("∫ Calcular P(a ≤ X ≤ b)")
        self.btn_calcular_rango.clicked.connect(self._on_calcular_rango)
        form_rango.addRow(self.btn_calcular_rango)
        grupo_rango.setLayout(form_rango)
        v.addWidget(grupo_rango)

        grupo_critico = QGroupBox("Valor crítico")
        form_crit = QFormLayout()
        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.0001, 0.5); self.spin_alpha.setSingleStep(0.01); self.spin_alpha.setValue(0.05)
        form_crit.addRow("α (nivel de significancia):", self.spin_alpha)
        self.combo_cola = QComboBox()
        self.combo_cola.addItems([
            "Cola derecha (α a la derecha)",
            "Cola izquierda (α a la izquierda)",
            "Dos colas (α/2 en cada lado)",
        ])
        form_crit.addRow("Zona crítica:", self.combo_cola)
        self.btn_critico = QPushButton("⚡ Calcular valor crítico")
        self.btn_critico.clicked.connect(self._on_critico)
        form_crit.addRow(self.btn_critico)
        grupo_critico.setLayout(form_crit)
        v.addWidget(grupo_critico)

        v.addStretch()
        self._actualizar_parametros_visibles(0)
        return w

    def _actualizar_parametros_visibles(self, idx: int) -> None:
        self.stack_parametros.setCurrentIndex(idx)

    def _dist_actual(self):
        opcion = self.combo_dist.currentText()
        if opcion.startswith("Z"):
            dist = SamplingDistributions.z_dist(self.spin_mu.value(), self.spin_sigma.value())
            rango = (self.spin_mu.value() - 4 * self.spin_sigma.value(),
                      self.spin_mu.value() + 4 * self.spin_sigma.value())
            return opcion, dist, rango
        elif opcion.startswith("t"):
            df = self.spin_df_t.value()
            dist = SamplingDistributions.t_dist(df)
            return opcion, dist, (-4.0, 4.0)
        elif opcion.startswith("Chi"):
            df = self.spin_df_chi2.value()
            dist = SamplingDistributions.chi2_dist(df)
            return opcion, dist, (0.0, float(dist.ppf(0.999)))
        else:
            df1, df2 = self.spin_df1_f.value(), self.spin_df2_f.value()
            dist = SamplingDistributions.f_dist(df1, df2)
            return opcion, dist, (0.0, float(dist.ppf(0.999)))

    def _on_calcular_puntual(self) -> None:
        nombre, dist, (xmin, xmax) = self._dist_actual()
        x = self.spin_x.value()
        p_menor = float(dist.cdf(x))
        self.txt_resultado.setPlainText(
            f"Distribución: {nombre}\n"
            f"P(X ≤ {x}) = {p_menor:.6f}\n"
            f"P(X > {x}) = {1 - p_menor:.6f}"
        )
        self._graficar_area(dist, xmin, xmax, mascara=lambda xs: xs <= x, marcas=[x])
        self._log("Probabilidad puntual", f"{nombre}, x={x}, P(X≤x)={p_menor:.4f}")

    def _on_calcular_rango(self) -> None:
        nombre, dist, (xmin, xmax) = self._dist_actual()
        a, b = self.spin_a.value(), self.spin_b.value()
        if a > b:
            a, b = b, a
        p_entre = SamplingDistributions.probability_between(dist, a, b)
        self.txt_resultado.setPlainText(
            f"Distribución: {nombre}\n"
            f"P({a} ≤ X ≤ {b}) = {p_entre:.6f}"
        )
        self._graficar_area(dist, xmin, xmax, mascara=lambda xs: (xs >= a) & (xs <= b), marcas=[a, b])
        self._log("Probabilidad en un rango", f"{nombre}, a={a}, b={b}, P={p_entre:.4f}")

    def _on_critico(self) -> None:
        nombre, dist, (xmin, xmax) = self._dist_actual()
        alpha = self.spin_alpha.value()
        cola = self.combo_cola.currentIndex()
        if cola == 0:
            c = float(dist.ppf(1 - alpha))
            texto = (f"Valor crítico (cola derecha) para α = {alpha}:\n"
                     f"   x_crítico = {_fmt(c)}\n"
                     f"P(X > x_crítico) = {alpha}     P(X ≤ x_crítico) = {1 - alpha:.4f}")
            mascara, marcas, detalle = (lambda xs: xs >= c), [c], f"cola derecha, valor crítico={c:.6f}"
        elif cola == 1:
            c = float(dist.ppf(alpha))
            texto = (f"Valor crítico (cola izquierda) para α = {alpha}:\n"
                     f"   x_crítico = {_fmt(c)}\n"
                     f"P(X < x_crítico) = {alpha}     P(X ≥ x_crítico) = {1 - alpha:.4f}")
            mascara, marcas, detalle = (lambda xs: xs <= c), [c], f"cola izquierda, valor crítico={c:.6f}"
        else:
            lo, hi = float(dist.ppf(alpha / 2)), float(dist.ppf(1 - alpha / 2))
            texto = (f"Valores críticos (dos colas) para α = {alpha} (α/2 = {alpha / 2:g} en cada cola):\n"
                     f"   x_inferior = {_fmt(lo)}\n"
                     f"   x_superior = {_fmt(hi)}\n"
                     f"P(x_inferior ≤ X ≤ x_superior) = {1 - alpha:.4f}")
            mascara, marcas, detalle = (lambda xs: (xs <= lo) | (xs >= hi)), [lo, hi], \
                f"dos colas, valores críticos={lo:.6f} y {hi:.6f}"
        self.txt_resultado.setPlainText(f"Distribución: {nombre}\n{texto}")
        self._graficar_area(dist, xmin, xmax, mascara=mascara, marcas=marcas)
        self._log("Valor crítico", f"{nombre}, α={alpha}, {detalle}")

    def _graficar_area(self, dist, xmin, xmax, mascara, marcas) -> None:
        """
        Dibuja la densidad con el área sombreada y, en cada punto donde el
        área «corta», marca la línea vertical, el punto sobre la curva y el
        valor exacto de x (también se agrega al cuadro de resultados).
        """
        marcas = [float(m) for m in marcas]
        margen = 0.15 * (xmax - xmin)
        for m in marcas:                      # que el corte siempre quede dentro del dibujo
            if m < xmin:
                xmin = m - margen
            if m > xmax:
                xmax = m + margen

        self.canvas.clear()
        ax = self.canvas.axes
        xs = np.linspace(xmin, xmax, 800)
        ys = dist.pdf(xs)
        ax.plot(xs, ys, color="#4C72B0", linewidth=2)
        ax.fill_between(xs, ys, where=mascara(xs), interpolate=True, color="#4C72B0", alpha=0.3)

        caja = theme.colores_figura()["ax_bg"]
        for i, marca in enumerate(marcas):
            y_m = float(dist.pdf(marca))
            ax.axvline(marca, color="#C44E52", linestyle="--", linewidth=1.5, label=f"Corte: x = {_fmt(marca)}")
            ax.plot([marca], [y_m], "o", color="#C44E52", zorder=5)
            ax.annotate(
                f"x = {_fmt(marca)}", (marca, y_m), textcoords="offset points",
                xytext=(10, 14 + 18 * (i % 2)), fontsize=9, color="#C44E52",
                bbox=dict(boxstyle="round,pad=0.3", fc=caja, ec="#C44E52", alpha=0.95),
                arrowprops=dict(arrowstyle="-", color="#C44E52", lw=0.8),
            )
        ax.set_title("Función de densidad de probabilidad")
        ax.set_xlabel("x"); ax.set_ylabel("f(x)")
        if marcas:
            ax.legend(loc="best", fontsize=9)
            etiqueta = "Valor exacto de corte" if len(marcas) == 1 else "Valores exactos de corte"
            self.txt_resultado.append(f"\n{etiqueta} en la gráfica:  " + "   |   ".join(f"x = {_fmt(m)}" for m in marcas))
        self.canvas.redraw()

    # ================================================================== #
    # 2. Diferencia de medias
    # ================================================================== #
    def _build_panel_diferencia_medias(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        grupo1 = QGroupBox("Muestra 1")
        f1 = QFormLayout()
        self.dm_x1 = QDoubleSpinBox(); self.dm_x1.setRange(-1e9, 1e9); self.dm_x1.setValue(52.1)
        self.dm_n1 = QSpinBox(); self.dm_n1.setRange(2, 1000000); self.dm_n1.setValue(15)
        self.dm_s1 = QDoubleSpinBox(); self.dm_s1.setRange(0.0001, 1e9); self.dm_s1.setValue(6.2)
        f1.addRow("Media (x̄₁):", self.dm_x1)
        f1.addRow("Tamaño (n₁):", self.dm_n1)
        f1.addRow("Desv. estándar (s₁):", self.dm_s1)
        grupo1.setLayout(f1)
        v.addWidget(grupo1)

        grupo2 = QGroupBox("Muestra 2")
        f2 = QFormLayout()
        self.dm_x2 = QDoubleSpinBox(); self.dm_x2.setRange(-1e9, 1e9); self.dm_x2.setValue(48.3)
        self.dm_n2 = QSpinBox(); self.dm_n2.setRange(2, 1000000); self.dm_n2.setValue(12)
        self.dm_s2 = QDoubleSpinBox(); self.dm_s2.setRange(0.0001, 1e9); self.dm_s2.setValue(5.8)
        f2.addRow("Media (x̄₂):", self.dm_x2)
        f2.addRow("Tamaño (n₂):", self.dm_n2)
        f2.addRow("Desv. estándar (s₂):", self.dm_s2)
        grupo2.setLayout(f2)
        v.addWidget(grupo2)

        grupo3 = QGroupBox("Supuestos")
        f3 = QFormLayout()
        self.dm_chk_sigma_conocida = QCheckBox("Las desviaciones anteriores son poblacionales (σ conocida) → usar Z")
        f3.addRow(self.dm_chk_sigma_conocida)
        self.dm_combo_varianzas = QComboBox()
        self.dm_combo_varianzas.addItems(["Varianzas iguales (pooled)", "Varianzas distintas (Welch)"])
        f3.addRow("Si se usa t:", self.dm_combo_varianzas)
        self.dm_valor_hip = QDoubleSpinBox(); self.dm_valor_hip.setRange(-1e9, 1e9); self.dm_valor_hip.setValue(0.0)
        f3.addRow("Diferencia hipotética (μ₁-μ₂):", self.dm_valor_hip)
        grupo3.setLayout(f3)
        v.addWidget(grupo3)

        self.btn_dm_calcular = QPushButton("Σ Calcular diferencia de medias")
        self.btn_dm_calcular.clicked.connect(self._on_calcular_diferencia_medias)
        v.addWidget(self.btn_dm_calcular)
        v.addStretch()
        return w

    def _on_calcular_diferencia_medias(self) -> None:
        sigma1 = self.dm_s1.value() if self.dm_chk_sigma_conocida.isChecked() else None
        sigma2 = self.dm_s2.value() if self.dm_chk_sigma_conocida.isChecked() else None
        r = mean_difference(
            x1=self.dm_x1.value(), n1=self.dm_n1.value(), s1=self.dm_s1.value(),
            x2=self.dm_x2.value(), n2=self.dm_n2.value(), s2=self.dm_s2.value(),
            sigma1=sigma1, sigma2=sigma2,
            varianzas_iguales=(self.dm_combo_varianzas.currentIndex() == 0),
            valor_hipotetico=self.dm_valor_hip.value(),
        )
        df_txt = f"{r.grados_libertad:.2f}" if r.grados_libertad is not None else "—"
        self.txt_resultado.setPlainText(
            f"Método: {r.metodo}\n"
            f"Diferencia observada (x̄₁-x̄₂): {r.diferencia_medias:.4f}\n"
            f"Error estándar: {r.error_estandar:.4f}   Grados de libertad: {df_txt}\n"
            f"Estadístico: {r.estadistico:.4f}\n"
            f"P(X ≤ estadístico) = {r.p_menor_igual:.6f}   P(X > estadístico) = {r.p_mayor:.6f}"
        )
        if r.grados_libertad is None:
            dist = sp_stats.norm()
        else:
            dist = sp_stats.t(df=r.grados_libertad)
        self._graficar_area(dist, -4, 4, mascara=lambda xs: xs <= r.estadistico, marcas=[r.estadistico])
        self._log("Diferencia de medias", f"{r.metodo}, diff={r.diferencia_medias:.4f}, estadístico={r.estadistico:.4f}")

    # ================================================================== #
    # 3. Proporción muestral
    # ================================================================== #
    def _build_panel_proporcion(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.pr_p = QDoubleSpinBox(); self.pr_p.setRange(0.0001, 0.9999); self.pr_p.setDecimals(4); self.pr_p.setValue(0.40)
        self.pr_n = QSpinBox(); self.pr_n.setRange(1, 10000000); self.pr_n.setValue(150)
        form.addRow("Proporción poblacional (p):", self.pr_p)
        form.addRow("Tamaño de muestra (n):", self.pr_n)
        self.pr_chk_evaluar = QCheckBox("Evaluar una proporción muestral observada (p̂)")
        self.pr_chk_evaluar.setChecked(True)
        form.addRow(self.pr_chk_evaluar)
        self.pr_p_hat = QDoubleSpinBox(); self.pr_p_hat.setRange(0.0, 1.0); self.pr_p_hat.setDecimals(4); self.pr_p_hat.setValue(0.46)
        form.addRow("p̂ observada:", self.pr_p_hat)
        v.addLayout(form)

        self.btn_pr_calcular = QPushButton("Σ Calcular distribución de p̂")
        self.btn_pr_calcular.clicked.connect(self._on_calcular_proporcion)
        v.addWidget(self.btn_pr_calcular)
        v.addStretch()
        return w

    def _on_calcular_proporcion(self) -> None:
        p_hat = self.pr_p_hat.value() if self.pr_chk_evaluar.isChecked() else None
        r = proportion(p=self.pr_p.value(), n=self.pr_n.value(), p_hat=p_hat)
        texto = (
            f"Media de p̂: {r.media:.4f}   Error estándar: {r.error_estandar:.4f}\n"
            f"¿Cumple aproximación normal? (np≥5 y n(1-p)≥5): "
            f"{'Sí' if r.cumple_aproximacion_normal else 'No — la aproximación normal puede no ser adecuada'}\n"
        )
        if p_hat is not None:
            texto += f"p̂ = {p_hat}   →   P(p̂ ≤ {p_hat}) = {r.p_menor_igual:.6f}   P(p̂ > {p_hat}) = {r.p_mayor:.6f}"
        self.txt_resultado.setPlainText(texto)

        dist = sp_stats.norm(loc=r.media, scale=r.error_estandar)
        xmin, xmax = r.media - 4 * r.error_estandar, r.media + 4 * r.error_estandar
        if p_hat is not None:
            self._graficar_area(dist, xmin, xmax, mascara=lambda xs: xs <= p_hat, marcas=[p_hat])
        else:
            self._graficar_area(dist, xmin, xmax, mascara=lambda xs: xs <= r.media, marcas=[r.media])
        self._log("Proporción muestral", f"p={self.pr_p.value()}, n={self.pr_n.value()}, p̂={p_hat}")

    # ================================================================== #
    # 4. Diferencia de proporciones
    # ================================================================== #
    def _build_panel_diferencia_proporciones(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.dp_p1 = QDoubleSpinBox(); self.dp_p1.setRange(0.0001, 0.9999); self.dp_p1.setDecimals(4); self.dp_p1.setValue(0.40)
        self.dp_n1 = QSpinBox(); self.dp_n1.setRange(1, 10000000); self.dp_n1.setValue(150)
        self.dp_p2 = QDoubleSpinBox(); self.dp_p2.setRange(0.0001, 0.9999); self.dp_p2.setDecimals(4); self.dp_p2.setValue(0.35)
        self.dp_n2 = QSpinBox(); self.dp_n2.setRange(1, 10000000); self.dp_n2.setValue(130)
        form.addRow("p₁:", self.dp_p1)
        form.addRow("n₁:", self.dp_n1)
        form.addRow("p₂:", self.dp_p2)
        form.addRow("n₂:", self.dp_n2)
        self.dp_chk_evaluar = QCheckBox("Evaluar una diferencia observada (p̂₁-p̂₂)")
        self.dp_chk_evaluar.setChecked(True)
        form.addRow(self.dp_chk_evaluar)
        self.dp_diferencia_hat = QDoubleSpinBox(); self.dp_diferencia_hat.setRange(-1.0, 1.0); self.dp_diferencia_hat.setDecimals(4); self.dp_diferencia_hat.setValue(0.08)
        form.addRow("(p̂₁-p̂₂) observada:", self.dp_diferencia_hat)
        v.addLayout(form)

        self.btn_dp_calcular = QPushButton("Σ Calcular distribución de (p̂₁-p̂₂)")
        self.btn_dp_calcular.clicked.connect(self._on_calcular_diferencia_proporciones)
        v.addWidget(self.btn_dp_calcular)
        v.addStretch()
        return w

    def _on_calcular_diferencia_proporciones(self) -> None:
        dif_hat = self.dp_diferencia_hat.value() if self.dp_chk_evaluar.isChecked() else None
        r = proportion_difference(
            p1=self.dp_p1.value(), n1=self.dp_n1.value(),
            p2=self.dp_p2.value(), n2=self.dp_n2.value(),
            diferencia_hat=dif_hat,
        )
        texto = f"Diferencia esperada (p₁-p₂): {r.diferencia:.4f}   Error estándar: {r.error_estandar:.4f}\n"
        if dif_hat is not None:
            texto += (f"(p̂₁-p̂₂) observada = {dif_hat}   →   "
                      f"P(X ≤ {dif_hat}) = {r.p_menor_igual:.6f}   P(X > {dif_hat}) = {r.p_mayor:.6f}")
        self.txt_resultado.setPlainText(texto)

        dist = sp_stats.norm(loc=r.diferencia, scale=r.error_estandar)
        xmin, xmax = r.diferencia - 4 * r.error_estandar, r.diferencia + 4 * r.error_estandar
        marca = dif_hat if dif_hat is not None else r.diferencia
        self._graficar_area(dist, xmin, xmax, mascara=lambda xs: xs <= marca, marcas=[marca])
        self._log("Diferencia de proporciones", f"p1={self.dp_p1.value()}, p2={self.dp_p2.value()}, diff_hat={dif_hat}")

    # ================================================================== #
    # 5. Varianza muestral (Chi²)
    # ================================================================== #
    def _build_panel_varianza_muestral(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.vm_n = QSpinBox(); self.vm_n.setRange(2, 10000000); self.vm_n.setValue(20)
        self.vm_s2 = QDoubleSpinBox(); self.vm_s2.setRange(0.0001, 1e9); self.vm_s2.setValue(25.0)
        self.vm_sigma2 = QDoubleSpinBox(); self.vm_sigma2.setRange(0.0001, 1e9); self.vm_sigma2.setValue(20.0)
        form.addRow("Tamaño de muestra (n):", self.vm_n)
        form.addRow("Varianza muestral (s²):", self.vm_s2)
        form.addRow("Varianza poblacional supuesta (σ²):", self.vm_sigma2)
        v.addLayout(form)

        self.btn_vm_calcular = QPushButton("Σ Calcular distribución de la varianza")
        self.btn_vm_calcular.clicked.connect(self._on_calcular_varianza_muestral)
        v.addWidget(self.btn_vm_calcular)
        v.addStretch()
        return w

    def _on_calcular_varianza_muestral(self) -> None:
        r = sample_variance_distribution(n=self.vm_n.value(), s2=self.vm_s2.value(), sigma2=self.vm_sigma2.value())
        self.txt_resultado.setPlainText(
            f"(n-1)·s²/σ² ~ Chi-cuadrada(df={r.grados_libertad})\n"
            f"Estadístico χ² = {r.estadistico_chi2:.4f}\n"
            f"P(χ² ≤ {r.estadistico_chi2:.4f}) = {r.p_menor_igual:.6f}   "
            f"P(χ² > {r.estadistico_chi2:.4f}) = {r.p_mayor:.6f}"
        )
        dist = sp_stats.chi2(df=r.grados_libertad)
        self._graficar_area(dist, 0, float(dist.ppf(0.999)),
                             mascara=lambda xs: xs <= r.estadistico_chi2, marcas=[r.estadistico_chi2])
        self._log("Varianza muestral", f"n={r.n}, s²={r.varianza_muestral}, σ²={r.varianza_poblacional}, χ²={r.estadistico_chi2:.4f}")

    # ================================================================== #
    # 6. Razón de varianzas (F)
    # ================================================================== #
    def _build_panel_razon_varianzas(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.rv_s1 = QDoubleSpinBox(); self.rv_s1.setRange(0.0001, 1e9); self.rv_s1.setValue(30.0)
        self.rv_n1 = QSpinBox(); self.rv_n1.setRange(2, 10000000); self.rv_n1.setValue(16)
        self.rv_s2 = QDoubleSpinBox(); self.rv_s2.setRange(0.0001, 1e9); self.rv_s2.setValue(18.0)
        self.rv_n2 = QSpinBox(); self.rv_n2.setRange(2, 10000000); self.rv_n2.setValue(21)
        form.addRow("Varianza muestra 1 (s₁²):", self.rv_s1)
        form.addRow("Tamaño muestra 1 (n₁):", self.rv_n1)
        form.addRow("Varianza muestra 2 (s₂²):", self.rv_s2)
        form.addRow("Tamaño muestra 2 (n₂):", self.rv_n2)
        v.addLayout(form)

        self.btn_rv_calcular = QPushButton("Σ Calcular razón de varianzas")
        self.btn_rv_calcular.clicked.connect(self._on_calcular_razon_varianzas)
        v.addWidget(self.btn_rv_calcular)
        v.addStretch()
        return w

    def _on_calcular_razon_varianzas(self) -> None:
        r = variance_ratio(s1_2=self.rv_s1.value(), n1=self.rv_n1.value(),
                            s2_2=self.rv_s2.value(), n2=self.rv_n2.value())
        self.txt_resultado.setPlainText(
            f"s₁²/s₂² ~ F(df1={r.grados_libertad1}, df2={r.grados_libertad2})\n"
            f"Estadístico F = {r.estadistico_f:.4f}\n"
            f"P(F ≤ {r.estadistico_f:.4f}) = {r.p_menor_igual:.6f}   "
            f"P(F > {r.estadistico_f:.4f}) = {r.p_mayor:.6f}"
        )
        dist = sp_stats.f(dfn=r.grados_libertad1, dfd=r.grados_libertad2)
        self._graficar_area(dist, 0, float(dist.ppf(0.999)),
                             mascara=lambda xs: xs <= r.estadistico_f, marcas=[r.estadistico_f])
        self._log("Razón de varianzas", f"s1²={r.s1_2}, s2²={r.s2_2}, F={r.estadistico_f:.4f}")

    # ================================================================== #
    # 7. Tamaño de muestra
    # ================================================================== #
    def _build_panel_tamano_muestra(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        form = QFormLayout()
        self.tm_objetivo = QComboBox()
        self.tm_objetivo.addItems(["Estimar una media", "Estimar una proporción"])
        self.tm_objetivo.currentIndexChanged.connect(self._on_tm_objetivo_cambiado)
        form.addRow("Objetivo:", self.tm_objetivo)
        self.tm_confianza = QDoubleSpinBox(); self.tm_confianza.setRange(0.5, 0.9999); self.tm_confianza.setDecimals(4); self.tm_confianza.setValue(0.95)
        form.addRow("Nivel de confianza:", self.tm_confianza)
        self.tm_error = QDoubleSpinBox(); self.tm_error.setRange(0.0001, 1e6); self.tm_error.setDecimals(4); self.tm_error.setValue(2.0)
        form.addRow("Error máximo aceptable (E):", self.tm_error)
        self.tm_sigma = QDoubleSpinBox(); self.tm_sigma.setRange(0.0001, 1e9); self.tm_sigma.setValue(10.0)
        form.addRow("σ (desviación estándar, para media):", self.tm_sigma)
        self.tm_p = QDoubleSpinBox(); self.tm_p.setRange(0.0, 1.0); self.tm_p.setDecimals(4); self.tm_p.setValue(0.5)
        form.addRow("p estimado (para proporción; 0.5 = conservador):", self.tm_p)
        v.addLayout(form)

        self.btn_tm_calcular = QPushButton("Σ Calcular tamaño de muestra")
        self.btn_tm_calcular.clicked.connect(self._on_calcular_tamano_muestra)
        v.addWidget(self.btn_tm_calcular)
        v.addStretch()
        self._on_tm_objetivo_cambiado(0)
        return w

    def _on_tm_objetivo_cambiado(self, idx: int) -> None:
        es_media = idx == 0
        self.tm_sigma.setEnabled(es_media)
        self.tm_p.setEnabled(not es_media)

    def _on_calcular_tamano_muestra(self) -> None:
        if self.tm_objetivo.currentIndex() == 0:
            r = sample_size_for_mean(confianza=self.tm_confianza.value(), sigma=self.tm_sigma.value(),
                                      error_maximo=self.tm_error.value())
            detalle = f"σ = {self.tm_sigma.value()}"
        else:
            r = sample_size_for_proportion(confianza=self.tm_confianza.value(), error_maximo=self.tm_error.value(),
                                            p=self.tm_p.value())
            detalle = f"p estimado = {self.tm_p.value()}"

        self.txt_resultado.setPlainText(
            f"Objetivo: {r.objetivo}   Confianza: {r.confianza*100:.2f}%   z = {r.z:.4f}\n"
            f"Error máximo: {r.error_maximo}   {detalle}\n"
            f"n exacto = {r.detalle['n_exacto']:.4f}\n"
            f"n requerido (redondeado hacia arriba) = {r.n_requerido}"
        )
        self.canvas.clear()
        ax = self.canvas.axes
        ns = np.arange(max(2, r.n_requerido - 40), r.n_requerido + 40)
        if r.objetivo == "media":
            errores = r.z * self.tm_sigma.value() / np.sqrt(ns)
        else:
            p_ = self.tm_p.value()
            errores = r.z * np.sqrt(p_ * (1 - p_) / ns)
        ax.plot(ns, errores, color="#4C72B0", linewidth=2)
        ax.axhline(r.error_maximo, color="#C44E52", linestyle="--", linewidth=1.2, label="Error máximo deseado")
        ax.axvline(r.n_requerido, color="#55A868", linestyle="--", linewidth=1.2, label=f"n = {r.n_requerido}")
        ax.set_xlabel("Tamaño de muestra (n)"); ax.set_ylabel("Error máximo esperado")
        ax.set_title("Relación entre n y el error máximo")
        ax.legend()
        self.canvas.redraw()
        self._log("Tamaño de muestra", f"{r.objetivo}, confianza={r.confianza}, E={r.error_maximo}, n={r.n_requerido}")

    # ================================================================== #
    # 8. Fórmula e integración simbólica
    # ================================================================== #
    def _build_panel_simbolico(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        v.addWidget(QLabel("Distribución:"))
        self.sim_combo_dist = QComboBox()
        self.sim_combo_dist.addItems(["Z (Normal)", "t de Student", "Chi-cuadrada", "F de Fisher"])
        self.sim_combo_dist.currentIndexChanged.connect(lambda i: self.sim_stack.setCurrentIndex(i))
        v.addWidget(self.sim_combo_dist)

        self.sim_stack = QStackedWidget()
        w_z = QWidget(); f_z = QFormLayout(w_z)
        self.sim_mu = QDoubleSpinBox(); self.sim_mu.setRange(-1e6, 1e6); self.sim_mu.setValue(0.0)
        self.sim_sigma = QDoubleSpinBox(); self.sim_sigma.setRange(1e-6, 1e6); self.sim_sigma.setValue(1.0)
        f_z.addRow("μ:", self.sim_mu); f_z.addRow("σ:", self.sim_sigma)
        self.sim_stack.addWidget(w_z)

        w_t = QWidget(); f_t = QFormLayout(w_t)
        self.sim_df_t = QSpinBox(); self.sim_df_t.setRange(1, 500); self.sim_df_t.setValue(10)
        f_t.addRow("Grados de libertad:", self.sim_df_t)
        self.sim_stack.addWidget(w_t)

        w_chi2 = QWidget(); f_chi2 = QFormLayout(w_chi2)
        self.sim_df_chi2 = QSpinBox(); self.sim_df_chi2.setRange(1, 500); self.sim_df_chi2.setValue(5)
        f_chi2.addRow("Grados de libertad:", self.sim_df_chi2)
        self.sim_stack.addWidget(w_chi2)

        w_f = QWidget(); f_f = QFormLayout(w_f)
        self.sim_df1 = QSpinBox(); self.sim_df1.setRange(1, 500); self.sim_df1.setValue(5)
        self.sim_df2 = QSpinBox(); self.sim_df2.setRange(1, 500); self.sim_df2.setValue(10)
        f_f.addRow("df1:", self.sim_df1); f_f.addRow("df2:", self.sim_df2)
        self.sim_stack.addWidget(w_f)
        v.addWidget(self.sim_stack)

        form_lim = QFormLayout()
        self.sim_a = QDoubleSpinBox(); self.sim_a.setRange(-1e6, 1e6); self.sim_a.setValue(-1.96)
        self.sim_b = QDoubleSpinBox(); self.sim_b.setRange(-1e6, 1e6); self.sim_b.setValue(1.96)
        form_lim.addRow("Límite inferior (a):", self.sim_a)
        form_lim.addRow("Límite superior (b):", self.sim_b)
        v.addLayout(form_lim)

        self.btn_sim_calcular = QPushButton("∫ Mostrar fórmula e integrar")
        self.btn_sim_calcular.clicked.connect(self._on_calcular_simbolico)
        v.addWidget(self.btn_sim_calcular)
        v.addStretch()
        return w

    def _on_calcular_simbolico(self) -> None:
        opcion = self.sim_combo_dist.currentText()
        a, b = self.sim_a.value(), self.sim_b.value()
        if a > b:
            a, b = b, a

        if opcion.startswith("Z"):
            r = SymbolicDistributions.integrar("z", a, b, mu=self.sim_mu.value(), sigma=self.sim_sigma.value())
            dist_scipy = SamplingDistributions.z_dist(self.sim_mu.value(), self.sim_sigma.value())
            xmin, xmax = self.sim_mu.value() - 4 * self.sim_sigma.value(), self.sim_mu.value() + 4 * self.sim_sigma.value()
        elif opcion.startswith("t"):
            r = SymbolicDistributions.integrar("t", a, b, df=self.sim_df_t.value())
            dist_scipy = SamplingDistributions.t_dist(self.sim_df_t.value())
            xmin, xmax = -4.0, 4.0
        elif opcion.startswith("Chi"):
            r = SymbolicDistributions.integrar("chi2", a, b, df=self.sim_df_chi2.value())
            dist_scipy = SamplingDistributions.chi2_dist(self.sim_df_chi2.value())
            xmin, xmax = 0.0, float(dist_scipy.ppf(0.999))
        else:
            r = SymbolicDistributions.integrar("f", a, b, df1=self.sim_df1.value(), df2=self.sim_df2.value())
            dist_scipy = SamplingDistributions.f_dist(self.sim_df1.value(), self.sim_df2.value())
            xmin, xmax = 0.0, float(dist_scipy.ppf(0.999))

        p_scipy = SamplingDistributions.probability_between(dist_scipy, a, b)

        texto = (
            f"Distribución: {r.distribucion}\n\n"
            f"f(x) = {r.formula_fx}\n\n"
            f"Integral planteada:\n{r.integral_planteada}\n\n"
        )
        if r.resultado_simbolico:
            texto += f"Forma cerrada (símbolica): {r.resultado_simbolico}\n"
        else:
            texto += "Forma cerrada: no elemental; se resuelve por cuadratura numérica.\n"
        texto += (
            f"Resultado numérico de la integral: {r.resultado_numerico:.6f}\n"
            f"Verificación con SciPy (P(a≤X≤b)): {p_scipy:.6f}"
        )
        self.txt_resultado.setPlainText(texto)
        self._graficar_area(dist_scipy, xmin, xmax, mascara=lambda xs: (xs >= a) & (xs <= b), marcas=[a, b])
        self._log("Fórmula e integración simbólica", f"{r.distribucion}, a={a}, b={b}, resultado={r.resultado_numerico:.4f}")

    # ================================================================== #
    # 9. Interpolación de valores críticos
    # ================================================================== #
    def _build_panel_interpolacion(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.addWidget(QLabel(
            "Replica el método clásico de leer una tabla t impresa: si los\n"
            "grados de libertad buscados no están tabulados, se interpola\n"
            "linealmente entre el df inferior y superior más cercanos."
        ))
        form = QFormLayout()
        self.ip_df = QDoubleSpinBox(); self.ip_df.setRange(1, 100000); self.ip_df.setValue(35)
        self.ip_alpha = QDoubleSpinBox(); self.ip_alpha.setRange(0.0001, 0.5); self.ip_alpha.setSingleStep(0.01); self.ip_alpha.setValue(0.05)
        self.ip_dos_colas = QCheckBox("Prueba de dos colas")
        self.ip_dos_colas.setChecked(True)
        form.addRow("Grados de libertad buscados:", self.ip_df)
        form.addRow("α:", self.ip_alpha)
        form.addRow(self.ip_dos_colas)
        v.addLayout(form)

        self.btn_ip_calcular = QPushButton("↔ Interpolar valor crítico t")
        self.btn_ip_calcular.clicked.connect(self._on_calcular_interpolacion)
        v.addWidget(self.btn_ip_calcular)
        v.addStretch()
        return w

    def _on_calcular_interpolacion(self) -> None:
        r = interpolar_t_critico(df_objetivo=self.ip_df.value(), alpha=self.ip_alpha.value(),
                                  two_tailed=self.ip_dos_colas.isChecked())
        error = abs(r.valor_interpolado - r.valor_exacto)
        self.txt_resultado.setPlainText(
            f"df buscado: {r.df_objetivo}\n"
            f"Puntos de la tabla usados: df={r.df_inferior} → t={r.valor_inferior:.4f}   "
            f"y   df={r.df_superior} → t={r.valor_superior:.4f}\n"
            f"Valor interpolado: {r.valor_interpolado:.4f}\n"
            f"Valor exacto (SciPy, para comparar): {r.valor_exacto:.4f}\n"
            f"Error de la interpolación: {error:.5f}"
        )
        self.canvas.clear()
        ax = self.canvas.axes
        xs_tabla = [r.df_inferior, r.df_superior]
        ys_tabla = [r.valor_inferior, r.valor_superior]
        ax.plot(xs_tabla, ys_tabla, "o-", color="#4C72B0", label="Puntos de la tabla")
        ax.plot([r.df_objetivo], [r.valor_interpolado], "s", color="#C44E52", markersize=9, label="Interpolado")
        ax.plot([r.df_objetivo], [r.valor_exacto], "^", color="#55A868", markersize=9, label="Exacto (SciPy)")
        ax.set_xlabel("Grados de libertad (df)"); ax.set_ylabel("Valor crítico t")
        ax.set_title("Interpolación lineal del valor crítico")
        ax.legend()
        self.canvas.redraw()
        self._log("Interpolación de valores críticos",
                   f"df={r.df_objetivo}, interpolado={r.valor_interpolado:.4f}, exacto={r.valor_exacto:.4f}")
