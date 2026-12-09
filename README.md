# Sistema Estadístico Modular — Módulos 1, 2, 3 y 4

Sistema estadístico modular con GUI de escritorio (PyQt6).

- **Módulo 1:** lectura de archivos, estadística descriptiva, muestreo
  probabilístico y no probabilístico, distribuciones muestrales y
  Teorema del Límite Central.
- **Módulo 2:** estimación de parámetros (estimación puntual e
  intervalos de confianza) y cálculo del tamaño de muestra óptimo.
- **Módulo 3:** pruebas de hipótesis paramétricas y no paramétricas
  (una, dos y más poblaciones, ANOVA, homogeneidad de varianzas,
  independencia, bondad de ajuste) con valor p y región de rechazo.
- **Módulo 4:** regresión lineal simple (con intervalos de confianza y de
  predicción), regresión logística binaria y multinomial, calidad del
  ajuste (R², razón de verosimilitud, pseudo-R², curva ROC), diagnóstico
  de residuos y reporte en PDF.

Link de descarga Windows y Linux:
https://drive.google.com/drive/folders/1Z2RUjrz0L3ZWR7Q3IGOQ_kPgemUZAJ5f?usp=sharing

## 1. Requisitos

- Python **3.10 o superior**
- Dependencias listadas en `requirements.txt`

## 2. Instalación

**Windows (CMD):**

```bat
cd ruta\a\sistema_estadistico
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
cd ruta/a/sistema_estadistico
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Ejecución

```bat
python main.py
```

Se abrirá la ventana principal con 11 pantallas (Autores, las 5 del Módulo 1, las 2 del Módulo 2, la de
pruebas de hipótesis del Módulo 3, la de regresión del Módulo 4 y el Historial). Puedes usar los archivos de
ejemplo en `sample_data/` (`ejemplo_ventas.csv/.xlsx` para los Módulos 1 y 2, `ejemplo_pruebas.csv/.xlsx` para el
Módulo 3 y `ejemplo_regresion.csv/.xlsx` para el Módulo 4) para probar el sistema de inmediato desde la pestaña
**📁 Datos**.

Para correr las pruebas automáticas del motor: `pip install pytest` y luego `python -m pytest tests/ -q`.

## 3b. Novedades de esta versión

- **Modo claro / oscuro** y **6 colores de acento** (Azul, Turquesa, Verde, Violeta,
  Naranja, Rosa). Se cambian desde la cabecera o el menú *Apariencia* y se recuerdan
  al volver a abrir el programa. Las gráficas también cambian de tema.
- **Interfaz reorganizada:** barra lateral agrupada por módulo (en lugar de pestañas
  horizontales), cabecera con el selector de apariencia y tarjetas por sección.
- **Gráficas en ventana nueva:** el botón **⧉ Ventana nueva** (encima de cada gráfica)
  la abre en una ventana independiente con su propia barra de herramientas.
- **Guardado vectorial:** el botón **💾 Guardar vectorial** (y el icono de disquete de
  la barra de Matplotlib) guarda en **SVG** por defecto, o **PDF / EPS** (vectoriales)
  y PNG a 300 dpi. Siempre se exporta con fondo blanco, aunque la app esté en modo oscuro.
- **Muestreo hasta 1,000,000:** la casilla *Expandir muestra* permite que `n` sea mayor
  que la población (con reemplazo en aleatorio/estratificado/cuotas; recorrido
  repetido en sistemático/conveniencia). Límite: 1,000,000 por muestra y 20,000,000
  filas en total entre réplicas. El número de muestras a generar llega hasta 1,000,000.
- **Distribuciones — valor exacto de corte:** cada gráfica marca con una línea, un punto
  y una etiqueta el valor exacto de x (10 decimales) donde corta el área, y lo repite en
  el cuadro de resultados. El valor crítico ahora admite cola derecha, izquierda o dos colas.

## 4. Estructura del proyecto

```
sistema_estadistico/
├── main.py                        # Punto de entrada
├── requirements.txt
├── core/                          # Motor estadístico (sin dependencias de GUI)
│   ├── data_manager.py            # Carga y limpieza de CSV/Excel (Pandas/NumPy)
│   ├── descriptive_stats.py       # Estadísticas descriptivas
│   ├── sampling.py                # Muestreo probabilístico y no probabilístico
│   ├── distributions.py           # Distribuciones Z, t, Chi², F (SciPy)
│   ├── clt_simulation.py          # Teorema del Límite Central
│   ├── estimation.py              # Módulo 2: IC y tamaño de muestra
│   ├── hypothesis.py              # Módulo 3: pruebas de hipótesis
│   ├── apa_report.py              # Módulo 3: reporte PDF en formato APA 7
│   ├── regression.py              # Módulo 4: regresión lineal simple, logística binaria y multinomial
│   └── regression_report.py       # Módulo 4: reporte PDF (APA 7) de un modelo de regresión
├── gui/                           # Interfaz gráfica (PyQt6)
│   ├── app_state.py               # Estado compartido entre pestañas (señales Qt)
│   ├── theme.py                   # Temas claro/oscuro + color de acento (QSS)
│   ├── main_window.py             # Ventana principal (QTabWidget)
│   ├── widgets/
│   │   ├── mpl_canvas.py          # Matplotlib en Qt: tema, ventana nueva, guardado vectorial
│   │   ├── pandas_model.py        # DataFrame → QTableView
│   │   ├── ci_plots.py            # Gráficos de IC y curva de tamaño de muestra
│   │   ├── ht_plots.py            # Gráficos de pruebas de hipótesis (Módulo 3)
│   │   └── reg_plots.py           # Gráficos de regresión: recta y bandas, residuos, ROC (Módulo 4)
│   └── tabs/
│       ├── data_tab.py            # 📁 Carga y limpieza
│       ├── stats_tab.py           # 📊 Estadística descriptiva
│       ├── sampling_tab.py        # 🎯 Muestreo
│       ├── distributions_tab.py   # 🔔 Distribuciones muestrales
│       ├── clt_tab.py             # 🎲 Teorema del Límite Central
│       ├── estimation_tab.py      # 📐 Estimación de parámetros (Módulo 2)
│       ├── sample_size_tab.py     # 🧮 Tamaño de muestra (Módulo 2)
│       ├── hypothesis_tab.py      # 🧪 Pruebas de hipótesis (Módulo 3)
│       ├── regression_tab.py      # 📈 Regresión (Módulo 4)
│       └── historial_tab.py       # 🗂️ Historial
├── tests/
│   ├── test_estimation.py         # Pruebas del motor del Módulo 2 (pytest)
│   ├── test_hypothesis.py         # Pruebas del motor del Módulo 3 (pytest)
│   ├── test_apa_report.py         # Pruebas del reporte PDF APA (pytest)
│   ├── test_regression.py         # Pruebas del motor del Módulo 4 (pytest)
│   └── test_sampling.py           # Pruebas de la expansión de muestras (pytest)
└── sample_data/
    ├── ejemplo_ventas.csv
    ├── ejemplo_ventas.xlsx
    ├── ejemplo_pruebas.csv        # Módulo 3: métodos A/B/C, antes/después, categorías
    ├── ejemplo_pruebas.xlsx
    ├── ejemplo_regresion.csv      # Módulo 4: horas de estudio, asistencia, calificación, aprobó, nivel
    └── ejemplo_regresion.xlsx
```

**Por qué esta separación:** `core/` no importa nada de PyQt6, así que el
motor estadístico se puede probar por separado (scripts, notebooks, tests
unitarios) y reutilizar en los próximos módulos del sistema sin arrastrar
la GUI. Cada pestaña de `gui/tabs/` es independiente y se comunica con las
demás únicamente a través de `AppState` (patrón Observer vía señales Qt),
por lo que agregar un módulo nuevo (p. ej. pruebas de hipótesis o
regresión) más adelante implica solo sumar una pestaña más, sin tocar el
resto del código.

## 5. Funcionalidades del Módulo 1

### 📁 Lectura y limpieza de datos
- Importación nativa de **CSV** y **Excel** (`.xlsx`, `.xls`, `.xlsm`),
  con detección automática de separador y codificación en CSV.
- Limpieza: eliminación de duplicados, filas nulas o imputación
  (media / mediana / moda / cero), recorte de espacios en texto.
- Vista previa tabular y resumen (filas, columnas, tipos de dato,
  memoria, valores faltantes por columna).

### 📊 Estadísticas descriptivas
Por cada variable numérica: n, media, mediana, moda, desviación estándar,
varianza, mínimo, máximo, rango, Q1, Q3, IQR, coeficiente de variación,
asimetría y curtosis. Incluye tablas de frecuencia para variables
categóricas y matriz de correlación. Visualización con histograma,
boxplot, KDE o violin plot (Matplotlib + Seaborn).

### 🎯 Muestreo
**Probabilístico:** aleatorio simple, sistemático (intervalo `k = N/n`
con arranque aleatorio), estratificado (asignación proporcional o
igualitaria) y por conglomerados (una o dos etapas).
**No probabilístico:** por conveniencia y por cuotas.
Cada método incluye una visualización comparativa población vs. muestra.

### 🔔 Distribuciones muestrales
Cálculo de `P(X ≤ x)`, `P(X > x)` y valores críticos para las
distribuciones **Z** (normal estándar), **t de Student**,
**Chi-cuadrada** y **F de Fisher**, apoyado en SciPy, con gráfico de la
función de densidad y el área correspondiente sombreada.

### 🎲 Teorema del Límite Central
Genera una población sintética claramente no normal (uniforme,
exponencial, binomial o log-normal) —o usa una columna real de tus
datos—, extrae repetidamente muestras de tamaño `n` y calcula su media,
suma o proporción. Compara el error estándar teórico vs. empírico y
aplica la prueba de normalidad de Shapiro-Wilk sobre la distribución
muestral resultante.

> **Nota estadística:** con miles de muestras simuladas, la prueba de
> Shapiro-Wilk gana mucha potencia y puede marcar como "no normal" una
> distribución que en la práctica ya es una aproximación razonable — es
> el comportamiento esperado de esa prueba con `n_samples` grandes, no
> un error del simulador.

## 5b. Funcionalidades del Módulo 2

### 📐 Estimación de parámetros
Estimación puntual e intervalo de confianza (bilateral, cota inferior o
cota superior, con el nivel de confianza que se elija) para:

| Parámetro | Método |
|---|---|
| Media μ | Z si σ es conocida; t de Student si no |
| Diferencia de medias μ₁−μ₂ | Z (σ conocidas), t con varianza agrupada o t de Welch |
| Proporción p | Wald (clásico) o Wilson |
| Diferencia de proporciones p₁−p₂ | Wald (aproximación normal) |
| Varianza σ² (y σ) | Chi-cuadrada |
| Razón de varianzas σ₁²/σ₂² | F de Fisher |

Cada herramienta acepta **datos resumidos capturados a mano** o
**columnas del dataset cargado** (para proporciones se elige qué valor de
la columna cuenta como "éxito"). El resultado incluye el error estándar,
grados de libertad, valores críticos, margen de error, una advertencia si
no se cumple la aproximación normal en proporciones, y un gráfico con la
distribución pivote y las zonas críticas sombreadas junto al intervalo.

### 🧮 Tamaño de muestra óptimo
n necesario para estimar, con un error máximo E y una confianza dados:
una media, una proporción, una diferencia de medias o una diferencia de
proporciones (n por grupo), con corrección opcional por población finita
(media y proporción). Para la media, σ puede tomarse de una columna de
los datos como estimación piloto. El gráfico muestra cómo crece n al
exigir menos error o más confianza.

### 🗂️ Historial
Cada cálculo de estos dos módulos registra en el historial **todos los
datos de entrada** (estadísticos o columnas usadas, y sus valores),
el nivel y tipo de intervalo, el método y el resultado. Todo se guarda con
*Archivo → Guardar sesión*. Como estos módulos pueden usarse sin cargar un
archivo, ahora la sesión también se puede guardar con solo el historial.

## 5c. Funcionalidades del Módulo 3

### 🧪 Pruebas de hipótesis
Una sola pantalla con un selector de prueba. En todas se elige el nivel de significancia α y, cuando aplica,
la hipótesis alternativa (bilateral, cola izquierda o cola derecha). Los datos pueden venir de **datos
resumidos** capturados a mano, de **columnas del dataset** cargado, o de **texto pegado**. El reporte incluye
H0 y H1, estadístico, grados de libertad, valor(es) crítico(s), **valor p**, decisión y conclusión, y se
acompaña de una gráfica con la región de rechazo (o diagramas de caja, Q-Q, barras observado/esperado).

| Grupo | Pruebas |
|---|---|
| Una población | Media Z (σ conocida) · Media t · Proporción Z (con p exacto binomial) · Varianza χ² |
| Dos poblaciones | Diferencia de medias Z · t (varianza agrupada o Welch) · Muestras pareadas t · Diferencia de proporciones Z · Razón de varianzas F |
| Más de dos | ANOVA de un factor (tabla ANOVA, η², Tukey HSD) · Levene · Bartlett |
| Independencia y ajuste | χ² de independencia (V de Cramér, Fisher en 2×2) · χ² de bondad de ajuste · Ajuste a normal/exponencial/uniforme · Normalidad (Shapiro-Wilk, D'Agostino-Pearson, Kolmogorov-Smirnov) |
| No paramétricas | U de Mann-Whitney · Wilcoxon (pareada y una muestra) · Signos · Kruskal-Wallis · Friedman |

### 📄 Exportar reporte a PDF (formato APA)
Tras realizar una prueba, el botón **«Exportar reporte a PDF (formato APA)»** genera un documento con la
información ordenada en tres secciones:

1. **Problema:** hipótesis nula y alternativa, nivel de significancia, tipo de contraste y los datos de entrada
   (tabla de datos y estadísticos descriptivos).
2. **Procedimiento:** prueba aplicada, estadístico y su distribución bajo H0, regla de decisión (valor crítico / valor p)
   y pasos seguidos.
3. **Resultados:** estadístico, grados de libertad, valor crítico, valor p, tablas (p. ej. ANOVA y Tukey), figuras
   numeradas (región de rechazo, cajas, Q-Q, barras), decisión y conclusión.

Después incluye **Referencias** y la **tabla de datos originales al inicio (sección Problema, bajo «Datos»)** (solo si hay más de 100 observaciones por grupo pasa a un Apéndice). Formato APA 7: Times New Roman 12 pt,
márgenes de 2.54 cm, doble espacio, número de página arriba a la derecha, tablas con tres líneas horizontales,
«Tabla n»/«Figura n» con título en cursiva y «Nota.», símbolos estadísticos en cursiva y valores p sin cero inicial
(*p* = .034; *p* < .001). Requiere `reportlab` (incluido en `requirements.txt`).

Cada prueba registra en el **Historial** todos los datos de entrada, α, el tipo de contraste y el resultado.

## 5d. Funcionalidades del Módulo 4

### 📈 Regresión
Una sola pantalla con un selector de modelo. Los datos pueden venir de **columnas del dataset** cargado o de
**texto pegado** (una observación por línea; la última columna es la respuesta Y y la primera línea puede ser un
encabezado). Se elige el nivel de significancia α; el reporte incluye la ecuación, tablas, una interpretación en
español y cuatro (o tres) gráficas del modelo.

| Modelo | Qué calcula |
|---|---|
| **Regresión lineal simple** | Recta ŷ = b₀ + b₁x por mínimos cuadrados · errores estándar, pruebas t y valores p · IC de β₀ y β₁ · tabla ANOVA (F) · R², R² ajustado y r de Pearson · diagnóstico de residuos (Shapiro-Wilk, Breusch-Pagan, Durbin-Watson, distancia de Cook) · **intervalo de confianza de la media e intervalo de predicción** para cualquier x₀ (con aviso de extrapolación) |
| **Regresión logística binaria** | Uno o varios predictores numéricos · coeficientes con prueba de Wald · **razones de momios (OR) con IC** · razón de verosimilitud · pseudo-R² (McFadden, Cox-Snell, Nagelkerke) · Hosmer-Lemeshow · **matriz de confusión con umbral ajustable**, sensibilidad, especificidad, precisión, F1 · **curva ROC y AUC** · probabilidad predicha con IC para valores nuevos |
| **Regresión logística multinomial** | Respuesta con 3 a 12 categorías y categoría de referencia a elegir · una ecuación por categoría con OR e IC · razón de verosimilitud y pseudo-R² · matriz de confusión y métricas por categoría · probabilidades de cada categoría para valores nuevos |

El panel **«Predicción con valores nuevos»** aparece al ajustar un modelo: en la lineal grafica el punto estimado con
su intervalo de predicción; en las logísticas devuelve la probabilidad (o probabilidades) y la clase predicha. El
botón **«Exportar reporte a PDF (formato APA)»** genera el planteamiento, la ecuación, las tablas, las figuras, la
interpretación y la predicción realizada. Cada ajuste y cada predicción quedan en el **Historial** con sus datos de
entrada.

Alcance: los predictores de las regresiones logísticas deben ser numéricos (una variable categórica con 0/1 sirve
como predictor); la regresión lineal es *simple* (un solo predictor).

## 6. Extender el sistema (próximos módulos)

Gracias a la separación `core/` (lógica) vs. `gui/` (presentación):
- Un nuevo módulo estadístico (p. ej. regresión lineal múltiple) se agrega como un archivo nuevo en `core/` y una pestaña nueva
  en `gui/tabs/`, registrada en `gui/main_window.py`.
- El motor (`core/`) puede probarse con `pytest` sin necesidad de
  levantar la interfaz gráfica.

## 7. Verificación realizada

Todo el código de `core/` fue ejecutado y verificado directamente
(lectura de CSV/XLSX, limpieza, estadísticas, los 6 métodos de muestreo,
y las 4 distribuciones contra valores críticos de tabla — p. ej.
Z(0.05, dos colas) = 1.9600, t₁₀(0.05, dos colas) = 2.2281,
χ²₅(0.05) = 11.0705, F₅,₁₀(0.05) = 3.3258 — todos coincidentes). Todos los
archivos `.py` del proyecto, GUI incluida, se validaron con
`python -m py_compile` para confirmar que la sintaxis es correcta.
Para el Módulo 3, `tests/test_hypothesis.py` contrasta cada prueba contra SciPy y contra valores de tabla
(27 pruebas automáticas); la lógica de la pestaña se ejercitó con las 23 pruebas en sus distintos orígenes de datos.
Para el Módulo 4, `tests/test_regression.py` contrasta la regresión lineal contra SciPy y statsmodels (coeficientes,
ANOVA, intervalos de predicción, distancia de Cook), y las logísticas contra scikit-learn y statsmodels (coeficientes,
probabilidades, AUC, razón de verosimilitud); también comprueba los mensajes de error, la lectura de texto pegado, las
gráficas y la generación del PDF. La pestaña de regresión se ejercitó en modo *offscreen* con los tres modelos, el
cambio de umbral, la predicción, la exportación a PDF, el guardado de sesión y la ventana de gráfica desacoplada.
Si al ejecutar la interfaz en tu máquina surge algún ajuste menor, revisa la consola.
