"""
Paquete `core`
---------------
Contiene el motor estadístico del sistema, independiente de la interfaz
gráfica: carga de datos, estadística descriptiva, muestreo, distribuciones
muestrales, simulación del Teorema del Límite Central, y estimación
de parámetros (intervalos de confianza y tamaño de muestra) y pruebas de
hipótesis (paramétricas, no paramétricas, ANOVA, χ²), y modelos de
regresión (lineal simple, logística binaria y multinomial).

Al mantenerse desacoplado de PyQt6, este paquete puede reutilizarse en
próximos módulos del sistema o incluso probarse mediante scripts / notebooks sin necesidad
de levantar la GUI.
"""
