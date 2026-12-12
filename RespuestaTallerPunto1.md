# Actividad 1. Análisis crítico: modelado del caudal del río Pescador

**Asignatura:** Inteligencia Artificial
**Docente:** Oscar F. Pulgarin
**Estudiante:** José Eduardo Borja

## Planteamiento

Se requiere modelar el caudal del río Pescador con lecturas cada 10 minutos durante 3 años. Se debe elegir entre una LSTM, una GRU y un Transformer según el volumen de datos, el costo computacional y la latencia.

## Decisión

**Implementaría una GRU** como modelo principal y usaría una LSTM como punto de comparación. No usaría un Transformer en la primera versión.

## 1. Volumen de datos

El número de registros es aproximadamente:

$$N = 6 \times 24 \times 1095 = 157\,680$$

Aunque parece una cantidad alta, su variedad es limitada:

- Las lecturas consecutivas están muy correlacionadas.
- Tres años apenas permiten observar tres veces cada temporada.
- Las crecientes, que son los eventos de mayor interés, representan una parte pequeña de los datos.

En estas condiciones, un Transformer tiene mayor riesgo de sobreajuste, porque incorpora menos supuestos sobre el orden temporal que una red recurrente.

## 2. Costo computacional

Para comparar supongo 6 variables de entrada, un estado oculto de 64 unidades y una ventana de 24 horas ($L = 144$ pasos). El Transformer considerado tiene 2 capas codificadoras, $d_{model} = 64$ y una red feed-forward de 256.

| Modelo | Parámetros aproximados | Crecimiento del costo con la ventana | Cómputo temporal |
|---|---|---|---|
| GRU (1 capa) | 14 000 | Lineal en $L$ | Secuencial |
| LSTM (1 capa) | 18 000 | Lineal en $L$ | Secuencial |
| Transformer (2 capas) | 100 000 | Cuadrático en $L$ (atención) | Paralelo |

La GRU calcula 3 transformaciones afines por paso y la LSTM 4, por lo que la GRU tiene cerca de 25 % menos parámetros. La paralelización del Transformer acelera el entrenamiento, pero no reduce el número total de operaciones.

## 3. Requerimientos de latencia

Llega una lectura cada 10 minutos, así que hay un margen amplio para responder. Con modelos de este tamaño, cualquiera de los tres puede hacer la inferencia en mucho menos tiempo, incluso en una CPU. **La latencia no es el criterio que decide.**

La GRU sí tendría una ventaja si el modelo se ejecutara en un dispositivo de bajo consumo instalado junto a la estación de medición.

## 4. Metodología propuesta

1. **Preparación de datos:** revisar vacíos, valores atípicos y fallas del sensor, sin eliminar las crecientes reales.
2. **Variables de entrada:** incluir el caudal pasado y, sobre todo, la precipitación aguas arriba, además de variables que representen la hora y la época del año.
3. **Horizonte de predicción:** acordarlo con la entidad, por ejemplo 1, 3 o 6 horas.
4. **División cronológica:** años 1 y 2 para entrenamiento, primer semestre del año 3 para validación y segundo semestre para prueba. La normalización se ajusta solo con los datos de entrenamiento.
5. **Línea base:** comparar contra el modelo de persistencia, que supone que el caudal futuro es igual al actual.
6. **Métricas:** RMSE, eficiencia de Nash-Sutcliffe (NSE) o Kling-Gupta (KGE) y error en los picos de caudal.

## 5. Cuándo reconsideraría la decisión

Evaluaría un Transformer, como el Temporal Fusion Transformer, si se dispusiera de varias estaciones o cuencas, más años de registros, o se necesitaran horizontes largos con muchas variables externas.

## Conclusión

La GRU ofrece el mejor equilibrio para este caso: es más liviana que la LSTM, se ajusta al volumen y la variedad de los datos disponibles y cumple con holgura la latencia requerida. Esta elección es una hipótesis de diseño que debe confirmarse comparando los modelos con los datos reales.