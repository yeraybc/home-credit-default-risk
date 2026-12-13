# Metodología

## Motivación

Un EDA en Kaggle sobre este dataset suele durar un notebook: se ordenan los valores nulos, se imputan con la media, se capa todo por encima del percentil 99 y se pasa al modelo. El problema es que, en credit risk, esas tres decisiones destruyen información antes de que el modelo llegue a verla, y ninguna puede tomarse mirando la distribución de una variable a nivel global.

Este proyecto va en la dirección contraria: cada decisión sobre un nulo, un valor extremo o una agregación se toma cruzando la variable con la tasa de default, separando por grupo y validando con un contraste estadístico. Las preguntas son "¿por qué falta este dato y qué dice esa ausencia?" y "¿esto es un error de captura o es otra población?"

> **Hallazgo principal:** varias de las variables más predictivas no existían como columnas. `AMT_CREDIT_SUM_DEBT` (deuda) y `AMT_CREDIT_SUM` (crédito concedido) correlacionan con el target por debajo de 0,011 cada una; o sea, ruido. Su cociente da un rank-biserial de **0,1828**, con un gradiente monótono del **5,64% al 18,61%** de default. Deber 50.000 no significa nada; un deber de 50.000 sobre un crédito de 60.000 lo significa todo. El mismo mecanismo se repite en el historial interno, con el coste implícito del crédito (0,1334) y la sobreconcesión (0,1458).

Y una segunda lección que atraviesa la fase de agregación: al comprimir 1,7 millones de créditos en una fila por cliente, el `fillna(0)` que hace cualquier pipeline por defecto mete a los 44.020 clientes **sin historial** en el grupo "0" de todas las features a la vez. Ese grupo defaultea al 10,12% frente al 7,73% de base, así que contamina la referencia de cada comparación. Corregirlo no cambia los decimales: invierte el ranking de las variables.

## Fuente de datos

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) (Kaggle). Siete tablas relacionales en dos ramas: la del buró de crédito externo y la del historial interno de Home Credit.

| Tabla | Filas | Relación | EDA |
|---|---|---|---|
| `application_train` | 307.511 | Principal, contiene el TARGET | ✅ |
| `bureau` | 1.716.428 | Muchos-a-uno con la principal | ✅ |
| `bureau_balance` | 27.299.925 | Muchos-a-uno con `bureau` (panel mensual) | ✅ |
| `previous_application` | 1.670.214 | Muchos-a-uno con la principal | ✅ |
| `POS_CASH_balance` | 10.001.358 | Muchos-a-uno con `previous_application` | Fuera de alcance |
| `credit_card_balance` | 3.840.312 | Muchos-a-uno con `previous_application` | Fuera de alcance |
| `installments_payments` | 13.605.401 | Muchos-a-uno con `previous_application` | Fuera de alcance |

El alcance se fijó en cuatro tablas de forma deliberada: profundidad antes que cobertura. Las cuatro cubren las tres fuentes de información distintas del problema (la solicitud que se evalúa, el buró externo y el historial interno del prestamista), mientras que las tres restantes son paneles de pagos de créditos ya concedidos, por lo que aportan una cuarta dimensión y no tres.

El target está desbalanceado: **24.825 impagos de 307.511 solicitudes, un 8,07%**. Las tablas auxiliares no tienen target propio, así que el análisis a nivel de fila lo hereda vía merge y el de nivel de cliente lo recupera tras la agregación.

## Cómo se toma cada decisión

Cada tabla auxiliar se recorre en dos fases porque un modelo de scoring no predice créditos, sino clientes. La **Fase A** trabaja a nivel de fila con el target heredado (integridad, distribuciones, missing, correlaciones, eje temporal y outliers) y la **Fase B** agrega por `SK_ID_CURR` y cruza con el target real. `bureau_balance` requiere doble agregación y un enlace triple para llegar al target.

Los criterios que se aplican de forma sistemática:

1. **Hipótesis antes del resultado**, planteada explícitamente y documentada cuando la evidencia la refuta.
2. **Doble criterio: estadístico y de negocio.** Con millones de filas, casi todo es significativo, así que el umbral vinculante es el tamaño del efecto (|delta| > 2pp, rank-biserial), con Bonferroni sobre la familia real de comparaciones realizadas.
3. **Nunca en global.** Un delta que existe en el conjunto puede desaparecer al controlar por una tercera variable, y al revés.
4. **Control de composición en toda feature agregada:** se mide de forma global y condicionada al flag de presencia; se reportan ambas.
5. **Redundancia medida sobre la feature agregada y no sobre la columna cruda**, con el estadístico correspondiente: Pearson si es magnitud, V de Cramér si es flag.
6. **Validez de dominio separada de la señal.** Un importe de 396 millones es un error de captura y se revierte aunque su cola tenga señal; un extremo plausible con señal se conserva.
7. **La medición que sustenta la decisión es la que se exporta a la receta**, no la última registrada ni la única que pasó por el acumulador. Las auditorías encontraron tres casos donde no coincidían.

Contrastes: U de Mann-Whitney con rank-biserial para variables continuas, z-test de proporciones para variables categóricas, Chi² y V de Cramér para variables categóricas, y Fisher exacto para eventos raros.

El EDA **no modifica los datos**. Todo lo que los notebooks describen como "imputar", "cappear" o "crear feature" es una decisión razonada. La transformación ocurre después, en el pipeline de features, ajustado solo con el split de entrenamiento para no filtrar información del target.

## Del análisis al código

Las recetas de `config/` no son documentación: se exportan desde el ranking consolidado de cada notebook con `exportar_receta()`, por lo que no pueden desincronizarse respecto de lo que concluyó el EDA, y el pipeline de features las consume a partir de ese ranking. Las tres comparten un esquema, con vocabulario cerrado en `decision` (un estado que no encaje rompe el export en vez de colarse), un campo `firmeza` que separa lo target-independiente de lo que hay que remedir sobre el split, y `control: true` en las features que se quedan pase lo que pase con su capacidad predictiva.

## Limitaciones reconocidas

- **Las tasas de default están calculadas sobre `application_train` completo.** Sirven para explorar y fijar la receta, pero toda decisión basada en la asociación con el target se reconfirmó en el split de entrenamiento en la fase de features (245.993 clientes), no sobre la cartera completa. Los descartes por redundancia estructural son target-independientes y quedan firmes: el campo `firmeza` de cada receta indica cuáles son.
- **Pseudoreplicación en el análisis a nivel de fila.** Los tests de la Fase A tratan millones de créditos como observaciones independientes, aunque están anidados en clientes que comparten target. Los p-valores son anticonservadores, por lo que las decisiones se basan en el tamaño del efecto y en la revalidación a nivel de cliente.
- **Causalidad.** La asociación entre edad y default (12,29% en la franja de 20 a 25 años frente al 3,66% en la de 65 a 70 años) es consistente con la estabilidad financiera acumulada, pero no descarta un sesgo de selección: quien impagó joven puede no seguir en el dataset de mayor edad.
- **Eventos raros.** Varias de las señales más severas ocurren en cientos de casos (323 clientes con límite de crédito negativo, 284 con registro fantasma). Se reportan siempre con su n y su estabilidad fuera de muestra está por demostrar.
- **El comportamiento de pago mes a mes queda fuera.** Las cuatro tablas cubren la solicitud, el buró y el historial interno a nivel de solicitud, pero no cómo pagó el cliente los créditos que sí se le concedieron, lo cual está fuera del alcance de las tres tablas del panel.
