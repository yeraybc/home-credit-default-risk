# Hallazgos, con sus cifras

Todas las cifras salen de los outputs de los [notebooks](../notebooks). El resumen está en el [README](../README.md) y el método, en [metodologia.md](metodologia.md).

## La ausencia de un registro es una variable, y no significa lo mismo en cada fuente

| Qué se mide | Resultado |
|---|---|
| Clientes sin ningún crédito en el buró | 44.020 (14,31%), **10,12%** de default frente al 7,73% |
| Clientes sin ninguna solicitud previa al prestamista | 16.454 (5,35%), **5,96%** frente al 8,19% |
| Solapamiento entre las dos ausencias | V de Cramér **0,0047**, solo 2.470 clientes (0,80%) faltan en las dos |

Las dos ausencias tienen **signo opuesto**: la del buró es opacidad y penaliza; la del historial interno es un cliente nuevo y protege. El cruce ordena el riesgo de forma aditiva, del 5,72% de quien tiene buró y no previas al 10,29% de quien tiene previas y no buró, así que las dos banderas se conservan porque miden fenómenos distintos. Lo que sí es redundante es otra cosa: los 41.519 clientes con las consultas al buró en nulo están contenidos al 100% dentro de los 44.020 sin historial.

Lo que **no** se cumplió fue la relación simple entre el número de créditos y el riesgo: el patrón tiene forma de U en ambas tablas, del 10,12% sin historial al mínimo de 7,40% entre 3 y 5 créditos y un repunte al 8,18% a partir de 11 créditos.

## El grupo vacío contamina la medición, y el conteo tenía la ventana escondida

| Feature | Medición global | Condicionada a tener historial |
|---|---|---|
| `BUREAU_CLOSED_COUNT` (protectora) | 0,1085 | **0,0948**, la señal estaba inflada |
| `BUREAU_ACTIVE_COUNT` (penalizadora) | 0,0587 | **0,1208**, la señal estaba enmascarada |
| `BUREAU_LOAN_COUNT` (suma de ambas) | 0,0465 | **0,0098**, ruido puro |

La distorsión del `fillna(0)` **depende del signo de la variable**: los sin historial, metidos en el bin 0, inflaban el gradiente de la protectora y aplanaban el de la penalizadora, hasta invertir el conteo primario. Y sumar ambas en una sola variable de créditos totales cancela ambas fuerzas.

Ese 0,0098 tampoco era ruido, era **el conteo sin su ventana**: el buró observa 8,0000 años exactos, así que censura por la izquierda a quien lleva más tiempo pidiendo. Normalizado por los años observados, rinde **0,1569**, dieciséis veces más, con un gradiente monótono del 6,12% al 16,15%. El mismo mecanismo aparece en el historial interno, donde el conteo pasa de 0,0210 a **0,1149**.

## Una flag mide cómo la construiste, no lo que dice su nombre

`BUREAU_HAS_ANY_OVERDUE` se definió como "máximo histórico de mora > 0". Con un 64,73% de nulos en esa columna, el nulo evalúa a `False`, así que la variable no dice "tuvo mora" sino **"tuvo mora reportada"**: de los 3.334 clientes con mora **activa**, 1.834 figuraban como limpios, lo cual es imposible por definición. Partiendo del grupo bien, la señal aparece ordenada: sin mora 7,02%, mora histórica ya saldada 9,30% y mora activa hoy **16,20%**.

La misma estructura tripartita de nulo, cero y valor aparece en la cuota del buró, y ahí el orden **no** es monótono: sin cuota reportada 7,50%, cuota real 8,88%, y en medio los que reportan cuota **a cero** con un 6,32%, el grupo más seguro de los tres. El cero no es ausencia de información; es un crédito saldado, así que una flag `notna()` fusiona el grupo protector con el arriesgado y diluye la señal a +0,75pp frente a los +2,56pp del contraste real.

## El tamaño de un grupo no dice nada sobre su valor

De las 43 variables con cola analizadas en la tabla principal, 20 pasaron el filtro tras Bonferroni, y lo hicieron **en dos direcciones opuestas**: los outliers financieros y de scores tienen delta negativo (`EXT_SOURCE_2` -6,28pp, son los mejores pagadores del dataset) y los de conteo familiar y círculo social lo tienen positivo (`DEF_60_CNT_SOCIAL_CIRCLE` +6,84pp). Una única regla de capping habría borrado ambas.

El caso extremo está en `bureau`: el límite de crédito negativo en tarjeta afecta a **323 clientes, el 0,123%** de los que tienen historial, con un delta de **+12,72pp**, el más alto de la tabla. Severidad máxima e impacto de cartera casi nulo: la fase de features no la descarta por su Information Value bajo (0,0020 sin la presencia del buró), la conserva protegida por la severidad del efecto medido.

## El panel mensual aporta la dimensión que el snapshot no ve

`bureau_balance` cubre solo al 29,99% de los clientes, y su mera presencia **no discrimina** (+0,10pp, p = 0,35): la disponibilidad del panel la decide el buró, no el cliente. Lo que sí discrimina es **cuándo** ocurrió la mora: del 7,54% de quien la tuvo hace más de 24 meses al **13,20%** de quien la tuvo en los últimos 3 meses.

La flag de impago reciente, medida sobre la recencia relativa a la ventana observada de cada crédito, da **+4,92pp sobre 14.288 clientes**, por encima de la de fallido (+2,94pp) y de la de cualquier impago (+2,74pp), y complementa a `bureau` en vez de duplicarlo: V de Cramér 0,3945 entre ambas, y el panel **rescata 16.000 clientes** que la mora agregada del snapshot no marcaba. En sentido contrario, la variable con el rank-biserial más alto del panel (0,1502) se descarta por correlacionar con -0,7451 con la longitud de historial que ya aporta `bureau`: la señal más fuerte en crudo no siempre entra.

## El historial interno responde preguntas que la solicitud no puede

`previous_application` es la tabla de mayor cobertura (94,65% de los clientes) y sus tres señales de primer orden no están en ninguna columna cruda:

| Feature | r_rb | Qué mide |
|---|---|---|
| `PREV_CREDIT_APPLICATION_RATIO` | **0,1458** | Lo concedido frente a lo solicitado |
| `PREV_IMPLIED_COST_MEAN` | **0,1334** | Coste implícito: cuota × plazo / concedido |
| `PREV_REFUSED_RATIO` | **0,1204** | Proporción de solicitudes rechazadas |

El coste implícito proviene de la propia multicolinealidad: si cuota, plazo e importe correlacionan entre 0,72 y 0,82, la información nueva radica en cómo se relacionan entre sí. A nivel de solicitud, rinde 0,1111 frente al 0,0532 de la cuota, el 0,0526 del plazo y el 0,0287 del importe. Y **no se puede calcular en la solicitud que se evalúa**, porque `application_train` no trae plazo pactado: es un argumento que justifica esta tabla por sí solo.

La sobreconcesión va en contra de la intuición: recibir **menos** de lo pedido protege (6,87%), recibir la cifra exacta sale peor (8,80%) y el exceso grande dispara (**14,12%** por encima de 1,3 veces lo solicitado). Y el rechazo no es un evento homogéneo: entre las rechazadas, el motivo va del **6,25%** de default por rechazo administrativo al **20,93%** por rechazo por scoring externo, así que contar rechazos sin distinguir el motivo mezcla cosas opuestas.
