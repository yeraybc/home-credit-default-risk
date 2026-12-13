# Home Credit: qué distingue a quien no paga

[![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CI](https://github.com/yeraybc/home-credit-default-risk/actions/workflows/ci.yml/badge.svg)](https://github.com/yeraybc/home-credit-default-risk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Dos columnas que por separado no dicen nada, divididas entre sí, separan a los clientes que impagan un 5,64% de los que impagan un 18,61%.** Este proyecto busca ese tipo de señal en 31 millones de filas de historial de crédito, demuestra que es real y la deja lista para un modelo.

Son cuatro tablas relacionales de [Home Credit](https://www.kaggle.com/c/home-credit-default-risk), 307.511 solicitudes de préstamo y un 8,07% de impagos. Detrás de cada decisión hay una hipótesis, un contraste estadístico y un tamaño del efecto.

![Tasa de default según el historial de mora, el importe concedido y el motivo de rechazo](docs/hallazgos.svg)

## Lo que encontré

**1. Una de las mejores señales no existía como columna.** La deuda y el crédito concedido apenas correlacionan con el impago (menos de 0,011 cada uno). Su cociente alcanza un rank-biserial de 0,1828, con el impago subiendo tramo a tramo del 5,64% al 18,61%.

**2. La variable más obvia estaba mal construida.** La bandera "tuvo mora" daba por limpios a 1.834 de los 3.334 clientes con mora activa, porque leía los datos ausentes como un "no". Al separar bien los grupos aparece el orden real: 7,02% sin mora, 9,30% con mora ya saldada y 16,20% con mora hoy.

**3. Rellenar con ceros cambiaba el ranking.** 44.020 clientes no tienen historial en el buró e impagan un 10,12%, frente al 7,73% del resto. El `fillna(0)` habitual los mezcla con quienes tienen cero créditos de verdad, infla unas variables y tapa otras.

**4. Recibir más de lo pedido es mala señal.** Quien recibió bastante más de lo que solicitó (por encima de 1,3 veces) impaga un 14,12%. Quien recibió menos de lo pedido, un 6,87%.

Hay más en **[docs/hallazgos.md](docs/hallazgos.md)**: por qué importa el motivo de un rechazo, qué aporta el panel mensual y qué ocurre con los valores extremos.

## Qué demuestra

| Capacidad | Qué hay aquí | Dónde verlo |
|---|---|---|
| Detectar errores silenciosos | Una bandera de mora que fallaba en más de la mitad de los casos activos | [`02_eda_bureau.ipynb`](notebooks/02_eda_bureau.ipynb) |
| Rigor estadístico | Mann-Whitney, Chi², Fisher y z-test, con Bonferroni y umbral de tamaño del efecto | [`docs/metodologia.md`](docs/metodologia.md) |
| Trabajar con volumen | 31M de filas, de 4,9 GB a 0,5 GB en memoria | [`loader.py`](src/data/loader.py) |
| Crear variables que aportan | 163 features finales a partir de 180 columnas, elegidas por Information Value | [`05_feature_engineering.ipynb`](notebooks/05_feature_engineering.ipynb) |
| Evitar fugas de información | Todo lo que mira al target se ajusta solo con entrenamiento | [`pipeline.py`](src/features/pipeline.py) |
| Código en el que se puede confiar | 1.072 pruebas y CI en cada push y PR | [`tests/`](tests) |

## Estructura

```
notebooks/        La investigación, en orden: una tabla por notebook y el feature engineering al final
src/data/         Carga de las tablas y reducción de memoria
src/features/     Limpieza, agregación por cliente, selección y pipeline de scikit-learn
config/           Rutas del proyecto y la receta de features que deja cada análisis
docs/             Hallazgos completos y metodología
tests/            1.072 pruebas
```

Por dónde empezar según el tiempo que tengas: esta página en dos minutos, [`docs/hallazgos.md`](docs/hallazgos.md) en diez y [`02_eda_bureau.ipynb`](notebooks/02_eda_bureau.ipynb) para ver cómo razono con los datos delante.

## Alcance

El proyecto está cerrado: análisis de cuatro de las siete tablas y feature engineering, con una matriz final de 163 features reproducible. Cubre la solicitud, el buró externo y el historial interno del cliente. Quedan fuera el modelo de scoring y los tres paneles de pagos mensuales. Las limitaciones están detalladas en [`docs/metodologia.md`](docs/metodologia.md#limitaciones-reconocidas).

## Cómo ejecutarlo

```bash
git clone https://github.com/yeraybc/home-credit-default-risk.git
cd home-credit-default-risk
make setup       # entorno y dependencias
make test        # las pruebas que necesitan los datos se saltan si no están
```

Los datos ocupan 2,5 GB y no se versionan. Descárgalos de [Kaggle](https://www.kaggle.com/c/home-credit-default-risk/data), descomprímelos en `data/raw/` y construye la matriz de features:

```bash
make features    # escribe en data/processed/ y models/
```

Con `make help` ves el resto de comandos. Stack: Python 3.9, pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn, pytest y GitHub Actions.

## Autor

**Yeray Benito Calviño**, estudiante de Data Science en la Universidad Complutense de Madrid
[LinkedIn](https://www.linkedin.com/in/yeraybenit0) · [GitHub](https://github.com/yeraybc) · [Portfolio](https://yeraybenito.vercel.app/)

Licencia [MIT](LICENSE).
