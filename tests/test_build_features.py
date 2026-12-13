"""Test de integración de la capa 1 contra el dato real (src/features/build_features.py).

Los demás tests del bloque 1 corren sobre frames sintéticos, que verifican la lógica pero no
las cifras. Este corre el camino completo, carga, limpieza y partición, sobre
application_train de verdad, y fija la puerta de salida del punto 1.1.

Lo que protege por encima de las cifras es **el orden de las capas**. La limpieza es capa 1 y
va antes del split: si alguien los invierte, el fichero de partición pasa a declarar 19
clientes que no existen en la matriz, y eso es lo que detecta el test de cobertura exacta.

Se salta entero si no está el csv, que no viaja con el repo.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import RAIZ
from src.data.loader import load_table
from src.features.build_features import (
    cargar_y_limpiar,
    informe_base,
    matriz_de_features,
    preparar_application,
)
from src.features.cleaning import filas_a_eliminar
from src.features.params import alfa_bonferroni
from src.features.split import cargar_split, mascara, solo_train

# --- puerta de salida del punto 1.1, medida contra el dato real ------------------------------
FILAS_CRUDAS = 307_511
FILAS_LIMPIAS = 307_492
COLUMNAS_CRUDAS = 122
# 92 y no 90: FLAG_CONT_MOBILE y DEF_60_CNT_SOCIAL_CIRCLE se descartaron comparando contra la
# tasa de default sobre train completo, así que la capa 1 ya no las elimina. Sobreviven para
# que la 2b las juzgue sobre solo_train, que es la evidencia que vale.
COLUMNAS_LIMPIAS = 92
CENTINELA_MARCADO = 55_374
POSITIVOS = 24_825
TASA_CRUDA = 8.0729
TASA_LIMPIA = 8.0734

# desglose real de las filas eliminadas, que no es el del frame sintético de test_cleaning
MOTIVOS = 5
FILAS_BRUTAS = 21
FILAS_NETAS = 19
SOLAPES = 2

sin_csv = pytest.mark.skipif(
    not (RAIZ / "data" / "raw" / "application_train.csv").exists(),
    reason="data/raw no viaja con el repo",
)
pytestmark = sin_csv


@pytest.fixture(scope="module")
def cruda():
    return load_table("application_train", reduce_memory=False)


@pytest.fixture(scope="module")
def limpia():
    """Solo limpieza: es lo que mide la puerta del punto 1.1."""
    return cargar_y_limpiar()


@pytest.fixture(scope="module")
def base():
    """Capa 1 entera, limpieza más features: la puerta del punto 1.2."""
    return preparar_application()


@pytest.fixture(scope="module")
def tablas_auxiliares(base):
    """Lo caro del 5.3, cacheado por módulo y sin tocar `PARAMS`: el split y las tres tablas, con
    el mismo criterio de carga que el 5.2 (`bureau` y `previous_application` sin reducir memoria).
    `cargar_cortes()` sí muta `PARAMS`, así que va aparte en `base_ensamblada`, de function scope,
    para no fijarse antes del snapshot de `restaurar_params` (conftest.py) y filtrarse a otros
    ficheros, como ya explica el mismo desdoblamiento en `tests/test_ensamblado.py`."""
    split = cargar_split()
    bureau = load_table("bureau", reduce_memory=False)
    bb = load_table("bureau_balance")
    prev = load_table("previous_application", reduce_memory=False)
    return base, split, bureau, bb, prev


@pytest.fixture
def base_ensamblada(tablas_auxiliares):
    """La base con las tres auxiliares del 5.2 ya pegadas: las 180 columnas que el pipeline exige
    desde el 5.3, con el contrato de `verificar_contrato_columnas()` en verde."""
    from src.features.build_features import cargar_cortes, ensamblar_auxiliares

    base, split, bureau, bb, prev = tablas_auxiliares
    cargar_cortes(split, sobrescribir=True)
    return ensamblar_auxiliares(base, bureau, bb, prev)


def test_la_limpieza_reproduce_la_puerta_de_salida(cruda, limpia):
    assert len(cruda) == FILAS_CRUDAS
    assert cruda.shape[1] == COLUMNAS_CRUDAS
    assert len(limpia) == FILAS_LIMPIAS
    assert limpia.shape[1] == COLUMNAS_LIMPIAS


def test_el_desglose_de_filas_eliminadas_es_el_del_dato_real(cruda):
    """Cinco motivos, 21 brutas y 19 netas con 2 solapes."""
    from src.features.cleaning import FILAS_POR_CATEGORIA, FILAS_POR_NULO

    bruto = sum(
        int(cruda[c].eq(v).sum())
        for c, v in [("CODE_GENDER", "XNA"), ("NAME_FAMILY_STATUS", "Unknown")]
    ) + sum(int(cruda[c].isna().sum()) for c in FILAS_POR_NULO)
    neto = int(filas_a_eliminar(cruda).sum())

    assert len(FILAS_POR_CATEGORIA) + len(FILAS_POR_NULO) == MOTIVOS
    assert bruto == FILAS_BRUTAS
    assert neto == FILAS_NETAS
    assert bruto - neto == SOLAPES


def test_el_centinela_marca_los_mismos_de_siempre(limpia):
    assert int(limpia["FLAG_DAYS_EMPLOYED_ANOMALY"].sum()) == CENTINELA_MARCADO
    assert int(limpia["DAYS_EMPLOYED"].isna().sum()) == CENTINELA_MARCADO
    assert not limpia["DAYS_EMPLOYED"].eq(365243).any()
    assert pd.api.types.is_numeric_dtype(limpia["DAYS_EMPLOYED"]), "no puede volverse object"


def test_la_limpieza_no_se_lleva_ni_un_positivo(cruda, limpia):
    """Las 19 filas eliminadas son todas TARGET a 0, así que solo baja el denominador."""
    assert int(cruda["TARGET"].sum()) == POSITIVOS
    assert int(limpia["TARGET"].sum()) == POSITIVOS
    assert round(cruda["TARGET"].mean() * 100, 4) == TASA_CRUDA
    assert round(limpia["TARGET"].mean() * 100, 4) == TASA_LIMPIA


def test_el_informe_de_la_puerta_cuadra(cruda, limpia):
    inf = informe_base(cruda, limpia).set_index("medida")
    assert inf.loc["filas", "limpia"] == FILAS_LIMPIAS
    assert inf.loc["columnas", "limpia"] == COLUMNAS_LIMPIAS
    assert inf.loc["filas eliminadas (netas)", "cruda"] == FILAS_NETAS
    assert inf.loc["% default", "limpia"] == TASA_LIMPIA
    assert inf.loc["centinela marcado", "limpia"] == CENTINELA_MARCADO


# --- lo que de verdad protege el orden -------------------------------------------------------


def test_el_split_cubre_exactamente_la_poblacion_limpia(limpia):
    """Si alguien parte antes de limpiar, el split declara 19 clientes que no están en la matriz."""
    split = cargar_split()
    assert set(split["SK_ID_CURR"]) == set(limpia["SK_ID_CURR"]), (
        "la partición y la tabla limpia no cubren los mismos clientes: probablemente el split "
        "se construyó sobre la tabla cruda, o sea antes de la limpieza"
    )
    assert len(split) == FILAS_LIMPIAS


def test_las_dos_partes_suman_la_poblacion_limpia():
    split = cargar_split()
    train, valid = mascara(split, "train"), mascara(split, "valid")
    assert int(train.sum()) + int(valid.sum()) == FILAS_LIMPIAS
    assert int(split["TARGET"].sum()) == POSITIVOS


def test_ninguna_fila_eliminada_sobrevive_en_el_split(cruda):
    """Los 19 identificadores que la limpieza quita no pueden estar en la partición."""
    eliminados = set(cruda.loc[filas_a_eliminar(cruda), "SK_ID_CURR"])
    assert len(eliminados) == FILAS_NETAS
    assert not eliminados & set(cargar_split()["SK_ID_CURR"])


# --- puerta de salida del punto 1.2, las features de capa 1 ----------------------------------
# La tripartita del bloque edificio es la cifra que la fija. El notebook la computó sobre 15
# columnas, los 14 _AVG más TOTALAREA_MODE, aunque su prosa describa el bloque como 46; el
# detalle de los tres recuentos está en el comentario de cabecera de application.py. Aquí
# sobreviven esas mismas 15 tras la limpieza y la clasificación no cambia ni un grupo.
#
# Las tasas sí son las del EDA. Los n **no**: el notebook corrió sobre las 307.511 crudas y da
# 81.552, 77.794 y 148.165. Los de aquí son los de la población de modelado, esos mismos menos
# las 19 filas que la limpieza quita (4, 7 y 8 respectivamente). No es una diferencia a
# reconciliar, es que la población cambió.
COMPLETO, PARCIAL, TODO_NULO = 6.96, 7.03, 9.23
N_COMPLETO, N_PARCIAL, N_TODO_NULO = 81_548, 77_787, 148_157
N_CRUDOS_DEL_EDA = (81_552, 77_794, 148_165)
COLUMNAS_CON_FEATURES = 101  # las 92 limpias más las 9 features de capa 1
COLUMNAS_DE_MATRIZ = 99  # las mismas sin la etiqueta ni el identificador, que no son features
FEATURES_DE_CAPA1 = 9

GRUPOS = ("completo", "parcial", "todo nulo")


def _tripartita(conteo, target, top):
    """n y tasa de los tres grupos de completitud, para el denominador que se le pase."""
    grupo = np.select([conteo.eq(top), conteo.eq(0)], ["completo", "todo nulo"], default="parcial")
    tab = pd.DataFrame({"g": grupo, "t": target}).groupby("g")["t"].agg(["size", "mean"])
    return [(int(tab.loc[k, "size"]), round(tab.loc[k, "mean"] * 100, 2)) for k in GRUPOS]


def test_los_n_de_la_puerta_son_los_del_eda_menos_las_filas_limpiadas():
    """Que la diferencia sea exactamente las 19, y no un desajuste que nadie ha mirado."""
    nuestros = (N_COMPLETO, N_PARCIAL, N_TODO_NULO)
    assert [c - n for c, n in zip(N_CRUDOS_DEL_EDA, nuestros)] == [4, 7, 8]
    assert sum(N_CRUDOS_DEL_EDA) - sum(nuestros) == FILAS_NETAS
    assert sum(nuestros) == FILAS_LIMPIAS


def test_la_tripartita_del_bloque_edificio_reproduce_las_tasas_del_eda(base):
    n_cols = int(base["BUILDING_INFO_COUNT"].max())

    assert n_cols == 15, "el bloque edificio ya no tiene las 15 columnas que sobreviven"
    assert _tripartita(base["BUILDING_INFO_COUNT"], base["TARGET"], n_cols) == [
        (N_COMPLETO, COMPLETO),
        (N_PARCIAL, PARCIAL),
        (N_TODO_NULO, TODO_NULO),
    ]


# Cuánto pesa TOTALAREA_MODE dentro del denominador, que es lo que sostiene el comentario de
# cabecera de application.py. Los recuentos de 43 y 15 clasifican idéntico, y de ahí es fácil
# concluir de más y dar por bueno cualquier denominador mientras las categóricas se queden
# fuera. No: quitando esa columna quedan las 14 con pareja, que es el recuento de 42 del
# notebook una vez colapsan sus pares, y la tripartita se mueve.
TRIPARTITA_SIN_TOTALAREA = [(81_562, 6.96), (77_128, 7.05), (148_802, 9.22)]
SOLO_TIENEN_TOTALAREA = 645
COMPLETOS_QUE_LO_PIERDEN = 14


def test_totalarea_mode_mueve_la_tripartita_y_por_eso_esta_en_el_contrato(base):
    """Sin ella, 645 clientes con dato del edificio pasan a leerse como si no tuvieran ninguno."""
    from src.features.application import COLUMNAS_EDIFICIO

    con_pareja = [c for c in COLUMNAS_EDIFICIO if c != "TOTALAREA_MODE"]
    conteo = base[con_pareja].notna().sum(axis=1)

    completa = [(N_COMPLETO, COMPLETO), (N_PARCIAL, PARCIAL), (N_TODO_NULO, TODO_NULO)]
    assert len(con_pareja) == 14
    assert _tripartita(conteo, base["TARGET"], 14) == TRIPARTITA_SIN_TOTALAREA
    assert TRIPARTITA_SIN_TOTALAREA != completa, "si coincidieran, el test no diría nada"
    assert (
        int(conteo.eq(0).sum() - base["BUILDING_INFO_COUNT"].eq(0).sum()) == SOLO_TIENEN_TOTALAREA
    )
    assert int(conteo.eq(14).sum() - base["BUILDING_INFO_COUNT"].eq(15).sum()) == (
        COMPLETOS_QUE_LO_PIERDEN
    )


def test_las_banderas_de_ausencia_reproducen_su_cobertura(base):
    assert int(base["HAS_BUILDING_INFO"].eq(0).sum()) == N_TODO_NULO
    assert int(base["HAS_BUREAU_INFO"].eq(0).sum()) == 41_516
    assert int(base["FLAG_EXT_SOURCE_1_NULL"].sum()) == 173_370
    assert int(base["FLAG_EXT_SOURCE_3_NULL"].sum()) == 60_962
    assert round(base["FLAG_EXT_SOURCE_1_NULL"].mean() * 100, 2) == 56.38
    assert round(base["FLAG_EXT_SOURCE_3_NULL"].mean() * 100, 2) == 19.83


def test_el_nulo_de_las_seis_consultas_al_buro_es_el_mismo(base):
    """Es lo que justifica una sola bandera para el bloque y no seis."""
    from src.features.application import columnas_buro

    cols = columnas_buro(base)
    assert len(cols) == 6
    assert base[cols].isna().nunique(axis=1).eq(1).all()


def test_los_ratios_de_capa1_no_inventan_datos(base):
    assert int(base["EMPLOYED_TO_AGE_RATIO"].isna().sum()) == CENTINELA_MARCADO
    assert not np.isinf(base["LTV"].dropna()).any()
    assert base["AGE_YEARS"].between(20, 70).all()
    assert base.shape[1] == COLUMNAS_CON_FEATURES


def test_la_capa1_no_toca_el_recuento_de_filas(limpia, base):
    """Las features añaden columnas y no quitan clientes."""
    assert len(base) == len(limpia) == FILAS_LIMPIAS
    assert base.shape[1] == limpia.shape[1] + FEATURES_DE_CAPA1


def test_el_informe_declara_el_recorrido_entero_de_columnas(cruda, limpia, base):
    """122, 92 y 101 salen del informe, para que el cierre no tenga que contarlas a mano."""
    inf = informe_base(cruda, limpia, base).set_index("medida")
    assert inf.loc["columnas", "cruda"] == COLUMNAS_CRUDAS
    assert inf.loc["columnas", "limpia"] == COLUMNAS_LIMPIAS
    assert inf.loc["columnas", "con features"] == COLUMNAS_CON_FEATURES
    assert inf.loc["features de capa 1", "con features"] == FEATURES_DE_CAPA1


# --- la ruta de inferencia, contra el dato real ----------------------------------------------

FILAS_TEST = 48_744
NULOS_ANNUITY_TEST = 24


def test_application_test_no_pierde_ni_un_cliente():
    """Con el borrado de filas dentro de la limpieza, estos 24 desaparecían en silencio.

    En una submission eso es una entrega inválida, y en la API un solicitante sin cuota
    declarada que se queda sin score en vez de recibir uno.
    """
    cruda = load_table("application_test", reduce_memory=False)
    limpia_test = cargar_y_limpiar("application_test")

    assert int(cruda["AMT_ANNUITY"].isna().sum()) == NULOS_ANNUITY_TEST
    assert len(cruda) == FILAS_TEST
    assert len(limpia_test) == FILAS_TEST, "la ruta de inferencia no puede perder clientes"
    assert "TARGET" not in limpia_test.columns


def test_las_provisionales_llegan_a_la_matriz(base):
    """Sobreviven a la capa 1 justo para que la 2b pueda decidirlas sobre el split."""
    from src.features.cleaning import COLUMNAS_PROVISIONALES

    for col in COLUMNAS_PROVISIONALES:
        assert col in base.columns


# --- la remedición del 5.5 de los dos provisionales de application_train ---------------------


def test_informe_provisionales_reproduce_el_comentario_de_cleaning_sobre_la_tabla_cruda(cruda):
    """Antes de remedir sobre train, los estratos tienen que reproducir las cifras del comentario
    de `COLUMNAS_PROVISIONALES` (`cleaning.py`), medidas sobre las 307.511 filas crudas. Si no
    cuadran, los estratos de `DEF_30_CNT_SOCIAL_CIRCLE` están mal definidos.
    """
    from src.features.build_features import informe_provisionales_application

    informe = informe_provisionales_application(cruda)
    assert informe.loc["FLAG_CONT_MOBILE", "pearson_r"] == pytest.approx(0.0004, abs=5e-5)
    assert informe.loc["FLAG_CONT_MOBILE", "n_pos"] == 306_937

    esperado = {
        "DEF_60_CNT_SOCIAL_CIRCLE | DEF_30==1": (0.9419, 0.01623, 19_862),
        "DEF_60_CNT_SOCIAL_CIRCLE | DEF_30==2": (1.8476, 0.1344, 4_529),
        "DEF_60_CNT_SOCIAL_CIRCLE | DEF_30>=3": (3.8636, 0.1997, 1_378),
        "DEF_30_CNT_SOCIAL_CIRCLE | DEF_60==0": (1.7590, 4.421e-10, 9_397),
    }
    for fila, (efecto, p, n_pos) in esperado.items():
        assert informe.loc[fila, "efecto"] == pytest.approx(efecto, abs=5e-4), fila
        assert informe.loc[fila, "p"] == pytest.approx(p, rel=1e-3), fila
        assert informe.loc[fila, "n_pos"] == n_pos, fila


def test_informe_provisionales_remedido_sobre_train():
    """La remedición real del 5.5, sobre los 245.993 de train y no sobre la tabla cruda.

    `FLAG_CONT_MOBILE` sigue sin sostenerse (r casi nulo, incluso cambia de signo), lo que dice su
    campo `remedir`. `DEF_60_CNT_SOCIAL_CIRCLE` sigue sin efecto propio dentro de los tres
    estratos de `DEF_30` (ningún p pasa `alfa_bonferroni`), y `DEF_30` sigue separando dentro de
    los clientes sin `DEF_60`, con una p que no ha perdido su orden de magnitud.
    """
    from src.features.build_features import informe_provisionales_application

    train = solo_train(preparar_application(), cargar_split())
    assert len(train) == 245_993
    informe = informe_provisionales_application(train)

    assert informe.loc["FLAG_CONT_MOBILE", "pearson_r"] == pytest.approx(-0.0009, abs=5e-5)
    assert informe.loc["FLAG_CONT_MOBILE", "p"] > 0.5

    esperado = {
        "DEF_60_CNT_SOCIAL_CIRCLE | DEF_30==1": (1.0202, 0.019507, 15_847),
        "DEF_60_CNT_SOCIAL_CIRCLE | DEF_30==2": (1.6999, 0.220667, 3_581),
        "DEF_60_CNT_SOCIAL_CIRCLE | DEF_30>=3": (5.0343, 0.134812, 1_102),
        "DEF_30_CNT_SOCIAL_CIRCLE | DEF_60==0": (1.6886, 7.761e-08, 7_564),
    }
    for fila, (efecto, p, n_pos) in esperado.items():
        assert informe.loc[fila, "efecto"] == pytest.approx(efecto, abs=5e-4), fila
        assert informe.loc[fila, "p"] == pytest.approx(p, rel=1e-3), fila
        assert informe.loc[fila, "n_pos"] == n_pos, fila
    # los tres estratos de DEF_30 siguen sin significación dentro de su propia familia: los cinco
    # contrastes que este informe emite (FLAG_CONT_MOBILE y los cuatro de DEF_30/DEF_60)
    alfa = alfa_bonferroni(5)
    for fila in esperado:
        if fila != "DEF_30_CNT_SOCIAL_CIRCLE | DEF_60==0":
            assert informe.loc[fila, "p"] > alfa, fila
        else:
            assert informe.loc[fila, "p"] < alfa, fila


# --- puerta de salida del punto 1.3, los 3xp99 reestimados sobre el split --------------------
# Lo que el bloque pide es la comparación entre lo reestimado y la referencia del EDA, "para que
# la desviación quede medida y no supuesta". Sale cero en las diez, y por eso este test **no**
# es la guarda contra ajustar fuera del split: con desviación cero no distingue un ajuste sobre
# train de uno sobre la tabla entera. Esa guarda vive en tests/test_transformers.py, donde el
# fixture da percentiles distintos de la referencia a propósito, y en test_orden_de_capas.py,
# que es la que corre en CI.
#
# **Por qué la desviación sale cero, que está medido y no supuesto.** La regla del proyecto dice
# que un reajustable que conserva el valor del EDA o es casualidad o no se reestimó, así que la
# casualidad hay que enseñarla: con 200 submuestras aleatorias del 80%, nueve de las diez dan
# siempre el mismo valor, porque son conteos discretos y el p99 cae en una meseta de empates (su
# p99 vale 2 y el siguiente valor de la rejilla es 3, y así las nueve). Esas nueve no podían
# salir distintas con ninguna partición. La única que se mueve de verdad es el ingreso, que
# reproduce 1.417.500 en el 74% de las submuestras y recorre de 1.350.000 a 1.458.000: que la
# partición real caiga justo en la referencia es un suceso del 74%, no una certeza.
N_TRAIN = 245_993
LIMITES_SOBRE_TRAIN = {
    "AMT_INCOME_TOTAL": (1_417_500, N_TRAIN),
    "DEF_30_CNT_SOCIAL_CIRCLE": (6, 245_162),
    "DEF_60_CNT_SOCIAL_CIRCLE": (6, 245_162),
    "OBS_30_CNT_SOCIAL_CIRCLE": (30, 245_162),
    "AMT_REQ_CREDIT_BUREAU_QRT": (6, 212_866),
    "AMT_REQ_CREDIT_BUREAU_MON": (12, 212_866),
    "AMT_REQ_CREDIT_BUREAU_WEEK": (3, 212_866),
    "CNT_CHILDREN": (9, N_TRAIN),
    "CNT_FAM_MEMBERS": (15, N_TRAIN),
    "OWN_CAR_AGE": (64, 83_745),
}


@pytest.fixture(scope="module")
def winsor(base):
    from src.features.build_features import matriz_de_features
    from src.features.split import solo_train
    from src.features.transformers import Winsorizador

    entrenamiento = matriz_de_features(solo_train(base))
    assert len(entrenamiento) == N_TRAIN
    return Winsorizador().fit(entrenamiento)


def test_los_3xp99_reestimados_sobre_train_reproducen_la_referencia_del_eda(winsor):
    from src.features.transformers import informe_winsorizacion

    assert winsor.limites_ == {c: float(v) for c, (v, _) in LIMITES_SOBRE_TRAIN.items()}
    assert winsor.n_ajuste_ == {c: n for c, (_, n) in LIMITES_SOBRE_TRAIN.items()}
    assert (informe_winsorizacion(winsor)["% desviación"] == 0).all()


def test_ajustar_capa2a_ajusta_sobre_train_y_registra_lo_reestimado(base):
    """El camino completo, que es lo que el test de arriba no cubre: fija sobre solo_train().

    Escribe de verdad en `PARAMS`, y quien lo deshace es la fixture autouse de conftest.py: sin
    ella este fichero, que corre antes que test_params.py, le rompería allí dos tests.
    """
    from src.features.build_features import ajustar_capa2a
    from src.features.params import parametro, valor

    w, inf = ajustar_capa2a(base)
    assert w.limites_ == {c: float(v) for c, (v, _) in LIMITES_SOBRE_TRAIN.items()}
    assert (inf["% desviación"] == 0).all()
    assert valor("app_winsor_amt_income_total") == 1_417_500
    assert parametro("app_cap_p99_own_car_age").n_train_operativo == 83_745


def test_el_contrato_de_nombres_es_el_de_la_matriz_y_no_el_de_la_base(base):
    """Las 101 de la base menos la etiqueta y el identificador, que no son features.

    Con la base entera el contrato prometía 101 columnas y `transform` sobre la X devolvía
    100, y el test de contrato no lo veía porque ajustaba y transformaba el mismo frame.
    """
    from src.features.build_features import matriz_de_features
    from src.features.transformers import Winsorizador

    X = matriz_de_features(base)
    assert base.shape[1] == COLUMNAS_CON_FEATURES
    assert X.shape[1] == COLUMNAS_DE_MATRIZ
    assert not {"TARGET", "SK_ID_CURR"} & set(X.columns)

    prometidas = list(Winsorizador().fit(X).get_feature_names_out())
    assert prometidas == list(X.columns)


def test_la_columna_que_la_limpieza_elimina_no_llega_a_winsorizarse(base, winsor):
    """OBS_60 es descarte firme y DEF_60 provisional: solo una de las dos se capa."""
    assert "OBS_60_CNT_SOCIAL_CIRCLE" not in base.columns
    assert "OBS_60_CNT_SOCIAL_CIRCLE" not in winsor.limites_
    assert "DEF_60_CNT_SOCIAL_CIRCLE" in winsor.limites_


# --- puerta de salida del punto 1.4, el ensamblado de las capas 2 -----------------------------
# El reparto de buckets suma las 180 que ve el ColumnTransformer desde el 5.3 (antes 101): las
# 178 de la matriz ensamblada más los dos ratios que añade el 1.3. Cuidado con el otro 101, el de
# COLUMNAS_CON_FEATURES: ese es solo la capa 1 de application_train, sin las auxiliares, y sigue
# en 101 porque el 5.3 no lo toca.
COLUMNAS_DEL_COLUMNTRANSFORMER = 180
# lo que emite el ColumnTransformer, antes del SelectorIV: no se mueve con el 5.8, porque
# informe_buckets() lee output_indices_ del propio ColumnTransformer y no ve lo que pasa detrás
COLUMNAS_QUE_EMITE_EL_COLUMNTRANSFORMER = 218
# la matriz que de verdad entrega ajustar_pipeline(), con el SelectorIV del 5.8 al final:
# descarta lo que las recetas y el 5.6 ya sacan (18 columnas), los perdedores del 5.7 cuya
# ganadora se queda y las candidatas cuyo IV no llega a min_iv, medido sobre los 245.993 de train
# (PUERTA_5_8 en test_iv.py). Era 164 hasta que el término de la interacción dejó de protegerse
COLUMNAS_DE_LA_MATRIZ_FINAL = 163
COLUMNAS_DE_OHE = 52
BUCKETS = {"num": 93, "ohe": 14, "ord": 1, "woe": 1, "tgt": 1, "bin": 39, "cero": 30, "tray": 1}


@sin_csv
def test_la_matriz_final_sale_de_180_columnas_y_da_218(base_ensamblada):
    """La cifra de la puerta del 5.3, contra la tabla real y no contra el frame sintético."""
    from src.features.build_features import ajustar_pipeline
    from src.features.pipeline import informe_buckets
    from src.features.split import cargar_split, solo_train
    from src.features.transformers import RatiosPosteriores, Winsorizador

    split = cargar_split()
    entrenamiento = solo_train(base_ensamblada, split)
    matriz = matriz_de_features(entrenamiento)
    previo = RatiosPosteriores().fit(matriz).transform(Winsorizador().fit(matriz).transform(matriz))
    pipeline, salida = ajustar_pipeline(base_ensamblada, split)
    informe = informe_buckets(previo, pipeline)

    assert previo.shape[1] == COLUMNAS_DEL_COLUMNTRANSFORMER
    assert dict(zip(informe["bucket"], informe["entran"])) == BUCKETS
    assert sum(BUCKETS.values()) == COLUMNAS_DEL_COLUMNTRANSFORMER
    assert len(salida) == len(entrenamiento)
    assert int(salida.isna().sum().sum()) == 0, "la matriz no puede salir con ningún NaN"
    # las dos cifras de la puerta salen del informe y no de contarlas a mano
    assert informe.set_index("bucket").loc["ohe", "salen"] == COLUMNAS_DE_OHE
    assert informe["salen"].sum() == COLUMNAS_QUE_EMITE_EL_COLUMNTRANSFORMER


@sin_csv
def test_el_ohe_expande_sus_14_columnas_en_52(base_ensamblada):
    """El resto de la aritmética: 93 + 52 + 1 + 1 + 1 + 39 + 30 + 1 son las 218 que emite el
    ColumnTransformer, antes de que el SelectorIV del 5.8 saque las suyas."""
    from src.features.build_features import ajustar_pipeline
    from src.features.split import cargar_split

    pipeline, _ = ajustar_pipeline(base_ensamblada, cargar_split())
    ohe = pipeline.named_steps["columnas"].named_transformers_["ohe"]

    assert len(ohe.named_steps["codifica"].get_feature_names_out()) == COLUMNAS_DE_OHE
    assert (
        sum(BUCKETS.values()) - BUCKETS["ohe"] + COLUMNAS_DE_OHE
        == COLUMNAS_QUE_EMITE_EL_COLUMNTRANSFORMER
    )


@sin_csv
def test_el_selector_iv_deja_la_matriz_en_163(base_ensamblada):
    """La puerta del 5.8: lo que de verdad sale de `ajustar_pipeline()`, después del
    `SelectorIV`. `PUERTA_5_8` en `tests/test_iv.py` fija el IV de cada candidata que sostiene
    este número."""
    from src.features.build_features import ajustar_pipeline
    from src.features.split import cargar_split

    _, salida = ajustar_pipeline(base_ensamblada, cargar_split())

    assert salida.shape[1] == COLUMNAS_DE_LA_MATRIZ_FINAL


@sin_csv
def test_los_dos_180_no_son_el_mismo_y_se_distinguen(base_ensamblada):
    """El guardián que el plan pedía: coinciden en número y no en contenido.

    El de la capa 1 ensamblada lleva `TARGET` y `SK_ID_CURR`; el del ColumnTransformer lleva en
    su lugar los dos ratios del 1.3. Confundirlos deja un conteo equivocado pasando por bueno.
    """
    from src.features.transformers import RatiosPosteriores, Winsorizador

    matriz = matriz_de_features(base_ensamblada)
    previo = RatiosPosteriores().fit(matriz).transform(Winsorizador().fit(matriz).transform(matriz))

    assert base_ensamblada.shape[1] == COLUMNAS_CON_FEATURES + 79 == COLUMNAS_DEL_COLUMNTRANSFORMER
    assert {"TARGET", "SK_ID_CURR"} <= set(base_ensamblada.columns)
    assert not {"TARGET", "SK_ID_CURR"} & set(previo.columns)
    assert {"ANNUITY_TO_INCOME_RATIO", "CHILDREN_TO_FAM_RATIO"} <= set(previo.columns)
    assert not {"ANNUITY_TO_INCOME_RATIO", "CHILDREN_TO_FAM_RATIO"} & set(base_ensamblada.columns)


@sin_csv
def test_la_ocupacion_se_codifica_fuera_de_fold_sobre_la_tabla_real(base_ensamblada):
    """La codificación cruzada, contra el dato real: 19 niveles y 95 valores fuera de fold.

    Y la consecuencia operativa, que es la que importa para el modelado: la matriz de
    entrenamiento tiene que salir de `fit_transform`, no de transformar después con el pipeline
    ya ajustado. Por ese segundo camino cada fila recibe la media de su propia categoría
    calculada con ella dentro, que es fuga de etiqueta en la matriz con la que se entrena.
    """
    from src.features.pipeline import COL_OCUPACION, construir_pipeline
    from src.features.split import cargar_split, solo_train

    entrenamiento = solo_train(base_ensamblada, cargar_split())
    matriz, objetivo = matriz_de_features(entrenamiento), entrenamiento["TARGET"]
    fuera_de_fold = construir_pipeline().fit_transform(matriz, objetivo)[COL_OCUPACION]
    dentro = construir_pipeline().fit(matriz, objetivo).transform(matriz)[COL_OCUPACION]

    assert dentro.nunique() == entrenamiento[COL_OCUPACION].nunique(dropna=False)
    assert fuera_de_fold.nunique() > dentro.nunique()


@sin_csv
def test_toda_numerica_con_nulos_declara_de_donde_se_recupera_su_ausencia(base_ensamblada):
    """La imputación rellena las 93 del bucket de mediana (48 de application_train más 45 de las
    auxiliares desde el 5.3), así que se declara de dónde se recupera cada una.

    Rellenar sin rastro borra la diferencia entre "vale la mediana" y "no se sabe". Este test
    comprueba contra la tabla real que ninguna numérica con nulos se queda fuera de los cinco
    grupos declarados, que las banderas exactas lo son de verdad, y fija los residuos de los
    grupos B, C y D, que es lo que hace ruidoso que crezcan.
    """
    from src.features.pipeline import (
        IMPUTACION_SIN_RASTRO,
        NUMERICAS,
        NUMERICAS_AUX,
        PRESENCIA_CASI_EXACTA,
        PRESENCIA_POR_BANDERA,
        PRESENCIA_POR_BLOQUE,
        PRESENCIA_POR_COLUMNA,
        RESIDUO_PRESENCIA_POR_COLUMNA,
        aplicar_dominio,
    )
    from src.features.split import cargar_split, solo_train
    from src.features.transformers import RatiosPosteriores, Winsorizador

    matriz = matriz_de_features(solo_train(base_ensamblada, cargar_split()))
    previo = RatiosPosteriores().fit(matriz).transform(Winsorizador().fit(matriz).transform(matriz))
    previo = aplicar_dominio(previo)
    con_nulos = {c for c in (NUMERICAS + NUMERICAS_AUX) if previo[c].isna().any()}
    declaradas = (
        set(PRESENCIA_POR_BANDERA)
        | set(PRESENCIA_POR_COLUMNA)
        | set(PRESENCIA_CASI_EXACTA)
        | set(PRESENCIA_POR_BLOQUE)
        | set(IMPUTACION_SIN_RASTRO)
    )

    assert con_nulos == declaradas, (
        f"sin declarar: {sorted(con_nulos - declaradas)}; declaradas y sin nulos: "
        f"{sorted(declaradas - con_nulos)}"
    )
    for numerica, bandera in PRESENCIA_POR_BANDERA.items():
        nulo = previo[numerica].isna()
        casa = (previo[bandera] == 0).equals(nulo) or (previo[bandera] == 1).equals(nulo)
        assert casa, f"{bandera} no reproduce el patrón de nulos de {numerica}"

    # grupo B: recuperación exacta por otra columna de la matriz. `RESIDUO_PRESENCIA_POR_COLUMNA`
    # no es un fallo de la máscara (la máscara recupera el NaN exacto, comprobado abajo): es
    # cuántos de los que sí tienen panel mensual caen en esa condición, y por eso se mide entre
    # `HAS_BUREAU_BALANCE == 1` y no como lo que la máscara deja sin explicar
    con_panel = previo["HAS_BUREAU_BALANCE"].eq(1)
    for numerica, condicion in PRESENCIA_POR_COLUMNA.items():
        nulo = previo[numerica].isna()
        recupera = previo["HAS_BUREAU_BALANCE"].eq(0) | condicion(previo)
        assert recupera.equals(nulo), f"{numerica}: la máscara no reproduce el NaN exacto"
        dentro_del_panel = int((nulo & con_panel).sum())
        assert dentro_del_panel == RESIDUO_PRESENCIA_POR_COLUMNA[numerica], (
            f"{numerica}: {dentro_del_panel} con panel y NaN, esperado "
            f"{RESIDUO_PRESENCIA_POR_COLUMNA[numerica]}"
        )

    # grupo C: recuperación casi exacta, con su residuo entre quien sí tiene la tabla que
    # recupera la bandera (bureau para las tres de bureau, FLAG_OWN_CAR ya cubierto aparte)
    from src.features.pipeline import RESIDUO_PRESENCIA_CASI_EXACTA

    sin_bureau = previo["HAS_BUREAU_HISTORY"].eq(0)
    columnas_bureau_casi_exactas = (
        "BUREAU_CURRENT_OVERDUE_SUM",
        "BUREAU_MAX_OVERDUE_EVER",
        "BUREAU_DEBT_CREDIT_RATIO",
    )
    for numerica in columnas_bureau_casi_exactas:
        bandera = PRESENCIA_CASI_EXACTA[numerica]
        nulo = previo[numerica].isna()
        residuo = int((nulo & ~sin_bureau & previo[bandera].ne(0)).sum())
        assert residuo == RESIDUO_PRESENCIA_CASI_EXACTA[numerica]

    # grupo D: sin rastro, con su residuo entre quien sí tiene la tabla de origen
    con_bureau = previo["HAS_BUREAU_HISTORY"].eq(1)
    con_previas = previo["HAS_PREV_APPLICATION"].eq(1)
    for numerica, esperado in IMPUTACION_SIN_RASTRO.items():
        grupo = con_bureau if numerica.startswith("BUREAU") else con_previas
        if numerica in ("AMT_GOODS_PRICE", "LTV", "EXT_SOURCE_2"):
            residuo = int(previo[numerica].isna().sum())
        else:
            residuo = int((previo[numerica].isna() & grupo).sum())
        assert residuo == esperado, f"{numerica}: residuo medido {residuo}, esperado {esperado}"


@sin_csv
def test_la_antiguedad_del_coche_pierde_cuatro_clientes_al_imputar():
    """El residuo declarado: los que dicen tener coche y no dicen desde cuándo.

    A esos cuatro la mediana les borra el dato y `FLAG_OWN_CAR` no lo señala. Se fija el número
    para que crecer deje de ser silencioso.
    """
    from src.features.pipeline import N_COCHE_SIN_EDAD
    from src.features.split import solo_train

    entrenamiento = solo_train(preparar_application(), cargar_split())
    con_coche = entrenamiento["FLAG_OWN_CAR"].eq("Y")

    assert int((con_coche & entrenamiento["OWN_CAR_AGE"].isna()).sum()) == N_COCHE_SIN_EDAD
    assert int((~con_coche & entrenamiento["OWN_CAR_AGE"].notna()).sum()) == 0


@sin_csv
def test_las_dos_banderas_protegidas_no_pueden_quedarse_constantes():
    """Por qué la exclusión del plan es inocua con el suelo de varianza a cero.

    No es que se confíe en que no pase: es que sobre train la 3 está al 70,99% de unos y la 6 al
    8,79%, así que ni un fold del CV del modelado las va a dejar sin variación.
    """
    from src.features.pipeline import COLUMNAS_PROTEGIDAS_DE_VARIANZA
    from src.features.split import solo_train

    entrenamiento = solo_train(preparar_application(), cargar_split())
    cuotas = {b: entrenamiento[b].mean() for b in COLUMNAS_PROTEGIDAS_DE_VARIANZA}

    assert cuotas == pytest.approx({"FLAG_DOCUMENT_3": 0.7099, "FLAG_DOCUMENT_6": 0.0879}, abs=1e-4)
    assert all(0.01 < c < 0.99 for c in cuotas.values())
