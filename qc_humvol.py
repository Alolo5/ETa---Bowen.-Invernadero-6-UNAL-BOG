# Calculos de qc para humedad volumetrica en el suelo basados en:
# A methodological proposal for quality control of the soil moisture variable, measured in Colombian automatic agrometeorological stations
# Propuesta metodológica para el control de calidad de la variable humedad del suelo, medida en las estaciones agrometeorológicas automáticas colombianas
# Francisco Javier Hernández-Guzmán1, José Alejandro Cleves-Leguízamo2* and Eliecer David Díaz-Almanza1
# DOI: https://doi.org/10.15446/rfnam.v75n3.99145
# Adaptado en python para realizar qc en invernadero No6 en la UNAL por Humberto Alejandro Lopez Garces

import numpy as np
import pandas as pd

def crear_mascara_riego(df_est, df_riego, col_fecha_est = 'Timestamp', col_fecha_riego = 'Fecha', horas_ventana = 12):
    
    '''
    ESta funcion lo que hace es aplicar a cada fecha un booleano cuando la fecha de df_est coincide con 
    alguna fecha de df_riego.
    '''

    # En caso que la columna de tiempo no este presente en el DataFrame
    ts_est = pd.to_datetime(df_est[col_fecha_est])

    # Descarta los NaN en la columna de tiempo
    ts_riego = pd.to_datetime(df_riego[col_fecha_riego]).dropna()

    # Lista de días únicos en los que se regó (sin hora)
    # set() descarta posibles datos repetidos
    dias_riego = set(ts_riego.dt.normalize())

    # Coloca True en los dias que se realizo riego
    en_dia_riego = ts_est.dt.normalize().isin(dias_riego)

    return pd.Series(en_dia_riego, index = df_est.index)
    
def detectar_aumento_sin_riego(df, mascara_riego, col = 'm³/m³ Water Content', pasos_por_hora = 12):
    
    '''
    El primer enfoque para la relación entre precipitación y respuestas en la humedad del suelo para denotar observaciones 
    de humedad espurias fue propuesto por You et al. (2010). 
    Sin embargo, Dorigo et al. (2013) comenzaron a denotar mediciones como sospechosas cuando se registra un aumento en 
    la humedad sin la ocurrencia de lluvia significativa en las 24 h anteriores.
    '''
    x = df[col].astype(float).copy()

    # Averigua basicamente si las unidades son en % o en m3/m3. SI no se han 
    # modificado los datos originales, deberia estar en m3/m3
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica
    if x.max() <= 1.0:
        x = x * 100.0

    # Pasos diarios
    w_24h = 24 * pasos_por_hora

    # shift(1) lo que hace es subir la serie de datos en una posicion
    # Se compara (xt - xt-1) > 0 y devuelve un booleano
    # Ecuacion (1)
    cond1 = (x - x.shift(1)) > 0

    # mira las últimas 24 horas hacia atrás en cada fila y calcula su desviación estándar
    # Yo asumo que se hizo con el suavizado de la serie (rolling) debido a que ante un valor
    # muy grande, por ejemplo, lo que hace es sesgar la medicion
    sigma_24h = x.rolling(w_24h, min_periods = 2).std()

    # Ecuacion (2)
    # COmpara en el mismo tiempo la humedad de un dia con respecto a otro.
    cond2 = (x - x.shift(w_24h)) > (2 * sigma_24h)

    # Me dice si hubo riego en las ultimas 24 hrs
    hubo_riego_24h = mascara_riego.rolling(w_24h, min_periods = 1).max().astype(bool)

    # Si alguna de las condiciones no se cumple, devuelve False
    return (cond1 & cond2 & (~hubo_riego_24h)).fillna(False)


def detectar_saltos_positivos(df, mascara_riego, col = 'm³/m³ Water Content', pasos_por_hora = 12):
    '''
    Los saltos se caracterizan por un cambio repentino en las mediciones de humedad del suelo de un paso de tiempo a otro. 
    A diferencia de un pico, después del salto, la humedad no regresa al valor inicial, sino que permanece modificada 
    hasta cierto tiempo. Existen dificultades en su detección debido a la similitud en el comportamiento con los aumentos
    naturales causados por las precipitaciones. Para la aplicacion actual, la precipitacion es realmente el riego
    '''
    x = df[col].astype(float).copy()

    # Averigua basicamente si las unidades son en % o en m3/m3. SI no se han 
    # modificado los datos originales, deberia estar en m3/m3
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica
    if x.max() <= 1.0:
        x = x * 100.0

    # Fundamento matematico: teorema del punto medio
    # Derivada entre dos puntos... o pendiente
    # Se divide en dos porque (t+1)-(t-1) = 2
    d1 = (x.shift(-1) - x.shift(1)) / 2.0
    # Segunda derivada es la derivada entre derivadas
    # (xt+1-xt)-(xt-xt-1) = xt+1-2xt+xt-1
    # deltaT es unitario, es decir 5 min
    d2 = x.shift(-1) - 2 * x + x.shift(1)

    # Ecuacion (17)  
    cond1 = (x / x.shift(1) > 1.1) & (x - x.shift(1) > 0.5)
    # Ecuacion (18)  
    cond2_d1 = (d1 / d1.shift(1)).between(-0.05, 0.05)
    # Ecuacion (19)  
    cond2_d2 = (d2 / d2.shift(1)).between(-0.05, 0.05)
    cond2 = cond2_d1 & cond2_d2
    # Ecuacion (20) 
    cond3_d1 = (np.abs(d2.shift(2) / d2.shift(1)) < 0.15) & d2.shift(1) != 0.0
    # Ecuacion (21) 
    cond3_d2 = ((np.abs(d2.shift(-1) / d2)) < 0.15) & (d2 != 0.0)
    cond3 = cond3_d1 & cond3_d2

    # Ventana de 6 horas
    w = 6 * pasos_por_hora
    # Calcula el valor absoluto de la primer derivada
    abs_d1 = np.abs(d1)
    # SUma de los valores +/- 6h menos el valor en t y en t-1
    suma_ventana = abs_d1.rolling(2 * w + 1, center = True, min_periods = 1).sum() - 
        (abs_d1.shift(1).fillna(0) + abs_d1.fillna(0))
    # COnteo del num de filas desde t-6 hasta t+6 y le resto 2 que corresponden a t y en t-1
    conteo_ventana = abs_d1.rolling(2 * w + 1, center = True, min_periods = 1).count() - 2
    # Ecuacion (22), que es el promedio realmente. Evita ademas que se divida por cero
    media_entorno = suma_ventana / conteo_ventana.replace(0, np.nan)
    # Condicion de la ecuacion (22)
    cond4 = media_entorno < 0.5
    
    # Ecuacion (23)
    cond5 = (d1.shift(1) + d1) > (10 * media_entorno)
    # Ecuacuon (24 & 25)
    cond6 = (x / x.shift(-1)).between(0.99, 1.01) & (x.shift(-1) / x.shift(-2)).between(0.99, 1.01)

    return (cond1 & cond2 & cond3 & cond4 & cond5 & cond6 & (~mascara_riego)).fillna(False)


def detectar_caida_severa(df, mascara_riego, col = 'm³/m³ Water Content', textura = 'media', pasos_por_hora = 12):
    
    x = df[col].astype(float).copy()
    if x.max() <= 1.5:
        x = x * 100.0

    umbrales = {'fina': 0.918, 'media': 0.878, 'gruesa': 0.73}
    limite = umbrales.get(textura, 0.878)

    x_1h_antes = x.shift(pasos_por_hora)
    caida_1h = (x / x_1h_antes < limite) & (x_1h_antes > 0) & ((x - x_1h_antes) < -0.5)

    return (caida_1h & (~mascara_riego)).fillna(False)


def detectar_picos(df, col='m³/m³ Water Content', pasos_por_hora=1):
    '''
    Un pico es un evento que dura un solo intervalo de tiempo (medición) y difiere notablemente de los valores anteriores 
    y posteriores. Este valor puede estar por encima o por debajo de los valores de humedad del suelo medidos. 
    Teniendo en cuenta las condiciones meteorológicas y edáficas de Colombia, el algoritmo se ajustó modificando el rango 
    de 5 a 10% para que un cambio de humedad en un intervalo de tiempo se considerara un pico, después de una inspección 
    visual donde se evidenciaron aumentos naturales en la humedad del suelo de menos del 10% en un solo intervalo de tiempo.
    '''
    x = df[col].astype(float).copy()
    
    # Averigua basicamente si las unidades son en % o en m3/m3. SI no se han 
    # modificado los datos originales, deberia estar en m3/m3
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica
    if x.max() <= 1.0:
        x = x * 100.0

    # Fundamento matematico: teorema del punto medio
    # Derivada entre dos puntos... o pendiente
    # Se divide en dos porque (t+1)-(t-1) = 2
    d1 = (x.shift(-1) - x.shift(1)) / 2.0
    # Segunda derivada es la derivada entre derivadas
    # (xt+1-xt)-(xt-xt-1) = xt+1-2xt+xt-1
    # deltaT es unitario, es decir 5 min
    d2 = x.shift(-1) - 2 * x + x.shift(1)

    # Ecuacion (3)
    cond1_ant = ((x / x.shift(1) < 0.9) | (x / x.shift(1) > 1.1)) & (x.shift(1) != 0.0) & (np.abs(x.shift(1) - x))
    # Ecuacion (4)
    cond1_sig = ((x / x.shift(-1) < 0.9) | (x / x.shift(-1) > 1.1)) & (x.shift(-1) != 0.0) & (np.abs(x.shift(-1) - x))
    cond1 = cond1_ant & cond1_sig

    cond2_d1 = (d1.shift(1) / d1.shift(-1)).between(-1.5, -0.5)
    cond2_d2 = (d2.shift(1) / d2.shift(-1)).between(0.5, 1.5)
    cond2 = cond2_d1 & cond2_d2

    cond3 = (np.abs(d2) >= 2 * np.minimum(np.abs(d2.shift(1)), np.abs(d2.shift(-1)))) & ((d2 * d2.shift(1)) < 0)

    w = 6 * pasos_por_hora
    abs_d2 = np.abs(d2)
    suma_ventana = abs_d2.rolling(2 * w + 1, center=True, min_periods=1).sum() - (
        abs_d2.shift(1).fillna(0) + abs_d2.fillna(0) + abs_d2.shift(-1).fillna(0)
    )
    conteo_ventana = abs_d2.rolling(2 * w + 1, center=True, min_periods=1).count() - 3
    media_entorno = suma_ventana / conteo_ventana.replace(0, np.nan)
    cond4 = media_entorno < 0.5

    return (cond1 & cond2 & cond3 & cond4).fillna(False)


def detectar_saltos_negativos(df, col = 'm³/m³ Water Content', pasos_por_hora = 1):
    '''
    Los saltos se caracterizan por un cambio repentino en las mediciones de humedad del suelo de un paso de tiempo a otro. 
    A diferencia de un pico, después del salto, la humedad no regresa al valor inicial, sino que permanece modificada 
    hasta cierto tiempo.
    '''
    x = df[col].astype(float).copy()

    # Averigua basicamente si las unidades son en % o en m3/m3. SI no se han 
    # modificado los datos originales, deberia estar en m3/m3
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica
    if x.max() <= 1.0:
        x = x * 100.0

    # Fundamento matematico: teorema del punto medio
    # Derivada entre dos puntos... o pendiente
    # Se divide en dos porque (t+1)-(t-1) = 2
    d1 = (x.shift(-1) - x.shift(1)) / 2.0
    # Segunda derivada es la derivada entre derivadas
    # (xt+1-xt)-(xt-xt-1) = xt+1-2xt+xt-1
    # deltaT es unitario, es decir 5 min
    d2 = x.shift(-1) - 2 * x + x.shift(1)

    # Ecuacion (10)  
    cond1 = (x / x.shift(1) < 0.9) & (x - x.shift(1) < -0.5)
    # Ecuacion (11)  
    cond2_d1 = (d1 / d1.shift(1)).between(-0.05, 0.05) & (d1.shift(1) != 0.0)
    # Ecuacion (12)  
    cond2_d2 = (d2 / d2.shift(1)).between(-0.05, 0.05) & (d2.shift(1) != 0.0)
    cond2 = cond2_d1 & cond2_d2
    # Ecuacion (13) 
    cond3_d1 = (np.abs(d2.shift(2) / d2.shift(1)) < 0.15) & (d2.shift(1) != 0.0)
    # Ecuacion (14) 
    cond3_d2 = ((np.abs(d2.shift(-1) / d2)) < 0.15) & (d2 != 0.0)
    cond3 = cond3_d1 & cond3_d2

    # Ventana de 6 horas
    w = 6 * pasos_por_hora
    # Calcula el valor absoluto de la primer derivada
    abs_d1 = np.abs(d1)
    # SUma de los valores +/- 6h menos el valor en t y en t-1
    suma_ventana = abs_d1.rolling(2 * w + 1, center = True, min_periods = 1).sum() - 
        (abs_d1.shift(1).fillna(0) + abs_d1.fillna(0))
    # COnteo del num de filas desde t-6 hasta t+6 y le resto 2 que corresponden a t y en t-1
    conteo_ventana = abs_d1.rolling(2 * w + 1, center = True, min_periods = 1).count() - 2
    # Ecuacion (15), que es el promedio realmente. Evita ademas que se divida por cero
    media_entorno = suma_ventana / conteo_ventana.replace(0, np.nan)
    # Condicion de la ecuacion (15)
    cond4 = media_entorno < 0.5
    
    # Ecuacion (16)
    cond5 = (d1.shift(1) + d1) < (-10 * media_entorno)

    return (cond1 & cond2 & cond3 & cond4 & cond5 & (~mascara_riego)).fillna(False)


def detectar_sospechosos_na(df, col='m³/m³ Water Content', pasos_por_hora=1):
    x = df[col].astype(float).copy()
    if x.max() <= 1.5:
        x = x * 100.0

    d2 = x.shift(-1) - 2 * x + x.shift(1)
    abs_d2 = np.abs(d2)
    min_na = 3 * pasos_por_hora
    w = 6 * pasos_por_hora

    es_na = x.isna()
    grupos_na = (es_na != es_na.shift()).cumsum()
    tamano_na = es_na.groupby(grupos_na).transform('sum')
    na_largo = es_na & (tamano_na >= min_na)

    borde_antes = (~es_na) & na_largo.shift(-1, fill_value=False)
    salto_antes = ((x / x.shift(1) < 0.9) | (x / x.shift(1) > 1.1)) & (np.abs(x - x.shift(1)) > 0.5)
    media_previa = abs_d2.shift(2).rolling(w, min_periods=1).mean()
    ruptura_antes = np.abs(x - x.shift(1)) > (10 * media_previa)
    flag_antes = borde_antes & salto_antes & (media_previa < 1.0) & ruptura_antes

    borde_despues = (~es_na) & na_largo.shift(1, fill_value=False)
    salto_despues = ((x / x.shift(-1) < 0.9) | (x / x.shift(-1) > 1.1)) & (np.abs(x - x.shift(-1)) > 0.5)
    media_posterior = abs_d2.shift(-2).iloc[::-1].rolling(w, min_periods=1).mean().iloc[::-1]
    ruptura_despues = np.abs(x - x.shift(-1)) > (10 * media_posterior)
    flag_despues = borde_despues & salto_despues & (media_posterior < 1.0) & ruptura_despues

    return (flag_antes | flag_despues).fillna(False)


def detectar_valores_alternos(df, col='m³/m³ Water Content', ventana=13):
    x = df[col].astype(float).copy()
    if x.max() <= 1.5:
        x = x * 100.0

    vals = x.to_numpy()
    n = len(vals)
    flags = np.zeros(n, dtype=bool)

    for i in range(n - ventana + 1):
        tramo = vals[i : i + ventana]
        if np.isnan(tramo).any():
            continue

        umbral = (tramo.max() + tramo.min()) / 2.0
        es_alto = tramo >= umbral
        X = tramo[es_alto]
        Y = tramo[~es_alto]

        if len(X) < 3 or len(Y) < 3:
            continue

        alterna_X = any(es_alto[j] and not es_alto[j - 1] and not es_alto[j + 1] for j in range(1, ventana - 1))
        alterna_Y = any((not es_alto[j]) and es_alto[j - 1] and es_alto[j + 1] for j in range(1, ventana - 1))
        if not (alterna_X and alterna_Y):
            continue

        if np.var(X, ddof=1) >= 0.5 or np.var(Y, ddof=1) >= 0.5:
            continue

        media_X, media_Y = X.mean(), Y.mean()
        if media_Y == 0 or ((media_X - media_Y) / media_Y) < 0.25:
            continue

        if np.any(np.abs(X - media_X) > 1.0) or np.any(np.abs(Y - media_Y) > 1.0):
            continue

        flags[i : i + ventana] = True

    return pd.Series(flags, index=df.index)


def detectar_valores_constantes(df, col='m³/m³ Water Content', horas=24, pasos_por_hora=1):
    x = df[col].astype(float)
    min_pasos = horas * pasos_por_hora
    grupos = (x != x.shift()).cumsum()
    conteo_consecutivo = x.groupby(grupos).transform('count')

    return (x.notna() & (conteo_consecutivo >= min_pasos)).fillna(False)


def detectar_espectro_altamente_marcado(df_banderas, pasos_por_hora=1):
    cualquier_error = df_banderas.any(axis=1)
    ventana_24h = 24 * pasos_por_hora + 1
    proporcion_errores = cualquier_error.rolling(ventana_24h, center=True, min_periods=1).mean()

    return (cualquier_error & (proporcion_errores > 0.5)).fillna(False)

