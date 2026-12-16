# Calculos de qc para humedad volumetrica en el suelo basados en:
# A methodological proposal for quality control of the soil moisture variable, measured in Colombian automatic agrometeorological stations
# Propuesta metodológica para el control de calidad de la variable humedad del suelo, medida en las estaciones agrometeorológicas automáticas colombianas
# Francisco Javier Hernández-Guzmán1, José Alejandro Cleves-Leguízamo2* and Eliecer David Díaz-Almanza1
# DOI: https://doi.org/10.15446/rfnam.v75n3.99145
# Adaptado en python para realizar qc en invernadero No6 en la UNAL por Humberto Alejandro Lopez Garces

# Si bien, son los metodos adaptados por la publicacion, no se intengran todos, unicamente los necesarios para el desarrollo de la tesis.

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
    de humedad espurias fue propuesto por You et al. (2010). Sin embargo, Dorigo et al. (2013) comenzaron a denotar mediciones 
    como sospechosas cuando se registra un aumento en 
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


def detectar_saltos_positivos(
    df,
    mascara_riego,
    col='m³/m³ Water Content',
    pasos_por_hora=12,
    umbral_abs=0.5,
    umbral_entorno=0.5,
    escalar_porcentaje=True,
    mascara_ignorar=None,
):
    '''
    Los saltos se caracterizan por un cambio repentino en las mediciones de humedad del suelo de un paso de tiempo a otro. 
    A diferencia de un pico, después del salto, la humedad no regresa al valor inicial, sino que permanece modificada 
    hasta cierto tiempo. Existen dificultades en su detección debido a la similitud en el comportamiento con los aumentos
    naturales causados por las precipitaciones. Para la aplicacion actual, la precipitacion es realmente el riego.
    '''
    # Si no se entrega mascara de zonas a ignorar, crea una serie en False
    if mascara_ignorar is None:
        mascara_ignorar = pd.Series(False, index=df.index)

    # Copia la columna como float para trabajar con seguridad
    x = df[col].astype(float).copy()

    # Escala m3/m3 a porcentaje (0-100 %) si corresponde a humedad volumetrica
    if escalar_porcentaje and x.max() <= 1.0:
        x = x * 100.0

    # Primera derivada centrada (pendiente) y segunda derivada discreta (curvatura)
    d1 = (x.shift(-1) - x.shift(1)) / 2.0
    d2 = x.shift(-1) - 2 * x + x.shift(1)

    # Ecuacion (17): el valor actual (t) sube mas de un 10 % relativo respecto a t-1
    # y el incremento positivo (x - x_prev) supera umbral_abs (ej. > 0.5 % en VWC)
    cond1 = (
        (x.shift(1) != 0.0)
        & ((np.abs(x - x.shift(1)) / np.abs(x.shift(1))) > 0.1)
        & ((x - x.shift(1)) > umbral_abs)
    )

    # Ecuacion (18): la primera derivada antes del salto (t-1) es despreciable frente a la del salto (t)
    cond2_d1 = (d1 / d1.shift(1)).between(-0.05, 0.05) & (d1.shift(1) != 0.0)

    # Ecuacion (19): la segunda derivada antes del salto (t-1) es despreciable frente a la del salto (t)
    cond2_d2 = (d2 / d2.shift(1)).between(-0.05, 0.05) & (d2.shift(1) != 0.0)
    cond2 = cond2_d1 & cond2_d2

    # Ecuacion (20): la serie venia plana dos pasos atras (|d2 en t-2| < 15 % de |d2 en t-1|)
    cond3_d1 = (np.abs(d2.shift(2) / d2.shift(1)) < 0.15) & (d2.shift(1) != 0.0)

    # Ecuacion (21): la serie queda plana inmediatamente despues del salto (|d2 en t+1| < 15 % de |d2 en t|)
    cond3_d2 = (np.abs(d2.shift(-1) / d2) < 0.15) & (d2 != 0.0)
    cond3 = cond3_d1 & cond3_d2

    # Ventana de 6 horas hacia atras y 6 horas hacia adelante
    w = 6 * pasos_por_hora

    # Valor absoluto de la primera derivada para medir la variabilidad del entorno
    abs_d1 = np.abs(d1)

    # Suma de |d1| en +/- 6 h restando los puntos del escalon (t-1 y t) para no sesgar el promedio
    suma_ventana = (
        abs_d1.rolling(2 * w + 1, center=True, min_periods=1).sum()
        - (abs_d1.shift(1).fillna(0) + abs_d1.fillna(0))
    )

    # Conteo de registros validos en +/- 6 h restando las 2 posiciones del escalon
    conteo_ventana = abs_d1.rolling(2 * w + 1, center=True, min_periods=1).count() - 2

    # Ecuacion (22): promedio de |d1| en el entorno sin el salto; evita dividir por cero
    media_entorno = suma_ventana / conteo_ventana.replace(0, np.nan)
    cond4 = media_entorno < umbral_entorno
    
    # Ecuacion (23): la magnitud combinada del salto (d1 en t-1 + d1 en t) es mas de 10 veces el ruido normal
    cond5 = (d1.shift(1) + d1) > (10 * media_entorno)

    # Ecuacion (24) y (25): confirma que despues de subir, el valor se queda pegado en una meseta
    # (el dato en t varia menos de +/- 1 % respecto a t+1, y t+1 varia menos de +/- 1 % respecto a t+2)
    cond6 = (x / x.shift(-1)).between(0.99, 1.01) & (x.shift(-1) / x.shift(-2)).between(0.99, 1.01)

    # Marca True solo si cumple las 6 ecuaciones, NO hubo riego (~mascara_riego) y NO esta en zona ignorada
    return (cond1 & cond2 & cond3 & cond4 & cond5 & cond6 & (~mascara_riego) & (~mascara_ignorar)).fillna(False)


def detectar_low_level_plateau(df, col_vwc = "m³/m³ Water Content", col_tiempo = "Timestamp", saltos_negativos = None, pasos_por_hora = 12, mascara_riego = None, umbral_var = 0.01, min_horas = 12):
    '''
    Las mesetas se definen como valores relativamente constantes. Pueden ser bajos o altos, con características 
    definidas; por lo tanto, los algoritmos de detección son diferentes. El ISMN define una meseta como aquella 
    que dura al menos 12 horas. Meseta de bajo nivelLos valores constantes bajos son principalmente  como resultado 
    de una fuente de alimentación deficiente del sensor, a continuación  un salto negativo con lecturas inadecuadas
    para suelo bajo  humedad
    '''
    
    # Comunicación directa con la función de saltos negativos si no se pasa la serie
    if saltos_negativos is None:
        saltos_negativos = detectar_saltos_negativos(
            df,
            col=col_vwc,
            pasos_por_hora=pasos_por_hora,
            mascara_riego=mascara_riego,
        )

    # Preparar datos ordenados cronológicamente conservando el índice original
    datos = df[[col_tiempo, col_vwc]].copy()
    datos["_idx_orig"] = df.index
    datos["_salto_neg"] = saltos_negativos.reindex(df.index, fill_value=False).values
    datos[col_tiempo] = pd.to_datetime(datos[col_tiempo])
    datos = datos.sort_values(col_tiempo).reset_index(drop = True)

    # COnversion de los datos a float
    x = datos[col_vwc].astype(float).copy()

    # Averigua basicamente si las unidades son en % o en m3/m3. SI no se han 
    # modificado los datos originales, deberia estar en m3/m3
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica
    if x.max() <= 1.0:
        x = x * 100.0

    # Primera derivada centrada (misma definición que en detectar_saltos_negativos)
    d1 = (x.shift(-1) - x.shift(1)) / 2.0

    # SIguiendo la definicion citada por DOrigo, se toma una ventana de 12 hrs
    min_pasos = min_horas * pasos_por_hora
    
    # Crea una mascara booleana con el indice que ya se usa
    flag = pd.Series(False, index = datos.index)

    # Condición 1: tomar únicamente los índices donde ocurrió un salto negativo (t = t_pl_start)
    indices_saltos = datos.index[datos["_salto_neg"]].tolist()

    for t_start in indices_saltos:
        if flag.iloc[t_start]:
            continue

        # Verificar que queden al menos 12 horas de registros después del salto
        if t_start + min_pasos > len(x):
            continue

        # Evaluar primero la ventana mínima de 12 horas [t_start, t_start + min_pasos - 1]
        segmento_min = x.iloc[t_start : t_start + min_pasos]
        if segmento_min.isna().any() or segmento_min.var(ddof=0) >= umbral_var:
            continue

        # Extender la meseta paso a paso hasta encontrar t_pl_end (último punto antes
        # de que la varianza acumulada supere 0.01 o aparezca un NaN)
        t_end = t_start + min_pasos - 1
        while (t_end + 1) < len(x):
            if pd.isna(x.iloc[t_end + 1]):
                break
            if x.iloc[t_start : t_end + 2].var(ddof=0) < umbral_var:
                t_end += 1
            else:
                break

        # Condición 3 (Ec. 27): verificar que al finalizar la meseta en t = t_pl_end
        # exista un incremento de humedad (x'_{t_pl_end} > 0)
        if pd.notna(d1.iloc[t_end]) and (d1.iloc[t_end] > 0):
            flag.iloc[t_start : t_end + 1] = True

    # Realinear al índice original de df
    resultado = pd.Series(flag.values, index=datos["_idx_orig"]).reindex(df.index, fill_value=False)
    return resultado


def detectar_caida_severa(df, mascara_riego, col = 'm³/m³ Water Content', textura = 'media', pasos_por_hora = 12):

    '''
    Los valores constantes bajos se deben principalmente a una alimentación eléctrica deficiente del sensor, 
    tras un salto negativo con lecturas inadecuadas para la baja humedad del suelo.
    '''   
    x = df[col].astype(float).copy()
    
    # Averigua basicamente si las unidades son en % o en m3/m3. SI no se han 
    # modificado los datos originales, deberia estar en m3/m3
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica
    if x.max() <= 1.0:
        x = x * 100.0

    # Umbrales definidos en las ecuaciones (37), (38) y (39)
    umbrales = {'fina': 0.918, 'media': 0.878, 'gruesa': 0.73}
    limite = umbrales.get(textura, 0.878)

    # Ventana de 1 hr
    x_1h_antes = x.shift(pasos_por_hora)

    # Ecuaciones (37), (38) y (39)
    caida_1h = (x / x_1h_antes < limite) & (x_1h_antes > 0) & ((x - x_1h_antes) < -0.5)

    return (caida_1h & (~mascara_riego)).fillna(False)


def detectar_picos(
    df,
    col='m³/m³ Water Content',
    pasos_por_hora=12,
    umbral_abs=0.5,
    umbral_entorno=0.5,
    escalar_porcentaje=True,
    mascara_ignorar=None,
):
    '''
    Un pico es un evento que dura un solo intervalo de tiempo (medición) y difiere notablemente de los valores anteriores 
    y posteriores. Este valor puede estar por encima o por debajo de los valores de humedad del suelo medidos. 
    Teniendo en cuenta las condiciones meteorológicas y edáficas de Colombia, el algoritmo se ajustó modificando el rango 
    de 5 a 10% para que un cambio de humedad en un intervalo de tiempo se considerara un pico, después de una inspección 
    visual donde se evidenciaron aumentos naturales en la humedad del suelo de menos del 10% en un solo intervalo de tiempo.

    Nota de generalizacion:
    - Para VWC (humedad volumetrica): escalar_porcentaje=True, umbral_abs=0.5, umbral_entorno=0.5
    - Para Bulk EC (mS/cm): escalar_porcentaje=False, umbral_abs=0.02, umbral_entorno=0.05
    - Para Matric Potential (kPa): escalar_porcentaje=False, umbral_abs=2.0, umbral_entorno=2.0
    '''
    # Si no se entrega una mascara de zonas a ignorar, crea una serie de puros False (no ignora nada)
    if mascara_ignorar is None:
        mascara_ignorar = pd.Series(False, index=df.index)

    # Extrae la columna de interes como decimal (float) y hace una copia para no alterar el DataFrame original
    x = df[col].astype(float).copy()
    
    # Averigua basicamente si las unidades son en % o en m3/m3 (solo cuando escalar_porcentaje=True).
    # Si no se han modificado los datos originales de humedad, deberia estar en m3/m3.
    # Nota: 0.01 m3/m3 es 1% de humedad volumetrica. Para EC (mS/cm) y Potencial (kPa) se apaga (False).
    if escalar_porcentaje and x.max() <= 1.0:
        x = x * 100.0

    # Fundamento matematico: teorema del punto medio
    # Derivada entre dos puntos... o pendiente (usa el dato siguiente t+1 y el anterior t-1)
    # Se divide en dos porque (t+1) - (t-1) = 2 pasos de tiempo
    d1 = (x.shift(-1) - x.shift(1)) / 2.0

    # Segunda derivada es la derivada entre derivadas (mide la curvatura o cambio brusco de pendiente)
    # (xt+1 - xt) - (xt - xt-1) = xt+1 - 2*xt + xt-1
    # deltaT es unitario, es decir, 1 paso de medicion (5 min)
    d2 = x.shift(-1) - 2 * x + x.shift(1)

    # Ecuacion (3): compara el dato actual (t) con el dato anterior (t-1)
    # Exige que: 1) t-1 no sea cero (evita division por cero),
    # 2) el cambio relativo supere el 10 % (> 0.1), usando valor absoluto para que sirva en kPa negativos,
    # 3) la diferencia absoluta supere umbral_abs (0.5 % en VWC, 0.02 mS/cm en EC, 2.0 kPa en potencial)
    cond1_ant = (
        (x.shift(1) != 0.0)
        & ((np.abs(x - x.shift(1)) / np.abs(x.shift(1))) > 0.1)
        & (np.abs(x.shift(1) - x) > umbral_abs)
    )

    # Ecuacion (4): compara el dato actual (t) con el dato siguiente (t+1)
    # Exige exactamente lo mismo hacia adelante para confirmar que el dato subio y volvio a bajar (o viceversa)
    cond1_sig = (
        (x.shift(-1) != 0.0)
        & ((np.abs(x - x.shift(-1)) / np.abs(x.shift(-1))) > 0.1)
        & (np.abs(x.shift(-1) - x) > umbral_abs)
    )

    # Ambas condiciones deben cumplirse: el pico debe diferir tanto del pasado (t-1) como del futuro (t+1)
    cond1 = cond1_ant & cond1_sig

    # Ecuacion (5): simetria de la primera derivada antes (t-1) y despues (t+1) del pico
    # Como un lado sube y el otro baja con pendiente similar, su cociente debe estar entre -1.5 y -0.5
    cond2_d1 = (d1.shift(1) / d1.shift(-1)).between(-1.5, -0.5) & (d1.shift(-1) != 0.0)

    # Ecuacion (6): simetria de la segunda derivada antes (t-1) y despues (t+1) del pico
    # Ambos hombros del pico tienen curvatura del mismo signo y magnitud parecida (cociente entre 0.5 y 1.5)
    cond2_d2 = (d2.shift(1) / d2.shift(-1)).between(0.5, 1.5) & (d2.shift(-1) != 0.0)

    # Une las dos condiciones de simetria geometrica del pico
    cond2 = cond2_d1 & cond2_d2

    # Ecuacion (7) y (8): la curvatura en el vertice del pico (|d2|) debe ser mayor o igual que la de sus vecinos,
    # y ademas debe cambiar de signo respecto a t-1 (d2 * d2.shift(1) < 0)
    cond3 = (np.abs(d2) >= np.minimum(np.abs(d2.shift(1)), np.abs(d2.shift(-1)))) & ((d2 * d2.shift(1)) < 0)

    # Define el radio de la ventana de entorno: 6 horas hacia atras y 6 horas hacia adelante
    w = 6 * pasos_por_hora

    # Toma el valor absoluto de la segunda derivada para medir la agitacion o ruido de la serie
    abs_d2 = np.abs(d2)

    # Numerador de Ecuacion (9): suma |d2| en toda la ventana de +/- 6 h (2*w + 1 filas)
    # y le resta los 3 puntos centrales del pico (t-1, t y t+1) para que el propio pico no contamine el promedio
    suma_ventana = (
        abs_d2.rolling(2 * w + 1, center=True, min_periods=1).sum()
        - (abs_d2.shift(1).fillna(0) + abs_d2.fillna(0) + abs_d2.shift(-1).fillna(0))
    )

    # Denominador de Ecuacion (9): cuenta cuantas filas validas hay en +/- 6 h y resta las 3 excluidas
    conteo_ventana = abs_d2.rolling(2 * w + 1, center=True, min_periods=1).count() - 3

    # Ecuacion (9): promedio de |d2| en el entorno (reemplaza 0 por NaN para evitar division por cero)
    media_entorno = suma_ventana / conteo_ventana.replace(0, np.nan)

    # Exige que el entorno de +/- 6 h sea tranquilo/suave (menor a umbral_entorno)
    cond4 = media_entorno < umbral_entorno

    # Devuelve True solo si se cumplen las 4 condiciones matematicas y el dato NO esta en zona ignorada
    return (cond1 & cond2 & cond3 & cond4 & (~mascara_ignorar)).fillna(False)


def detectar_saltos_negativos(
    df,
    col='m³/m³ Water Content',
    pasos_por_hora=12,
    mascara_riego=None,
    umbral_abs=0.5,
    umbral_entorno=0.5,
    escalar_porcentaje=True,
    mascara_ignorar=None,
):
    '''
    Los saltos se caracterizan por un cambio repentino en las mediciones de humedad del suelo de un paso de tiempo a otro. 
    A diferencia de un pico, después del salto, la humedad no regresa al valor inicial, sino que permanece modificada 
    hasta cierto tiempo.
    '''
    # Si no se entrega mascara de riego o de zonas a ignorar, se inicializan en False
    if mascara_riego is None:
        mascara_riego = pd.Series(False, index=df.index)
    if mascara_ignorar is None:
        mascara_ignorar = pd.Series(False, index=df.index)

    # Copia la columna como float
    x = df[col].astype(float).copy()

    # Convierte m3/m3 a porcentaje (0-100 %) cuando corresponde
    if escalar_porcentaje and x.max() <= 1.0:
        x = x * 100.0

    # Primera derivada centrada (pendiente) y segunda derivada discreta (curvatura)
    d1 = (x.shift(-1) - x.shift(1)) / 2.0
    d2 = x.shift(-1) - 2 * x + x.shift(1)

    # Ecuacion (10): caida abrupta respecto a t-1 (> 10 % relativo y descenso mayor a umbral_abs)
    cond1 = (
        (x.shift(1) != 0.0)
        & ((np.abs(x - x.shift(1)) / np.abs(x.shift(1))) > 0.1)
        & ((x - x.shift(1)) < -umbral_abs)
    )

    # Ecuacion (11) y (12): antes del salto (t-1) tanto d1 como d2 eran casi cero frente al salto en t
    cond2_d1 = (d1 / d1.shift(1)).between(-0.05, 0.05) & (d1.shift(1) != 0.0)
    cond2_d2 = (d2 / d2.shift(1)).between(-0.05, 0.05) & (d2.shift(1) != 0.0)
    cond2 = cond2_d1 & cond2_d2

    # Ecuacion (13) y (14): estabilidad de curvatura antes (t-2 vs t-1) y despues (t+1 vs t) del salto
    cond3_d1 = (np.abs(d2.shift(2) / d2.shift(1)) < 0.15) & (d2.shift(1) != 0.0)
    cond3_d2 = (np.abs(d2.shift(-1) / d2) < 0.15) & (d2 != 0.0)
    cond3 = cond3_d1 & cond3_d2

    # Ventana de 6 horas hacia atras y 6 horas hacia adelante
    w = 6 * pasos_por_hora
    abs_d1 = np.abs(d1)

    # Suma de |d1| en +/- 6 h restando t-1 y t para aislar el entorno
    suma_ventana = (
        abs_d1.rolling(2 * w + 1, center=True, min_periods=1).sum()
        - (abs_d1.shift(1).fillna(0) + abs_d1.fillna(0))
    )

    # Conteo de filas validas en +/- 6 h menos las 2 del escalon
    conteo_ventana = abs_d1.rolling(2 * w + 1, center=True, min_periods=1).count() - 2

    # Ecuacion (15): promedio de variabilidad del entorno; evita dividir por cero
    media_entorno = suma_ventana / conteo_ventana.replace(0, np.nan)
    cond4 = media_entorno < umbral_entorno
    
    # Ecuacion (16): la caida combinada (d1 en t-1 + d1 en t) es mas de 10 veces mas negativa que el entorno
    cond5 = (d1.shift(1) + d1) < (-10 * media_entorno)

    # Marca True solo si cumple las 5 condiciones, no coincide con riego y no esta en zona ignorada
    return (cond1 & cond2 & cond3 & cond4 & cond5 & (~mascara_riego) & (~mascara_ignorar)).fillna(False)


def detectar_sospechosos_na(
    df,
    col='m³/m³ Water Content',
    pasos_por_hora=12,
    umbral_abs=0.5,
    umbral_suavidad=1.0,
    escalar_porcentaje=True,
    mascara_ignorar=None,
):
    '''
    Detecta valores sospechosos antes y después de ausencias prolongadas (>= 3 h),
    siguiendo las ecuaciones (33) a (36) de la adaptación para Colombia y su bloque
    especular (espejo) para el momento de reconexion del sensor.
    '''
    # Si no se entrega mascara de zonas a ignorar, se inicializa en False
    if mascara_ignorar is None:
        mascara_ignorar = pd.Series(False, index=df.index)

    # Copia la columna como float
    x = df[col].astype(float).copy()
    
    # Convierte m3/m3 a porcentaje (0-100 %) cuando corresponde
    if escalar_porcentaje and x.max() <= 1.0:
        x = x * 100.0

    # Primera derivada centrada x'
    d1 = (x.shift(-1) - x.shift(1)) / 2.0

    # Duracion minima del vacio (3 horas = 36 registros a 5 min) y radio de entorno (6 horas = 72 registros)
    min_na = 3 * pasos_por_hora
    w = 6 * pasos_por_hora

    # Ecuacion (33): identifica huecos de datos faltantes (NaN) de al menos 3 horas consecutivas
    es_na = x.isna()
    grupos_na = (es_na != es_na.shift()).cumsum()
    tamano_na = es_na.groupby(grupos_na).transform("sum")
    na_largo = es_na & (tamano_na >= min_na)

    # ==========================================================================
    # BLOQUE 1: ULTIMO DATO VALIDO ANTES DEL CORTE (Ecuaciones 33 a 36)
    # ==========================================================================
    # Identifica el ultimo registro valido (t) inmediatamente anterior a un hueco >= 3 h (en t+1)
    borde_antes = (~es_na) & na_largo.shift(-1, fill_value=False)

    # Ecuacion (34): salto relativo > 10 % y diferencia absoluta > umbral_abs respecto a x_{t-1}
    x_prev = x.shift(1)
    cond34_antes = (
        (x_prev != 0.0)
        & ((np.abs(x - x_prev) / np.abs(x_prev)) > 0.1)
        & (np.abs(x - x_prev) > umbral_abs)
    )

    # Suavidad del espectro previo en las 6 horas anteriores [x'_{t-2}, x'_{t-6h}]:
    # se desplaza 2 pasos hacia atras (shift(2)) para no incluir el propio salto del borde
    abs_media_previa = d1.shift(2).rolling(w, min_periods=1).mean().abs()
    suave_antes = abs_media_previa < umbral_suavidad

    # Derivada centrada en t-1 y derivada en el borde t (usa diferencia hacia atras porque t+1 es NaN)
    d1_t_menos_1 = d1.shift(1)
    d1_t_borde_antes = d1.fillna(x - x_prev)

    # Ecuacion (35): caida brusca antes del corte | Ecuacion (36): subida brusca antes del corte
    cond35_antes = d1_t_menos_1 < (-10.0 * abs_media_previa)
    cond36_antes = (d1_t_menos_1 + d1_t_borde_antes) > (10.0 * abs_media_previa)

    # Une todas las condiciones del borde de entrada al hueco
    flag_antes = borde_antes & cond34_antes & suave_antes & (cond35_antes | cond36_antes)

    # ==========================================================================
    # BLOQUE 2: PRIMER DATO VALIDO DESPUES DEL CORTE (Simetria temporal)
    # ==========================================================================
    # Identifica el primer registro valido (t) inmediatamente despues de un hueco >= 3 h (en t-1)
    borde_despues = (~es_na) & na_largo.shift(1, fill_value=False)

    # Compara el dato de reconexion (t) contra el siguiente dato valido (t+1)
    x_next = x.shift(-1)
    cond_salto_despues = (
        (x_next != 0.0)
        & ((np.abs(x - x_next) / np.abs(x_next)) > 0.1)
        & (np.abs(x - x_next) > umbral_abs)
    )

    # Invierte la serie (.iloc[::-1]) para calcular la suavidad en las 6 horas posteriores [x'_{t+2}, x'_{t+6h}]
    abs_media_posterior = (
        d1.shift(-2).iloc[::-1].rolling(w, min_periods=1).mean().iloc[::-1].abs()
    )
    suave_despues = abs_media_posterior < umbral_suavidad

    # Derivada centrada en t+1 y derivada en el borde t (usa diferencia hacia adelante porque t-1 es NaN)
    d1_t_mas_1 = d1.shift(-1)
    d1_t_borde_despues = d1.fillna(x_next - x)

    # Simetrico Ec. (35): arranco muy bajo al reconectar y subio de golpe | Simetrico Ec. (36): arranco muy alto y cayo
    cond_caida_despues = d1_t_mas_1 > (10.0 * abs_media_posterior)
    cond_subida_despues = (d1_t_mas_1 + d1_t_borde_despues) < (-10.0 * abs_media_posterior)

    # Une todas las condiciones del borde de salida del hueco
    flag_despues = (
        borde_despues
        & cond_salto_despues
        & suave_despues
        & (cond_caida_despues | cond_subida_despues)
    )

    # Devuelve la union de ambos bordes excluyendo cualquier zona en mascara_ignorar
    return ((flag_antes | flag_despues) & (~mascara_ignorar)).fillna(False)

    
def detectar_valores_alternantes(
    df,
    col='m³/m³ Water Content',
    n_min=12,
    umbral_var=0.5,
    umbral_desv=1.0,
    umbral_amp=None,
    n_max=288,
    escalar_porcentaje=True,
    mascara_ignorar=None,
):
    '''
    Detecta oscilaciones repetidas tipo onda cuadrada entre dos niveles X e Y
    (Ecuaciones 39 a 46 de Dorigo et al., 2013), evitando falsos positivos en
    curvas lentas de secado o calentamiento diurno.
    '''
    # Si no se define amplitud minima entre el nivel alto y el bajo, exige al menos umbral_desv
    if umbral_amp is None:
        umbral_amp = umbral_desv

    # Convierte la columna a un arreglo numerico de NumPy para que los calculos vayan rapido
    vals = pd.to_numeric(df[col], errors='coerce').to_numpy(dtype=float)

    # Si es humedad volumetrica en fraccion (0-1), la pasa a porcentaje (0-100) como pide Dorigo et al. (2013)
    if escalar_porcentaje:
        vals = vals * 100.0

    # Inicializa el arreglo de banderas en puros False del mismo tamaño que la serie
    n_total = len(vals)
    flags = np.zeros(n_total, dtype=bool)

    # Identifica que registros son validos (que no sean NaN)
    valido = ~np.isnan(vals)

    # Si se paso una mascara para ignorar zonas validas (ej. suelo saturado), las excluye tambien
    if mascara_ignorar is not None:
        ignorar = pd.Series(mascara_ignorar, index=df.index).fillna(False).to_numpy(dtype=bool)
        valido = valido & (~ignorar)

    # Detecta donde empiezan y terminan los tramos continuos de datos validos (sin cortes de NaN)
    cambios = np.diff(valido.astype(np.int8), prepend=0, append=0)
    inicios = np.where(cambios == 1)[0]
    fines = np.where(cambios == -1)[0]

    def _evaluar_ventana(ventana_vals, vmin, vmax):
        # Si la distancia total entre minimo y maximo ya supera 4 veces la desviacion permitida,
        # es imposible separarlos en dos bandas estrechas X e Y -> corta el crecimiento de inmediato
        if (vmax - vmin) > 4.0 * umbral_desv:
            return False, False

        # Calcula el punto medio entre el minimo y el maximo para dividir la ventana en dos grupos (X abajo, Y arriba)
        umbral = 0.5 * (vmin + vmax)
        mascara_X = ventana_vals <= umbral

        # Identifica en que pasos la señal paso del grupo bajo (X) al grupo alto (Y) o viceversa
        cruces = mascara_X[1:] != mascara_X[:-1]

        # Exige que el cruce venga acompañado de un brinco real entre pasos consecutivos
        # (evita que un micro-ruido cruzando la mitad de una curva diurna lenta dispare la bandera)
        saltos_reales = np.abs(ventana_vals[1:] - ventana_vals[:-1]) >= (0.5 * umbral_amp)

        # Ecuaciones (41) y (42): exige al menos 3 transiciones reales entre los dos niveles X e Y
        if int(np.count_nonzero(cruces & saltos_reales)) < 3:
            return False, True

        # Separa los valores que cayeron en el grupo bajo (X) y en el grupo alto (Y)
        X = ventana_vals[mascara_X]
        Y = ventana_vals[~mascara_X]

        # Si alguno de los dos grupos quedo vacio, no hay alternancia
        if len(X) == 0 or len(Y) == 0:
            return False, True

        # Ecuaciones (43) y (44): calcula la varianza interna dentro del grupo X y dentro del grupo Y
        var_X = float(np.var(X, ddof=1)) if len(X) > 1 else 0.0
        var_Y = float(np.var(Y, ddof=1)) if len(Y) > 1 else 0.0

        # Ecuaciones (45) y (46): calcula que tanto se aleja el punto mas extremo respecto a la media de su grupo
        desv_X = float(np.max(np.abs(X - np.mean(X))))
        desv_Y = float(np.max(np.abs(Y - np.mean(Y))))

        # Si alguno de los grupos tiene demasiada dispersion interna, deja de ser una onda cuadrada limpia
        if var_X > umbral_var or var_Y > umbral_var or desv_X > umbral_desv or desv_Y > umbral_desv:
            return False, False

        # Si paso todas las condiciones, la ventana es una oscilacion alternante valida y puede seguir creciendo
        return True, True

    # Recorre cada bloque continuo de datos validos por separado
    for ini, fin in zip(inicios, fines):
        seg = vals[ini:fin]
        L = len(seg)

        # Si el bloque completo es mas corto que el minimo requerido (n_min + 1 pasos), pasa al siguiente
        if L <= n_min:
            continue

        # Desliza el punto de inicio 'i' a lo largo del bloque continuo
        for i in range(L - n_min):
            # Toma un tramo maximo de n_max + 1 pasos hacia adelante (ej. hasta 24 horas)
            sub = seg[i : i + n_max + 1]

            # Calcula de una sola vez el minimo y maximo acumulado para cada longitud de ventana
            c_min = np.minimum.accumulate(sub)
            c_max = np.maximum.accumulate(sub)

            # Atajo rapido: si en todo ese tramo la diferencia entre maximo y minimo ni siquiera llega
            # a la amplitud minima, salta directo al siguiente punto sin entrar al ciclo interno
            if float(c_max[-1] - c_min[-1]) < umbral_amp:
                continue

            # Guarda la longitud mas grande que cumplio todas las reglas desde el inicio 'i'
            n_valido = -1

            # Va haciendo crecer la ventana paso a paso desde n_min hasta el final del subtramo
            for n in range(n_min, len(sub)):
                vmin = float(c_min[n])
                vmax = float(c_max[n])

                # Mientras la ventana todavia sea muy plana (menor a umbral_amp), sigue creciendo sin evaluar
                if (vmax - vmin) < umbral_amp:
                    continue

                # Evalua si la ventana de longitud n + 1 cumple las ecuaciones de Dorigo
                es_valida, puede_crecer = _evaluar_ventana(sub[: n + 1], vmin, vmax)
                if es_valida:
                    n_valido = n

                # Si la ventana ya se abrio demasiado y no puede recuperarse, frena el crecimiento aqui
                if not puede_crecer:
                    break

            # Si encontro una ventana alternante valida de al menos n_min + 1 pasos, marca todos sus puntos en True
            if n_valido >= n_min:
                flags[ini + i : ini + i + n_valido + 1] = True

    # Devuelve la serie booleana alineada con el indice original del DataFrame
    return pd.Series(flags, index=df.index, name='flag_valores_alternantes')


def detectar_valores_constantes(
    df,
    col='m³/m³ Water Content',
    horas=72,
    pasos_por_hora=12,
    tol=0.0,
    mascara_ignorar=None,
):
    '''
    Detecta tramos donde el sensor permanece congelado dentro de su resolucion
    de fabrica (`max - min <= tol`) durante al menos `horas` seguidas (Dorigo et al., 2013).
    '''
    # Convierte la columna a serie numerica flotante
    s = pd.to_numeric(df[col], errors='coerce').astype(float)

    # Si se paso una mascara de zonas validas a excluir, las convierte temporalmente en NaN
    if mascara_ignorar is not None:
        ignorar = pd.Series(mascara_ignorar, index=df.index).fillna(False).to_numpy(dtype=bool)
        s = s.where(~ignorar)

    # Calcula cuantos pasos consecutivos equivalen a las horas exigidas (ej. 24 h * 12 = 288 pasos)
    n_min = int(round(horas * pasos_por_hora))
    if len(s) < n_min or n_min < 1:
        return pd.Series(False, index=df.index, name='flag_valores_constantes')

    # Calcula en ventana movil el maximo y minimo de cada bloque de n_min pasos completos (sin NaN)
    roll_max = s.rolling(window=n_min, min_periods=n_min).max()
    roll_min = s.rolling(window=n_min, min_periods=n_min).min()

    # Una ventana cumple si todos sus datos son validos y su amplitud total no supera la resolucion (tol)
    ventana_plana = (roll_max - roll_min) <= tol

    # Si el punto 'i' cierra una ventana plana de n_min pasos, marca hacia atras los n_min puntos de esa ventana
    arr_ventana = ventana_plana.fillna(False).to_numpy(dtype=bool)
    flags = np.zeros(len(s), dtype=bool)

    indices_fin = np.where(arr_ventana)[0]
    for idx_fin in indices_fin:
        flags[idx_fin - n_min + 1 : idx_fin + 1] = True

    # Devuelve la serie booleana alineada con el indice original del DataFrame
    return pd.Series(flags, index=df.index, name='flag_valores_constantes')


def detectar_espectro_altamente_marcado(df_banderas, pasos_por_hora=1):
    # Revisa fila por fila si al menos una de las banderas anteriores marco error
    cualquier_error = df_banderas.any(axis=1)

    # Ventana de 24 h antes y 24 h despues del dato evaluado (48 h en total + el punto central)
    w = 24 * pasos_por_hora
    ventana = 2 * w + 1

    # Calcula la proporcion de datos marcados con error dentro de esa ventana de +/- 24 h
    proporcion_errores = cualquier_error.rolling(ventana, center=True, min_periods=1).mean()

    # Marca todo el espectro si mas de la mitad (> 50 %) de los datos en +/- 24 h tienen bandera,
    # atrapando tambien los datos ruidosos que no fueron detectados por las pruebas individuales
    return (proporcion_errores > 0.5).fillna(False)
