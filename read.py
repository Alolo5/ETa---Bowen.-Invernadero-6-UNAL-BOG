#----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------Librerias--------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

import pandas as pd

#----------------------------------------------------------------------------------------------------------------------
#------------------------------------------Leer archvio de la estacion met---------------------------------------------
#----------------------------------------------------------------------------------------------------------------------
def leer_estacion_excel(ruta_archivo, sr = 0):
    """
    Lee un archivo Excel con datos psicrométricos y los carga en un DataFrame.
    'hoja' puede ser el número de la pestaña (0 para la primera hasta n-1) o su nombre exacto (ej. "Datos1").
    """
    try:
        # Lee el xlsx estructurado como una tabla, usando el separador ya definido
        df = pd.read_excel(ruta_archivo, skiprows = sr) #, index_col = 'Timestamp'
        print(f"-> Archivo Excel '{ruta_archivo}' leído exitosamente.")
        return df
    except Exception as e:
        print(f"Error al leer el archivo Excel: {e}")
        return None

#----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------Leer fechas de riego---------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

def leer_dias_riego(ruta_archivo):
    """
    Lee un archivo txt con fechas y los carga en un DataFrame.
    """
    try:
        # Lee el txt estructurado como una tabla, usando el separador ya definido
        df = pd.read_csv(ruta_archivo, names = ['Fecha'])
        print(f"-> Archivo txt '{ruta_archivo}' leído exitosamente.")
        return df
    except Exception as e:
        print(f"Error al leer el archivo txt: {e}")
        return None

#----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------Leer excel del IDEAM---------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

def leer_xlsx(ruta, col_time, rad = None):
    if rad is not None:
        df = pd.read_excel(ruta, usecols = [col_time,rad])
    else:
        df = pd.read_excel(ruta)
    df[col_time] = pd.to_datetime(df[col_time], errors = 'coerce').astype('datetime64[ns]')
    df = df.dropna(subset = [col_time])
    df = df.rename(columns = {col_time: 'fecha'})
    df = df.sort_values('fecha')
    return df

#----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------Leer datos psicrometrico-----------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

def leer_psicrometricos_txt(ruta_archivo, separador = ','):
    """
    Lee un archivo .txt con datos psicrométricos y los carga en una variable (DataFrame)
    para poder analizar la fecha y hora, temperatura, humedad y punto de rocío por separado.
    
    'separador' puede ser ',' (coma), '\t' (tabulador) o ';' (punto y coma)... depende mucho del archivo fuente
    En este caso, el psicrometrico separa los datos por comas
    """
    try:
        # Lee el texto estructurado como una tabla, usando el separador ya definido
        df = pd.read_csv(ruta_archivo, sep=separador)
        df["Time"] = pd.to_datetime(df["Time"]).dt.floor("10min")
        print(f"-> Archivo '{ruta_archivo}' leído exitosamente.")
        return df
    except Exception as e:
        print(f"Error al leer el archivo psicrométrico: {e}")
        return None

#----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------Leer datos Indice de Area Foliar --------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

def leer_iaf(ruta_csv, col_tratamiento="IAF T2"):
    """
    Lee el archivo .csv de IAF y extrae Fecha, DDT y el tratamiento indicado.
    """
    df = pd.read_csv(ruta_csv, sep=None, engine="python")
    df.columns = df.columns.str.strip()

    df["Fecha"] = pd.to_datetime(df["Fecha"], dayfirst=True, errors="coerce")
    df["DDT"] = pd.to_numeric(df["DDT"], errors="coerce")
    df[col_tratamiento] = pd.to_numeric(df[col_tratamiento], errors="coerce")

    return (
        df[["Fecha", "DDT", col_tratamiento]]
        .dropna()
        .sort_values("Fecha")
        .reset_index(drop=True)
    )

