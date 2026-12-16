#----------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------Librerias--------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------

import pandas as pd
import matplotlib.pyplot as plt
from windrose import WindroseAxes
import numpy as np
import matplotlib.dates as mdates

#----------------------------------------------------------------------------------------------------------------------
#---------------------------------Graficar una o dos variables (opcional: unidades iguales)----------------------------
#----------------------------------------------------------------------------------------------------------------------

def graficar_dos_var (df_est, color1, color2, ylabel1, ylabel2, var1, var2, posley, titulo, df_riego = None, ley1 = "", 
                      ley2 = ""):

    # Crear lienzo
    fig, ax = plt.subplots(figsize=(18, 9))
    
    # Cuadricula
    ax.grid(True, linestyle = "--", alpha=0.5)
    
    # Crear eje X y Y
    ax.set_xlabel("Fecha", fontsize = 11, fontweight = "bold")
    ax.set_ylabel(ylabel1, fontsize = 10, fontweight = "bold", color = color1)
    fig1 = ax.plot(df_est["Timestamp"], df_est[var1], linewidth = 1.2, label = ylabel1, color = color1)
    ax.tick_params(axis = "y", labelcolor = color1) # Cambia el color de los numeros y marcas de graduacion del eje y

    if var2: 
        # Segundo eje Y que comparte X... por lo que no es necesario usar de nuevo ax.set_xlabel()
        if ylabel1 != ylabel2:
            ax1 = ax.twinx()
        else:
            ax1 = ax
        ax1.set_ylabel(ylabel2, fontsize = 10, fontweight = "bold", color = color2)
        fig2 = ax1.plot(df_est["Timestamp"], df_est[var2], linewidth = 1.2, label = ylabel2, color = color2)
        ax1.tick_params(axis = "y", labelcolor = color2)

    # Lineas verticales
    if df_riego is not None: 
        for fecha in df_riego["Fecha"]:  
            ax.axvline(x = pd.Timestamp(fecha), color = "skyblue", linestyle = ":")
    
    # Si uso ax.legeng() y ax1.legeng() se solapan... entonces
    if var2:
        figg = fig1 + fig2
        # Si se pasaron textos personalizados en ley1 y ley2, se usan directamente
        if ley1 and ley2:
            labels = [ley1, ley2]
        else:
            labels = [l.get_label() for l in figg]
    else:
        figg = fig1
        # Si solo hay una variable pero ley1 tiene texto
        if ley1:
            labels = [ley1]
        else:
            labels = [l.get_label() for l in figg]

    ax.legend(figg, labels, loc = posley)
            
    # Titulo de la grafica
    plt.title(
        titulo,
        fontsize = 13,
        fontweight = "bold",
    )
    
    fig.tight_layout() # Buena practica para evitar errores graficos
    
    plt.show()

#----------------------------------------------------------------------------------------------------------------------
#---------------------Graficar por agregacion con desvest y amplitud y amplitud en el mismo eje------------------------
#----------------------------------------------------------------------------------------------------------------------

def graficar_est_desc(df, variable, cfg, frec = "D", df_riego = None):
    
    """Genera un gráfico dual (Media +/- Std y Amplitud) para una variable.
    Parámetros:
    -----------
    df : pd.DataFrame
        DataFrame base con la columna 'Timestamp' formateada como datetime. Si no esta asi arrojara un error
    variable : str
        Nombre exacto de la columna a procesar.
    cfg : dict
        Diccionario con colores, títulos y etiquetas de la variable. Previamente definidos 
    frec : str, opcional
        Código de frecuencia para la agrupación en Pandas (ej. 'D', '15min', 'ME').
        Por defecto es 'D' (Diario).
    """
    
    # Agregación temporal según la variable frec.
    # Si no se especifica se toma diario.
    resumen = (
        df.groupby(pd.Grouper(key = "Timestamp", freq = frec))[variable]
        .agg(
            Media = "mean",
            Std = "std",
            Min = "min",
            Max = "max",
            Amplitud = lambda x: x.max() - x.min(),
        )
        .reset_index()
    )

    # Creación de figura y lienzo
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize = (18, 9), sharex = True, gridspec_kw = {"height_ratios": [3, 1]}
    )

    # Grafica de la amplitud
    ax1.fill_between(
        resumen["Timestamp"],
        resumen["Max"],
        resumen["Min"],
        color = cfg["amplitud"],
        alpha = 0.15,
        label = "Rango extremo (Min - Max)",
    )

    # Grafica de la desvest
    ax1.fill_between(
        resumen["Timestamp"],
        resumen["Media"] - resumen["Std"],
        resumen["Media"] + resumen["Std"],
        color = cfg["std"],
        alpha = 0.3,
        label = "Variabilidad (+/- Std)",
    )

    # Grafica de la media
    ax1.plot(
        resumen["Timestamp"],
        resumen["Media"],
        color = cfg["media"],
        linewidth = 2,
        marker = "o",
        markersize = 3,
        label = f"{cfg['leyenda']} (Media) - {frec}",
    )

    if df_riego is not None: 
        for fecha in df_riego["Fecha"]:  
            ax1.axvline(x = pd.Timestamp(fecha), color = "skyblue", linestyle = ":")

    ax1.set_title(cfg["titulo"], fontweight = "bold", fontsize = 12)
    ax1.set_ylabel(cfg["eje_y"], fontweight = "bold", fontsize = 10)
    ax1.grid(True, linestyle = "--", alpha=0.5)
    ax1.legend(loc = "upper left")

    # Panel inferior, para colocar todas las amplitudes bajo el mismo eje
    ax2.bar(
        resumen["Timestamp"],
        resumen["Amplitud"],
        color = cfg["amplitud"],
        alpha = 0.7,
        width = 0.8,
        label = f"Amplitud ({frec})",
    )

    ax2.set_ylabel("Amplitud", fontweight="bold", fontsize=10)
    ax2.set_xlabel("Fecha", fontweight="bold", fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper left")

    plt.tight_layout()
    plt.show()

#----------------------------------------------------------------------------------------------------------------------
#---------------------------------Graficar vientos - rosa de los vientos, rafagas opcionales---------------------------
#----------------------------------------------------------------------------------------------------------------------

# https://python-windrose.github.io/windrose/usage-output.html
def graficar_vientos (df_est, incluir_rafagas = True, col_dir = "° Wind Direction", col_vel = "m/s Wind Speed",
    col_rafaga = "m/s Gust Speed", figsize = None, cmap_col1 = "tab20c", cmap_col2 = "Pastel2"):

    #Si no incluye un tamaño, por defecto se toma asi
    if figsize is None:
        figsize = (18, 9) if incluir_rafagas else (9, 9)

    #Lienzo
    fig = plt.figure(figsize = figsize)

    #Num de columnas si se tiene rafagas
    ncols = 2 if incluir_rafagas else 1

    # ROSA DE LOS VIENTOS: VELOCIDAD PROMEDIO DE VIENTO ax1
    ax1 = fig.add_subplot(1, ncols, 1, projection = "windrose") # filas = 1, columnas = 2, posición = 1
    ax1.bar(
        df_est[col_dir],
        df_est[col_vel],
        normed = True, #Porcentajes
        opening = 0.8, #Para dejar un espaico
        edgecolor = "white", #Color del borde para diferenciarlo mejor
        linewidth = 1, #Grosor de ese borde
        cmap = plt.get_cmap(cmap_col1), # Para mas mapas de color https://matplotlib.org/stable/users/explain/colors/colormaps.html
    )
    ax1.set_title(
        "Distribución del viento",
        fontweight = "bold",
        fontsize = 11,
        pad = 10,
    )
    ax1.legend(
        title = "Velocidad [m/s]",
        loc = "lower right",
        bbox_to_anchor = (1.25, -0.1), #Esto corre la posicion de la leyenda con respecto al lower right
        fontsize = 9,
    )
    
    # ROSA DE LOS VIENTOS: RÁFAGAS MÁXIMAS ax2
    if incluir_rafagas:
        ax2 = fig.add_subplot(1, 2, 2, projection = "windrose") # filas = 1, columnas = 2, posición = 2
        ax2.contourf(
            df_est[col_dir],
            df_est[col_rafaga],
            normed = True,
            cmap = plt.get_cmap(cmap_col2), # Para mas mapas de color https://matplotlib.org/stable/users/explain/colors/colormaps.html
            bins = np.linspace(0, 12, 7), #Division de rangos para que sea 0,2,4,6,8,10,12 y los colores entre esos numeros
        )
        ax2.set_title(
            "Contornos de Frecuencia: Ráfagas de Viento",
            fontweight = "bold",
            fontsize = 11,
            pad = 10,
        )
        ax2.legend(
            title = "Ráfaga [m/s]",
            loc = "lower right",
            bbox_to_anchor = (1.25, -0.1),
            fontsize = 9,
        )

    plt.tight_layout() # Buena practica para evitar errores graficos
    plt.show()


#----------------------------------------------------------------------------------------------------------------------
#---------------------------------Graficar perfil diario del viento (Mediana, Q1-Q3 y ráfagas)-------------------------
#----------------------------------------------------------------------------------------------------------------------

def graficar_perfil_viento (df_est, incluir_rafagas = True, frec = "D", col_tiempo = "Timestamp",
                            col_vel = "m/s Wind Speed", col_rafaga = "m/s Gust Speed",
                           viento_median = '#2b5c8f', rang_int = '#1a365d', raf_max = '#c53030', 
                           amp_raf = '#742a2a', figsize = None):

    # Si no incluye un tamaño, por defecto se ajusta según haya 1 o 2 paneles
    if figsize is None:
        figsize = (18, 10) if incluir_rafagas else (18, 5)

    # Diccionario de agregación base (velocidad)
    agg_dict = {
        "viento_mediana": (col_vel, "median"),
        "viento_q25": (col_vel, lambda x: x.quantile(0.25)),
        "viento_q75": (col_vel, lambda x: x.quantile(0.75)),
    }

    # Solo agregar métricas de ráfaga si se van a graficar (evita errores si la columna no existe)
    if incluir_rafagas:
        agg_dict["rafaga_max"] = (col_rafaga, "max")

    # Agrupación temporal y cálculo de métricas estadísticas descriptivas
    df_diario_viento = (
        df_est.resample(frec, on = col_tiempo)
        .agg(**agg_dict)
        .dropna()
        .reset_index()
    )

    # Configuración de la figura (2 paneles si hay ráfagas, 1 panel si no)
    if incluir_rafagas:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize = figsize, sharex = True)
    else:
        fig, ax1 = plt.subplots(figsize = figsize)

    # -------------------------------------------------------------------------
    # PANEL 1: LÍNEA DE MEDIANA + ÁREA INTERCUARTÍLICA (Q1 - Q3)
    # Reemplazando la media por la mediana y la media +/- sd por el rango intercuartilico
    # En el viento es mejor usar la mediana en lugar de la media.
    # un valor alto, afecta significativamente la media, pero la mediana
    # representa mucho mejor el comportamiento del viento ya que no se afecta por valores
    # atipicamente altos.
    # -------------------------------------------------------------------------
    
    # Área sombreada (Sustituto de Media ± Std)
    ax1.fill_between(
        df_diario_viento[col_tiempo],
        df_diario_viento["viento_q25"],
        df_diario_viento["viento_q75"],
        color = viento_median,
        alpha = 0.25,
        label = "Rango Intercuartílico (Q1-Q3)",
    )

    # Línea principal de Mediana con puntos
    ax1.plot(
        df_diario_viento[col_tiempo],
        df_diario_viento["viento_mediana"],
        color = rang_int,
        linewidth = 2,
        marker = "o",
        markersize = 4,
        label = "Velocidad Mediana Diaria (Q2)",
    )

    ax1.set_ylabel("Velocidad del Viento [m/s]", fontweight = "bold", fontsize = 10)
    ax1.set_title(
        "Perfil Robusto Diario del Viento: Mediana y Dispersión Intercuartílica",
        fontweight = "bold",
        fontsize = 12,
    )
    ax1.grid(True, linestyle = "--", alpha = 0.5)
    ax1.legend(loc = "upper left", frameon = True)

    # Si no hay segundo panel, la etiqueta del eje X va en ax1
    if not incluir_rafagas:
        ax1.set_xlabel("Fecha", fontweight = "bold", fontsize = 10)

    # -------------------------------------------------------------------------
    # PANEL 2: AMPLITUD DE RÁFAGA (RÁFAGA MÁXIMA VS MEDIANA) - OPCIONAL
    # -------------------------------------------------------------------------
    if incluir_rafagas:
        # Calcular la Amplitud de Ráfaga (Diferencia entre el pico máximo y el viento medio diario)
        df_diario_viento["amplitud_rafaga"] = (
            df_diario_viento["rafaga_max"] - df_diario_viento["viento_mediana"]
        )

        # Gráfico de barras/puntos para representar el impacto estructural del día
        ax2.bar(
            df_diario_viento[col_tiempo],
            df_diario_viento["amplitud_rafaga"],
            bottom = df_diario_viento["viento_mediana"],
            color = raf_max,
            alpha = 0.7,
            width = 0.6,
            label = "Amplitud de Ráfaga (Pico Máximo - Mediana)",
        )

        # Punto flotante con el valor exacto de la ráfaga máxima
        ax2.scatter(
            df_diario_viento[col_tiempo],
            df_diario_viento["rafaga_max"],
            color = amp_raf,
            s = 25,
            zorder = 3,
            label = "Ráfaga máxima absoluta ($Gust_{max}$)",
        )

        ax2.set_ylabel("Magnitud / Ráfaga [m/s]", fontweight = "bold", fontsize = 10)
        ax2.set_xlabel("Fecha", fontweight = "bold", fontsize = 10)
        ax2.set_title(
            "Amplitud de turbulencia diaria y picos extremos de ráfaga",
            fontweight = "bold",
            fontsize = 12,
        )
        ax2.grid(True, linestyle = "--", alpha = 0.5)
        ax2.legend(loc = "upper left", frameon = True)

    plt.tight_layout()
    plt.show()

def graficar_perfil_robusto(df_est, config_vars, incluir_amplitud=True, frec="D", col_tiempo="Timestamp", figsize=None):
    """
    Genera perfiles temporales robustos (Mediana + RIC Q25-Q75 y Amplitud máxima)
    para una o varias variables no paramétricas definidas en `config_vars`.
    """
    if figsize is None:
        figsize = (18, 10) if incluir_amplitud else (18, 5)

    ancho_barra = 0.6 if frec == "D" else 0.025

    for col_var, cfg in config_vars.items():
        if col_var not in df_est.columns:
            print(f"Aviso: la columna '{col_var}' no existe en el DataFrame.")
            continue

        # Si es variable radiativa en escala diaria, excluir ceros nocturnos
        # para no colapsar la mediana y el Q25 hacia cero.
        df_trabajo = df_est.copy()
        if cfg.get("solo_diurno", False) and frec == "D":
            df_trabajo = df_trabajo[df_trabajo[col_var] > 0]

        # Determinar qué columna define el pico máximo en el Panel 2
        col_max = cfg.get("col_extremo", col_var)
        if col_max not in df_trabajo.columns:
            col_max = col_var

        agg_dict = {
            "mediana": (col_var, "median"),
            "q25": (col_var, lambda x: x.quantile(0.25)),
            "q75": (col_var, lambda x: x.quantile(0.75)),
        }
        if incluir_amplitud:
            agg_dict["maximo"] = (col_max, "max")

        df_res = (
            df_trabajo.resample(frec, on=col_tiempo)
            .agg(**agg_dict)
            .dropna()
            .reset_index()
        )

        # Configuración de paneles
        if incluir_amplitud:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True)
        else:
            fig, ax1 = plt.subplots(figsize=figsize)

        # ---------------------------------------------------------------------
        # PANEL 1: MEDIANA (Q2) + RANGO INTERCUARTÍLICO (Q1 - Q3)
        # ---------------------------------------------------------------------
        ax1.fill_between(
            df_res[col_tiempo],
            df_res["q25"],
            df_res["q75"],
            color=cfg["ric"],
            alpha=0.25,
            label="Rango Intercuartílico (Q1–Q3)",
        )

        ax1.plot(
            df_res[col_tiempo],
            df_res["mediana"],
            color=cfg["mediana"],
            linewidth=2,
            marker="o",
            markersize=4,
            label=f"Mediana {cfg['leyenda']} (Q2)",
        )

        ax1.set_ylabel(cfg["eje_y"], fontweight="bold", fontsize=10)
        ax1.set_title(cfg["titulo"], fontweight="bold", fontsize=12)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper left", frameon=True)

        if not incluir_amplitud:
            ax1.set_xlabel("Fecha", fontweight="bold", fontsize=10)

        # ---------------------------------------------------------------------
        # PANEL 2: AMPLITUD SUPERIOR (MÁXIMO DIARIO - MEDIANA)
        # ---------------------------------------------------------------------
        if incluir_amplitud:
            df_res["amplitud"] = df_res["maximo"] - df_res["mediana"]

            es_rafaga = col_max != col_var
            lbl_barra = (
                "Amplitud de Ráfaga (Pico Máximo - Mediana)"
                if es_rafaga
                else f"Excursión Superior (Máximo - Mediana {cfg['leyenda']})"
            )
            lbl_punto = (
                "Ráfaga máxima absoluta ($Gust_{max}$)"
                if es_rafaga
                else f"Máximo absoluto ({cfg['leyenda']})"
            )

            ax2.bar(
                df_res[col_tiempo],
                df_res["amplitud"],
                bottom=df_res["mediana"],
                color=cfg["amplitud"],
                alpha=0.7,
                width=ancho_barra,
                label=lbl_barra,
            )

            ax2.scatter(
                df_res[col_tiempo],
                df_res["maximo"],
                color=cfg["extremo"],
                s=25,
                zorder=3,
                label=lbl_punto,
            )

            ax2.set_ylabel(cfg["eje_y"], fontweight="bold", fontsize=10)
            ax2.set_xlabel("Fecha", fontweight="bold", fontsize=10)
            ax2.set_title(
                f"Amplitud máxima diaria respecto a la mediana — {cfg['leyenda']}",
                fontweight="bold",
                fontsize=12,
            )
            ax2.grid(True, linestyle="--", alpha=0.5)
            ax2.legend(loc="upper left", frameon=True)

        plt.tight_layout()
        plt.show()

def graficar_iaf(df_iaf, col_tratamiento="IAF T2", eje_x="Fecha", color="#1b5e20", figsize=(18, 5), ruta_guardado=None):
    """
    Grafica la curva de evolución del IAF a partir del DataFrame de `leer_iaf`.
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        df_iaf[eje_x],
        df_iaf[col_tratamiento],
        color=color,
        linewidth=2.2,
        marker="o",
        markersize=6,
        label=col_tratamiento,
    )

    ax.set_title(
        f"Evolución temporal del Índice de Área Foliar ({col_tratamiento})",
        fontweight="bold",
        fontsize=12,
    )
    ax.set_ylabel("Índice de Área Foliar (IAF) [m²/m²]", fontweight="bold", fontsize=10)
    ax.set_ylim(bottom=0)

    if eje_x == "Fecha":
        ax.set_xlabel("Fecha", fontweight="bold", fontsize=10)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
        plt.xticks(rotation=0, ha="right")
    else:
        ax.set_xlabel("Días Después de Trasplante (DDT)", fontweight="bold", fontsize=10)

    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    if ruta_guardado is not None:
        plt.savefig(ruta_guardado, dpi=300, bbox_inches="tight")
    plt.show()

def graficar_asociaciones_iaf(
    df_cruce,
    col_iaf="IAF T2",
    figsize=(16, 11),
    ruta_guardado=None,
):
    """
    Genera un tablero de 4 paneles asociando el IAF con:
    1. Tasa de agotamiento de humedad del suelo (-dθ/dt)
    2. Razón de amortiguamiento térmico del suelo (ΔT_suelo / ΔT_aire)
    3. Déficit de Presión de Vapor diurno (VPD)
    4. Grados Día de Desarrollo acumulados (GDD)
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    ax1, ax2, ax3, ax4 = axes.flatten()

    def _graficar_dispersion(ax, x_col, y_col, color, xlabel, ylabel, titulo):
        datos = df_cruce[[x_col, y_col, "DDT"]].dropna()
        ax.scatter(
            datos[x_col],
            datos[y_col],
            color=color,
            s=65,
            edgecolor="black",
            linewidth=0.7,
            zorder=3,
        )

        # Etiquetar cada punto con su DDT para lectura fenológica
        for _, r in datos.iterrows():
            ax.annotate(
                f"{int(r['DDT'])}d",
                (r[x_col], r[y_col]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
                color="#333333",
            )

        # Línea de tendencia lineal y coeficiente de correlación (r)
        if len(datos) >= 3:
            m, b = np.polyfit(datos[x_col], datos[y_col], 1)
            x_seq = np.linspace(datos[x_col].min(), datos[x_col].max(), 100)
            r_val = np.corrcoef(datos[x_col], datos[y_col])[0, 1]
            ax.plot(
                x_seq,
                m * x_seq + b,
                color=color,
                linestyle="--",
                linewidth=1.8,
                label=f"Tendencia lineal (r = {r_val:.2f})",
            )
            ax.legend(loc="best", frameon=True)

        ax.set_xlabel(xlabel, fontweight="bold", fontsize=10)
        ax.set_ylabel(ylabel, fontweight="bold", fontsize=10)
        ax.set_title(titulo, fontweight="bold", fontsize=11)
        ax.grid(True, linestyle="--", alpha=0.5)

    # Panel 1: IAF vs Agotamiento hídrico del suelo
    _graficar_dispersion(
        ax1,
        x_col=col_iaf,
        y_col="agotamiento_vwc",
        color="#1d4ed8",
        xlabel=f"{col_iaf} [m²/m²]",
        ylabel="Tasa de agotamiento VWC [m³·m⁻³·d⁻¹]",
        titulo="1. Demanda transpirativa: IAF vs. Agotamiento de humedad",
    )

    # Panel 2: IAF vs Amortiguamiento térmico del suelo
    _graficar_dispersion(
        ax2,
        x_col=col_iaf,
        y_col="razon_termica",
        color="#9a3412",
        xlabel=f"{col_iaf} [m²/m²]",
        ylabel="Razón térmica (ΔT_suelo / ΔT_aire)",
        titulo="2. Efecto de sombreado: IAF vs. Amortiguamiento térmico del suelo",
    )

    # Panel 3: IAF vs VPD diurno
    _graficar_dispersion(
        ax3,
        x_col=col_iaf,
        y_col="VPD_diurno",
        color="#0f766e",
        xlabel=f"{col_iaf} [m²/m²]",
        ylabel="VPD promedio diurno [kPa]",
        titulo="3. Acoplamiento atmosférico: IAF vs. VPD diurno",
    )

    # Panel 4: Curva fenológica (GDD acumulados vs IAF)
    datos_gdd = df_cruce[["GDD_acum", col_iaf, "DDT"]].dropna()
    ax4.plot(
        datos_gdd["GDD_acum"],
        datos_gdd[col_iaf],
        color="#1b5e20",
        linewidth=2.2,
        marker="o",
        markersize=7,
        label=f"Expansión foliar ({col_iaf})",
    )
    for _, r in datos_gdd.iterrows():
        ax4.annotate(
            f"{int(r['DDT'])}d",
            (r["GDD_acum"], r[col_iaf]),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=8,
            color="#333333",
        )
    ax4.set_xlabel("Grados Día Acumulados — GDD [°C·d]", fontweight="bold", fontsize=10)
    ax4.set_ylabel(f"{col_iaf} [m²/m²]", fontweight="bold", fontsize=10)
    ax4.set_title("4. Motor térmico: Expansión del IAF vs. GDD acumulados", fontweight="bold", fontsize=11)
    ax4.set_ylim(bottom=0)
    ax4.grid(True, linestyle="--", alpha=0.5)
    ax4.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    if ruta_guardado is not None:
        plt.savefig(ruta_guardado, dpi=300, bbox_inches="tight")
    plt.show()


def graficar_variables_con_iaf(df_est, df_iaf, col_iaf="IAF T2", col_tiempo="Timestamp", variables=None, figsize=(16, 13), ruta_guardado=None):
    """
    Grafica en paneles de doble eje Y las variables válidas de la estación
    meteorológica/edáfica junto con la evolución temporal del IAF.
    Aplica Media ± DE a variables térmicas y Mediana + RIC (P25-P75) a variables
    acotadas o gobernadas por pulsos.
    """
    # Preparar índice temporal de la estación
    df = df_est.copy()
    if col_tiempo in df.columns:
        df[col_tiempo] = pd.to_datetime(df[col_tiempo])
        df = df.sort_values(col_tiempo).set_index(col_tiempo)
    else:
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()

    df_canopy = df_iaf.copy()
    df_canopy["Fecha"] = pd.to_datetime(df_canopy["Fecha"])
    df_canopy = df_canopy.sort_values("Fecha")

    # Variables válidas por defecto (excluye radiación solar y potencial mátrico)
    if variables is None:
        candidatas = [
            "°C Air Temperature",
            "°C Soil Temperature",
            "RH Relative Humidity",
            "µmol·m⁻²·s⁻¹ PPFD",
            "m³/m³ Water Content",
            "mS/cm Bulk EC",
        ]
        variables = [c for c in candidatas if c in df.columns]

    # Configuración visual y estadística por variable
    config_vars = {
        "°C Air Temperature": {
            "titulo": "Temperatura del Aire",
            "ylabel": "Temp. Aire [°C]",
            "color": "#dc2626",
            "metodo": "parametrico",
            "piso_cero": False,
        },
        "°C Soil Temperature": {
            "titulo": "Temperatura del Suelo",
            "ylabel": "Temp. Suelo [°C]",
            "color": "#9a3412",
            "metodo": "parametrico",
            "piso_cero": False,
        },
        "RH Relative Humidity": {
            "titulo": "Humedad Relativa",
            "ylabel": "HR [%]",
            "color": "#0284c7",
            "metodo": "robusto",
            "piso_cero": True,
        },
        "µmol·m⁻²·s⁻¹ PPFD": {
            "titulo": "Densidad de Flujo Fotónico (PPFD)",
            "ylabel": "PPFD [µmol·m⁻²·s⁻¹]",
            "color": "#d97706",
            "metodo": "robusto",
            "piso_cero": True,
        },
        "m³/m³ Water Content": {
            "titulo": "Contenido Volumétrico de Agua (VWC)",
            "ylabel": "VWC [m³/m³]",
            "color": "#1d4ed8",
            "metodo": "robusto",
            "piso_cero": True,
        },
        "mS/cm Bulk EC": {
            "titulo": "Conductividad Eléctrica Aparente (Bulk EC)",
            "ylabel": "Bulk EC [mS/cm]",
            "color": "#7c3aed",
            "metodo": "robusto",
            "piso_cero": True,
        },
    }

    n_vars = len(variables)
    n_cols = 2
    n_rows = int(np.ceil(n_vars / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, sharex=True)
    axes_flat = np.atleast_1d(axes).flatten()

    for idx, var in enumerate(variables):
        ax1 = axes_flat[idx]
        cfg = config_vars.get(
            var,
            {
                "titulo": var,
                "ylabel": var,
                "color": "#334155",
                "metodo": "robusto",
                "piso_cero": False,
            },
        )

        serie = df[var].dropna()

        # Corregir escala si HR está almacenada entre 0 y 1 en lugar de 0 a 100
        if "RH" in var and serie.max() <= 1.0:
            serie = serie * 100.0

        # Agregación diaria según naturaleza física de la variable
        if cfg["metodo"] == "parametrico":
            centro = serie.resample("D").mean()
            disp = serie.resample("D").std().fillna(0)
            inf = centro - disp
            sup = centro + disp
            etiqueta_var = "Media diaria (±1 DE)"
        else:
            centro = serie.resample("D").median()
            inf = serie.resample("D").quantile(0.25)
            sup = serie.resample("D").quantile(0.75)
            etiqueta_var = "Mediana diaria (RIC P25–P75)"

        if cfg["piso_cero"]:
            inf = np.maximum(0.0, inf)

        # Eje izquierdo: variable de la estación
        l1 = ax1.plot(
            centro.index,
            centro.values,
            color=cfg["color"],
            linewidth=1.8,
            label=etiqueta_var,
        )
        ax1.fill_between(
            centro.index,
            inf.values,
            sup.values,
            color=cfg["color"],
            alpha=0.20,
        )
        ax1.set_ylabel(cfg["ylabel"], color=cfg["color"], fontweight="bold", fontsize=10)
        ax1.tick_params(axis="y", labelcolor=cfg["color"])
        ax1.grid(True, linestyle="--", alpha=0.45)

        # Eje derecho: Índice de Área Foliar (IAF)
        ax2 = ax1.twinx()
        l2 = ax2.plot(
            df_canopy["Fecha"],
            df_canopy[col_iaf],
            color="#15803d",
            linewidth=2.0,
            marker="o",
            markersize=4.5,
            linestyle="-",
            label=f"{col_iaf} [m²/m²]",
        )
        ax2.set_ylabel(f"{col_iaf} [m²/m²]", color="#15803d", fontweight="bold", fontsize=9.5)
        ax2.tick_params(axis="y", labelcolor="#15803d")
        ax2.set_ylim(bottom=0)

        # Leyenda combinada de ambos ejes
        lineas = l1 + l2
        etiquetas = [l.get_label() for l in lineas]
        ax1.legend(lineas, etiquetas, loc="upper left", fontsize=8.5, frameon=True, framealpha=0.9)

        ax1.set_title(cfg["titulo"], fontweight="bold", fontsize=11)

    # Ocultar ejes sobrantes si el número de variables es impar
    for j in range(n_vars, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Formato de fechas en la fila inferior
    for ax in axes_flat[:n_vars]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle(
        f"Dinámica Temporal de Variables de la Estación vs. {col_iaf}",
        fontweight="bold",
        fontsize=13,
        y=0.995,
    )
    plt.tight_layout()

    if ruta_guardado is not None:
        plt.savefig(ruta_guardado, dpi=300, bbox_inches="tight")

    plt.show()


#======================================================================================================================
#===============================================Graficar para el qc ===================================================
#======================================================================================================================
ESTILO_VARIABLES_QC = {
    "°C Air Temperature": {"color": "#EA580C", "titulo": "Temperatura del Aire", "ylabel": "Temperatura [°C]"},
    "°C Soil Temperature": {"color": "#9A3412", "titulo": "Temperatura del Suelo (TEROS 12)", "ylabel": "Temperatura [°C]"},
    "°C Soil Temperature.1": {"color": "#B45309", "titulo": "Temperatura del Suelo (TEROS 21)", "ylabel": "Temperatura [°C]"},
    "°C Anemometer Temp": {"color": "#DB2777", "titulo": "Temperatura Sónica del Anemómetro", "ylabel": "Temperatura [°C]"},
    "RH Relative Humidity": {"color": "#0284C7", "titulo": "Humedad Relativa", "ylabel": "Humedad Relativa [%]"},
    "m³/m³ Water Content": {"color": "#1D4ED8", "titulo": "Contenido Volumétrico de Agua (VWC)", "ylabel": "VWC [m³/m³]"},
    "mS/cm Bulk EC": {"color": "#7C3AED", "titulo": "Conductividad Eléctrica Aparente (Bulk EC)", "ylabel": "Bulk EC [mS/cm]"},
    "kPa Matric Potential": {"color": "#0F766E", "titulo": "Potencial Mátrico del Suelo", "ylabel": "Potencial Mátrico [kPa]"},
    "W/m² Solar Radiation": {"color": "#4F46E5", "titulo": "Radiación Solar Global", "ylabel": "Radiación Solar [W/m²]"},
    "µmol·m⁻²·s⁻¹ PPFD": {"color": "#059669", "titulo": "Densidad de Flujo Fotónico (PPFD)", "ylabel": "PPFD [µmol·m⁻²·s⁻¹]"},
    "m/s Wind Speed": {"color": "#0D9488", "titulo": "Velocidad del Viento", "ylabel": "Velocidad [m/s]"},
    "m/s Gust Speed": {"color": "#4338CA", "titulo": "Velocidad de Ráfaga", "ylabel": "Ráfaga [m/s]"},
    "° Wind Direction": {"color": "#475569", "titulo": "Dirección del Viento", "ylabel": "Dirección [°]"},
    "kPa Atmospheric Pressure": {"color": "#334155", "titulo": "Presión Atmosférica", "ylabel": "Presión [kPa]"},
    "kPa Reference Pressure": {"color": "#64748B", "titulo": "Presión de Referencia", "ylabel": "Presión [kPa]"},
}


MAPA_D03_VARS = {
    "flag_01_psicrometria_orden": ["°C Air Temperature", "RH Relative Humidity", "kPa Atmospheric Pressure"],
    "flag_02_condensacion_anem": ["°C Anemometer Temp", "m/s Wind Speed", "m/s Gust Speed"],
    "flag_03_diff_temp_aire": ["°C Air Temperature", "°C Anemometer Temp"],
    "flag_04_ppfd_nocturno": ["µmol·m⁻²·s⁻¹ PPFD"],
    "flag_05_ratio_par_srad": ["W/m² Solar Radiation", "µmol·m⁻²·s⁻¹ PPFD"],
    "flag_06_gust_menor_wind": ["m/s Wind Speed", "m/s Gust Speed"],
    "flag_07_diff_presion": ["kPa Atmospheric Pressure", "kPa Reference Pressure"],
    "flag_08_incoherencia_suelo_hidr": ["m³/m³ Water Content", "kPa Matric Potential"],
    "flag_09_diff_temp_suelo": ["°C Soil Temperature", "°C Soil Temperature.1"],
}


def _obtener_mascaras_qc(
    df_est, var, dfs_todos=None, df_errores_fisicos=None, df_qc_cruzado=None, mapa_d03=None
):
    """Extrae máscaras booleanas de Errores (D01) y Sospechosos (D02 ∪ D03) para una variable."""
    n = len(df_est)
    m_err = np.zeros(n, dtype=bool)
    m_sosp = np.zeros(n, dtype=bool)

    if mapa_d03 is None:
        mapa_d03 = MAPA_D03_VARS

    # Localizar el DataFrame individual de la variable dentro de dfs_todos
    df_v = None
    if dfs_todos is not None:
        if var in dfs_todos:
            df_v = dfs_todos[var]
        else:
            for cand in dfs_todos.values():
                if var in cand.columns:
                    df_v = cand
                    break

    # 1. Errores (D01 - Rango físico / instrumental)
    if df_v is not None and "error_rango" in df_v.columns:
        m_err |= df_v["error_rango"].fillna(False).to_numpy()
    elif df_errores_fisicos is not None and f"error_{var}" in df_errores_fisicos.columns:
        m_err |= df_errores_fisicos[f"error_{var}"].fillna(False).to_numpy()

    # 2. Sospechosos Nivel 2 (D02 - Consistencia dinámica)
    if df_v is not None and "flag_sospechoso_total" in df_v.columns:
        m_sosp |= df_v["flag_sospechoso_total"].fillna(False).to_numpy()

    # 3. Sospechosos Nivel 3 (D03 - Consistencia cruzada)
    if df_qc_cruzado is not None:
        for flag_c, cols_afectadas in mapa_d03.items():
            if var in cols_afectadas and flag_c in df_qc_cruzado.columns:
                m_sosp |= df_qc_cruzado[flag_c].fillna(False).to_numpy()

    # Priorizar Error (rojo) si el mismo punto también fue marcado como sospechoso
    m_sosp = m_sosp & (~m_err)
    return m_err, m_sosp


def _estilo_por_variable(col_var):
    """Asigna color, título y etiqueta por palabras clave (insensible a símbolos o espacios)."""
    v = col_var.lower()
    if "soil temp" in v and (".1" in v or "21" in v):
        return {"color": "#D97706", "titulo": "Temperatura del Suelo (TEROS 21)", "ylabel": "Temp. Suelo [°C]"}
    if "soil temp" in v:
        return {"color": "#B45309", "titulo": "Temperatura del Suelo (TEROS 12)", "ylabel": "Temp. Suelo [°C]"}
    if "anemometer" in v:
        return {"color": "#DB2777", "titulo": "Temperatura Sónica del Anemómetro", "ylabel": "Temp. Sónica [°C]"}
    if "air temp" in v or "temp aire" in v:
        return {"color": "#EA580C", "titulo": "Temperatura del Aire", "ylabel": "Temp. Aire [°C]"}
    if "humidity" in v or "hum relativa" in v or v.startswith("rh"):
        return {"color": "#0284C7", "titulo": "Humedad Relativa", "ylabel": "Humedad Relativa [%]"}
    if "water content" in v or "vwc" in v:
        return {"color": "#2563EB", "titulo": "Contenido Volumétrico de Agua (VWC)", "ylabel": "VWC [m³/m³]"}
    if "bulk ec" in v or "ec" in v:
        return {"color": "#7C3AED", "titulo": "Conductividad Eléctrica Aparente (Bulk EC)", "ylabel": "Bulk EC [mS/cm]"}
    if "matric" in v or "potential" in v:
        return {"color": "#0D9488", "titulo": "Potencial Mátrico del Suelo", "ylabel": "Potencial Mátrico [kPa]"}
    if "solar" in v or "rad" in v:
        return {"color": "#4F46E5", "titulo": "Radiación Solar Global", "ylabel": "Radiación Solar [W/m²]"}
    if "ppfd" in v:
        return {"color": "#059669", "titulo": "Densidad de Flujo Fotónico (PPFD)", "ylabel": "PPFD [µmol·m⁻²·s⁻¹]"}
    if "gust" in v or "rafaga" in v:
        return {"color": "#6D28D9", "titulo": "Velocidad de Ráfaga", "ylabel": "Ráfaga [m/s]"}
    if "wind speed" in v or "vel viento" in v:
        return {"color": "#0891B2", "titulo": "Velocidad del Viento", "ylabel": "Velocidad [m/s]"}
    if "wind dir" in v or "dir viento" in v:
        return {"color": "#64748B", "titulo": "Dirección del Viento", "ylabel": "Dirección [°]"}
    if "reference pressure" in v:
        return {"color": "#475569", "titulo": "Presión de Referencia", "ylabel": "Presión [kPa]"}
    if "pressure" in v:
        return {"color": "#334155", "titulo": "Presión Atmosférica", "ylabel": "Presión [kPa]"}
    return {"color": "#0F766E", "titulo": col_var, "ylabel": col_var}


def _obtener_mascaras_qc(
    df_est, var, dfs_todos=None, df_errores_fisicos=None, df_qc_cruzado=None, mapa_d03=None
):
    """Extrae máscaras booleanas de Errores (D01) y Sospechosos (D02 ∪ D03) para una variable."""
    n = len(df_est)
    m_err = np.zeros(n, dtype=bool)
    m_sosp = np.zeros(n, dtype=bool)

    if mapa_d03 is None:
        mapa_d03 = MAPA_D03_VARS

    df_v = None
    if dfs_todos is not None:
        if var in dfs_todos:
            df_v = dfs_todos[var]
        else:
            for cand in dfs_todos.values():
                if var in cand.columns:
                    df_v = cand
                    break

    if df_v is not None and "error_rango" in df_v.columns:
        m_err |= df_v["error_rango"].fillna(False).to_numpy()
    elif df_errores_fisicos is not None and f"error_{var}" in df_errores_fisicos.columns:
        m_err |= df_errores_fisicos[f"error_{var}"].fillna(False).to_numpy()

    if df_v is not None and "flag_sospechoso_total" in df_v.columns:
        m_sosp |= df_v["flag_sospechoso_total"].fillna(False).to_numpy()

    if df_qc_cruzado is not None:
        for flag_c, cols_afectadas in mapa_d03.items():
            if var in cols_afectadas and flag_c in df_qc_cruzado.columns:
                m_sosp |= df_qc_cruzado[flag_c].fillna(False).to_numpy()

    m_sosp = m_sosp & (~m_err)
    return m_err, m_sosp


def _aplicar_estilo_limpio(ax, tiene_segundo_eje=False):
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, linestyle="--", linewidth=0.7, color="#E2E8F0", alpha=0.9, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    if not tiene_segundo_eje:
        ax.spines["right"].set_visible(False)
    else:
        ax.spines["right"].set_color("#CBD5E1")
    ax.tick_params(axis="x", colors="#334155", labelsize=9.5)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


def graficar_dos_var(
    df_est,
    color1,
    color2,
    ylabel1,
    ylabel2,
    var1,
    var2,
    posley,
    titulo,
    df_riego=None,
    ley1="",
    ley2="",
    dfs_todos=None,
    df_errores_fisicos=None,
    df_qc_cruzado=None,
    mapa_d03=None,
    grosor_linea=0.65,
    ruta_guardado=None,
):
    fig, ax = plt.subplots(figsize=(18, 6.5), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    tiene_twin = bool(var2) and (ylabel1 != ylabel2)
    _aplicar_estilo_limpio(ax, tiene_segundo_eje=tiene_twin)

    ax.set_xlabel("Fecha", fontsize=10.5, fontweight="bold", color="#1E293B", labelpad=8)
    ax.set_ylabel(ylabel1, fontsize=10.5, fontweight="bold", color=color1, labelpad=8)
    fig1 = ax.plot(
        df_est["Timestamp"],
        df_est[var1],
        linewidth=grosor_linea,
        label=ylabel1,
        color=color1,
        alpha=0.92,
        zorder=2,
    )
    ax.tick_params(axis="y", labelcolor=color1, colors=color1, labelsize=9.5)

    ax1 = None
    if var2:
        ax1 = ax.twinx() if tiene_twin else ax
        if tiene_twin:
            ax1.spines["top"].set_visible(False)
            ax1.spines["left"].set_visible(False)
            ax1.spines["bottom"].set_visible(False)
            ax1.spines["right"].set_color("#CBD5E1")
        ax1.set_ylabel(ylabel2, fontsize=10.5, fontweight="bold", color=color2, labelpad=8)
        fig2 = ax1.plot(
            df_est["Timestamp"],
            df_est[var2],
            linewidth=grosor_linea,
            label=ylabel2,
            color=color2,
            alpha=0.92,
            zorder=2,
        )
        ax1.tick_params(axis="y", labelcolor=color2, colors=color2, labelsize=9.5)

    # Superponer banderas de QC (Sospechosos en amarillo, Errores en rojo)
    hay_qc = any(x is not None for x in (dfs_todos, df_errores_fisicos, df_qc_cruzado))
    handles_qc, labels_qc = [], []

    if hay_qc:
        pares = [(ax, var1)]
        if var2 and ax1 is not None:
            pares.append((ax1, var2))

        total_sosp = 0
        total_err = 0
        sc_sosp_ref = None
        sc_err_ref = None

        for eje_actual, col_actual in pares:
            m_err, m_sosp = _obtener_mascaras_qc(
                df_est,
                col_actual,
                dfs_todos=dfs_todos,
                df_errores_fisicos=df_errores_fisicos,
                df_qc_cruzado=df_qc_cruzado,
                mapa_d03=mapa_d03,
            )
            n_sosp = int(m_sosp.sum())
            n_err = int(m_err.sum())
            total_sosp += n_sosp
            total_err += n_err

            if n_sosp > 0:
                sc = eje_actual.scatter(
                    df_est.loc[m_sosp, "Timestamp"],
                    df_est.loc[m_sosp, col_actual],
                    color="#FACC15",
                    edgecolors="#854D0E",
                    linewidths=0.65,
                    s=34,
                    marker="o",
                    alpha=0.95,
                    zorder=4,
                )
                if sc_sosp_ref is None:
                    sc_sosp_ref = sc

            if n_err > 0:
                sc = eje_actual.scatter(
                    df_est.loc[m_err, "Timestamp"],
                    df_est.loc[m_err, col_actual],
                    color="#DC2626",
                    edgecolors="#FFFFFF",
                    linewidths=0.9,
                    s=75,
                    marker="X",
                    alpha=1.0,
                    zorder=5,
                )
                if sc_err_ref is None:
                    sc_err_ref = sc

        if sc_sosp_ref is not None:
            handles_qc.append(sc_sosp_ref)
            labels_qc.append(f"Sospechoso D02/D03 (n = {total_sosp})")
        if sc_err_ref is not None:
            handles_qc.append(sc_err_ref)
            labels_qc.append(f"Error D01 (n = {total_err})")

    handles_riego, labels_riego = [], []
    if df_riego is not None and len(df_riego) > 0:
        linea_r = None
        for fecha in df_riego["Fecha"]:
            linea_r = ax.axvline(
                x=pd.Timestamp(fecha), color="#38BDF8", linestyle=":", linewidth=1.0, alpha=0.5, zorder=1
            )
        if linea_r is not None:
            handles_riego.append(linea_r)
            labels_riego.append("Evento de riego")

    if var2:
        figg = fig1 + fig2
        labels = [ley1, ley2] if (ley1 and ley2) else [l.get_label() for l in figg]
    else:
        figg = fig1
        labels = [ley1] if ley1 else [l.get_label() for l in figg]

    ax.legend(
        figg + handles_qc + handles_riego,
        labels + labels_qc + labels_riego,
        loc=posley,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        fontsize=9.5,
    )

    ax.set_title(titulo, fontsize=13, fontweight="bold", color="#0F172A", pad=12)
    fig.tight_layout()

    if ruta_guardado is not None:
        plt.savefig(ruta_guardado, dpi=300, bbox_inches="tight")

    plt.show()


def graficar_todas_qc(
    df_est,
    dfs_todos,
    df_errores_fisicos=None,
    df_qc_cruzado=None,
    df_riego=None,
    grosor_linea=0.65,
    carpeta_salida=None,
):
    """Genera una gráfica individual con línea fina y color temático propio para cada variable."""
    for etiqueta, df_v in dfs_todos.items():
        cols_raw = [c for c in df_v.columns if c not in ("Timestamp", "error_rango") and not c.startswith("flag_")]
        col_var = cols_raw[0] if cols_raw else etiqueta
        if col_var not in df_est.columns:
            continue

        estilo = _estilo_por_variable(col_var)

        ruta = None
        if carpeta_salida is not None:
            nombre_limpio = "".join(ch if ch.isalnum() else "_" for ch in col_var).strip("_")
            ruta = f"{carpeta_salida}/{nombre_limpio}_qc.png"

        graficar_dos_var(
            df_est=df_est,
            color1=estilo["color"],
            color2="",
            ylabel1=estilo["ylabel"],
            ylabel2="",
            var1=col_var,
            var2=None,
            posley="upper left",
            titulo=f"Control de Calidad — {estilo['titulo']}",
            df_riego=df_riego,
            ley1=estilo["titulo"],
            dfs_todos=dfs_todos,
            df_errores_fisicos=df_errores_fisicos,
            df_qc_cruzado=df_qc_cruzado,
            grosor_linea=grosor_linea,
            ruta_guardado=ruta,
        )