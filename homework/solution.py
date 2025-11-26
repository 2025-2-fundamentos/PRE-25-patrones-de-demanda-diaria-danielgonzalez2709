"""
Solución para el análisis de patrones de demanda diaria comercial.

Este módulo genera datos simulados de demanda comercial por hora del día
y crea visualizaciones para identificar patrones de consumo.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


def generar_datos_demanda():
    """
    Genera datos sintéticos de demanda comercial por hora del día.
    Simula diferentes días con patrones típicos de demanda comercial.
    """
    np.random.seed(42)
    
    # Definir patrones típicos de demanda comercial (24 horas)
    # Patrón 1: Día laboral típico (pico mañana y tarde)
    patron_laboral = np.array([
        0.2, 0.15, 0.1, 0.1, 0.1, 0.15,  # 0-5h (madrugada)
        0.3, 0.5, 0.7, 0.85, 0.9, 0.95,  # 6-11h (mañana)
        1.0, 0.9, 0.85, 0.8, 0.85, 0.9,  # 12-17h (tarde)
        0.95, 0.85, 0.7, 0.5, 0.35, 0.25  # 18-23h (noche)
    ])
    
    # Patrón 2: Fin de semana (pico más tarde)
    patron_finsemana = np.array([
        0.15, 0.1, 0.1, 0.1, 0.1, 0.1,   # 0-5h
        0.15, 0.2, 0.35, 0.5, 0.7, 0.85, # 6-11h
        0.95, 1.0, 0.95, 0.9, 0.85, 0.9, # 12-17h
        0.95, 0.9, 0.8, 0.65, 0.45, 0.3  # 18-23h
    ])
    
    # Patrón 3: Día festivo/bajo
    patron_festivo = np.array([
        0.1, 0.08, 0.08, 0.08, 0.08, 0.1, # 0-5h
        0.15, 0.2, 0.3, 0.4, 0.5, 0.6,    # 6-11h
        0.7, 0.75, 0.7, 0.65, 0.6, 0.55,  # 12-17h
        0.5, 0.45, 0.35, 0.25, 0.18, 0.12 # 18-23h
    ])
    
    # Generar 365 días de datos
    n_dias = 365
    datos = []
    
    for dia in range(n_dias):
        dia_semana = dia % 7
        
        if dia_semana < 5:  # Días laborales
            base = patron_laboral
        elif dia_semana == 5:  # Sábado
            base = patron_finsemana
        else:  # Domingo
            base = patron_festivo
        
        # Añadir variación aleatoria
        ruido = np.random.normal(0, 0.05, 24)
        demanda = base + ruido
        demanda = np.clip(demanda, 0.05, 1.0)  # Mantener en rango válido
        
        # Escalar a valores realistas (kWh)
        demanda_kwh = demanda * 100  # Escalar a 0-100 kWh
        
        for hora in range(24):
            datos.append({
                'dia': dia + 1,
                'dia_semana': dia_semana,
                'hora': hora,
                'demanda': round(demanda_kwh[hora], 2)
            })
    
    return pd.DataFrame(datos)


def crear_grafico_demanda_general(df, filepath):
    """Crea gráfico general de demanda comercial promedio por hora."""
    plt.figure(figsize=(12, 6))
    
    demanda_promedio = df.groupby('hora')['demanda'].mean()
    
    plt.plot(demanda_promedio.index, demanda_promedio.values, 
             'b-', linewidth=2, marker='o', markersize=6)
    plt.fill_between(demanda_promedio.index, demanda_promedio.values, 
                     alpha=0.3)
    
    plt.xlabel('Hora del día', fontsize=12)
    plt.ylabel('Demanda promedio (kWh)', fontsize=12)
    plt.title('Demanda Comercial Promedio por Hora del Día', fontsize=14)
    plt.xticks(range(0, 24, 2))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()


def crear_grafico_perfiles(df, filepath):
    """Crea gráfico con perfiles de demanda por tipo de día."""
    plt.figure(figsize=(12, 6))
    
    # Agrupar por tipo de día
    dias_laborales = df[df['dia_semana'] < 5].groupby('hora')['demanda'].mean()
    sabados = df[df['dia_semana'] == 5].groupby('hora')['demanda'].mean()
    domingos = df[df['dia_semana'] == 6].groupby('hora')['demanda'].mean()
    
    plt.plot(dias_laborales.index, dias_laborales.values, 'b-', 
             linewidth=2, label='Días laborales', marker='o', markersize=4)
    plt.plot(sabados.index, sabados.values, 'g-', 
             linewidth=2, label='Sábados', marker='s', markersize=4)
    plt.plot(domingos.index, domingos.values, 'r-', 
             linewidth=2, label='Domingos', marker='^', markersize=4)
    
    plt.xlabel('Hora del día', fontsize=12)
    plt.ylabel('Demanda promedio (kWh)', fontsize=12)
    plt.title('Perfiles de Demanda Comercial por Tipo de Día', fontsize=14)
    plt.xticks(range(0, 24, 2))
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()


def crear_grafico_patrones_ejemplo(df, filepath):
    """Crea gráfico mostrando ejemplos de patrones detectados con clustering."""
    plt.figure(figsize=(12, 6))
    
    # Preparar datos para clustering (cada día como una fila de 24 valores)
    dias_pivot = df.pivot(index='dia', columns='hora', values='demanda')
    
    # Aplicar K-Means para detectar patrones
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(dias_pivot)
    
    # Obtener centroides (patrones promedio)
    centroides = kmeans.cluster_centers_
    
    colores = ['#2ecc71', '#3498db', '#e74c3c']
    etiquetas = ['Patrón A (Laboral)', 'Patrón B (Fin de semana)', 'Patrón C (Festivo)']
    
    for i, (centroide, color, etiqueta) in enumerate(zip(centroides, colores, etiquetas)):
        plt.plot(range(24), centroide, color=color, linewidth=2.5, 
                 label=etiqueta, marker='o', markersize=5)
    
    plt.xlabel('Hora del día', fontsize=12)
    plt.ylabel('Demanda (kWh)', fontsize=12)
    plt.title('Patrones de Demanda Comercial Identificados (K-Means)', fontsize=14)
    plt.xticks(range(0, 24, 2))
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150)
    plt.close()


def main():
    """Función principal que ejecuta todo el análisis."""
    # Generar datos
    print("Generando datos de demanda comercial...")
    df = generar_datos_demanda()
    
    # Guardar CSV
    csv_path = "files/data/demanda-comercial-dias.csv"
    df.to_csv(csv_path, index=False)
    print(f"Datos guardados en: {csv_path}")
    
    # Crear visualizaciones
    print("Creando gráfico de demanda general...")
    crear_grafico_demanda_general(df, "files/plots/demanda-comercial.png")
    
    print("Creando gráfico de perfiles...")
    crear_grafico_perfiles(df, "files/plots/demanda-comercial-perfiles.png")
    
    print("Creando gráfico de patrones ejemplo...")
    crear_grafico_patrones_ejemplo(df, "files/plots/demanda-comercial-patrones-ejemplo.png")
    
    print("¡Análisis completado exitosamente!")


if __name__ == "__main__":
    main()

