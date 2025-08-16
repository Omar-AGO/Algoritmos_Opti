# -*- coding: utf-8 -*-
"""
Created on Fri Mar 21 14:58:31 2025

@author: omrol
"""

import numpy as np 
import time

poblacion = 30
i_max = 400
cr = .9
m = np.random.uniform(0.3, 1, size=None)
limites = [(0, 1),
           (0, 1),
           (0, 1),
           (0, 1),
           (0, 1),
           (0, 1),
           (0, 1),
           (0, 1),
           (0, 1),
           (0, 100),
           (0, 100),
           (0, 100),
           (0, 1)]

def Funcion_objetivo(x):
    suma_x1_a_x4 = np.sum(x[:4])
    suma_cuadrados_x1_a_x4 = np.sum(np.square(x[:4]))
    suma_x5_a_x13 = np.sum(x[4:13])
    fo = 5 * suma_x1_a_x4 - 5 * suma_cuadrados_x1_a_x4 - suma_x5_a_x13
    return fo

def g1(x):
    return 2*x[0] + 2*x[1] + x[9] + x[10] - 10  #<= 0

def g2(x):
    return 2*x[0] + 2*x[2] + x[9] + x[11] - 10

def g3(x):
    return 2*x[1] + 2*x[2] + x[10] + x[11] - 10

def g4(x):
    return -8*x[0] + x[9]

def g5(x):
    return -8*x[1] + x[10]

def g6(x):
    return -8*x[2] + x[11]

def g7(x):
    return -2*x[3] - x[4] + x[9]

def g8(x):
    return -2*x[5] - x[6] + x[10]

def g9(x):
    return -2*x[7] - x[8] + x[11]

def evaluar(x):
    z = Funcion_objetivo(x) 
    g1e = g1(x)
    g2e = g2(x)
    g3e = g3(x)
    g4e = g4(x)
    g5e = g5(x)
    g6e = g6(x)
    g7e = g7(x)
    g8e = g8(x)
    g9e = g9(x)
    ap = max(0, g1e) + max(0, g2e) + max(0, g3e) + max(0, g4e) + max(0, g5e) + max(0, g6e) + max(0, g7e) + max(0, g8e) + max(0, g9e)
    
    if ap == 0:
        z = Funcion_objetivo(x) 
    else:
        z = 1000
    return z, ap

def evaluar_h(x):
    z = Funcion_objetivo(x) 
    g1e = g1(x)
    g2e = g2(x)
    g3e = g3(x)
    g4e = g4(x)
    g5e = g5(x)
    g6e = g6(x)
    g7e = g7(x)
    g8e = g8(x)
    g9e = g9(x)
    ap = max(0, g1e) + max(0, g2e) + max(0, g3e) + max(0, g4e) + max(0, g5e) + max(0, g6e) + max(0, g7e) + max(0, g8e) + max(0, g9e)
    return z, ap

x1_a_x9 = np.random.uniform(0, 1, size=(poblacion, 9))
x10_a_x12 = np.random.uniform(0, 100, size=(poblacion, 3))
x13 = np.random.uniform(0, 1, size=(poblacion, 1))
poblacion_padres = np.hstack((x1_a_x9, x10_a_x12, x13))
resultados = [evaluar(individuo) for individuo in poblacion_padres] 

z_padres = [resultado[0] for resultado in resultados]
ap_padres = [resultado[1] for resultado in resultados] 
print("\aZp:", z_padres)
print("\napp:", ap_padres)

def SR(poblacion, z_poblacion, ap_poblacion):
    pob_comb = []
    for i in range(len(poblacion)):
        pob_comb.append((poblacion[i], z_poblacion[i], ap_poblacion[i]))
    n = len(pob_comb)
    for i in range(n):
        for j in range(0, n - i - 1):
            z_actual = pob_comb[j][1]
            z_siguiente = pob_comb[j + 1][1]
            ap_actual = pob_comb[j][2]
            ap_siguiente = pob_comb[j + 1][2]
            
            if ap_actual == 0 and ap_siguiente == 0:
                if z_actual > z_siguiente:
                    pob_comb[j], pob_comb[j + 1] = pob_comb[j + 1], pob_comb[j]
            else:
                if ap_actual > ap_siguiente:
                    pob_comb[j], pob_comb[j + 1] = pob_comb[j + 1], pob_comb[j]
    
    pobf = []
    zf = []
    apf = []
    
    for pob_final, z, ap in pob_comb:
        pobf.append(pob_final)
        zf.append(z)
        apf.append(ap)
    
    return pobf, zf, apf

def ajustar_limites(hijo, limites):
    for j in range(len(hijo)):
        lim_inf, lim_sup = limites[j]
        while hijo[j] < lim_inf or hijo[j] > lim_sup:
            if hijo[j] < lim_inf:
                excedente = lim_inf - hijo[j]
                hijo[j] = lim_inf + excedente
            elif hijo[j] > lim_sup:
                excedente = hijo[j] - lim_sup
                hijo[j] = lim_sup - excedente
            
    return hijo

def evolucion_diferencial(evaluar_h, z_padres, ap_padres, poblacion_padres, poblacion, iteraciones_maximas, cr, m, limites):
    start_time = time.time()
    valores_z = []
    valores_ap = []
    mejor_z_total = float('0')
    peor_z_total = -float('0')
    m_values = []
    
    for iteracion in range(iteraciones_maximas):
        for i in range(poblacion):
            muestras = [v for v in range(poblacion) if v != i]
            variables = np.random.choice(muestras, 3, replace=False)
            o = poblacion_padres[variables[0]]
            p = poblacion_padres[variables[1]]
            q = poblacion_padres[variables[2]]
            mutante = o + m * (p - q)
            
            hijo = np.copy(poblacion_padres[i])
            for j in range(len(hijo)):
                if np.random.rand() < cr:
                    hijo[j] = mutante[j]
            hijo = ajustar_limites(hijo, limites)
            
            z_hijo, ap_hijo = evaluar_h(hijo)
            if ap_hijo < ap_padres[i] or (ap_hijo == ap_padres[i] and z_hijo < z_padres[i]):
                poblacion_padres[i] = hijo
                z_padres[i] = z_hijo
                ap_padres[i] = ap_hijo
                
        poblacion_padres, z_padres, ap_padres = SR(poblacion_padres, z_padres, ap_padres)
        m = np.random.uniform(0.3, 1, size=None)
        m_values.append(m)
        
        valores_z.extend(z_padres)
        valores_ap.extend(ap_padres)
        
        mejor_z_actual = min(z_padres)
        peor_z_actual = max(z_padres)
        
        if mejor_z_actual < mejor_z_total:
            mejor_z_total = mejor_z_actual
        if peor_z_actual > peor_z_total:
            peor_z_total = peor_z_actual
    
    tiempo_ejecucion = time.time() - start_time
    varianza_z = np.var(valores_z)
    desviacion_z = np.std(valores_z)
    
    mejor_indice = np.argmin(z_padres)
    mejor_solucion = poblacion_padres[mejor_indice]
    mejor_valor = z_padres[mejor_indice]
    
    print("/////////////////////////////////")
    print(f"Valor máximo de Z encontrado: {peor_z_total}")
    print(f"Valor mínimo de Z encontrado: {mejor_z_total}")
    print(f"Varianza de Z: {varianza_z}")
    print(f"Desviación de Z: {desviacion_z}")
    print(f"Número de iteraciones: {iteraciones_maximas}")
    print(f"Tiempo de ejecución: {tiempo_ejecucion:.4f} segundos")
    
    return mejor_solucion, mejor_valor

mejor_solucion, mejor_valor = evolucion_diferencial(evaluar_h, z_padres, ap_padres, poblacion_padres, poblacion, i_max, cr, m, limites)
print("\nX's:", mejor_solucion)
print("Z:", mejor_valor)