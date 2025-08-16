# -*- coding: utf-8 -*-
"""
Created on Sat Mar 29 14:53:56 2025

@author: omrol
"""

import numpy as np 
import time
import matplotlib.pyplot as plt

poblacion = 100
i_max = 500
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

def DEB(z_hijo, z_padre, ap_hijo, ap_padre, hijo, poblacion_padres, i):
    if ap_padre == 0 and ap_hijo == 0:  
        if z_hijo < z_padre:
            poblacion_padres[i] = hijo
            z_padre = z_hijo
    elif ap_padre == 0 and ap_hijo != 0:
        pass
    elif ap_padre != 0 and ap_hijo == 0: 
        poblacion_padres[i] = hijo
        z_padre = z_hijo
    elif ap_hijo < ap_padre:
        poblacion_padres[i] = hijo
        z_padre = z_hijo
    else:
        pass
    return poblacion_padres, z_padre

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

def lobos(evaluar_h, z_padres, ap_padres, poblacion_padres, poblacion, iteraciones_maximas, limites):
    start_time = time.time()
    valores_z = []
    mejor_z_total = float('0')
    peor_z_total = -float('0')
    
    for iteracion in range(iteraciones_maximas):
        a = 2.0 - iteracion * (2.0 / iteraciones_maximas)
        
        poblacion_ordenada, z_ordenado, ap_ordenado = SR(poblacion_padres, z_padres, ap_padres)
        alpha = poblacion_ordenada[0]
        beta = poblacion_ordenada[1]
        delta = poblacion_ordenada[2]
        
        for i in range(poblacion):
            A1 = 2 * a * np.random.rand(len(alpha)) - a
            C1 = 2 * np.random.rand(len(alpha))
            D_alpha = C1 * alpha - poblacion_padres[i]
            X1 = alpha - A1 * D_alpha
            
            A2 = 2 * a * np.random.rand(len(beta)) - a
            C2 = 2 * np.random.rand(len(beta))
            D_beta = C2 * beta - poblacion_padres[i]
            X2 = beta - A2 * D_beta
            
            A3 = 2 * a * np.random.rand(len(delta)) - a
            C3 = 2 * np.random.rand(len(delta))
            D_delta = C3 * delta - poblacion_padres[i]
            X3 = delta - A3 * D_delta
            
            hijo = (X1 + X2 + X3) / 3
            hijo = ajustar_limites(hijo, limites)
            z_hijo, ap_hijo = evaluar_h(hijo)
            
            poblacion_padres, z_padres[i] = DEB(z_hijo, z_padres[i], ap_hijo, ap_padres[i], hijo, poblacion_padres, i)
            ap_padres[i] = ap_hijo
        
        valores_z.extend(z_padres)
        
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
    print(f"Maximo de Z: {peor_z_total}")
    print(f"Minimo de Z: {mejor_z_total}")
    print(f"Varianza de Z: {varianza_z}")
    print(f"Desviación de Z: {desviacion_z}")
    print(f"Número de iteraciones: {iteraciones_maximas}")
    print(f"Tiempo de ejecución: {tiempo_ejecucion:.4f} segundos")
    
    return mejor_solucion, mejor_valor

mejor_solucion, mejor_valor = lobos(evaluar_h, z_padres, ap_padres, poblacion_padres, poblacion, i_max,limites)
print("\nMejor solución encontrada (X's):", mejor_solucion)
print("Mejor valor de Z encontrado:", mejor_valor)

def graficar_pareto(poblacion_padres, evaluar_h):
    resultados = [evaluar_h(individuo) for individuo in poblacion_padres]
    factibles = [(z, ap) for z, ap in resultados if ap == 0]
    z_values = [z for z, ap in factibles]
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(z_values)), sorted(z_values), color='blue', label='Soluciones factibles')
    plt.xlabel('Soluciones')
    plt.ylabel('Z')
    plt.title('Curva de Pareto')
    plt.legend()
    plt.grid(True)
    plt.show()

graficar_pareto(poblacion_padres, evaluar_h)