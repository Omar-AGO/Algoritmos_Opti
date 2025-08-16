# -*- coding: utf-8 -*-
"""
Created on Wed Mar 12 15:47:46 2025

@author: omrol
"""
import numpy as np 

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


def evolucion_diferencial(evaluar_h,z_padres, ap_padres, poblacion_padres, poblacion, iteraciones_maximas, cr, m, limites):

    for iteracion in range(iteraciones_maximas):
        for i in range(poblacion):
            muestras = [v for v in range(poblacion) if v != i]
            o, p, q = poblacion_padres[np.random.choice(muestras, 3, replace=False)]
            mutante = o + m * (p - q)
            
            hijo = np.copy(poblacion_padres[i])
            for j in range(len(hijo)):
                if np.random.rand() < cr:
                    hijo[j] = mutante[j]
                    hijo = ajustar_limites(hijo, limites)
            
            z_hijos, ap_hijos = evaluar_h(hijo)
            poblacion_padres, z_padres[i] = DEB(z_hijos, z_padres[i], ap_hijos, ap_padres[i], hijo, poblacion_padres, i)
            m = np.random.uniform(0.3, 1, size=None)
            
            if ap_hijos < ap_padres[i]:
                poblacion_padres[i] = hijo
                ap_padres[i] = ap_hijos
            m = np.random.uniform(0.3, 1, size=None)
    
    mejor_solucion = np.argmin(z_padres)
    
    return poblacion_padres[mejor_solucion], z_padres[mejor_solucion]

mejor_solucion, mejor_valor = evolucion_diferencial(evaluar_h, z_padres, ap_padres, poblacion_padres, poblacion, i_max, cr, m, limites)
print("\nX's:", mejor_solucion)
print("Z:", mejor_valor)