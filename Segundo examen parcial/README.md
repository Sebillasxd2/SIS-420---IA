# Segundo Examen Parcial - SIS 420 Inteligencia Artificial I

Estudiante: Arduz Espada Juan Sebastian

## Ejercicio 1: clasificacion de imagenes del rio Quirpinchaca

Cuadernillo: [ejercicio1_clasificacion_imagenes.ipynb](ejercicio1_clasificacion_imagenes.ipynb) ([abrir en Colab](https://colab.research.google.com/github/Sebillasxd2/SIS-420---IA/blob/main/Segundo%20examen%20parcial/ejercicio1_clasificacion_imagenes.ipynb))

- Fotos de las dos carpetas de Drive: dataset 1 (369 fotos) y dataset 2 (920 archivos, casi todos copias). Sin repetidas quedan 603 fotos.
- Cada foto se lleva a lado corto de 512 pixeles y se corta en mosaicos de 128x128 (12332 mosaicos).
- Etiquetado no supervisado: KMeans con 50 grupos sobre las caracteristicas de inception_v3 preentrenada, imagen representativa de cada grupo y propagacion de etiquetas.
- 6 clases: agua, basura, construccion, ramas_secas, tierra y vegetacion.
- Clasificador: red convolucional en PyTorch con division por foto en entrenamiento, validacion y prueba, revision de 200 mosaicos de prueba uno por uno y aprendizaje activo.
- Resultado en prueba: la red convolucional saca 78.7% de exactitud (la regresion logistica 45.8%). Contra 193 mosaicos de prueba revisados uno por uno, la red acierta 67.4%.

Para correrlo en Colab hay que agregar las dos carpetas a Mi unidad con "Agregar acceso directo" (quedan como `dataset quirpinchaca 02` y `dataset quirpinchaca 03`). Si estan en otro lugar, cambiar las rutas en `CARPETAS`. Conviene usar GPU.

## Ejercicio 2: Sapos y ranas con aprendizaje por refuerzo

Cuadernillo: [ejercicio2_sapos_y_ranas.ipynb](ejercicio2_sapos_y_ranas.ipynb) ([abrir en Colab](https://colab.research.google.com/github/Sebillasxd2/SIS-420---IA/blob/main/Segundo%20examen%20parcial/ejercicio2_sapos_y_ranas.ipynb))

- Juego registrado: Sapos y ranas (Toads and Frogs), https://en.wikipedia.org/wiki/Toads_and_Frogs
- Tablero de 9 casillas: `SSS___RRR`. Pierde el que no puede mover.
- Entorno y agentes con la estructura del cuadernillo de Q-learning y SARSA de la materia: tabla Q en un diccionario, politica epsilon-greedy y un rival que juega al azar.
- Contra el rival al azar: los sapos ganan 74.8% jugando al azar y 98.6% con Q-learning. Las ranas ganan 27.9% al azar y 100% con Q-learning.
- Al final se puede jugar contra el agente con `jugar_contra_agente()`.

## Archivos

- `ejercicio1_clasificacion_imagenes.ipynb` y `ejercicio2_sapos_y_ranas.ipynb`: cuadernillos de Google Colab, con el codigo sin comentarios.
- `mosaicos_etiquetados.csv`: la etiqueta que le puso KMeans a cada mosaico.
- `EXPLICACION.txt`: como hice el trabajo, las decisiones que tome y los resultados.
