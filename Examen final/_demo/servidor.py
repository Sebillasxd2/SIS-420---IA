import base64
import io
import json
import os
import pickle
import sys
import threading
import webbrowser
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image
import gymnasium as gym

CARPETA = os.path.dirname(os.path.abspath(__file__))
EXAMEN = os.path.dirname(CARPETA)
PUERTO = int(os.environ.get('PUERTO', '8420'))

ACCIONES = ['sur', 'norte', 'este', 'oeste', 'recoger', 'dejar']
SIMBOLOS = ['abajo', 'arriba', 'derecha', 'izquierda', 'REC', 'DEJ']
FLECHAS = ['v', '^', '>', '<', 'P', 'D']
LUGARES = ['R rojo', 'G verde', 'Y amarillo', 'B azul', 'dentro del taxi']

with open(os.path.join(EXAMEN, 'agente_taxi.pickle'), 'rb') as f:
    Q = pickle.load(f)

ENV = gym.make('Taxi-v4', render_mode='rgb_array')
LOCS = [tuple(int(v) for v in p) for p in ENV.unwrapped.locs]
CANDADO = threading.Lock()

RUTA_NPZ = os.path.join(CARPETA, 'datos_demo.npz')
D = np.load(RUTA_NPZ, allow_pickle=False) if os.path.exists(RUTA_NPZ) else None
if D is None:
    print('falta datos_demo.npz, corre primero: python preparar.py')
NOMBRES = [str(v) for v in D['nombres']] if D is not None else []


def png(arreglo):
    imagen = Image.fromarray(arreglo)
    buf = io.BytesIO()
    imagen.save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def png_28(vector, escala=5):
    v = np.clip(np.asarray(vector, dtype=np.float32).reshape(28, 28), 0, 1)
    gris = (255 - v * 255).astype(np.uint8)
    imagen = Image.fromarray(gris, mode='L').resize((28 * escala, 28 * escala), Image.NEAREST)
    buf = io.BytesIO()
    imagen.save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def politica(pasajero, destino):
    rejilla = []
    for fila in range(5):
        linea = []
        for col in range(5):
            s = int(ENV.unwrapped.encode(fila, col, pasajero, destino))
            a = int(np.argmax(Q[s]))
            letra = ''
            for nombre, (lf, lc) in zip('RGYB', LOCS):
                if (lf, lc) == (fila, col):
                    letra = nombre
            linea.append({'flecha': FLECHAS[a], 'accion': ACCIONES[a], 'valor': round(float(np.max(Q[s])), 2), 'letra': letra})
        rejilla.append(linea)
    return rejilla


def paso_info(obs, accion, recompensa, total, n, foto, fuente):
    fila, col, pasajero, destino = (int(v) for v in ENV.unwrapped.decode(obs))
    q = [round(float(v), 2) for v in Q[obs]]
    return {
        'n': n,
        'estado': int(obs),
        'fila': fila,
        'col': col,
        'pasajero': LUGARES[pasajero],
        'destino': LUGARES[destino],
        'q': q,
        'mejor': int(np.argmax(Q[obs])),
        'accion': accion,
        'recompensa': recompensa,
        'total': total,
        'foto': foto,
        'politica': politica(pasajero, destino),
        'fuente': fuente,
    }


def episodio_taxi(semilla, modo):
  with CANDADO:
    obs, info = ENV.reset(seed=int(semilla))
    if modo == 'azar':
        ENV.action_space.seed(int(semilla))
    pasos = [paso_info(obs, None, None, 0, 0, png(ENV.render()), 'inicio')]
    total = 0
    done = False
    n = 0
    llego = False
    while not done and n < 200:
        if modo == 'azar':
            a = int(ENV.action_space.sample())
            fuente = 'dado'
        else:
            a = int(np.argmax(Q[obs]))
            fuente = 'tabla'
        siguiente, recompensa, terminado, cortado, info = ENV.step(a)
        total += int(recompensa)
        n += 1
        obs = siguiente
        done = terminado or cortado
        llego = bool(terminado)
        pasos.append(paso_info(obs, ACCIONES[a], int(recompensa), total, n, png(ENV.render()), fuente))
    return {'modo': modo, 'semilla': int(semilla), 'pasos': pasos, 'n': n, 'total': total, 'llego': llego, 'acciones': ACCIONES}


def prenda(indice):
    x = D['X_demo'][indice]
    real = int(D['y_demo'][indice])
    centros = D['centros10']
    distancias = np.sqrt(((centros - x) ** 2).sum(axis=1))
    grupo = int(np.argmin(distancias))
    pool = D['pool'][grupo]
    d = np.sqrt(((pool - x) ** 2).sum(axis=1))
    cerca = np.argsort(d)[:7]
    centros50 = D['centros50']
    cercano = int(np.argmin(((centros50 - x) ** 2).sum(axis=1)))
    nombres_cerca = [NOMBRES[int(v)] for v in D['pool_y'][grupo][cerca]]
    iguales = sum(1 for n in nombres_cerca if n == NOMBRES[real])
    return {
        'indice': int(indice),
        'imagen': png_28(x, 7),
        'real': NOMBRES[real],
        'grupo': grupo,
        'centroide': png_28(centros[grupo], 4),
        'dominante': NOMBRES[int(D['dominante'][grupo])],
        'pureza': round(float(D['pureza'][grupo]), 2),
        'distancia': round(float(distancias[grupo]), 2),
        'parecidas': [png_28(pool[v], 3) for v in cerca],
        'parecidas_nombres': nombres_cerca,
        'iguales': iguales,
        'cae_bien': NOMBRES[real] == NOMBRES[int(D['dominante'][grupo])],
        'rep': png_28(centros50[cercano], 4),
        'rep_nombre': NOMBRES[int(D['y_rep50'][cercano])],
        'rep_n': cercano,
        'nombres': NOMBRES,
    }


def grupos():
    salida = []
    for g in range(10):
        salida.append({
            'grupo': g,
            'centroide': png_28(D['centros10'][g], 4),
            'dominante': NOMBRES[int(D['dominante'][g])],
            'pureza': round(float(D['pureza'][g]), 2),
            'cuenta': int(D['cuenta'][g]),
            'tipicas': [png_28(m, 3) for m in D['tipicas'][g]],
            'raras': [png_28(m, 3) for m in D['raras'][g]],
        })
    p50 = D['pureza50']
    return {
        'grupos': salida,
        'nombres': NOMBRES,
        'pureza10': round(float(D['pureza'].mean()), 4),
        'pureza50': round(float(p50.mean()), 4),
        'altos50': int((p50 > 0.8).sum()),
        'inercia': round(float(D['inercia_imagen']), 2),
    }


class Mano(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def responder(self, cuerpo, tipo):
        if isinstance(cuerpo, str):
            cuerpo = cuerpo.encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', tipo)
        self.send_header('Content-Length', str(len(cuerpo)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_GET(self):
        p = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(p.query)
        try:
            if p.path in ('/', '/index.html'):
                with open(os.path.join(CARPETA, 'pagina.html'), 'rb') as f:
                    return self.responder(f.read(), 'text/html; charset=utf-8')
            if p.path == '/api/taxi':
                semilla = int(q.get('semilla', ['8'])[0])
                modo = q.get('modo', ['entrenado'])[0]
                return self.responder(json.dumps(episodio_taxi(semilla, modo)), 'application/json; charset=utf-8')
            if p.path == '/api/prenda':
                if D is None:
                    return self.responder(json.dumps({'error': 'falta datos_demo.npz'}), 'application/json; charset=utf-8')
                n = len(D['X_demo'])
                i = int(q.get('i', [str(np.random.randint(n))])[0]) % n
                return self.responder(json.dumps(prenda(i)), 'application/json; charset=utf-8')
            if p.path == '/api/grupos':
                if D is None:
                    return self.responder(json.dumps({'error': 'falta datos_demo.npz'}), 'application/json; charset=utf-8')
                return self.responder(json.dumps(grupos()), 'application/json; charset=utf-8')
            self.send_response(404)
            self.send_header('Content-Length', '0')
            self.end_headers()
        except Exception as e:
            cuerpo = json.dumps({'error': type(e).__name__ + ': ' + str(e)}).encode('utf-8')
            self.send_response(500)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)


if __name__ == '__main__':
    servidor = ThreadingHTTPServer(('127.0.0.1', PUERTO), Mano)
    url = 'http://127.0.0.1:' + str(PUERTO)
    print('listo en ' + url)
    print('para cerrar: Ctrl+C en esta ventana')
    sys.stdout.flush()
    if os.environ.get('ABRIR', '1') == '1':
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    servidor.serve_forever()
