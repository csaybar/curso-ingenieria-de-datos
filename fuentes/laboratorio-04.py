"""Genera el notebook del laboratorio de la clase 4.

Uso, desde la raíz del repo:
    python fuentes/laboratorio-04.py
"""
import json, sys, os
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAIZ, 'clase-04', 'laboratorio-rumi-stateless.ipynb')
cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip('\n')})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip('\n')})

md('''
# Laboratorio 4 · Rumi es stateless

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/main/clase-04/laboratorio-rumi-stateless.ipynb)

Curso taller *Ingeniería de datos para la investigación: procesamiento de imágenes satelitales con deep learning* · Clase 4 · Cesar Aybar

En clase vimos que leer de la nube cuesta idas y vueltas: cada petición paga ~150 ms aunque pida pocos bytes. Aquí leemos la misma imagen desde un servidor «en Oregón» de dos formas:

- **GDAL con un GeoTIFF (COG)**: primero *abre* el archivo. Pregunta cuánto mide, baja su cabecera y guarda todo eso en un objeto. Recién después lee. Ese objeto es el **estado**: cada archivo nuevo, y cada worker, tiene que volver a abrir.
- **Rumi**: es **stateless** (sin estado). No hay abrir ni cerrar. `rumi.read(url, cabecera, ventana)` recibe en sus argumentos todo lo que necesita y va directo a los bytes. Cualquier worker puede leer cualquier ventana, en cualquier orden.

Corre las celdas en orden con Shift + Enter. En Colab basta la primera celda para instalar todo; no hace falta cuenta en ninguna nube.
''')
code('''
!pip install -q rumi-eo geozl rasterio
''')
code('''
import os, time, threading, socketserver, http.server
import numpy as np, rasterio, geozl, rumi
from rasterio.transform import from_origin

os.environ['GDAL_DISABLE_READDIR_ON_OPEN'] = 'EMPTY_DIR'   # que GDAL no liste la carpeta del servidor
CARPETA = os.path.abspath('laboratorio_clase4')
os.makedirs(CARPETA, exist_ok=True)
os.chdir(CARPETA)
print('rumi', rumi.__version__, '| geozl', geozl.__version__, '| GDAL', rasterio.__gdal_version__)
''')

md('''
## 1. Un servidor en «Oregón»

Es un servidor HTTP normal, como el de S3, que entiende la cabecera `Range` para mandar solo un pedazo del archivo. Además:

- espera **75 ms** al recibir cada petición y otros **75 ms** antes de responder: una ida y vuelta de **150 ms**, como de Chachapoyas a Oregón;
- anota cada petición en `PETICIONES`, para ver exactamente qué pide cada cliente.

Corre en este mismo computador, en `http://127.0.0.1:8899`.
''')
code('''
LATENCIA = 0.150          # segundos por ida y vuelta
PETICIONES = []           # aquí se anota todo lo que llega

class Oregon(http.server.SimpleHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'                 # deja la conexión abierta para reusarla
    def log_message(self, *a): pass
    def send_head(self):
        time.sleep(LATENCIA / 2)                  # la petición viaja hasta el servidor
        ruta = self.translate_path(self.path)
        if not os.path.isfile(ruta):
            self.send_error(404); return None
        total = os.path.getsize(ruta)
        rango = self.headers.get('Range')
        PETICIONES.append((self.command, os.path.basename(ruta), rango))
        f = open(ruta, 'rb')
        if rango:                                 # «bytes=desde-hasta»
            desde, hasta = rango.split('=')[1].split('-')
            desde, hasta = int(desde), min(int(hasta) if hasta else total - 1, total - 1)
            self.send_response(206)
            self.send_header('Content-Range', f'bytes {desde}-{hasta}/{total}')
            f.seek(desde)
            self.cuanto = hasta - desde + 1
        else:
            self.send_response(200)
            self.cuanto = total
        self.send_header('Content-Length', str(self.cuanto))
        self.send_header('Accept-Ranges', 'bytes')
        self.end_headers()
        time.sleep(LATENCIA / 2)                  # la respuesta viaja de vuelta
        return f
    def copyfile(self, origen, destino):
        destino.write(origen.read(self.cuanto))

class Servidor(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

servidor = Servidor(('127.0.0.1', 8899), Oregon)
threading.Thread(target=servidor.serve_forever, daemon=True).start()
URL = 'http://127.0.0.1:8899'

def medir(nombre, leer):
    """Corre leer(), y muestra cuánto tardó y qué peticiones llegaron al servidor."""
    PETICIONES.clear()
    t = time.perf_counter()
    resultado = leer()
    t = time.perf_counter() - t
    n = len(PETICIONES)
    print(f'{nombre}: {t * 1000:.0f} ms, {n}', 'petición' if n == 1 else 'peticiones')
    for metodo, archivo, rango in PETICIONES[:6]:
        print(f'   {metodo:4} {archivo:14} {rango or "(sin Range)"}')
    if n > 6:
        print(f'   ... y {n - 6} más')
    return resultado, t, n

print('servidor listo en', URL)
''')

md('''
## 2. Una escena sintética, en dos formatos

Una imagen de 4 bandas (como B2, B3, B4 y B8 de Sentinel-2) de 2048 × 2048 píxeles en `uint16`. Es ruido acumulado, para que tenga manchas suaves como una imagen real y se pueda comprimir.

Los dos formatos la guardan igual: **teselas de 512 × 512, una por banda**.

- **COG**: teselas de 512 × 512 con las bandas separadas (`interleave='band'`), comprimidas con DEFLATE.
- **Rumi**: un frame por tesela y por banda, comprimido con GeoZL. `rumi.write` devuelve la **cabecera**: unos bytes que dicen dónde está cada tesela. La guardamos aparte, en un catálogo.
''')
code('''
def escena(semilla, lado):
    r = np.random.default_rng(semilla)
    img = r.normal(0, 1, (4, lado, lado)).cumsum(1).cumsum(2) / 50 + 2000
    return img.clip(0, 65535).astype(np.uint16)

def guardar_cog(img, ruta):
    b, alto, ancho = img.shape
    with rasterio.open(ruta, 'w', driver='COG', width=ancho, height=alto, count=b, dtype='uint16',
                       crs='EPSG:32718', transform=from_origin(500000, 8000000, 10, 10),
                       blocksize=512, interleave='band', compress='deflate') as d:
        d.write(img)

def guardar_rumi(img, ruta):
    teselas = rumi.frames(img, 'b (row h) (col w) -> row col b (h w)', tile_size=512)
    for t in teselas:
        t.compressed = geozl.compress(t.data, graph=geozl.graph(t.data, 'planar>zigzag>zstd'))
    return rumi.write(ruta, teselas, bands=['B2', 'B3', 'B4', 'B8'], time=['2024-10-29'],
                      transform=from_origin(500000, 8000000, 10, 10), crs='EPSG:32718')

img = escena(0, 2048)
guardar_cog(img, 'escena.tif')
cabecera = guardar_rumi(img, 'escena.rumi')

print(f'imagen          {img.nbytes / 1e6:6.1f} MB sin comprimir')
print(f'escena.tif      {os.path.getsize("escena.tif") / 1e6:6.1f} MB')
print(f'escena.rumi     {os.path.getsize("escena.rumi") / 1e6:6.1f} MB')
print(f'cabecera Rumi   {len(cabecera)} bytes, guardada aparte')
''')

md('''
## 3. Una ventana desde «Oregón»

Leemos la misma ventana de 256 × 256 píxeles, las 4 bandas, desde el servidor.

- **GDAL** tiene que abrir el COG (`rasterio.open`) antes de leer.
- **Rumi** no abre nada: le pasamos la URL, la cabecera y la ventana. Por dentro usa **karu** para pedir los bytes.

Mira la lista de peticiones de cada uno.
''')
code('''
VENTANA = (1024, 1024, 256, 256)                      # fila, columna, alto, ancho
fila, col, h, w = VENTANA

def leer_gdal(url):
    # el ?n= evita que GDAL use lo que ya bajó en una corrida anterior
    with rasterio.open(f'/vsicurl/{url}?n={time.time_ns()}') as d:      # abrir: el estado
        return d.read(window=((fila, fila + h), (col, col + w)))

a, t_gdal, p_gdal = medir('GDAL + COG ', lambda: leer_gdal(f'{URL}/escena.tif'))
print()
b, t_rumi, p_rumi = medir('Rumi       ', lambda: rumi.read(f'{URL}/escena.rumi', cabecera, window=VENTANA))
print()
print('¿mismos píxeles?', np.array_equal(a, np.asarray(b)))
''')
md('''
GDAL gasta dos viajes solo en **abrir**:

1. `HEAD`: ¿cuánto mide el archivo?
2. `GET` de los primeros 16 KB: la cabecera del COG, para saber dónde está cada tesela.

y recién después pide las teselas de la ventana.

Rumi va **directo a las teselas**: no abre, no guarda nada entre una lectura y otra. Las 4 teselas (una por banda) están seguidas en el archivo, así que karu las pide juntas.
''')

md('''
## 4. Como un DataLoader: una ventana de 24 escenas

Al entrenar, cada batch toma ventanas de **muchas escenas distintas**, y muchas veces desde varios workers. Simulemos un batch: 24 escenas de 1024 × 1024, una ventana de 256 × 256 de cada una.

- **GDAL**: tiene que abrir cada COG (pagar su estado) y leer su ventana, una escena tras otra.
- **Rumi**: `rumi.read_many` recibe las 24 URLs con sus 24 cabeceras y karu pide todo **a la vez**. No hay nada que abrir.
''')
code('''
N = 24
cabeceras = []
for k in range(N):
    im = escena(100 + k, 1024)
    guardar_cog(im, f'e{k:02}.tif')
    cabeceras.append(guardar_rumi(im, f'e{k:02}.rumi'))

azar = np.random.default_rng(1)
ventanas = [(int(azar.integers(0, 768)), int(azar.integers(0, 768)), 256, 256) for _ in range(N)]
print('catálogo de cabeceras:', sum(len(c) for c in cabeceras), 'bytes para', N, 'escenas')
''')
code('''
def lote_gdal():
    salida = []
    for k, (f, c, h, w) in enumerate(ventanas):
        with rasterio.open(f'/vsicurl/{URL}/e{k:02}.tif?n={time.time_ns()}') as d:
            salida.append(d.read(window=((f, f + h), (c, c + w))))
    return np.stack(salida)

def lote_rumi():
    return rumi.read_many([f'{URL}/e{k:02}.rumi' for k in range(N)], cabeceras, windows=ventanas)

a, t_g, p_g = medir('GDAL, escena por escena', lote_gdal)
print()
b, t_r, p_r = medir('Rumi read_many', lote_rumi)
print()
print('forma del lote:', np.asarray(b).shape, '| ¿mismos píxeles?', np.array_equal(a, np.asarray(b)))
print(f'GDAL {t_g:.1f} s con {p_g} peticiones · Rumi {t_r:.2f} s con {p_r} peticiones · {t_g / t_r:.0f} veces más rápido')
''')
md('''
Las dos ideas de la clase juntas:

- **Sin estado, menos idas y vueltas**: Rumi no abre los archivos, así que cada escena cuesta solo las peticiones de sus teselas.
- **Todas a la vez**: como cada lectura es independiente, karu manda las 24 juntas y el lote espera una ida y vuelta, no 24.

GDAL también puede ir más rápido abriendo las escenas en paralelo con varios hilos o workers, pero cada archivo y cada worker sigue pagando su apertura.
''')

md('''
## Para pensar

1. Cambia `LATENCIA` a `0.030` (la nube en tu misma región) y vuelve a correr las secciones 3 y 4. ¿La diferencia crece o se achica?
2. En la sección 4, ¿cuántas peticiones haría GDAL con 1 000 escenas? ¿Cuántos segundos solo abriendo archivos?
3. En un DataLoader con 8 workers, cada worker es un proceso aparte. ¿Qué tiene que hacer cada worker antes de leer con GDAL? ¿Y con Rumi?

Para apagar el servidor y borrar los archivos:
''')
code('''
import shutil
servidor.shutdown()
os.chdir('..')
shutil.rmtree(CARPETA)
print('borrado:', CARPETA)
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"celda-{i:02d}"
json.dump(nb, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(out, len(cells), 'celdas')
