"""Genera el notebook del laboratorio de la clase 4.

Uso, desde la raíz del repo:
    python fuentes/laboratorio-04.py
"""
import json, sys, os
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RAIZ, 'clase-04', 'laboratorio-rumi-cabecera.ipynb')
cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip('\n')})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip('\n')})

md('''
# Laboratorio 4 · El truco de la cabecera de Rumi

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/main/clase-04/laboratorio-rumi-cabecera.ipynb)

Curso taller *Ingeniería de datos para la investigación: procesamiento de imágenes satelitales con deep learning* · Clase 4 · Cesar Aybar

En clase vimos que leer de la nube cuesta idas y vueltas: cada petición paga ~150 ms aunque pida pocos bytes. Aquí comparamos dos formatos leyendo la misma imagen desde un servidor «en Oregón»:

1. Un servidor de mentira, en este mismo computador, que tarda 150 ms en cada petición y anota todo lo que le piden.
2. Una escena sintética guardada como **Cloud Optimized GeoTIFF** y como **Rumi**.
3. Abrir a mano la cabecera de Rumi: 62 bytes que dicen dónde está cada pedazo del archivo.
4. Leer una ventana desde el servidor con GDAL y con Rumi, y contar las peticiones.
5. Leer una ventana de 24 escenas distintas, como haría un DataLoader.

Corre las celdas en orden con Shift + Enter. En Colab basta la primera celda para instalar todo; no hace falta cuenta en ninguna nube.
''')
code('''
!pip install -q rumi-eo geozl rasterio
''')
code('''
import os, time, struct, threading, socketserver, http.server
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

Es un servidor HTTP normal, como el de S3, que entiende la cabecera `Range` para mandar solo un pedazo del archivo. Tiene dos trucos:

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
    if len(PETICIONES) > 6:
        print(f'   ... y {len(PETICIONES) - 6} más')
    return resultado, t, len(PETICIONES)

print('servidor listo en', URL)
''')

md('''
## 2. Una escena sintética, en dos formatos

Una imagen de 4 bandas (como B2, B3, B4 y B8 de Sentinel-2) de 2048 × 2048 píxeles en `uint16`. Es ruido acumulado, para que tenga manchas suaves como una imagen real y se pueda comprimir.

La guardamos dos veces, cortada en pedazos de 512 × 512:

- **COG**: teselas de 512 × 512, comprimidas con DEFLATE. Así vienen las escenas de Sentinel-2 en AWS.
- **Rumi**: cada *frame* guarda las 4 bandas de un cuadro de 512 × 512, comprimido con GeoZL. `rumi.write` devuelve la **cabecera**, que guardamos aparte.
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
                       blocksize=512, compress='deflate') as d:
        d.write(img)

def guardar_rumi(img, ruta):
    frames = rumi.frames(img, 'b (row h) (col w) -> row col (b h w)', tile_size=512)
    for f in frames:
        f.compressed = geozl.compress(f.data, graph=geozl.graph(f.data, 'planar>zigzag>zstd'))
    return rumi.write(ruta, frames, bands=['B2', 'B3', 'B4', 'B8'], time=['2024-10-29'],
                      transform=from_origin(500000, 8000000, 10, 10), crs='EPSG:32718')

img = escena(0, 2048)
guardar_cog(img, 'escena.tif')
cabecera = guardar_rumi(img, 'escena.rumi')

print(f'imagen          {img.nbytes / 1e6:6.1f} MB sin comprimir')
print(f'escena.tif      {os.path.getsize("escena.tif") / 1e6:6.1f} MB')
print(f'escena.rumi     {os.path.getsize("escena.rumi") / 1e6:6.1f} MB')
print(f'cabecera Rumi   {len(cabecera)} bytes')
''')

md('''
## 3. Abrir la cabecera a mano

La cabecera de Rumi son **62 bytes**. Es tan chica que se puede guardar en un catálogo, en una base de datos o en el mismo DataLoader, separada del archivo.

Veamos qué tiene. Los primeros 32 bytes son campos fijos (ancho, alto, tamaño del frame, número de bandas…). El resto son los **tamaños comprimidos de cada frame**, empaquetados en pocos bits.
''')
code('''
print(cabecera.hex(' ', 2))
print()
(magia, version, ancho, alto, tiempos, tile_w, tile_h, bandas,
 bits, formato, unidad, minimo, nbits) = struct.unpack_from('<IHIIIHHHBBBIB', cabecera, 0)
print('magia        ', cabecera[:4])
print('ancho x alto ', ancho, 'x', alto)
print('frame        ', tile_w, 'x', tile_h, 'píxeles,', bandas, 'bandas,', bits, 'bits')
print('frame más chico', minimo, 'bytes; los demás se guardan como diferencia en', nbits, 'bits')
''')
code('''
# Los tamaños de los frames: N números de nbits cada uno, después del byte 32.
por_fila = -(-ancho // tile_w)                       # frames por fila (redondeado hacia arriba)
n = por_fila * (-(-alto // tile_h))
resto = int.from_bytes(cabecera[32:], 'little')
tamanos = [minimo + ((resto >> (i * nbits)) & ((1 << nbits) - 1)) for i in range(n)]

# Los frames van seguidos, uno tras otro, desde un byte fijo que solo depende de las bandas y de N.
externo = (4 * bandas if bandas >= 5 else 0) + (8 * n if n >= 2 else 0) + (4 * n if n >= 3 else 0) + 160
inicio = [292 + externo]
for t in tamanos[:-1]:
    inicio.append(inicio[-1] + t)

print('frames:', n, f'({por_fila} x {n // por_fila})')
for i in range(n):
    print(f'frame {i:2}  (fila {i // por_fila}, columna {i % por_fila})  empieza en el byte {inicio[i]:>9,}  mide {tamanos[i]:>7,} bytes')
''')
md('''
**Ese es el truco.** Con 62 bytes sabemos en qué byte empieza cada frame y cuánto mide, **sin abrir el archivo**. Para leer el cuadro de la fila 2, columna 2, basta pedir esos bytes.

Hagámoslo sin Rumi: `open`, `seek`, `read` y GeoZL para descomprimir.
''')
code('''
i = 2 * por_fila + 2                                  # fila 2, columna 2
with open('escena.rumi', 'rb') as f:
    f.seek(inicio[i])
    comprimido = f.read(tamanos[i])

cuadro = geozl.decompress(comprimido).view(np.uint16).reshape(bandas, tile_h, tile_w)
print('leímos', len(comprimido), 'bytes del byte', inicio[i])
print('¿es igual a la imagen original?', np.array_equal(cuadro, img[:, 1024:1536, 1024:1536]))
''')

md('''
## 4. Una ventana desde «Oregón»

Leemos la misma ventana de 256 × 256 píxeles (las 4 bandas) desde el servidor:

- **GDAL** lee el COG por HTTP con `/vsicurl/`. No conoce el archivo, así que primero tiene que bajar su cabecera.
- **Rumi** recibe la URL y la cabecera que ya tenemos. Por dentro usa **karu** para pedir los bytes.

Mira la lista de peticiones de cada uno.
''')
code('''
VENTANA = (1024, 1024, 256, 256)                      # fila, columna, alto, ancho
fila, col, h, w = VENTANA

def leer_gdal(url):
    # el ?n= evita que GDAL use lo que ya bajó en una corrida anterior
    with rasterio.open(f'/vsicurl/{url}?n={time.time_ns()}') as d:
        return d.read(window=((fila, fila + h), (col, col + w)))

a, t_gdal, p_gdal = medir('GDAL + COG ', lambda: leer_gdal(f'{URL}/escena.tif'))
print()
b, t_rumi, p_rumi = medir('Rumi + cabecera', lambda: rumi.read(f'{URL}/escena.rumi', cabecera, window=VENTANA))
print()
print('¿mismos píxeles?', np.array_equal(a, np.asarray(b)))
print(f'Rumi pidió desde el byte {inicio[i]:,}: el mismo que calculamos a mano.')
''')
md('''
GDAL hace tres viajes:

1. `HEAD`: ¿cuánto mide el archivo?
2. `GET` de los primeros 16 KB: la cabecera del COG, para saber dónde está cada tesela.
3. `GET` de la tesela que toca la ventana.

Rumi hace **uno**: ya sabe dónde está el frame, porque la cabecera vino con nosotros. Con 150 ms por viaje, eso es la diferencia entre ~450 ms y ~150 ms.

¿Y si no tenemos la cabecera? `rumi.info(source=url).header` la reconstruye leyendo el comienzo del archivo: un viaje más, como GDAL. La idea es pagarlo **una vez**, guardarla, y no volver a pagarlo en cada lectura.
''')

md('''
## 5. Como un DataLoader: una ventana de 24 escenas

Al entrenar, cada batch toma ventanas de **muchas escenas distintas**. Simulemos un batch: 24 escenas de 1024 × 1024, una ventana de 256 × 256 de cada una.

- **GDAL**: abre cada COG y lee su ventana, una escena tras otra. Cada escena nueva paga su cabecera.
- **Rumi**: `rumi.read_many` recibe las 24 URLs con sus 24 cabeceras (un catálogo de unos 24 × 62 bytes) y karu pide los 24 pedazos **a la vez**.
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

- **Menos idas y vueltas por escena**: la cabecera ya está en el catálogo, así que cada escena cuesta una petición y no tres.
- **Todas a la vez**: karu manda las 24 peticiones juntas, así que el lote espera una ida y vuelta y no 24.

GDAL también puede ir más rápido si abres las escenas en paralelo con varios hilos o workers, pero cada escena sigue pagando su cabecera.
''')

md('''
## Para pensar

1. Cambia `LATENCIA` a `0.030` (la nube en tu misma región) y vuelve a correr las secciones 4 y 5. ¿La diferencia crece o se achica?
2. En la sección 5, ¿cuántas peticiones haría GDAL con 1 000 escenas? ¿Y cuántos segundos solo esperando?
3. La cabecera de Rumi cabe en 62 bytes porque guarda solo los tamaños de los frames. ¿Por qué no necesita guardar también dónde empieza cada uno?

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
