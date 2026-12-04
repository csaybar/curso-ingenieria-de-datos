# Ingeniería de datos para la investigación

Curso taller: procesamiento de imágenes satelitales con deep learning. Cesar Aybar.

Material de las clases: slides, notas para el expositor y laboratorios.

En línea: https://csaybar.github.io/curso-ingenieria-de-datos/

| Clase | Fecha | Tema | Material |
|---|---|---|---|
| 1 | Miércoles 18 de noviembre de 2026 | La arquitectura de cómputo: disco, RAM y CPU | [slides](clase-01/slides.html) · [PDF](clase-01/slides.pdf) · [laboratorio en Colab](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/main/clase-01/laboratorio-disco-ram-cpu.ipynb) |
| 2 | Viernes 20 de noviembre de 2026 | PCIe, VRAM y la GPU | [slides](clase-02/slides.html) · [PDF](clase-02/slides.pdf) |
| 4 | Viernes 27 de noviembre de 2026 | Cliente, servidor y datos en la nube | [slides](clase-04/slides.html) · [PDF](clase-04/slides.pdf) · [laboratorio en Colab](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/main/clase-04/laboratorio-rumi-stateless.ipynb) |
| 5 | Jueves 3 de diciembre de 2026 | Formatos geoespaciales para machine learning | GeoZL: [slides](clase-05/slides-geozl/index.html) · [PDF](clase-05/slides-geozl.pdf) · TACO y Rumi: [slides](clase-05/slides-taco/index.html) · [PDF](clase-05/slides-taco.pdf) · [laboratorio en Colab](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/4e979d8550608a0147d9d1e3f844f1ad65a13b95/clase-05/laboratorio-taco.ipynb) |
| 6 | Viernes 4 de diciembre de 2026 | Entrena un modelo con tu propio dataset | Autoencoder de DEM con PyTorch Lightning: [laboratorio en Colab](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/434b26ba82f49e0646610f63e91c3ea1cc6c4761/clase-06/laboratorio-dem-autoencoder.ipynb). Antes de clase, crea una cuenta gratis en [wandb.ai](https://wandb.ai/) y ten a mano tu API key |

## Videos

Las clases están grabadas en [esta carpeta de Google Drive](https://drive.google.com/drive/folders/1BQBzRtLpf8Qqp2JQwqPLg9UIYa3yecwX).

## Ver las slides

Cada `slides.html` es un solo archivo que funciona sin internet. GitHub muestra el código, no la presentación: descárgalo (botón *Download raw file*) y ábrelo en Chrome, Edge o Firefox. Si solo quieres leerlas, abre el PDF. Las slides de la clase 5 son carpetas con imágenes y animaciones: ábrelas en línea o descarga el repositorio completo.

| Tecla | Qué hace |
|---|---|
| → / Espacio | siguiente (primero las animaciones de la slide) |
| ← | anterior |
| S | ventana del expositor: notas, siguiente slide y reloj |
| O | ver todas las slides |
| F | pantalla completa |
| B | pantalla en negro |
| D | lápiz para marcar (Z deshace, C borra) |
| número + Enter | ir a esa slide |

## Laboratorio de la clase 1

[`clase-01/laboratorio-disco-ram-cpu.ipynb`](https://colab.research.google.com/github/csaybar/curso-ingenieria-de-datos/blob/main/clase-01/laboratorio-disco-ram-cpu.ipynb) se abre en Colab y mide lo que vimos en clase: muchos archivos chicos contra uno grande, la segunda lectura desde la RAM, la RAM en orden y al azar, y el NDVI en C con y sin instrucciones SIMD.

En Colab no hay que instalar nada. Para correrlo en tu computador necesitas Python con NumPy y Jupyter (o VS Code); para el último experimento hace falta un compilador de C: `gcc` en Linux, `xcode-select --install` en Mac, WSL en Windows. Mientras corre ocupa unos 1,3 GB de disco; la última celda borra todo.

## Editar el material

Las slides se editan en `fuentes/clase-0X.src.html`: cada slide es un `<section class="slide">` y sus notas van en `<aside class="notes">`. Después:

```bash
python fuentes/build.py
node fuentes/pdf.js clase-01/slides.html clase-01/slides.pdf
node fuentes/pdf.js clase-02/slides.html clase-02/slides.pdf
node fuentes/pdf.js clase-04/slides.html clase-04/slides.pdf
```

Los notebooks de los laboratorios se generan con `python fuentes/laboratorio.py` (clase 1) y `python fuentes/laboratorio-04.py` (clase 4).

Las fuentes tipográficas (Inter, Space Grotesk y JetBrains Mono) tienen licencia SIL Open Font License; los textos de las licencias están en `fuentes/fuentes-tipograficas/`.
