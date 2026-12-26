# Transcripción de bajo

Scripts de Python que ayudan a sacar la línea de bajo de una canción y la convierten en notas, MIDI y tablatura.

## Scripts
| Script | Qué hace |
|---|---|
| `bp.py` | Detecta notas en el bajo aislado con Basic Pitch |
| `clean.py` | Corrige octavas con pYIN y cuadra las notas a los pulsos |
| `render.py` | Genera notas por compás, MIDI, acordes y tablatura de 4 y 5 cuerdas |
| `sheet.py` | Arma una hoja de cifrado |
| `check.py` | Compara el resultado con pYIN y crea un audio de control |

Cada script recibe la carpeta de trabajo como primer argumento. El bajo se separa antes con Demucs (`htdemucs_ft`); los archivos de pulsos y de pYIN también deben existir en esa carpeta.

Usa Basic Pitch, librosa, NumPy, mido y soundfile. No se incluyen audios ni transcripciones por derechos de autor.
