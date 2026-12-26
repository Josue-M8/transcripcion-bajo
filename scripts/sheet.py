"""Hoja estilo cifrado: secciones y lineas, acorde arriba y notas del bajo debajo, espaciadas por ritmo."""
import json, re, sys, html
import numpy as np

B = sys.argv[1].rstrip('/') + '/'
OUT = B + 'resultado/'
d = json.load(open(B + 'clean_notes.json'))
notes = [n for n in d['notes'] if n['p'] < 50]
g = json.load(open(B + 'grid.json'))
bt = np.array(g['beat_t']); bi = np.arange(len(bt))
tsec = lambda b: float(np.interp(b, bi, bt))
mmss = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
LET = 'C C# D D# E F F# G G# A A# B'.split()

# acordes por compas (los calculados en render.py)
chords = {}
for line in open(OUT + 'bajo_notas.txt', encoding='utf-8'):
    m = re.match(r'Compás\s+(\d+)\s+\[.*?\]\s+acordes:\s*(.*)', line)
    if m:
        cs = m.group(2).split()
        chords[int(m.group(1))] = cs if len(cs) == 2 else cs * 2 if cs else ['', '']

def name(p):
    s = LET[p % 12]
    if p < 28: s += '*'      # mas grave que el Mi al aire (bajo de 5)
    elif p >= 43: s += '^'   # octava alta
    return s

# lineas = (desde compas, hasta compas) 1-based, inclusive
def verse(a):  # 7 lineas: 1 compas cada una, la ultima de 2
    return [(a, a), (a + 1, a + 1), (a + 2, a + 2), (a + 3, a + 3), (a + 4, a + 4), (a + 5, a + 5), (a + 6, a + 7)]
def chorus(a):  # frases cantadas: 2 compases, 1, 1, 2, 1, 1
    return [(a, a + 1), (a + 2, a + 2), (a + 3, a + 3), (a + 4, a + 5), (a + 6, a + 6), (a + 7, a + 7)]

SECTIONS = [
    ('Intro', [(1, 2), (3, 4)]),
    ('Primera Parte', verse(5)),
    ('Estribillo', chorus(13)),
    ('Interludio', [(21, 21)]),
    ('Segunda Parte', verse(22)),
    ('Estribillo', chorus(30)),
    ('Interludio', [(38, 38)]),
    ('Tercera Parte', verse(39)),
    ('Estribillo', chorus(47)),
    ('Modulación a La (pedal de Mi)', [(55, 55)]),
    ('Estribillo (en La)', chorus(56)),
    ('Estribillo final (en La)', chorus(64)),
]

W = 3  # caracteres por semicorchea -> 12 por tiempo, 48 por compas
def render_line(a, b):
    """Devuelve (linea de acordes, linea de notas, regla) para los compases a..b."""
    width = (b - a + 1) * 16 * W
    ch = [' '] * (width + 8); nt = [' '] * (width + 8); ru = [' '] * (width + 8)
    def put(buf, pos, s):
        # si choca, se corre a la derecha hasta el primer hueco
        busy = lambda p: (p > 0 and buf[p - 1] != ' ') or any(buf[p + k] != ' ' for k in range(len(s) + 1) if p + k < len(buf))
        while busy(pos) and pos < len(buf) - len(s) - 1:
            pos += 1
        for k, c in enumerate(s):
            if pos + k < len(buf): buf[pos + k] = c
    for bar in range(a, b + 1):
        off = (bar - a) * 16 * W
        c1, c2 = chords.get(bar, ['', ''])
        if bar == a or c1 != prev:
            put(ch, off, c1)
        if c2 != c1:
            put(ch, off + 8 * W, c2)
        prev = c2
        for k in range(4):
            ru[off + k * 4 * W] = str(k + 1)
        if bar < b:
            ru[off + 16 * W - 1] = '|'
    prev = None
    for n in notes:
        bar = int(np.floor(n['b'] / 4)) + 1
        if a <= bar <= b:
            rel = n['b'] - (bar - 1) * 4
            pos = (bar - a) * 16 * W + int(round(rel * 4)) * W
            put(nt, pos, name(n['p']))
    j = lambda buf: ''.join(buf).rstrip()
    return j(ch), j(nt), j(ru)

prev = None
txt, htm = [], []
txt.append('CUÁN GRANDE ES ÉL — Conferencia Expositores 2020 — HOJA DE BAJO')
txt.append('Arriba: acorde que suena en la grabación. Abajo: notas que toca el bajo, en su lugar dentro del compás.')
txt.append('Regla: 1 2 3 4 = tiempos del compás (cada espacio = una semicorchea).  * = más grave que el Mi al aire (bajo de 5).  ^ = octava alta.')
txt.append('Cada línea coincide con una línea de tu cifrado (la letra va debajo). Las notas de anacrusa (tiempos 3–4) quedan al final de la línea anterior.')
txt.append('')
for sec, lines in SECTIONS:
    t0 = tsec((lines[0][0] - 1) * 4)
    txt.append(f'[{sec}]   ({mmss(t0)})')
    htm.append(f'<div class="sec">[{html.escape(sec)}] <span class="t">{mmss(t0)}</span></div>')
    for i, (a, b) in enumerate(lines, 1):
        c, n, r = render_line(a, b)
        lab = f'compás {a}' if a == b else f'compases {a}–{b}'
        txt.append(f'  · línea {i}  ({lab}, {mmss(tsec((a - 1) * 4))})')
        txt.append('    ' + c)
        txt.append('    ' + n)
        txt.append('    ' + r)
        txt.append('')
        htm.append(f'<div class="lab">línea {i} · {lab} · {mmss(tsec((a - 1) * 4))}</div>'
                   f'<pre><span class="ch">{html.escape(c)}</span>\n<span class="nt">{html.escape(n)}</span>\n'
                   f'<span class="ru">{html.escape(r)}</span></pre>')
    txt.append('')

open(OUT + 'bajo_cifrado.txt', 'w', encoding='utf-8').write('\n'.join(txt))
page = f'''<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><title>Cuán grande es Él — hoja de bajo</title>
<style>
body{{background:#1e1e1e;color:#eee;font-family:"Roboto Mono",Consolas,monospace;max-width:1000px;margin:30px auto;padding:0 20px}}
h1{{font-size:18px;color:#fff}} .note{{color:#aaa;font-size:13px;line-height:1.5}}
.sec{{margin-top:28px;font-size:16px;color:#fff}} .t{{color:#888;font-size:12px}}
.lab{{color:#777;font-size:11px;margin-top:12px}}
pre{{margin:2px 0 0;font-size:15px;line-height:1.35;font-family:inherit}}
.ch{{color:#f39c34;font-weight:700}} .nt{{color:#fff;font-weight:600}} .ru{{color:#555}}
</style></head><body>
<h1>CUÁN GRANDE ES ÉL — hoja de bajo (Conferencia Expositores 2020)</h1>
<p class="note">Naranja: acorde que suena en la grabación · Blanco: notas del bajo en su lugar del compás · Gris: tiempos 1 2 3 4<br>
* = más grave que el Mi al aire (bajo de 5) · ^ = octava alta · Cada línea corresponde a una línea de tu cifrado; la letra va debajo.</p>
{''.join(htm)}
</body></html>'''
open(OUT + 'bajo_cifrado.html', 'w', encoding='utf-8').write(page)
print('ok')
