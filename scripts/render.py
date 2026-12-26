"""Genera lista de notas por compas, MIDI con mapa de tempo, tabs (4 y 5 cuerdas) y acordes."""
import json, sys
import numpy as np
import librosa, mido

B = sys.argv[1].rstrip('/') + '/'
OUT = B + 'resultado/'
import os; os.makedirs(OUT, exist_ok=True)
d = json.load(open(B + 'clean_notes.json'))
notes = [n for n in d['notes'] if n['p'] < 50]
PH = 0  # el tiempo 1 cae en los indices de pulso multiplos de 4 (ver analisis de armonia)
BPB = 4

NAMES = 'Do Do# Re Re# Mi Fa Fa# Sol Sol# La La# Si'.split()
LET = 'C C# D D# E F F# G G# A A# B'.split()
def lat(p): return f"{NAMES[p % 12]}{p // 12 - 1}"
def ang(p): return f"{LET[p % 12]}{p // 12 - 1}"

# --- rejilla de pulsos en segundos (reconstruida desde las notas que caen en pulso exacto) ---
on_beat = np.array([[n['b'], n['t']] for n in notes if abs(n['b'] - round(n['b'])) < 1e-6])
nbeats = int(np.ceil(max(n['e'] for n in notes))) + 8
bidx = np.arange(0, nbeats + 1)
# interpolacion suave (mediana local del periodo para extrapolar)
beat_t = np.interp(bidx, on_beat[:, 0], on_beat[:, 1])
per = np.median(np.diff(on_beat[:, 1]) / np.diff(on_beat[:, 0]))
lo, hi = on_beat[0, 0], on_beat[-1, 0]
beat_t = np.where(bidx < lo, on_beat[0, 1] - (lo - bidx) * per, beat_t)
beat_t = np.where(bidx > hi, on_beat[-1, 1] + (bidx - hi) * per, beat_t)
# suavizar picos raros de tempo
iv = np.diff(beat_t)
iv = np.clip(iv, per * 0.8, per * 1.25)
beat_t = np.concatenate([[beat_t[0]], beat_t[0] + np.cumsum(iv)])
# si el primer compas empieza antes de 0, se arranca en compas 0 (anacrusa)
first_bar = int(np.floor((min(n['b'] for n in notes) - PH) / BPB))

def bar_of(b): return int(np.floor((b - PH) / BPB))
def tsec(b): return float(np.interp(b, bidx, beat_t))
def mmss(t): return f"{int(t // 60)}:{t % 60:04.1f}"

# --- acordes cada medio compas: croma de la banda sin bajo + nota del bajo ---
y, sr = librosa.load(B + 'sep/htdemucs_ft/song/no_bass.wav', sr=22050)
C = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
ct = librosa.frames_to_time(np.arange(C.shape[1]), sr=sr, hop_length=512)
templ = []
for r in range(12):
    for q, iv3 in (('', 4), ('m', 3)):
        v = np.zeros(12); v[r] = 1; v[(r + iv3) % 12] = .8; v[(r + 7) % 12] = .8
        templ.append((LET[r] + q, r, v / np.linalg.norm(v)))
# tonalidad Sol: preferir acordes diatonicos
DIAT_G = {'G', 'Am', 'Bm', 'C', 'D', 'Em'}
DIAT_A = {'A', 'Bm', 'C#m', 'D', 'E', 'F#m'}
MOD_BAR = 54  # indice 0: el compas 55 ya prepara La mayor (pedal de Mi)
def chord_at(b0, b1):
    DIAT = DIAT_A if bar_of(b0) >= MOD_BAR else DIAT_G
    m = (ct >= tsec(b0)) & (ct < tsec(b1))
    if not m.any(): return ''
    ch = C[:, m].mean(1)
    ch = ch / (np.linalg.norm(ch) + 1e-9)
    bass = [n for n in notes if n['b'] < b1 and n['e'] > b0]
    bpc = None
    if bass:
        w = {}
        for n in bass:
            dur = min(n['e'], b1) - max(n['b'], b0)
            w[n['p'] % 12] = w.get(n['p'] % 12, 0) + dur * (1.5 if abs(n['b'] - b0) < 1e-6 else 1)
        bpc = max(w, key=w.get)
    best = None
    for name, r, v in templ:
        s = float(ch @ v)
        if name in DIAT: s += 0.06
        if bpc is not None and bpc == r: s += 0.12
        if bpc is not None and v[bpc] == 0: s -= 0.08   # bajo fuera del acorde: poco probable
        if best is None or s > best[0]: best = (s, name, r)
    name, r = best[1], best[2]
    if bpc is not None and bpc != r:
        name = f"{name}/{LET[bpc]}"
    return name

# --- duraciones ---
DUR = {4: 'redonda', 3: 'blanca con puntillo', 2: 'blanca', 1.5: 'negra con puntillo', 1: 'negra',
       0.75: 'corchea con puntillo', 0.5: 'corchea', 0.25: 'semicorchea',
       1/3: 'tresillo de corchea', 2/3: 'negra de tresillo'}
def dur_name(x):
    k = min(DUR, key=lambda k: abs(k - x))
    if abs(k - x) < 0.05: return DUR[k]
    return f"{x:.2f} tiempos"
SUB = {0: '', 0.25: 'e', 0.5: 'y', 0.75: 'a'}
def count(b):
    rel = (b - PH) % BPB
    beat = int(np.floor(rel + 1e-6)); f = round(rel - beat, 3)
    if f in SUB: return f"{beat + 1}{SUB[f]}"
    if abs(f - 1/3) < 0.01: return f"{beat + 1}(tr2)"
    if abs(f - 2/3) < 0.01: return f"{beat + 1}(tr3)"
    return f"{beat + 1}+{f}"

# --- tab: programacion dinamica sobre posiciones (cuerda, traste) ---
def tab_positions(pitches, tuning):
    MAXF = 17
    opts = []
    for p in pitches:
        o = [(s, p - t) for s, t in enumerate(tuning) if 0 <= p - t <= MAXF]
        if not o:  # fuera de rango: una octava arriba
            o = [(s, p + 12 - t) for s, t in enumerate(tuning) if 0 <= p + 12 - t <= MAXF]
        opts.append(o)
    INF = 1e9
    cost = [{o: (o[1] * 0.15 if o[1] > 0 else 0) for o in opts[0]}]
    back = [{}]
    for i in range(1, len(opts)):
        c, bk = {}, {}
        for o in opts[i]:
            best = (INF, None)
            for q, cq in cost[-1].items():
                if o[1] == 0 or q[1] == 0:
                    mv = 0.3
                else:
                    mv = abs(o[1] - q[1])
                    if mv > 4: mv += (mv - 4) * 1.5   # estiramientos grandes cuestan mas
                mv += 0.25 * abs(o[0] - q[0])
                mv += 0.08 * max(0, o[1] - 7)
                if cq + mv < best[0]: best = (cq + mv, q)
            c[o], bk[o] = best
        cost.append(c); back.append(bk)
    o = min(cost[-1], key=cost[-1].get)
    path = [o]
    for i in range(len(opts) - 1, 0, -1):
        o = back[i][o]; path.append(o)
    return path[::-1]

pitches = [n['p'] for n in notes]
TUN4 = [43, 38, 33, 28]          # G D A E  (cuerda 0 = aguda)
TUN5 = [43, 38, 33, 28, 23]      # G D A E B
pos4 = tab_positions(pitches, TUN4)
pos5 = tab_positions(pitches, TUN5)

# --- compases ---
bars = {}
for i, n in enumerate(notes):
    bars.setdefault(bar_of(n['b']), []).append(i)
last_bar = max(bars)
SLOTS = 16  # semicorcheas por compas

def tab_block(bar_list, pos, tuning, labels):
    rows = [[] for _ in tuning]
    head = []
    for bar in bar_list:
        cells = [['-'] * SLOTS for _ in tuning]
        for i in bars.get(bar, []):
            rel = (notes[i]['b'] - PH) - bar * BPB
            k = int(round(rel * 4))
            k = min(max(k, 0), SLOTS - 1)
            s, f = pos[i]
            mark = str(f)
            if notes[i]['p'] < tuning[-1]: mark += '*'
            cells[s][k] = mark
        # ancho de cada semicorchea: 2, o mas si alguna cuerda tiene "12*" ahi (igual en todas las cuerdas)
        widths = [max(2, max(len(cells[s][k]) + 1 for s in range(len(tuning))) if any(
            len(cells[s][k]) > 1 for s in range(len(tuning))) else 2) for k in range(SLOTS)]
        for s in range(len(tuning)):
            rows[s].append(''.join(cells[s][k].ljust(widths[k], '-') for k in range(SLOTS)))
        head.append(f"{bar + 1}".ljust(sum(widths) + 1))
    lines = ['   ' + ''.join(head)]
    for s, lab in enumerate(labels):
        lines.append(f"{lab}|" + '|'.join(rows[s]) + '|')
    return '\n'.join(lines)

# acordes por compas
chords = {}
for bar in range(first_bar, last_bar + 1):
    b0 = PH + bar * BPB
    c1, c2 = chord_at(b0, b0 + 2), chord_at(b0 + 2, b0 + 4)
    chords[bar] = c1 if c1 == c2 else f"{c1} {c2}"

# ---------- 1) lista de notas ----------
L = []
L.append('CUÁN GRANDE ES ÉL (Conferencia Expositores 2020) - LÍNEA DE BAJO')
L.append('Transcripción automática (Demucs + basic-pitch + pyin), limpiada y cuadrada a compás.')
L.append('Tonalidad: Sol mayor; modula a La mayor (compás 55 pedal de Mi, compás 56 ya en La, ~2:55) · 4/4 · ~76 BPM en vivo')
L.append('Conteo: 1 e y a = semicorcheas dentro de cada tiempo. Notas en latino y (inglés).')
L.append('Octavas: Mi1 = cuerda Mi al aire en bajo de 4. Re1, Do1, Si0 = más grave que el Mi al aire (bajo de 5 cuerdas).')
L.append('')
for bar in range(first_bar, last_bar + 1):
    t0 = tsec(PH + bar * BPB)
    ids = bars.get(bar, [])
    L.append(f"Compás {bar + 1:>3}  [{mmss(t0)}]   acordes: {chords[bar]}")
    if not ids:
        L.append('      (silencio)')
    for i in ids:
        n = notes[i]
        L.append(f"      {count(n['b']):<7} {lat(n['p']):<5} ({ang(n['p'])}){'':<3} {dur_name(n['e'] - n['b'])}")
open(OUT + 'bajo_notas.txt', 'w', encoding='utf-8').write('\n'.join(L))

# ---------- 2) tabs ----------
def tabs(pos, tuning, labels, title, note):
    T = [title, note, '']
    T.append('Cada compás = 16 semicorcheas (2 caracteres por semicorchea). El número sobre la tab es el compás.')
    T.append('')
    bl = list(range(first_bar, last_bar + 1))
    for k in range(0, len(bl), 4):
        grp = bl[k:k + 4]
        t0 = tsec(PH + grp[0] * BPB)
        T.append(f"[{mmss(t0)}]   " + '  ·  '.join(f"c{b + 1}: {chords[b]}" for b in grp))
        T.append(tab_block(grp, pos, tuning, labels))
        T.append('')
    return '\n'.join(T)

open(OUT + 'bajo_tab_5_cuerdas.txt', 'w', encoding='utf-8').write(
    tabs(pos5, TUN5, ['G', 'D', 'A', 'E', 'B'], 'TAB BAJO 5 CUERDAS (B E A D G) - Cuán grande es Él',
         'Así lo toca el bajista original (usa notas más graves que el Mi al aire).'))
open(OUT + 'bajo_tab_4_cuerdas.txt', 'w', encoding='utf-8').write(
    tabs(pos4, TUN4, ['G', 'D', 'A', 'E'], 'TAB BAJO 4 CUERDAS (E A D G) - Cuán grande es Él',
         'Las notas marcadas con * van más graves que el Mi al aire en el original: aquí están una octava arriba.\n'
         'Si quieres el Re grave real, afina la cuerda Mi a Re (drop D).'))

# ---------- 3) MIDI con mapa de tempo (cuadra con el audio y con los compases) ----------
TPB = 480
mid = mido.MidiFile(ticks_per_beat=TPB)
tr0 = mido.MidiTrack(); mid.tracks.append(tr0)
tr0.append(mido.MetaMessage('track_name', name='Tempo', time=0))
tr0.append(mido.MetaMessage('time_signature', numerator=4, denominator=4, time=0))
tr0.append(mido.MetaMessage('key_signature', key='G', time=0))
MOD_TICK = (PH + MOD_BAR * BPB - (PH + first_bar * BPB)) * TPB
# offset: el MIDI arranca en el tiempo 1 del primer compas
start_b = PH + first_bar * BPB
lead = tsec(start_b)  # segundos de audio antes del compas 1 del MIDI (si es negativo, se ignora)
prev_tick = 0
for b in range(int(start_b), int(start_b) + 4 * (last_bar - first_bar + 2)):
    sec_per_beat = tsec(b + 1) - tsec(b)
    tick = (b - int(start_b)) * TPB
    tr0.append(mido.MetaMessage('set_tempo', tempo=int(sec_per_beat * 1e6), time=tick - prev_tick))
    prev_tick = tick
    if tick == MOD_TICK:
        tr0.append(mido.MetaMessage('key_signature', key='A', time=0))
tr = mido.MidiTrack(); mid.tracks.append(tr)
tr.append(mido.MetaMessage('track_name', name='Bajo', time=0))
tr.append(mido.Message('program_change', program=33, channel=0, time=0))  # Electric Bass (finger)
ev = []
for n in notes:
    a = int(round((n['b'] - start_b) * TPB)); e = int(round((n['e'] - start_b) * TPB)) - 10
    vel = int(np.clip(50 + n['amp'] * 70, 40, 120))
    ev.append((a, 1, n['p'], vel)); ev.append((max(e, a + 30), 0, n['p'], 0))
ev.sort(key=lambda x: (x[0], x[1]))
now = 0
for t, on, p, v in ev:
    tr.append(mido.Message('note_on' if on else 'note_off', note=p, velocity=v, time=t - now, channel=0))
    now = t
mid.save(OUT + 'bajo.mid')

json.dump(dict(lead=lead, start_b=start_b, first_bar=first_bar, last_bar=last_bar,
               beat_t=beat_t.tolist()), open(B + 'grid.json', 'w'))
print('compases', first_bar + 1, '->', last_bar + 1, ' notas', len(notes), ' MIDI empieza en', round(lead, 2), 's del audio')
