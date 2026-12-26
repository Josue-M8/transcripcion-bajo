"""Limpia las notas de basic-pitch usando pyin, y las cuadra a la rejilla de pulsos."""
import json, sys
import numpy as np

B = sys.argv[1].rstrip('/') + '/'
notes = json.load(open(B + 'raw_notes.json'))
f0 = np.load(B + 'pyin_f0.npy')
vp = np.load(B + 'pyin_vp.npy')
beats = np.load(B + 'beats_orig.npy')
HOP, SR = 256, 22050
fr = lambda t: int(t * SR / HOP)
f0m = 69 + 12 * np.log2(f0 / 440.0)  # NaN donde no hay voz

# 1) corregir octava / altura con pyin
fixed = []
for s, e, p, a in notes:
    if p > 64:  # mas alto que E4: artefacto
        continue
    seg = f0m[fr(s) + 2: max(fr(e), fr(s) + 4)]
    seg = seg[~np.isnan(seg)]
    q = p
    if len(seg) >= 3:
        m = float(np.median(seg))
        cand = [p, p - 12, p + 12]
        best = min(cand, key=lambda c: abs(c - m))
        if abs(best - m) < 0.7:
            q = best
        elif abs(round(m) - m) < 0.3 and abs(round(m) - p) <= 2:
            q = int(round(m))
    fixed.append([s, e, int(q), a])

# 2) quitar duplicados (misma clase de altura casi al mismo tiempo)
fixed.sort()
out = []
for n in fixed:
    dup = False
    for m in out[-4:]:
        same_pc = n[2] % 12 == m[2] % 12
        # octava duplicada al mismo tiempo, o la misma nota partida en pedazos
        if (abs(n[0] - m[0]) < 0.08 and same_pc) or \
           (n[2] == m[2] and n[0] - m[0] < 0.16 and n[0] <= m[1] + 0.04):
            m[1] = max(m[1], n[1]); m[3] = max(m[3], n[3]); dup = True
            break
    if not dup:
        out.append(n)

# 3) monofonico: la nota anterior termina cuando empieza la siguiente
out.sort()
mono = []
for n in out:
    if mono and n[0] < mono[-1][1]:
        prev = mono[-1]
        if n[0] - prev[0] < 0.06:  # dos notas a la vez: queda la mas fuerte
            if n[3] > prev[3]:
                mono[-1] = n
            continue
        prev[1] = n[0]
    mono.append(n)

# 4) fuera fantasmas: muy cortas y suaves
mono = [n for n in mono if not ((n[1] - n[0]) < 0.09 and n[3] < 0.45)]

# 5) rejilla que sigue el rubato: los pulsos se pegan a las notas fuertes y largas
anchors = np.array([n[0] for n in mono if n[1] - n[0] >= 0.4 and n[3] >= 0.6])
period = float(np.median(np.diff(beats)))
snapped = np.zeros(len(beats), bool)
nb = beats.copy()
for i, b in enumerate(beats):
    if len(anchors):
        j = np.argmin(np.abs(anchors - b))
        if abs(anchors[j] - b) < 0.22 * period:
            nb[i] = anchors[j]; snapped[i] = True
idx = np.where(snapped)[0]
if len(idx) >= 2:
    inner = np.arange(idx[0], idx[-1] + 1)
    nb[inner] = np.interp(inner, idx, nb[idx])
    # antes del primer / despues del ultimo ancla: desplazar con el tempo local
    nb[:idx[0]] = beats[:idx[0]] + (nb[idx[0]] - beats[idx[0]])
    nb[idx[-1] + 1:] = beats[idx[-1] + 1:] + (nb[idx[-1]] - beats[idx[-1]])
beats = nb
print('pulsos pegados a notas fuertes:', int(snapped.sum()), 'de', len(beats))
bi = np.arange(len(beats))
def to_beat(t):
    return float(np.interp(t, beats, bi, left=(t - beats[0]) / (beats[1] - beats[0]),
                           right=bi[-1] + (t - beats[-1]) / (beats[-1] - beats[-2])))

pos = np.array([to_beat(n[0]) for n in mono])
frac = pos - np.floor(pos)
# que rejilla encaja mejor: semicorcheas (1/4) o tresillos (1/3)
err4 = np.mean(np.abs(frac * 4 - np.round(frac * 4)))
err3 = np.mean(np.abs(frac * 3 - np.round(frac * 3)))
print('err 16th', round(err4, 3), 'err triplet', round(err3, 3))

# rejilla mixta: cada nota va a la de 1/4 o 1/3 que este mas cerca (con preferencia por 1/4)
def q(x):  # balada: rejilla de semicorcheas
    return float(np.round(x * 4) / 4)

qpos = [q(x) for x in pos]
qend = []
for i, n in enumerate(mono):
    e = q(to_beat(n[1]))
    if e <= qpos[i]:
        e = qpos[i] + 0.25
    if i + 1 < len(mono):
        e = min(e, qpos[i + 1])
    qend.append(e)

# quitar notas que cayeron en la misma posicion
final = []
for i, n in enumerate(mono):
    if final and abs(final[-1]['b'] - qpos[i]) < 1e-6:
        if n[3] > final[-1]['amp']:
            final[-1].update(p=n[2], amp=n[3], t=n[0])
        continue
    if qend[i] - qpos[i] <= 0:
        continue
    # misma nota repetida pegada y suave: es la misma nota que sigue sonando
    if final and final[-1]['p'] == n[2] and abs(final[-1]['e'] - qpos[i]) < 1e-6 \
            and n[3] < 0.5 and (qend[i] - qpos[i]) <= 0.25:
        final[-1]['e'] = float(qend[i]); continue
    final.append(dict(t=round(n[0], 3), b=float(qpos[i]), e=float(qend[i]), p=int(n[2]), amp=round(n[3], 2)))

# 6) compas 1: la fase (de 4) en la que mas notas fuertes caen en el tiempo 1
scores = []
for ph in range(4):
    sc = sum(f['amp'] for f in final if abs(f['b'] - round(f['b'])) < 1e-6 and (round(f['b']) - ph) % 4 == 0)
    scores.append(sc)
phase = int(np.argmax(scores))
print('fase', phase, [round(s, 1) for s in scores])

json.dump(dict(notes=final, phase=phase, beats=beats.tolist()), open(B + 'clean_notes.json', 'w'))
print('notas limpias', len(final))
import collections
print(collections.Counter(f['p'] for f in final).most_common(16))
