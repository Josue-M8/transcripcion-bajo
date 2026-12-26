"""Compara la transcripcion con pyin y arma un audio de control (bajo sintetizado + banda sin bajo)."""
import json, sys
import numpy as np, soundfile as sf, librosa

B = sys.argv[1].rstrip('/') + '/'
d = json.load(open(B + 'clean_notes.json'))
g = json.load(open(B + 'grid.json'))
bt = np.array(g['beat_t']); bi = np.arange(len(bt))
notes = [n for n in d['notes'] if n['p'] < 50]
tsec = lambda b: float(np.interp(b, bi, bt))

# 1) acuerdo cuadro a cuadro con pyin (solo donde pyin esta seguro)
f0 = np.load(B + 'pyin_f0.npy'); vp = np.load(B + 'pyin_vp.npy')
HOP, SR = 256, 22050
t = np.arange(len(f0)) * HOP / SR
ref = 69 + 12 * np.log2(f0 / 440.0)
est = np.full(len(f0), np.nan)
for n in notes:
    a, e = tsec(n['b']), tsec(n['e'])
    est[(t >= a + 0.05) & (t < e)] = n['p']
ok = (~np.isnan(ref)) & (vp > 0.5) & (~np.isnan(est))
diff = np.round(ref[ok]) - est[ok]
exact = np.mean(diff == 0); pc = np.mean(diff % 12 == 0)
cover = np.mean(~np.isnan(est[(~np.isnan(ref)) & (vp > 0.5)]))
print(f'cuadros con bajo claro: {ok.sum()}  nota exacta: {exact:.1%}  misma nota (cualquier octava): {pc:.1%}  cobertura: {cover:.1%}')

# compases dudosos
bars = {}
for i in np.where(ok)[0]:
    bar = int(np.floor(np.interp(t[i], bt, bi) / 4))
    bars.setdefault(bar, []).append(diff[np.searchsorted(np.where(ok)[0], i)] == 0)
bad = sorted([(np.mean(v), k + 1) for k, v in bars.items() if len(v) > 20 and np.mean(v) < 0.7])
print('compases con menos de 70% de acuerdo:', [(c, round(m * 100)) for m, c in bad])

# 2) audio de control
sr = 44100
band, _ = librosa.load(B + 'sep/htdemucs_ft/song/no_bass.wav', sr=sr, mono=True)
syn = np.zeros(len(band) + sr)
for n in notes:
    a, e = tsec(n['b']), tsec(n['e'])
    s0, s1 = int(a * sr), int(e * sr)
    if s1 <= s0 or s0 < 0: continue
    L = s1 - s0 + int(0.05 * sr)
    tt = np.arange(L) / sr
    f = 440 * 2 ** ((n['p'] - 69) / 12)
    wave = sum(np.sin(2 * np.pi * f * k * tt) / k ** 1.6 for k in range(1, 7))
    env = np.minimum(1, tt / 0.008) * np.exp(-tt * 1.2)
    rel = np.ones(L); rr = int(0.05 * sr); rel[-rr:] = np.linspace(1, 0, rr)
    syn[s0:s0 + L] += wave * env * rel * (0.5 + 0.5 * n['amp'])
syn = syn[:len(band)]
syn *= np.sqrt(np.mean(band ** 2)) / (np.sqrt(np.mean(syn ** 2)) + 1e-9) * 0.9
mix = band + syn
mix /= np.max(np.abs(mix)) * 1.05
sf.write(B + 'resultado/control_bajo_transcrito_con_banda.wav', mix, sr)
real, _ = librosa.load(B + 'sep/htdemucs_ft/song/bass.wav', sr=sr, mono=True)
real /= np.max(np.abs(real)) * 1.05
sf.write(B + 'resultado/bajo_original_aislado.wav', real, sr)
print('audios listos')
