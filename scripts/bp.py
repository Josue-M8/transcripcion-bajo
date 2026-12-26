import sys, numpy as np, json
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH
base = sys.argv[1]
mo, midi, notes = predict(base + '/sep/htdemucs_ft/song/bass.wav', ICASSP_2022_MODEL_PATH,
    onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=60,
    minimum_frequency=28, maximum_frequency=400, multiple_pitch_bends=False, melodia_trick=True)
midi.write(base + '/raw_basicpitch.mid')
notes = sorted([(float(s), float(e), int(p), float(a)) for s,e,p,a,_ in notes])
json.dump(notes, open(base + '/raw_notes.json','w'))
print(len(notes))
# polyphony check
ov = sum(1 for i in range(1,len(notes)) if notes[i][0] < notes[i-1][1]-0.03)
print('overlaps', ov)
import collections
print(collections.Counter(p for _,_,p,_ in notes).most_common(15))
