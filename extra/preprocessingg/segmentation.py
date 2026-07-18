import numpy as np
SR = 1000
SEGMENT_SEC = 2.0
OVERLAP = 0.5

def segment_signal(signal, sr=SR):
    seg_len = int(SEGMENT_SEC * sr)
    step = int(seg_len * (1 - OVERLAP))

    if len(signal) < seg_len:
        pad = seg_len - len(signal)
        left = pad // 2
        right = pad - left
        return [np.pad(signal, (left, right))]

    segments = []
    for start in range(0, len(signal) - seg_len + 1, step):
        segments.append(signal[start:start+seg_len])

    return segments
