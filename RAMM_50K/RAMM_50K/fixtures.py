import numpy as np
def synthetic(events=(), live=1, depth=1000.0):
    n = live + 15
    t = 86340000 - 200 + np.arange(-live, 15, dtype='i8') * 300
    b = np.column_stack([t + 140, np.full(n, 99.99), np.full(n, depth), np.full(n, 100.01), np.full(n, depth)])
    v = b.copy()
    v[:, 0] = t + 199
    off = np.r_[0, np.bincount([e[0] for e in events], minlength=n).cumsum()]
    pt = np.array([t[j] + delay for j, delay, *_ in events], dtype='i8')
    px = np.array([e[2] for e in events], float)
    qty = np.array([e[3] for e in events], float)
    side = np.array([e[4] for e in events], dtype='i8')
    feat = np.zeros((n, 7))
    feat[:, 0] = 1
    return [t, b, v, off, pt, px, qty, side, feat, np.zeros((10, 6, 8)), 2.0, np.empty((0,2)), np.full((n, 2), 0.25)]
def curve():
    table = np.zeros((4, 4, 16, 90, 3))
    table[:] = [0.25, 2.5, 0.1]
    return table
