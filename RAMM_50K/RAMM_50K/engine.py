FORECAST_BATCH=16384
ENCODER_BATCH=262144

# Python 3.12. Use a CUDA-enabled PyTorch wheel on the RTX 3090.
# Dependencies: numpy, pandas, pyarrow, torch, numba, lightgbm, matplotlib, IPython
import gc, os, json, hashlib, shutil, time, zipfile, urllib.request
import datetime as dt

from itertools import product
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import pyarrow.csv as csv
import pyarrow as pa

# Shared data and output directory. A single nested dataset is also supported.
def dataset_folder(base):
    if (base / "protocol.json").is_file():
        return base
    matches = sorted({p.parent for p in base.rglob("protocol.json") if p.is_file()})
    if len(matches) > 1:
        raise ValueError(f"Multiple RAMM datasets. Specify one folder in the first cell: {matches}")
    return matches[0] if matches else base

HOME = Path(os.environ.get("RAMM_HOME","/workspace/RAMM")).resolve()
print("RAMM workspace", HOME)
HOME.mkdir(parents=True, exist_ok=True)
BUDGET = int(os.getenv("RAMM_DISK_GB", "500")) * 10**9


def disk_guard(extra=0):
    # Reserve 20 GB for the system, temporary buffers and the next atomic write.
    used = 0
    for p in HOME.rglob("*"):
        try:
            if p.is_file():
                used += p.stat().st_size
        except FileNotFoundError:
            continue  # Another worker atomically published its temporary file.
    free = min(shutil.disk_usage(HOME).free, BUDGET - used)
    if free < 20 * 10**9 + extra:
        raise OSError(
            f"Insufficient space in {HOME}. Free {free / 1e9:.1f} GB. Resume after moving the workspace or freeing space."
        )


def progress(name, steps):
    steps = list(steps)
    durations = []
    for idx, item in enumerate(steps):
        t = time.perf_counter()
        yield item
        elapsed = time.perf_counter() - t
        # Ignore near-instant cache hits. Remaining work assumes uncached items.
        if elapsed >= 0.5:
            durations.append(elapsed)
        if durations and (
            len(durations) <= 3 or (idx + 1) % 5 == 0 or idx + 1 == len(steps)
        ):
            hours = np.mean(durations) * (len(steps) - idx - 1) / 3600
            print(
                f"{name}  {idx + 1}/{len(steps)}   {elapsed:.1f} s   estimated phase time remaining {hours:.2f} h",
                flush=True,
            )

# Market conventions and feature order
ASSETS = ("BTC", "ETH", "SOL")

TICKS = dict(BTC=0.10, ETH=0.01, SOL=0.001)

STEPS = dict(BTC=0.001, ETH=0.001, SOL=1.0)

FEATURES = [
    "mid_return_bp",
    "log_relative_size",
    "spread_bp",
    "depth_imbalance",
    "taker_sign",
    "past_rv_bp",
    "past_flow",
]

L, H = 60, 20

SEED = 159

VERSION = "ramm-clock-3"


def dates(a, b):
    d = dt.date.fromisoformat(a)
    return [
        (d + dt.timedelta(days=i)).isoformat()
        for i in range((dt.date.fromisoformat(b) - d).days + 1)
    ]


def write_json(p, v):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + ".part")
    tmp.write_text(json.dumps(v, indent=2, allow_nan=False))
    tmp.replace(p)


from functools import lru_cache

def digest(p):
    p = Path(p)
    stat = p.stat()
    return file_hash(p, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


@lru_cache(maxsize=2048)
def file_hash(p, size, modified, changed, inode):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

spec = json.loads((HOME / "protocol.json").read_text())
if spec["version"] != VERSION or tuple(spec["assets"]) != ASSETS:
    raise ValueError("Mismatched preprocessing")
DS = spec["dates"]
DOWNLOAD = False

class Run:
    def __init__(self, ds):
        self.home = HOME
        self.raw = HOME / "raw"
        self.data = HOME / "days"
        self.root = HOME / "primary"
        self.train, self.val, self.test = ds["primary"], ds["primary_valid"], ds["test"]
        self.stride, self.decision = 150, 5
        self.hidden, self.epochs, self.rounds, self.patience = 128, 50, 2000, 5
        self.profile = "full"
        self.spec = dict(
            dates=ds,
            target="20 events after profiled arrival",
            features=FEATURES,
            hidden=self.hidden,
            stride=self.stride,
            seed=SEED,
            version=VERSION,
            history=L,
            horizon=H,
        )
        self.key = hashlib.sha256(
            json.dumps(self.spec, sort_keys=True).encode()
        ).hexdigest()[:12]
        for directory in (self.raw, self.data, self.root):
            directory.mkdir(exist_ok=True, parents=True)

    def path(self, a, d):
        return self.data / f"{a}-{d}.parquet"

    def model(self, f, a):
        return self.root / f"{f}_{a}"


cfg = Run(DS)
AUX = HOME / "aux"
LEGACY = HOME / "conditional"
CONTROLLERS = HOME / "controllers"
CURVES = HOME / "execution_fit/models"
TRAIN = DS["train"]
VALID = DS["validation"]
LATER = DS["test"]

FAMILY = "lstm"
FEE_SCENARIOS = (0.0, 0.25)
LOT_LIMIT = 5
BUFFER_BP = 0.05


from concurrent.futures import ThreadPoolExecutor
SCRATCH = Path(os.environ["RAMM_CACHE"])

def ready_path(a, d):
    return (SCRATCH / f'{a}-{d}' if SCRATCH else location(a,d)) / 'ready.npz'

import torch
from torch import nn
from torch.nn import functional as F
from numba import njit
import lightgbm as lgb

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
THREADS = int(os.environ.get("RAMM_THREADS", min(os.cpu_count() or 2, 8)))
torch.set_num_threads(THREADS)
torch.set_float32_matmul_precision("highest")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
if DEVICE.startswith("cuda"):
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.80, 0)
    print(torch.cuda.get_device_name(0), "FP32, 80% PyTorch allocator ceiling")
else:
    print("CPU mode. Check the CUDA runtime before starting a long run.")
# Default CPU preserves deterministic LightGBM. CUDA requires a CUDA-enabled LightGBM build.
TREE_CUDA = os.getenv("RAMM_TREE_CUDA", "0") == "1"
if TREE_CUDA and DEVICE == "cpu":
    raise RuntimeError("CUDA requested but unavailable")


def clean_memory():
    gc.collect()
    if DEVICE != "cpu":
        torch.cuda.empty_cache()


def device_batch(x):
    return torch.as_tensor(np.ascontiguousarray(x)).to(DEVICE, non_blocking=True)


def adaptive_step(count, chunk, calculate, reset):
    # calculate accumulates gradients only. The optimizer commits once, outside this loop.
    size = min(chunk, count)
    while True:
        reset()
        try:
            return calculate(size), size
        except torch.cuda.OutOfMemoryError:
            if size <= 1:
                raise
        reset()
        clean_memory()
        size = max(1, size // 2)
        print("CUDA memory pressure, retrying the same rows in chunks of", size)


@torch.inference_mode()
def forecast_chunks(model, z):
    out = np.empty((len(z), 2), dtype=np.float64)

    def compute(size):
        for i in range(0, len(z), size):
            out[i : i + size] = model(device_batch(z[i : i + size])).cpu().numpy()
        return out

    adaptive_step(len(z), FORECAST_BATCH, compute, lambda: None)
    if DEVICE != "cpu" and not getattr(model, "_verified", False):
        with torch.random.fork_rng(devices=[]):
            reference = RegimeAdaptiveLSTM(model.lstm.hidden_size).eval()
            reference.load_state_dict(
                {k: v.cpu() for k, v in model.state_dict().items()}
            )
            expected = reference(torch.from_numpy(z[:128])).numpy()
        np.testing.assert_allclose(
            out[:128], expected, rtol=5e-5, atol=2e-6, equal_nan=False
        )
        model._verified = True
    return out


def tree_train(params, *args, **kwargs):
    if not TREE_CUDA:
        return lgb.train(params, *args, **kwargs)
    # Run serially. Avoid native CUDA when less than 12 GiB is free.
    clean_memory()
    if torch.cuda.mem_get_info(0)[0] < 12 * 2**30:
        raise RuntimeError(
            "Insufficient free VRAM for optional CUDA trees. Use CPU mode in a separate run."
        )
    options = dict(
        params,
        device_type="cuda",
        gpu_device_id=0,
        gpu_use_dp=True,
        deterministic=False,
        force_col_wise=False,
    )
    return lgb.train(options, *args, **kwargs)

# Binance archives and prior quote alignment
BOOK = "update_id best_bid_price best_bid_qty best_ask_price best_ask_qty transaction_time event_time".split()

TRADE = "agg_trade_id price quantity first_trade_id last_trade_id transact_time is_buyer_maker".split()


def fetch(raw, a, d, kind, online):
    symbol = a + "USDT"
    name = f"{symbol}-{kind}-{d}.zip"
    path = raw / name
    if not path.exists() and path.with_suffix(".csv").exists():
        return path.with_suffix(".csv")
    url = f"https://data.binance.vision/data/futures/um/daily/{kind}/{symbol}/{name}"
    for ext in [".CHECKSUM", ""]:
        dest = raw / (name + ext)
        if dest.exists() or not online:
            continue
        for attempt in range(3):
            try:
                part = raw / (name + ext + ".part")
                with (
                    urllib.request.urlopen(
                        url + ext + (f"?retry={attempt}" if attempt else ""),
                        timeout=360,
                    ) as r,
                    open(part, "wb") as f,
                ):
                    shutil.copyfileobj(r, f, 1024 * 1024)
                if (
                    not ext
                    and digest(part)
                    != Path(str(path) + ".CHECKSUM").read_text().split()[0]
                ):
                    raise OSError("Downloaded checksum mismatch")
                part.replace(dest)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    if not path.exists():
        raise FileNotFoundError(f"{path} absent. Supply CSV/ZIP or use --download.")
    check = raw / (name + ".CHECKSUM")
    if check.exists() and digest(path) != check.read_text().split()[0]:
        raise ValueError(f"Checksum failure: {name}")
    return path


def blocks(path, names, block=2**24):
    """Stream either original single-member archives or extracted CSVs, with/without header."""
    import contextlib

    with contextlib.ExitStack() as stack:
        if path.suffix == ".zip":
            z = stack.enter_context(zipfile.ZipFile(path))
            (member,) = [n for n in z.namelist() if n.lower().endswith(".csv")]
            stream = stack.enter_context(z.open(member))
        else:
            stream = stack.enter_context(open(path, "rb"))
        import io

        f = stack.enter_context(io.BufferedReader(stream))
        first = f.peek(1024).splitlines()[0].decode("utf-8-sig").strip().split(",")
        header = not first[0].isdigit()
        if header and first != names:
            raise ValueError(f"Unexpected schema {first} in {path}")
        types = [pa.int64(), pa.float64(), pa.float64()]
        types += (
            [pa.float64(), pa.float64(), pa.int64(), pa.int64()]
            if names == BOOK
            else [pa.int64(), pa.int64(), pa.int64(), pa.bool_()]
        )
        reader = csv.open_csv(
            f,
            read_options=csv.ReadOptions(
                column_names=names, skip_rows=int(header), block_size=block
            ),
            convert_options=csv.ConvertOptions(column_types=dict(zip(names, types))),
        )
        for batch in reader:
            if any(x.null_count for x in batch.columns):
                raise ValueError("Null in archive")
            yield tuple(x.to_numpy(zero_copy_only=False) for x in batch.columns)


def quote_ofi(b, u, a, v):
    """Cont, Kukanov & Stoikov increments, first observation initializes the book."""
    return (
        (b[1:] >= b[:-1]) * u[1:]
        - (b[1:] <= b[:-1]) * u[:-1]
        - (a[1:] <= a[:-1]) * v[1:]
        + (a[1:] >= a[:-1]) * v[:-1]
    )

def align(t, chunks, tick):
    """Strictly earlier book availability. Carry state and sums through CSV batch boundaries."""
    n = len(t)
    out = np.empty((n, 7), np.float64)
    prev = None
    start = count = delayed = offgrid = 0
    last_id = last_time = -1
    total = absolute = 0.0
    for ids, b, u, a, v, tx, event in chunks:
        if ids[0] <= last_id or (np.diff(ids) <= 0).any():
            raise ValueError("Book updates out of sequence")
        last_id = ids[-1]
        if (
            not all(np.isfinite(x).all() and x.min() > 0 for x in (b, u, a, v))
            or (a <= b).any()
        ):
            raise ValueError("Invalid quote or depth")
        for x in b, a:
            offgrid += int((abs(x / tick - np.rint(x / tick)) > 1e-5).sum())
        raw = np.maximum(tx, event)
        avail = np.maximum.accumulate(np.maximum(raw, last_time))
        delayed += int((avail > raw).sum())
        count += len(ids)
        if prev is not None:
            b, u, a, v = [np.r_[s, x] for s, x in zip(prev, (b, u, a, v))]
            avail = np.r_[last_time, avail]
        e = quote_ofi(b, u, a, v)
        S = total + np.r_[0.0, np.cumsum(e)]
        A = absolute + np.r_[0.0, np.cumsum(abs(e))]
        total, absolute = S[-1], A[-1]
        last_time = avail[-1]
        prev = b[-1], u[-1], a[-1], v[-1]
        stop = np.searchsorted(t, last_time, side="right")
        if stop > start:
            idx = np.searchsorted(avail, t[start:stop], side="left") - 1
            for j, x in enumerate((avail, b, u, a, v, S, A)):
                out[start:stop, j] = x[idx]
            out[start:stop][idx < 0] = np.nan
            start = stop
    if not count:
        raise ValueError("Empty book")
    out[start:] = [last_time, *prev, total, absolute]
    return out, count, delayed, offgrid


def reorder(path, stats):
    """External sort for interleaved archives. Final global ID order is checked by align."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=path.parent) as tmp:
        for chunk in blocks(path, BOOK):
            hour = chunk[5] // 3600000
            for h in np.unique(hour):
                mask = hour == h
                with open(Path(tmp) / str(h), "ab") as f:
                    np.column_stack([v[mask] for v in chunk]).astype("f8").tofile(f)
        for part in sorted(Path(tmp).iterdir(), key=lambda p: int(p.name)):
            rows = np.fromfile(part, dtype="f8").reshape(-1, 7)
            rows = rows[np.argsort(rows[:, 0], kind="stable")]
            repeated = rows[1:, 0] == rows[:-1, 0]
            if np.any(repeated):
                if not np.array_equal(rows[1:][repeated], rows[:-1][repeated]):
                    raise ValueError("Conflicting records at a single update ID")
                stats["duplicates"] += int(repeated.sum())
                rows = rows[np.r_[True, ~repeated]]
            yield tuple(
                x.astype("i8") if i in [0, 5, 6] else x for i, x in enumerate(rows.T)
            )


def roll(x, w):
    s = np.r_[0.0, np.cumsum(x, dtype=np.float64)]
    return s[1:] - s[np.maximum(np.arange(len(x)) + 1 - w, 0)]


def ratio(s, m):
    return np.clip(np.divide(s, m, out=np.zeros_like(s), where=m > 1e-9), -1.0, 1.0)


MAX_AGE_MS = 5000


def stale(f):
    return f.t.to_numpy() - f.qt.to_numpy() > MAX_AGE_MS


def eligible(f, ids, future=0):
    """Reset after gaps. The earliest input also needs H prior increments."""
    bad = stale(f)
    k = np.r_[0, np.cumsum(bad)]
    return k[ids + future + 1] == k[ids - (L + H - 1)]


def arrays(f):
    """Inputs through i and labels over (i,i+H]. Trailing labels are missing, never padded."""
    mid = (f.bid.to_numpy() + f.ask.to_numpy()) * 0.5
    depth = f.bq.to_numpy() + f.aq.to_numpy()
    ret = 1e4 * np.diff(np.log(mid), prepend=np.log(mid[0]))
    rv = np.sqrt(np.maximum(0.0, roll(ret * ret, H)))
    flow = ratio(roll(f.flow.to_numpy(), H), roll(f.mass.to_numpy(), H))
    x = np.column_stack(
        (
            ret,
            np.log1p(f.qty.to_numpy() / depth),
            1e4 * (f.ask.to_numpy() - f.bid.to_numpy()) / mid,
            (f.bq.to_numpy() - f.aq.to_numpy()) / depth,
            f.sign,
            rv,
            flow,
        )
    )
    y = np.full((len(x), 2), np.nan)
    y[:-H] = x[H:, -2:]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    return x.astype("float32"), y.astype("float32")

# Exchange timestamps and individual prints
def location(a, d):
    return HOME / "clock_cache" / f"{a}-{d}"


def read_prints(p):
    with zipfile.ZipFile(p) as z, z.open(z.namelist()[0]) as f:
        tab = csv.read_csv(
            f,
            read_options=csv.ReadOptions(use_threads=False),
            convert_options=csv.ConvertOptions(
                column_types=dict(
                    id=pa.int64(),
                    price=pa.float64(),
                    qty=pa.float64(),
                    time=pa.int64(),
                    is_buyer_maker=pa.bool_(),
                ),
                include_columns=["id", "time", "price", "qty", "is_buyer_maker"],
            ),
        )
    ids, t, px, q, m = [c.to_numpy() for c in tab.columns]
    assert (np.diff(ids) > 0).all() and (np.diff(t) >= 0).all()
    assert (q > 0).all() and (px > 0).all() and np.isfinite(q + px).all()
    return ids, t, px, q, np.where(m, -1, 1).astype("i1")

# Shared 60-event inputs and primary forecasters
FIRST = L + H - 1

FAMILIES = ("lstm", "tree")


def windows(x, ids):
    return x[ids[:, None] + np.arange(1 - L, 1)]


def normalize(x, s):
    return (x - np.array(s["mean"], "f4")) / np.array(s["sd"], "f4")


class RegimeAdaptiveLSTM(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.lstm = nn.LSTM(7, hidden, 2, dropout=0.2, batch_first=True)
        self.vol = nn.Sequential(nn.Linear(hidden, 1), nn.Softplus())
        self.flow = nn.Sequential(nn.Linear(hidden, 1), nn.Tanh())

    def forward(self, x):
        h = self.lstm(x)[0][:, -1]
        return torch.cat([self.vol(h), self.flow(h)], 1)


def tree_view(z):
    """Same transform at fit and deployment. All statistics are within one 60-row example."""
    lag = [z[:, -1 - i] for i in (0, 1, 5, 10, 20, 30, 59)]
    stats = [op(z[:, -w:], axis=1) for w in (10, 30, 60) for op in (np.mean, np.std)]
    return np.concatenate(lag + stats, axis=1).astype("f4", copy=False)


def load_model(c, f, a):
    p = c.model(f, a)
    meta = json.loads((p / "model.json").read_text())
    if (meta["run"], meta["source"], meta["family"]) != (c.key, a, f):
        raise ValueError("Wrong checkpoint")
    for path, h in meta["weights"].items():
        if digest(p / path) != h:
            raise ValueError("Checkpoint fingerprint mismatch")
    if f == "lstm":
        model = RegimeAdaptiveLSTM(c.hidden)
        model.load_state_dict(
            torch.load(p / "best.pt", map_location="cpu", weights_only=True)
        )
        model.to(DEVICE).eval()
    else:
        model = [
            lgb.Booster(model_file=str(p / (key + ".txt"))) for key in ("vol", "flow")
        ]
    return model, meta["scale"]


def bound(raw):
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite forecast")
    return np.column_stack([np.maximum(0, raw[:, 0]), np.clip(raw[:, 1], -1, 1)])


@torch.inference_mode()
def predict(f, loaded, x):
    model, s = loaded
    z = normalize(x, s)
    if f == "tree":
        a = tree_view(z)
        raw = np.column_stack(
            [m.predict(a, num_threads=torch.get_num_threads()) for m in model]
        )
    else:
        raw = forecast_chunks(model, z)
    raw[:, 0] *= s["rv_scale"]
    return bound(raw), raw

# Batched historical inference
GAP = 251


def build(a, d, models):
    import json

    root = location(a, d)
    f = pd.read_parquet(root / "features.parquet")
    with np.load(root / "book.npz") as z:
        ts, ids = z["ts"], z["ids"]
    ids = ids - json.loads((root / "info.json").read_text())["leading"]
    pick = np.flatnonzero(ids >= 79)
    ix = ids[pick]
    bad = np.r_[0, np.cumsum(~f.matched.to_numpy())]
    ok = (
        eligible(f, ix)
        & (bad[ix + 1] == bad[ix - 79])
        & (f.ready.to_numpy()[ix] <= ts[pick] + 100)
    )
    pick = pick[ok]
    ix = ids[pick]
    assert np.array_equal(f.t.to_numpy()[ix], ts[pick]) and len(ix) > 0
    ixall = np.r_[pick, np.arange(len(ids), len(ts))]
    ts = ts[ixall]
    assert np.all(np.diff(ts) >= GAP)
    n = len(ix)
    x, _ = arrays(f)
    mid = (f.bid.to_numpy()[ix] + f.ask.to_numpy()[ix]) / 2
    del f
    # Form each sequence block once for all six models.
    pred = {fam + "_" + src: np.empty((n, 2), dtype=np.float64) for fam, src in models}
    # Only one outstanding batch of windows per process. Tree boosters stay
    # on their own CPU thread while the main thread handles CUDA inference.
    def forecast_family(fam, batch, start):
        for src in ASSETS:
            model = models[(fam, src)]
            result = predict(fam, model, batch)[0]
            pred[fam + "_" + src][start : start + len(batch)] = result

    with ThreadPoolExecutor(2) as pool:
        pending = pool.submit(windows, x, ix[:FORECAST_BATCH])
        for k in range(0, n, FORECAST_BATCH):
            obs_batch = pending.result()
            nxt = k + FORECAST_BATCH
            if nxt < n:
                pending = pool.submit(windows, x, ix[nxt:nxt + FORECAST_BATCH])
            tree_job = pool.submit(forecast_family, "tree", obs_batch, k)
            forecast_family("lstm", obs_batch, k)
            tree_job.result()
    output = ready_path(a, d)
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".part.npz")
    np.savez(tmp, ts=ts, mid=mid, **pred)
    tmp.replace(output)


# Clock assumptions, private jitter and historical exchange matching
KNOTS = np.array([175.0, 185.0, 200.0, 225.0])

DEFAULT = dict(
    public_ms=150.0, processing_ms=2.0, network_ms=20.0, exchange_ms=5.0, jitter_ms=2.0
)


def schedule(n, profile, d, asset, params=DEFAULT):
    """Elapsed inference is observable. Realized outbound jitter remains private."""
    if (
        params["public_ms"] != 150.0
        or any(not np.isfinite(x) or x < 0 for x in params.values())
        or params["jitter_ms"] > params["network_ms"]
    ):
        raise ValueError("Invalid clock settings")
    seed = 159 + int(d.replace("-", "")) * 3 + ASSETS.index(asset)
    rng = np.random.default_rng(seed)
    u = rng.random(n)
    jitter = rng.uniform(-params["jitter_ms"], params["jitter_ms"], n)
    common = sum(
        params[k] for k in ("public_ms", "processing_ms", "network_ms", "exchange_ms")
    )
    out = {}
    for key, m in profile["models"].items():
        q = m["quantiles_ms"]
        elapsed = np.interp(u, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99], q)
        expected = common + elapsed
        actual = expected + jitter
        if not (
            np.isfinite(q).all()
            and np.min(q) > 0
            and np.all(np.diff(q) >= 0)
            and common + q[0] - params["jitter_ms"] >= 175
            and common + q[-1] + params["jitter_ms"] <= 225
        ):
            raise ValueError(
                "Outside 175–225 ms support. The public cutoff, TTL and reporting budget must remain causal."
            )
        out[key] = (expected, actual)
    return out


def asof(times, chunks):
    """Exchange timestamp strictly before arrival. Query times must be ordered."""
    if np.any(np.diff(times) < 0):
        raise ValueError("Unsorted arrivals")
    result = np.full((len(times), 5), np.nan)
    last = np.full(5, np.nan)
    s = 0
    for _, b, u, a, v, tx, _event in chunks:
        if tx[0] < last[0] or (np.diff(tx) < 0).any():
            raise ValueError("Unordered venue book")
        end = np.searchsorted(times, tx[-1], side="right")
        if end > s:
            ix = np.searchsorted(tx, times[s:end], side="left") - 1
            for h, col in enumerate((tx, b, u, a, v)):
                result[s:end, h] = np.where(ix < 0, last[h], col[ix])
            s = end
        last = np.array([tx[-1], b[-1], u[-1], a[-1], v[-1]])
    result[s:] = last
    assert np.all(~np.isfinite(result[:, 0]) | (result[:, 0] < times))
    return result


def cut(ts, delay, venue, prints):
    """Open interval (activation, activation+200 ms). No reuse across rounds."""
    _, pt, px, qty, side = prints
    arr = ts + delay
    if (np.diff(arr) < 200).any() or not np.all((delay >= 175) & (delay <= 225)):
        raise ValueError("Unsafe latency")
    lo = pt.searchsorted(arr, "right")
    hi = pt.searchsorted(arr + 200, "left")
    offsets = np.r_[0, (hi - lo).cumsum()]
    keep = np.arange(offsets[-1]) + np.repeat(lo - offsets[:-1], hi - lo)
    return dict(
        venue=venue,
        off=offsets,
        pt=pt[keep],
        px=px[keep],
        qty=qty[keep],
        side=side[keep],
    )


def tapes(a, d, z, delays, online=False):
    """Read each complete raw archive once. Never shift the filtered 200 ms grid."""
    ts = z["ts"]
    book = fetch(HOME / "raw", a, d, "bookTicker", online)
    trades = fetch(HOME / "prints", a, d, "trades", online)
    meta = json.loads(gridpath(a, d).with_suffix(".json").read_text())
    if meta["book_sha256"] != digest(book) or meta["prints_sha256"] != digest(trades):
        raise ValueError("Archive mismatch")
    chunks = (
        reorder(book, {"duplicates": 0})
        if meta["reordered"]
        else blocks(book, BOOK, block=2**22)
    )
    arrivals = np.column_stack([ts + delay for delay in delays.values()])
    # Binance stamps are integer ms. ceil preserves strict inequality for fractional delays.
    unique, inv = np.unique(np.ceil(arrivals.ravel()).astype("i8"), return_inverse=True)
    lookup = asof(unique, chunks)
    inv = inv.reshape(arrivals.shape)
    prints = read_prints(trades)
    for i, (key, delay) in enumerate(delays.items()):
        v = cut(ts, delay, lookup[inv[:, i]], prints)
        yield key, v

def label_delay(a, d, n):
    profile = json.loads((HOME / "label_clock.json").read_text())
    if profile["meta"]["run"] != cfg.key or profile["meta"]["params"] != DEFAULT:
        raise ValueError("Wrong label clock")
    return schedule(n, profile, d, a)["shared"][1]


def arrival_times(ts, delay):
    arr = ts + delay
    if (np.diff(arr) <= 0).any() or not np.isfinite(arr).all():
        raise ValueError("Non-monotone arrivals")
    return arr

# 300 ms grid and strict trade-through windows
STEP = 300


def snapshots(ts, chunks, delay):
    stamps = (ts + 150, arrival_times(ts, delay))
    arrays = [np.full((len(ts), 5), np.nan) for _ in stamps]
    previous = [np.full(5, np.nan) for _ in stamps]
    starts = [0, 0]
    last = -1
    for ids, b, u, ask, v, tx, event in chunks:
        if (
            ids[0] <= last
            or (np.diff(ids) <= 0).any()
            or (np.diff(tx) < 0).any()
            or tx[0] < previous[1][0]
        ):
            raise ValueError("unordered BBO")
        last = ids[-1]
        pub = np.maximum.accumulate(np.maximum(tx, event))
        if np.isfinite(previous[0][0]):
            np.maximum(pub, int(previous[0][0]), out=pub)
        for k, tm in enumerate((pub, tx)):
            s = starts[k]
            e = np.searchsorted(stamps[k], tm[-1], side="right")
            if e > s:
                ix = np.searchsorted(tm, stamps[k][s:e], side="left") - 1
                for l, col in enumerate((tm, b, u, ask, v)):
                    arrays[k][s:e, l] = np.where(ix < 0, previous[k][l], col[ix])
                starts[k] = e
            previous[k] = np.array([tm[-1], b[-1], u[-1], ask[-1], v[-1]])
    for k in range(2):
        z = arrays[k]
        z[starts[k] :] = previous[k]
        valid = np.isfinite(z[:, 0])
        assert (
            valid.any()
            and (z[valid, 0] < stamps[k][valid]).all()
            and (z[valid, 1] < z[valid, 3]).all()
        )
    return arrays


def gridpath(a, d):
    return (SCRATCH or HOME) / "grid" / f"{a}-{d}.npz"


def make_grid(a, d, raw=None, forecasts=None):
    dest = gridpath(a, d)
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        return
    day = pd.Timestamp(d, tz="UTC").value // 1000000
    ts = day + np.arange(150, 86400000 - 450, STEP)
    book = fetch(raw or HOME / "raw", a, d, "bookTicker", False)
    trade = fetch(HOME / "prints", a, d, "trades", False)
    pre = forecasts or location(a, d)
    info = json.loads((pre / "info.json").read_text())
    assert info["book_sha256"] == digest(book) and info["prints_sha256"] == digest(
        trade
    )
    # Test grids contain public observations only. Replay reads the unfiltered tape.
    training = d not in DS["test"]
    delay = label_delay(a, d, len(ts)) if training else np.full(len(ts), 150.0)
    bbo, venue = snapshots(
        ts,
        reorder(book, {"duplicates": 0})
        if info["reordered"]
        else blocks(book, BOOK, block=2**22),
        delay,
    )
    with np.load(ready_path(a, d) if forecasts is None else pre / "ready.npz") as z:
        px0 = z["mid"]
        old = z["ts"][: len(px0)]
        j = np.searchsorted(old, ts, side="right") - 1
        age = np.where(j >= 0, ts - old[j], 10**9)
        available = j >= 0
        j = np.maximum(0, j)
        preds = {
            f + "_" + a: z[f + "_" + a][j].astype("f4")
            for f in ["tree", "lstm"]
            for a in ASSETS
        }
        mid = np.where(available, px0[j], np.nan)
        for values in preds.values():
            values[~available] = 0
    extra = {}
    if training:
        extra = cut(ts, delay, venue, read_prints(trade))
        extra["delay"] = delay
    tmp = dest.with_suffix(".part.npz")
    np.savez_compressed(tmp, ts=ts, obs=bbo, age=age, mid=mid, **extra, **preds)
    write_json(dest.with_suffix(".json"), info)
    tmp.replace(dest)
    print("Grid", a, d, len(ts), flush=True)

def stage(asset, day, models):
    if gridpath(asset, day).is_file():
        return
    disk_guard()
    folder = location(asset, day)
    if not (folder / "info.json").is_file():
        raise FileNotFoundError(f"Run preprocessing for {asset} {day}")
    if not ready_path(asset, day).is_file():
        build(asset, day, models)
    make_grid(asset, day)

# Volatility and order flow calibration
WIDTH = np.array([0.0, 1.0, 2.0, 4.0, 8.0, 12.0])


def load_day(a, d):
    with np.load(gridpath(a, d)) as z:
        return dict(z)


def features(z, f, src):
    o = z["obs"]
    b, u, a, v = o[:, 1:].T
    m = (a + b) / 2
    rv, flow = z[f + "_" + src].astype(float).T
    pressure = ((u - v) / (u + v) + flow + np.tanh((m / z["mid"] - 1) * 1e4 / 3)) / 3
    age = z["ts"] + 175 - o[:, 0]
    ok = (age > 25) & (age <= 500) & (z["age"] <= 5000) & np.isfinite(pressure)
    return m, rv, flow, pressure, ok


def table_id(rv, p, med):
    return (rv > med).astype("i8") * 5 + np.searchsorted([-0.35, -0.10, 0.10, 0.35], p)


def estimate(z, f, src, model):
    m, rv, flow, p, ok = features(z, f, src)
    b = table_id(rv, p, model["rv_med"])
    s = table_id(rv, -p, model["rv_med"])
    # Standardised score, with the inventory contribution added during replay.
    risk = (
        0.8 * (rv - model["rv_med"]) / model["rv_scale"]
        + 0.45 * (abs(flow) - model["flow_med"]) / model["flow_scale"]
    )
    return np.ascontiguousarray(np.column_stack([ok, b, s, risk, p, rv, flow]))


def extremes(z, a):
    off = z["off"]
    mask = z["qty"] >= STEPS[a] * 10 - 1e-10

    def extreme(sign):
        v = np.r_[
            np.where((z["side"] == sign) & mask, sign * z["px"], -np.inf), -np.inf
        ]
        return np.where(off[1:] > off[:-1], np.maximum.reduceat(v, off[:-1]), -np.inf)

    return -extreme(-1), extreme(1)

# Public market state and policy parameters
NAMES = [
    "fixed_gamma",
    "fast_exit",
    "patient_exit",
    "wider",
    "volatility_buffer",
    "pressure_skew",
    "aligned_flow",
    "reversal",
    "calm_book",
    "strong_queue",
    "breakout",
    "value_025",
    "value_125",
    "deep_7",
    "deep_14",
    "scaled_tail",
]

AGE = [
    3000,
    900,
    12000,
    3000,
    3000,
    3000,
    3000,
    6000,
    3000,
    3000,
    6000,
    3000,
    3000,
    3000,
    3000,
    3000,
]


@njit(cache=False)
def bounds(off, px, side):
    out = np.empty((len(off) - 1, 2))
    for j in range(len(out)):
        lo = np.inf
        hi = -np.inf
        for i in range(off[j], off[j + 1]):
            if side[i] < 0:
                lo = min(lo, px[i])
            else:
                hi = max(hi, px[i])
        out[j, 0] = lo
        out[j, 1] = hi
    return out


def context(z):
    b, u, a, v = z["obs"][:, 1:].T
    m = (a + b) * 0.5

    def move(n):
        r = (m / np.roll(m, n) - 1) * 1e4
        r[:n] = np.nan
        return r

    noise = np.sqrt(
        np.maximum(0.0, pd.Series(move(1) ** 2).rolling(10).sum().to_numpy())
    )
    return np.column_stack(((u - v) / (u + v), move(2), move(10), noise))


def tail_width(z):
    # Five-minute trailing RMS of observed 1.2 s mid moves, raw basis points.
    # The 14 bp floor and 42 bp cap are fixed for all sources, families and dates.
    m = (z["obs"][:, 1] + z["obs"][:, 3]) * 0.5
    x = (m / np.roll(m, 4) - 1.0) * 1.0e4
    x[:4] = np.nan
    square = pd.Series(x * x).rolling(1000, min_periods=100).mean().to_numpy()
    return 14.0 * np.clip(np.sqrt(np.maximum(0.0, square)), 1.0, 3.0)


def extended(z, src, fam, aux, context_data, range_data, scores=None):
    with np.load(aux / f"{fam}_{src}.npz") as model:
        feat = estimate(z, fam, src, model)
        table, k = model["table"], float(model["k"])
    if scores is None:
        scores = np.full((len(feat), 2), -np.inf)
    extra = np.column_stack((feat, context_data, scores, range_data))
    return extra, table, k

# Conditional return features
CONDITIONAL_FEATURES = [
    "imbalance",
    "return_600",
    "return_3000",
    "rv_3000",
    "depth_change",
    "spread",
    "size",
    "opp_size",
    "vol_pred",
    "flow_pred",
    "pressure",
    "mid_change",
    "ret_300",
    "ret_1200",
    "ret_12000",
    "staleness_ms",
]


def shifted(a, n):
    z = np.roll(a, n)
    z[:n] = np.nan
    return z


def design(z, c, fam, src, sign):
    m, rv, flow, p, ok = features(z, fam, src)
    b, u, a, v = z["obs"][:, 1:].T
    dep, opp = (u, v) if sign == 1 else (v, u)
    x = np.column_stack(
        (
            sign * c[:, 0],
            sign * c[:, 1],
            sign * c[:, 2],
            c[:, 3],
            sign * (c[:, 0] - shifted(c[:, 0], 2)),
            1e4 * (a - b) / m,
            np.log1p(dep * m),
            np.log1p(opp * m),
            rv,
            sign * flow,
            sign * p,
            sign * (m / z["mid"] - 1) * 1e4,
            *(sign * (m / shifted(m, n) - 1) * 1e4 for n in (1, 4, 40)),
            z["ts"] + 175 - z["obs"][:, 0],
        )
    )
    return x.astype("f4"), ok & np.isfinite(x).all(axis=1)


def predict_scores(z, c, src, fam, root):
    model = lgb.Booster(model_file=str(root / f"{fam}_{src}.txt"))
    assert model.feature_name() == CONDITIONAL_FEATURES
    out = np.full((len(c), 2), -np.inf)
    for col, sign in enumerate([1, -1]):
        x, ok = design(z, c, fam, src, sign)
        out[ok, col] = model.predict(x[ok], num_threads=1)
    return out

DIST = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        5.0,
        7.0,
        9.0,
        12.0,
        15.0,
        20.0,
        28.0,
        42.0,
        55.0,
    ]
)

HORIZON = np.array([4, 11, 21, 41])

STATES = 90


@njit(cache=False)
def state(bucket, imb, momentum, sign):
    return (
        int(bucket) * 9
        + (int(sign * imb > -0.5) + int(sign * imb > 0.5)) * 3
        + int(sign * momentum > -0.5)
        + int(sign * momentum > 0.5)
    )


@njit(cache=False)
def price_at(b, a, mid, tick, sign, i):
    raw = mid * (1.0 - sign * DIST[i] / 1e4)
    if sign == 1:
        return np.floor(min(b, raw) / tick + 1e-9) * tick
    return np.ceil(max(a, raw) / tick - 1e-9) * tick


def load_execution_model(a, f, d, root):
    import json

    p = root / f"{f}_{a}.npz"
    m = json.loads(p.with_suffix(".json").read_text())
    if (
        m["source"] != a
        or m["family"] != f
        or not max(m["train"]) < min(m["validation"])
        or max(m["validation"]) >= d
        or digest(p) != m["sha256"]
    ):
        raise ValueError("Invalid or overlapping checkpoint")
    with np.load(p) as w:
        for field, x in [("knots", KNOTS), ("dist", DIST), ("horizons", HORIZON)]:
            np.testing.assert_array_equal(w[field], x)
        table = w["table"]
        if table.shape != (len(HORIZON), len(KNOTS), len(DIST), STATES, 3):
            raise ValueError("Invalid table")
        return table


# Entry gate and price selection
AUDIT = "screened unsupported invalid nonpositive thin passed min_net_bp min_margin_bp entry_orders reduce_orders displaced sum_fill_prob sum_pred_bp".split()


def counters():
    result = np.zeros(len(AUDIT))
    result[6:8] = np.inf
    return result


@njit(cache=False)
def lookup(table, ms, i, s, sign, fee, taker):
    # Interpolate P(hit) and E[return * hit], then condition on a hit.
    if not KNOTS[0] <= ms <= KNOTS[-1]:
        return np.nan, np.nan, np.inf
    u = np.searchsorted(KNOTS, ms)
    p, g, c = table[u, i, s]
    if ms != KNOTS[u]:
        z = (ms - KNOTS[u - 1]) / (KNOTS[u] - KNOTS[u - 1])
        pp, gg, cc = table[u - 1, i, s]
        mass = z * p + (1.0 - z) * pp
        if not mass > 0:
            return np.nan, np.nan, np.inf
        g = (z * p * g + (1.0 - z) * pp * gg) / mass
        c = z * c + (1.0 - z) * cc
        p = mass
    # Conservative gate assumes an aggressive exit on every hypothetical hit.
    cost = fee*(2.0+sign*g/1e4) if fee == taker else fee + taker*(1.0+sign*g/1e4)
    return p, g - cost, c


@njit(cache=False)
def choose(
    table,
    estimated,
    sign,
    tick,
    b,
    a,
    width,
    bucket,
    imb,
    move,
    fee,
    buffer,
    valid,
    audit,
    available, taker, relax,
):
    # A-S determines the minimum distance. Search the next three distinct ticks on the ladder.
    mid = 0.5 * (b + a)
    cell = state(bucket, imb, move, sign)
    best = np.zeros((2, 4))
    used = 0
    last = -1.0
    for i in range(np.searchsorted(DIST, width), len(DIST)):
        price = price_at(b, a, mid, tick, sign, i)
        if price <= 0.0 or abs(price - last) < 0.5 * tick:
            continue
        # Use exactly the canonical ladder index used at fit time after rounding.
        canonical = i
        while (
            canonical > 0
            and abs(price - price_at(b, a, mid, tick, sign, canonical - 1)) < tick * 0.5
        ):
            canonical -= 1
        last = price
        audit[0] += 1
        used += 1
        prob, net, safety = lookup(table, estimated, canonical, cell, sign, fee, taker)
        margin = net - safety - buffer
        if not np.isfinite(safety) or safety < 0:
            audit[1] += 1
        elif (
            not valid
            or not (0 < prob <= 1)
            or not np.isfinite(net)
            or not np.isfinite(margin)
        ):
            audit[2] += 1
        elif net <= 0.0 and not relax:
            audit[3] += 1
        elif margin <= 0.0 and not relax:
            audit[4] += 1
        else:
            audit[5] += 1
            audit[6] = min(audit[6], net)
            audit[7] = min(audit[7], margin)
            value = prob * margin if margin > 0 else 1e-14 * prob
            if value > best[0, 0]:
                for j in range(4):
                    best[1, j] = best[0, j]
                best[0, 0] = value
                best[0, 1] = price
                best[0, 2] = prob
                best[0, 3] = net
            elif value > best[1, 0]:
                best[1, 0] = value
                best[1, 1] = price
                best[1, 2] = prob
                best[1, 3] = net
        if used == 3:
            break
    if available == 1:
        best[1, :] = 0
    elif best[1, 0] > 0 and sign * (best[0, 1] - best[1, 1]) < 0:
        for j in range(4):
            best[0, j], best[1, j] = best[1, j], best[0, j]
    return best

# Chronological inventory, FIFO fills and strict execution
CAPITAL = 50_000.0
SKEW_UNIT = 10000.
DAILY_STOP = 250.

LIMITS = [5, 10, 15, 20, 25]

FEES = [0.0, 0.25, 1.0, 2.0]

MODES = ["strict", "queue", "stochastic"]

FIELDS = "rounds submitted rejected accepted first_level second_level expired partial executed_orders fills queue_fills iocs lots cycles peak_lots peak_cost max_mark gross funding turnover ioc_turn buys sells gamma_mean gamma_sd gamma_min gamma_max gamma_floor gamma_ceiling stopped age_exits cap_events mean_entry_ms mean_hold_ms max_hold_ms skipped_stale passed_ev max10min max1min max10sec".split()

TRACE = "signal_ms fill_ms kind level signed_steps price after_steps lots gross_cash turnover funding".split()


@njit(cache=False)
def dynamic_gamma(risk, n, limit, tox):
    signal = risk + 1.5 * n / limit + 2.0 * (tox - 0.5) - 1.0
    return 0.01 + 0.59 / (1.0 + np.exp(-max(-15.0, min(15.0, signal))))


@njit(cache=False)
def learned_gamma(excursion, toxicity, n, limit):
    # Excursion is a supervised risk proxy. Preferences are unobserved.
    risk = min(0.995, max(0.005, excursion))
    score = np.log(risk / (1.0 - risk)) + 1.5 * n / limit + toxicity - 0.5
    return 0.01 + 0.59 / (1.0 + np.exp(-score))


@njit(cache=False)
def adaptation(prob, adverse, exit_cost, net):
    if not np.isfinite(net) or net <= 0.0:
        return 0.0
    confidence = min(1.0, np.sqrt(max(0.0, prob) * 100.0))
    edge = 0.5 + 0.5 * np.tanh(net / 3.0)
    return (
        (0.3 + 0.7 * edge)
        * (0.6 + 0.4 * confidence)
        * (1.0 - 0.4 * adverse)
        / (1.0 + min(3.0, exit_cost))
    )


@njit(cache=False)
def adjustment(case, sign, j, feat, width, g, drift):
    # Negative distance means abstain on that side. No future observations.
    if case <= 2:
        return width
    pressure = sign * feat[j, 4]
    imbalance = sign * feat[j, 7]
    fast = sign * feat[j, 8]
    slow = sign * feat[j, 9]
    noise = feat[j, 10]
    if case == 3:
        return width + 1.25
    if case == 4:
        return max(width, 1.5 + (0.75 + g) * min(6.0, noise))
    if case == 5:
        return max(0.0, width - 2.5 * pressure - 0.5 * imbalance)
    if case == 6:
        if pressure < 0.10 or imbalance < 0.20 or fast < -0.25:
            return -1.0
        return max(0.0, width - 1.5 * pressure)
    if case == 7:
        if slow >= -max(1.5, 1.2 * noise) or imbalance < 0.15 or fast < -0.25:
            return -1.0
        return max(0.0, width - 0.5)
    if case == 8:
        if (
            noise > 1.25
            or abs(fast) > 0.75
            or abs(imbalance) > 0.90
            or abs(pressure) > 0.35
        ):
            return -1.0
        return width
    if case == 9:
        if imbalance < 0.65 or pressure <= 0.0 or slow < -0.5:
            return -1.0
        return 0.0
    if case == 10:
        if slow < max(1.0, noise) or fast < 0.2 or imbalance < 0.25 or pressure < 0.05:
            return -1.0
        return 0.0
    if case == 11 or case == 12:
        # Future liquidation value predicted conditional on a through fill.
        score = feat[j, 11 if sign == 1 else 12]
        threshold = 0.25 if case == 11 else 1.25
        if score < threshold:
            return -1.0
        return 0.0
    if case == 13:
        return width + 7.0
    if case == 14:
        return width + 14.0
    if case == 15:
        return width + feat[j, 15]
    raise ValueError("unknown strategy")


@njit(cache=False)
def match(print_qty, share, step, through, ahead, requested, remaining):
    # Available trade participation is shared by both price levels.
    eligible = print_qty if through else max(0.0, print_qty - ahead)
    units = min(remaining, requested, int(np.floor(share * eligible / step + 1e-9)))
    return units, 0.0 if through else max(0.0, ahead - print_qty)


@njit(cache=False)
def proposed_net(state, noise, c, d, sign, fee):
    raw = (
        state
        + c[5]
        + (c[0] + c[6]) * d
        + c[1] * np.log1p(d)
        + c[2] * max(0.0, d - 2.0)
        + c[3] * max(0.0, d - 7.0)
        + c[4] * d * noise
    )
    gross = c[7] + c[8] * (raw - c[7])
    return gross - fee * (2.0 + sign * gross / 1e4)

@njit(cache=False)
def screen(state, noise, c, audit, d, sign, fee, prob, valid):
    audit[0] += 1
    if not np.isfinite(c[9]) or c[9] < 0 or not np.isfinite(c[10]) or d > c[10] + 1e-6:
        audit[1] += 1
        return -np.inf
    value = proposed_net(state, noise, c, d, sign, fee)
    margin = value - c[9] - c[11]
    if (
        not valid
        or not np.isfinite(value)
        or not np.isfinite(margin)
        or not (0.0 < prob <= 1.0)
    ):
        audit[2] += 1
    elif value <= 0.0:
        audit[3] += 1
    elif margin <= 0.0:
        audit[4] += 1
    else:
        audit[5] += 1
        audit[6] = min(audit[6], value)
        audit[7] = min(audit[7], margin)
        return value
    return -np.inf

@njit(cache=False)
def apply_funding(events, cursor, until, ts, obs, pos, step, carry):
    # Process only events already reached. Funding precedes fills at the same ms.
    while cursor < len(events) and events[cursor, 0] <= until:
        event_ms, rate = events[cursor, 0], events[cursor, 1]
        if pos != 0 and rate != 0.0:
            # Proxy: most recent public grid midpoint available by settlement.
            k = np.searchsorted(ts, event_ms - 150.0, side="right") - 1
            if k < 0 or not obs[k, 0] < event_ms:
                raise ValueError("No causal funding quote for open inventory")
            mid = (obs[k, 1] + obs[k, 3]) * 0.5
            if not np.isfinite(mid) or mid <= 0.0:
                raise ValueError("Invalid funding midpoint")
            carry -= rate * pos * step * mid
        cursor += 1
    return cursor, carry


@njit(cache=False, nogil=True)
def replay(
    ts,
    obs,
    venue,
    off,
    pt,
    px,
    qty,
    side,
    feat,
    tab,
    kappa,
    funding,
    rand,
    tick,
    step,
    limit,
    mode,
    fee,
    policy=0,
    log=False,
    stop_loss=250.0,
    clip=10000.0,
    age_limit=3000,
    case=0,
    flat_cache=None,
    edge_state=None,
    latency_state=None,
    variant=0, taker=0.25, budget=50000., share=0.10, dynamic_size=False,
):
    # 4 gates the original neural score, 5 replaces it with a quote-specific estimate.
    # policy 0 adaptive AS, 1 fixed gamma, 2 expected-edge screen, 3 signal-free AS control
    assert (
        0 < limit <= 25
        and 0 < clip <= CAPITAL / limit
        and 0 <= mode <= 2
        and kappa > 0
        and fee >= 0
    )
    if policy == 6:
        if (
            latency_state is None
            or flat_cache is not None
            or edge_state is not None
            or mode != 0
            or not 1 <= case <= 15
        ):
            raise ValueError("Latency-aware decision requires a strict uncached replay")
        est, real, curve, tally, buffer = latency_state
        if (
            len(est) != len(ts)
            or len(real) != len(ts)
            or curve.shape != (4, 16, 90, 3)
            or len(tally) != 13
            or not np.isfinite(buffer)
            or buffer < 0
        ):
            raise ValueError("Invalid clock or curve")
        if feat.shape[1] != 32 or not np.isfinite(fee):
            raise ValueError("Invalid inputs")
        for ii in range(len(ts)):
            if not (175.0 <= est[ii] <= 225.0 and 175.0 <= real[ii] <= 225.0) or (
                ii > 0 and ts[ii] - ts[ii - 1] < 300
            ):
                raise ValueError("Clock crosses a decision boundary")
    if policy == 4 and flat_cache is not None:
        raise ValueError("Screened decisions require an uncached path")
    if policy == 5:
        if edge_state is None or flat_cache is not None or not 1 <= case <= 15:
            raise ValueError("Missing gate or incompatible cache")
        proj, noise, cfg, audit = edge_state
        if (
            proj.shape != (len(ts), 2)
            or noise.shape != proj.shape
            or len(cfg) != 12
            or len(audit) != 10
            or not np.isfinite(cfg[11])
            or cfg[11] < 0
        ):
            raise ValueError("Invalid gate inputs")
    units = np.zeros(limit, np.int64)
    prices = np.zeros(limit)
    opened = np.zeros(limit, np.int64)
    ids = np.full(limit, -1, np.int64)
    req = np.zeros(4, np.int64)
    orig = np.zeros(4, np.int64)
    price = np.zeros(4)
    ahead = np.zeros(4)
    ledger = np.empty((len(pt) * 2 + len(ts) if log else 0, 11))
    n = pos = rounds = orders = rejects = front = back = expired = partial = traded = (
        fills
    ) = qfills = iocs = added = closed = cycles = 0
    peak_n = peak_cost = peak_mark = buy = sell = gross = turn = entry = carry = (
        ioc_turn
    ) = 0.0
    gsum = g2 = 0.0
    gmin = 1.0
    gmax = 0.0
    gf = gc = lat = hold = longest = age_hits = cap_hits = stale = evskip = 0
    stop = drain = False
    last_used = -1
    # 0 original, 1 fixed gamma, 2 ungated, 3 symmetric, 4 AS reference,
    # 5 relax sign and margin tests on supported prices only.
    direct = variant in (2,3,4)
    simple = variant in (3,4)
    assert 0 < budget <= CAPITAL and 0 < share <= .1 and taker >= fee
    norm = SKEW_UNIT  # Common notional unit across all policies and ceilings.
    demand = 0.
    depth_binds = room_binds = 0
    tokens = 6.0
    max600 = max60 = max10 = c600 = c60 = c10 = 0
    bound = np.full(4,fee)
    high = np.zeros(4)
    dd = np.zeros(4)
    lows = np.zeros(4)
    funding_cursor = 0
    # Compute fee sensitivities on the same path. Driver replays any binding stop or fee-aware decision separately.
    for j in range(len(ts)):
        s = ts[j]
        if j and s - ts[j - 1] < 251:
            raise ValueError("overlapping intervals")
        decision = s + 175
        arrival = float(s + 200)
        prior = float(ts[j - 1] + 200)
        if policy == 6 and latency_state is not None:
            # No private result can change this round's quotes.
            decision = s + 150
            arrival = s + latency_state[1][j]
            prior = ts[j - 1] + latency_state[1][j - 1]
        endday = (s + (225 if policy == 6 else 200)) % 86400000 >= 86340000
        if (endday or stop) and pos == 0:
            break
        tokens = min(6.0, tokens + 2.4)
        if j and arrival // 600000 != prior // 600000:
            c600 = 0
        if j and arrival // 60000 != prior // 60000:
            c60 = 0
        if j and arrival // 10000 != prior // 10000:
            c10 = 0
        tm, b, u, a, v = obs[j]
        vt, vb, vu, va, vv = venue[j]
        fresh = 25 < s + 175 - tm <= 500
        assert not np.isfinite(vt) or vt < arrival
        if funding_cursor < len(funding) and funding[funding_cursor, 0] <= decision:
            funding_cursor, carry = apply_funding(
                funding, funding_cursor, decision, ts, obs, pos, step, carry
            )
        if pos and fresh:
            mtm = gross + carry + pos * step * (b if pos > 0 else a)
            peak_mark = max(peak_mark, abs(pos) * step * (a + b) * 0.5)
            for f in range(4):
                y = mtm - (turn * bound[f] + ioc_turn * (taker-fee)) / 1e4
                high[f] = max(high[f], y)
                dd[f] = max(dd[f], high[f] - y)
                lows[f] = min(lows[f], y)
            if mtm - (turn * fee + ioc_turn * (taker-fee)) / 1e4 <= -stop_loss:
                stop = True
        if n and not drain and decision - opened[0] >= age_limit:
            drain = True
            age_hits += 1
        if n == limit:
            cap_hits += 1
        active = stop or drain or endday
        count = 0
        if active:
            if not pos:
                break
            if not np.isfinite(vt) or vt <= last_used or arrival - vt > 1000:
                continue
            amount = min(
                abs(pos), int(np.floor((vu if pos > 0 else vv) * share / step + 1e-9))
            )
            if not amount:
                continue
            last_used = vt
            begin = -1
            end = 0
            count = 1
            req[:] = 0
            orig[:] = 0
        else:
            if not fresh or feat[j, 0] == 0:
                stale += 1
                continue
            # Cache only exact outcomes of FLAT quotes with no possible print
            # at or through the inner posted price, even with zero queue ahead.
            # Local to one strategy, tape, feature set and clip. Never used for screening.
            cached = -1
            if flat_cache is not None and n == 0 and tokens >= 2:
                cached = 0 if tokens < 4 else 1
                value = flat_cache[j, cached, 0]
                if value > 0.0:
                    g = value
                    gsum += g
                    g2 += g * g
                    gmin = min(gmin, g)
                    gmax = max(gmax, g)
                    gf += int(g <= 0.011)
                    gc += int(g >= 0.599)
                    rounds += 1
                    nf = int(flat_cache[j, cached, 1])
                    nb = int(flat_cache[j, cached, 2])
                    nr = int(flat_cache[j, cached, 3])
                    count = nf + nb
                    rejects += nr
                    front += nf
                    back += nb
                    orders += count
                    expired += count - nr
                    tokens -= count
                    c10 += count
                    c60 += count
                    c600 += count
                    max10 = max(max10, c10)
                    max60 = max(max60, c60)
                    max600 = max(max600, c600)
                    continue
            mid = (a + b) * 0.5
            ib = int(feat[j, 1])
            ia = int(feat[j, 2])
            risk = feat[j, 3]
            # Source-fitted variance in squared basis points over 1.2s. Inventory in 10k reference lots.
            variance = min(100.0, 0.5 * (tab[ib, 0, 1] + tab[ia, 0, 1]))
            drift = max(-2.0, min(2.0, 0.5 * (tab[ib, 0, 0] - tab[ia, 0, 0])))
            tox = 0.5 * (tab[ib, 0, 3] + tab[ia, 0, 3])
            g = dynamic_gamma(risk, n, limit, tox)
            if policy in (4, 5, 6) and not simple:
                # Average active sides after undoing directional signs.
                ibid = feat[j, 19] >= 0.0
                iask = feat[j, 27] >= 0.0
                if ibid or iask:
                    x = 16 if ibid else 24
                    y = 24 if iask else 16
                    rv = 0.5 * (feat[j, x] + feat[j, y])
                    sb = 1.0 if ibid else -1.0
                    sa = -1.0 if iask else 1.0
                    ofi = 0.5 * (sb * feat[j, x + 1] + sa * feat[j, y + 1])
                    move = 0.5 * (sb * feat[j, x + 2] + sa * feat[j, y + 2])
                    tox = 0.5 * (feat[j, x + 4] + feat[j, y + 4])
                    excursion = 0.5 * (feat[j, x + 7] + feat[j, y + 7])
                    g = learned_gamma(excursion, tox, n, limit)
                    variance = min(100.0, 0.5 * (variance + rv * rv))
                    drift = max(-2.0, min(2.0, 0.5 * (drift + move) + 0.25 * ofi))
            if variant==1 or simple or policy == 1 or policy == 3:
                g = 0.17
            if simple or policy == 3:
                variance = 1.0
                drift = 0.0
            r = drift - max(-6.0, min(6.0, (pos * step * mid / norm) * g * variance))
            half = 0.5 * g * variance + np.log1p(g / (1.0 if simple else kappa)) / g
            gsum += g
            g2 += g * g
            gmin = min(gmin, g)
            gmax = max(gmax, g)
            gf += int(g <= 0.011)
            gc += int(g >= 0.599)
            rounds += 1
            remaining = limit - n
            # At most two new lots per side. Reverse quotes on existing inventory cannot increase it.
            # Outer level is quoted only when both sides can be refreshed in budget.
            levels = 2 if tokens >= 4 else 1
            if tokens < 2:
                continue
            for l in range(4):
                req[l] = 0
                orig[l] = 0
                ahead[l] = 0.0
            prev_front = front
            prev_back = back
            prev_rejects = rejects
            for h in range(2):
                sign = 1 if h == 0 else -1
                bucket = ib if h == 0 else ia
                reducing = sign * pos < 0
                if not simple and policy in (4, 5, 6) and not reducing and feat[j, 19 + 8 * h] < 0.0:
                    continue
                if not reducing and remaining == 0:
                    continue
                width = 1.25 if variant==3 else half - sign * r
                if not simple and policy != 3:
                    width += max(0.0, tab[bucket, 0, 3] - 0.5) * 1.5
                width = max(0.0, min(12.0, width))
                if reducing:
                    width = 0.0
                    if case == 2 and decision - opened[0] < 8000:
                        basis = entry / (abs(pos) * step)
                        # Closing a long means sell (sign -1), and vice versa.
                        target = basis * (1.0 - sign * 1.5e-4)
                        width = max(0.0, sign * (mid - target) * 1e4 / mid)
                elif case and not simple:
                    width = adjustment(case, sign, j, feat, width, g, drift)
                    if width < 0.0:
                        continue
                depth = u if h == 0 else v
                if not direct and policy == 6 and latency_state is not None and not reducing:
                    est, real, curve, tally, buffer = latency_state
                    before = tally[0] - tally[5]
                    valid = True
                    for c in (0, 1, 2, 4, 5, 7):
                        if not np.isfinite(feat[j, 16 + 8 * h + c]):
                            valid = False
                    choices = choose(
                        curve,
                        est[j],
                        sign,
                        tick,
                        b,
                        a,
                        width,
                        bucket,
                        feat[j, 7],
                        feat[j, 8],
                        fee,
                        buffer,
                        valid,
                        tally,
                        min(levels, remaining), taker, variant==5,
                    )
                    evskip += int(tally[0] - tally[5] - before)
                for lev in range(levels):
                    if (reducing and lev > 0) or (not reducing and lev >= remaining):
                        continue
                    l = 2 * lev + h
                    dist = width + lev * max(1.5, half)
                    raw = mid * (1.0 - sign * dist / 1e4)
                    p = (
                        np.floor(min(b, raw) / tick + 1e-9) * tick
                        if sign == 1
                        else np.ceil(max(a, raw) / tick - 1e-9) * tick
                    )
                    if lev and (sign * (price[h] - p) < tick * 0.5):
                        p = price[h] - sign * tick
                    if not direct and policy == 6 and latency_state is not None and not reducing:
                        if choices[lev, 0] <= 0.0:
                            continue
                        p = choices[lev, 1]
                    price[l] = p
                    if p <= 0:
                        continue
                    w = abs(p - mid) * 1e4 / mid
                    col = (
                        0
                        if w < 0.5
                        else 1
                        if w < 1.5
                        else 2
                        if w < 3
                        else 3
                        if w < 6
                        else 4
                        if w < 10
                        else 5
                    )
                    if reducing:
                        order = abs(pos)
                    else:
                        hitprob = tab[bucket, col, 2]
                        expected = hitprob * (
                            tab[bucket, col, 4]
                            - tab[bucket, col, 5]
                            - 2 * fee
                            - 0.25 * tab[bucket, col, 6]
                        )
                        if policy == 2 and (expected <= 0 or tab[bucket, col, 7] < 25):
                            evskip += 1
                            continue
                        # A quote can exceed displayed size. Actual fills are capped by observed trades.
                        factor = (0.35 + 0.65 * min(1.0, depth * mid / 10000.0)) * (
                            1.0 - 0.75 * n / limit
                        )
                        if not simple and policy != 3:
                            factor *= max(0.15, 1.0 - 0.65 * tab[bucket, col, 3]) / (
                                1.0 + g
                            )
                        if policy in (4, 5, 6) and not direct:
                            col0 = 16 + 8 * h
                            edge_bp = feat[j, col0 + 6]
                            if policy == 4 and (
                                not np.isfinite(edge_bp) or edge_bp <= 0.0
                            ):
                                evskip += 1
                                continue
                            if policy == 5 and edge_state is not None:
                                proj, noise, cfg, audit = edge_state
                                valid = True
                                for colx in range(8):
                                    if colx != 6 and not np.isfinite(
                                        feat[j, col0 + colx]
                                    ):
                                        valid = False
                                edge_bp = screen(
                                    proj[j, h],
                                    noise[j, h],
                                    cfg,
                                    audit,
                                    w,
                                    sign,
                                    fee,
                                    feat[j, col0 + 3],
                                    valid,
                                )
                                if not edge_bp > 0.0:
                                    evskip += 1
                                    continue
                            probability = feat[j, col0 + 3]
                            if policy == 6 and latency_state is not None:
                                probability = choices[lev, 2]
                                edge_bp = choices[lev, 3]
                                if variant == 5:
                                    edge_bp = max(1e-9,edge_bp)
                                assert edge_bp > 0.0
                            factor *= adaptation(
                                probability,
                                feat[j, col0 + 4],
                                feat[j, col0 + 5],
                                edge_bp,
                            )
                        dollars = min(
                            clip * factor / (1 + lev),
                            max(0.0, CAPITAL - max(entry, abs(pos) * step * mid)) * 0.5,
                        )
                        if dynamic_size:
                            # Reserve room for two entry levels even if they both fill.
                            # Public side depth only. Two levels together <= share of displayed depth.
                            room = max(0.,budget-max(entry,abs(pos)*step*mid))*.5
                            depth_cap = .5*share*depth*mid
                            depth_binds += int(depth_cap < min(room,dollars))
                            room_binds += int(room < min(depth_cap,dollars))
                            dollars = min(dollars,room,depth_cap)
                        order = int(np.floor(dollars / (step * max(mid, p)) + 1e-9))
                    if order <= 0:
                        continue
                    if not reducing:
                        demand += order * step * p
                    if policy == 5 and edge_state is not None:
                        edge_state[3][9 if reducing else 8] += 1
                    if policy == 6 and latency_state is not None:
                        latency_state[3][9 if reducing else 8] += 1
                        if not reducing:
                            if not direct:
                                latency_state[3][11] += choices[lev, 2]
                                latency_state[3][12] += choices[lev, 3]
                    count += 1
                    if lev:
                        back += 1
                    else:
                        front += 1
                    if (sign == 1 and p >= va - 1e-10) or (
                        sign == -1 and p <= vb + 1e-10
                    ):
                        rejects += 1
                        continue
                    req[l] = order
                    orig[l] = order
                    # Touch eligibility only when the activation BBO actually shows our price.
                    best = vb if sign == 1 else va
                    ahead[l] = np.inf
                    if mode and abs(best - p) < tick * 0.01:
                        ahead[l] = (vu if sign == 1 else vv) * (
                            1.0 if mode == 1 else rand[j, h]
                        )
            orders += count
            begin = off[j]
            end = off[j + 1]
            if cached >= 0 and flat_cache is not None:
                if (not (req[0] + req[2]) or feat[j, 13] > price[0] + 1e-9) and (
                    not (req[1] + req[3]) or feat[j, 14] < price[1] - 1e-9
                ):
                    flat_cache[j, cached, 0] = g
                    flat_cache[j, cached, 1] = front - prev_front
                    flat_cache[j, cached, 2] = back - prev_back
                    flat_cache[j, cached, 3] = rejects - prev_rejects
                    end = begin
        tokens -= count
        c10 += count
        c60 += count
        c600 += count
        max10 = max(max10, c10)
        max60 = max(max60, c60)
        max600 = max(max600, c600)
        for i in range(begin, end):
            if active:
                stamp = arrival
                sgn = -1 if pos > 0 else 1
                available = amount
                h = 0
            else:
                sgn = -side[i]
                h = 0 if sgn == 1 else 1
                if req[h] + req[h + 2] == 0:
                    continue
                stamp = pt[i]
                assert arrival < stamp < arrival + 200
                available = int(np.floor(qty[i] * share / step + 1e-9))
            for lev in range(1 if active else 2):
                l = 2 * lev + h
                if active:
                    p = vb if pos > 0 else va
                    take = amount
                    iocs += 1
                    ioc_turn += take * step * p
                    kind = 2
                else:
                    if not req[l]:
                        continue
                    p = price[l]
                    diff = sgn * (p - px[i])
                    through = diff > 1e-9
                    if not through and (
                        diff < -1e-9 or mode == 0 or not np.isfinite(ahead[l])
                    ):
                        continue
                    take, ahead[l] = match(
                        qty[i], share, step, through, ahead[l], req[l], available
                    )
                    if not take:
                        continue
                    available -= take
                    req[l] -= take
                    kind = 0 if through else 1
                    qfills += int(not through)
                # Settle on inventory held before this passive fill or IOC.
                if funding_cursor < len(funding) and funding[funding_cursor, 0] <= stamp:
                    funding_cursor, carry = apply_funding(
                        funding, funding_cursor, stamp, ts, obs, pos, step, carry
                    )
                signed = sgn * take
                value = signed * step * p
                if signed > 0:
                    buy += value
                else:
                    sell -= value
                gross -= value
                turn += abs(value)
                rem = take
                if pos * signed < 0:
                    while n and rem:
                        sub = min(rem, units[0])
                        units[0] -= sub
                        rem -= sub
                        entry -= sub * step * prices[0]
                        if units[0] == 0:
                            hold += stamp - opened[0]
                            longest = max(longest, stamp - opened[0])
                            closed += 1
                            n -= 1
                            for z in range(n):
                                units[z] = units[z + 1]
                                prices[z] = prices[z + 1]
                                ids[z] = ids[z + 1]
                                opened[z] = opened[z + 1]
                    if n == 0:
                        cycles += 1
                        drain = False
                        entry = 0.0
                if rem:
                    assert not active
                    oid = 4 * j + l
                    slot = n
                    for z in range(n):
                        if ids[z] == oid:
                            slot = z
                            break
                    if slot == n:
                        assert n < limit
                        units[n] = 0
                        prices[n] = p
                        ids[n] = oid
                        opened[n] = stamp
                        lat += stamp - s
                        n += 1
                        added += 1
                    units[slot] += rem
                    entry += rem * step * p
                pos += signed
                assert (pos == 0) == (n == 0) and entry <= budget + 0.01
                peak_n = max(peak_n, n)
                peak_cost = max(peak_cost, entry)
                peak_mark = max(peak_mark, abs(pos) * step * p)
                mark = gross + carry + pos * step * p
                for f in range(4):
                    y = mark - (turn * bound[f] + ioc_turn * (taker-fee)) / 1e4
                    high[f] = max(high[f], y)
                    dd[f] = max(dd[f], high[f] - y)
                    lows[f] = min(lows[f], y)
                if mark - (turn * fee + ioc_turn * (taker-fee)) / 1e4 <= -stop_loss:
                    stop = True
                if log:
                    ledger[fills, 0] = s
                    ledger[fills, 1] = stamp
                    ledger[fills, 2] = kind
                    ledger[fills, 3] = lev
                    ledger[fills, 4] = signed
                    ledger[fills, 5] = p
                    ledger[fills, 6] = pos
                    ledger[fills, 7] = n
                    ledger[fills, 8] = gross
                    ledger[fills, 9] = turn
                    ledger[fills, 10] = carry
                fills += 1
        if not active:
            for l in range(4):
                if orig[l] > 0:
                    expired += int(req[l] == orig[l])
                    partial += int(0 < req[l] < orig[l])
                    traded += int(req[l] < orig[l])
    if n or pos:
        raise ValueError("Unresolved inventory at UTC close")
    assert (
        added == closed
        and orders == rejects + expired + traded
        and abs(sell - buy - gross) < 0.001
    )
    ng = max(rounds, 1)
    gm = gsum / ng
    ret = np.array(
        [
            float(rounds),
            orders,
            rejects,
            orders - rejects,
            front,
            back,
            expired,
            partial,
            traded,
            fills,
            qfills,
            iocs,
            closed,
            cycles,
            peak_n,
            peak_cost,
            peak_mark,
            gross,
            carry,
            turn,
            ioc_turn,
            buy,
            sell,
            gm,
            np.sqrt(max(0.0, g2 / ng - gm * gm)),
            gmin if rounds else 0.0,
            gmax,
            gf,
            gc,
            int(stop),
            age_hits,
            cap_hits,
            lat / max(1, added),
            hold / max(1, added),
            longest,
            stale,
            evskip,
            max600,
            max60,
            max10,
        ]
    )
    return ret, dd, lows, ledger[:fills], demand, depth_binds, room_binds


# Two-sided candidate inputs
CASES = tuple(range(1, 16))

HORIZONS = np.array([x // 300 + 1 for x in AGE], np.int64)

BASE_FEE = 0.25


@njit(cache=False)
def proposals(o, ft, table, k, tick, case, sign):
    """Baseline inner price at flat inventory. A skipped side has price zero."""
    p = np.zeros(len(o))
    for j in range(len(o)):
        if ft[j, 0] == 0 or (case == 15 and not np.isfinite(ft[j, 15])):
            continue
        b = o[j, 1]
        a = o[j, 3]
        mid = (a + b) * 0.5
        ib, ia = int(ft[j, 1]), int(ft[j, 2])
        bucket = ib if sign == 1 else ia
        v = min(100.0, 0.5 * (table[ib, 0, 1] + table[ia, 0, 1]))
        drift = max(-2.0, min(2.0, 0.5 * (table[ib, 0, 0] - table[ia, 0, 0])))
        tox = 0.5 * (table[ib, 0, 3] + table[ia, 0, 3])
        g = dynamic_gamma(ft[j, 3], 0, 5, tox)
        half = 0.5 * g * v + np.log1p(g / k) / g
        w = max(
            0.0,
            min(12.0, half - sign * drift + max(0.0, table[bucket, 0, 3] - 0.5) * 1.5),
        )
        w = adjustment(case, sign, j, ft, w, g, drift)
        if w < 0.0:
            continue
        raw = mid * (1.0 - sign * w / 1.0e4)
        p[j] = (
            np.floor(min(b, raw) / tick + 1.0e-9) * tick
            if sign == 1
            else np.ceil(max(a, raw) / tick - 1.0e-9) * tick
        )
    return p


def network_inputs(
    z, fam, src, aux=AUX, legacy=LEGACY, ranges=None
):
    c = context(z)
    rows = [design(z, c, fam, src, sign) for sign in [1, -1]]
    ok = rows[0][1] & rows[1][1]
    x = np.stack([np.where(ok[:, None], r[0], 0.0) for r in rows], axis=1)
    score = predict_scores(z, c, src, fam, legacy)
    if ranges is None:
        ranges = np.zeros((len(c), 2))
    ft, tab, k = extended(z, src, fam, aux, c, ranges, score)
    ft[:, 0] = ok
    ft = np.column_stack((ft, tail_width(z)))
    return x, ft, tab, k

# Reference controller and side-specific predictions
ROOT = CONTROLLERS


def cpu_model(a, f, root=ROOT):
    path = root / f"{f}_{a}.npz"
    if (
        digest(path)
        != json.loads(path.with_suffix(".json").read_text())["numeric_sha256"]
    ):
        raise ValueError("Unexpected inference checkpoint")
    with np.load(path, allow_pickle=False) as params:
        return dict(params)


def reference_encode(x, w):
    h = np.clip((x.reshape(-1, 16) - w["mean"][:16]) / w["scale"][:16], -6.0, 6.0)
    for k in ["encoder.0", "encoder.2"]:
        h = h @ w[k + ".weight"].T + w[k + ".bias"]
        h /= 1.0 + np.exp(-np.clip(h, -80.0, 80.0))
    return h


@njit(cache=False)
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-max(-60.0, min(60.0, x))))


@njit(cache=False)
def positive(x):
    return max(0.0, x) + np.log1p(np.exp(-abs(x)))


@njit(cache=False)
def score_side(o, ft, tab, k, tick, case, sign, latent, weight, mu, sd, fee, dst, save):
    price = proposals(o, ft, tab, k, tick, case, sign)
    col = 16 if sign == 1 else 24
    side = 0 if sign == 1 else 1
    raw = np.empty(8)
    for j in range(len(o)):
        if price[j] <= 0:
            dst[j, col + 3] = -1.0
            continue
        mid = (o[j, 1] + o[j, 3]) * 0.5
        delta = max(
            -6.0, min(6.0, (np.log1p(abs(price[j] / mid - 1.0) * 1.0e4) - mu) / sd)
        )
        i = 2 * j + side
        for r in range(8):
            t = weight[r, 17] + delta * weight[r, 16]
            for u in range(16):
                t += weight[r, u] * latent[i, u]
            raw[r] = t
        gross = raw[6] * 3.0
        dst[j, col] = positive(raw[0])
        dst[j, col + 1] = np.tanh(raw[1])
        dst[j, col + 2] = raw[2]
        dst[j, col + 3] = sigmoid(raw[3])
        dst[j, col + 4] = sigmoid(raw[4])
        dst[j, col + 5] = positive(raw[5])
        dst[j, col + 6] = gross - fee * (2.0 + sign * gross / 1.0e4)
        dst[j, col + 7] = sigmoid(raw[7])
        if len(save):
            save[j, side] = price[j]


def score_case(o, ft, table, k, tick, case, latent, w, fee=0.25, save=None):
    if not 1 <= case <= 15:
        raise ValueError("Invalid case")
    if fee < 0.0:
        raise ValueError("Invalid fee")
    if save is None:
        save = np.empty((0, 2))
    head = w["common"] + w["heads"][case - 1]
    out = np.zeros((len(o), 32))
    out[:, :16] = ft
    if case == 15:
        out[:, 0] *= np.isfinite(ft[:, 15])
    for sign in [1, -1]:
        score_side(
            o,
            ft,
            table,
            k,
            tick,
            case,
            sign,
            latent,
            head,
            w["mean"][16],
            w["scale"][16],
            float(fee),
            out,
            save,
        )
    return out

@torch.inference_mode()
def encode(x, w):
    if DEVICE == "cpu":
        return reference_encode(x, w)
    rows = x.reshape(-1, 16)
    result = np.empty_like(rows, dtype=np.result_type(x.dtype, w["mean"].dtype))
    dtype = torch.float64 if result.dtype == np.float64 else torch.float32
    params = {
        k: torch.as_tensor(v, device=DEVICE, dtype=dtype)
        for k, v in w.items()
        if k.startswith("encoder.") or k in ("mean", "scale")
    }

    def calculate(size):
        for i in range(0, len(rows), size):
            z = torch.as_tensor(rows[i : i + size], device=DEVICE, dtype=dtype)
            h = ((z - params["mean"][:16]) / params["scale"][:16]).clamp(-6, 6)
            for layer in ("encoder.0", "encoder.2"):
                h = F.linear(h, params[layer + ".weight"], params[layer + ".bias"])
                h = h / (1 + torch.exp((-h).clamp(-80, 80)))
            result[i : i + size] = h.cpu().numpy()
        return result

    adaptive_step(len(rows), ENCODER_BATCH, calculate, lambda: None)
    np.testing.assert_allclose(
        result[:1024], reference_encode(rows[:1024], w), rtol=5e-5, atol=1e-6
    )
    return result

# Funding and order timing
def funding_for(a, d, ts):
    import fcntl
    root = HOME / "funding"
    root.mkdir(exist_ok=True, parents=True)
    with (root / f"{a}-{d[:7]}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return locked_funding(a, d, ts)


def locked_funding(a, d, ts):
    root = HOME / "funding"
    root.mkdir(exist_ok=True, parents=True)
    f = root / f"{a}USDT-fundingRate-{d[:7]}.zip"
    for suffix in [".CHECKSUM", ""]:
        path = Path(str(f) + suffix)
        if not path.exists():
            url = f"https://data.binance.vision/data/futures/um/monthly/fundingRate/{a}USDT/{path.name}"
            tmp = path.with_suffix(".tmp_download")
            if not DOWNLOAD:
                raise FileNotFoundError(path)
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url, timeout=30) as response, tmp.open("wb") as fp:
                        shutil.copyfileobj(response, fp)
                    if suffix:
                        checksum = tmp.read_text().split()[0]
                        if len(checksum) != 64:
                            raise ValueError("Invalid funding checksum")
                        int(checksum, 16)
                    elif digest(tmp) != Path(str(f)+".CHECKSUM").read_text().split()[0]:
                        raise ValueError("Invalid funding archive checksum")
                    tmp.replace(path)
                    break
                except (OSError, ValueError, IndexError):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
    assert digest(f) == Path(str(f) + ".CHECKSUM").read_text().split()[0]
    df = pd.read_csv(f)
    start = pd.Timestamp(d, tz="UTC").value // 10**6
    # Keep actual millisecond event times. Do not snap them to a decision.
    t = pd.to_numeric(df["calc_time"], errors="raise").to_numpy(dtype=np.float64)
    r = pd.to_numeric(df["last_funding_rate"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(t).all() or np.any(t != np.floor(t)):
        raise ValueError(f"Invalid funding timestamp in {f}")
    keep = (t >= start) & (t < start + 86400000)
    events = np.column_stack((t[keep], r[keep]))
    if not len(events) or not np.isfinite(events).all():
        raise ValueError(f"Missing or invalid funding for {a} {d}")
    events = events[np.argsort(events[:, 0])]
    if np.any(np.diff(events[:, 0]) <= 0):
        raise ValueError(f"Duplicate funding timestamp for {a} {d}")
    return np.ascontiguousarray(events)



def inputs(z, delay):
    keys = "ts obs venue off pt px qty side".split()
    args = tuple(z[k] for k in keys)
    t, o, v, off, pt, *_ = args
    assert np.all(np.diff(t) == 300) and off[-1] == len(pt)
    assert np.all((o[:, 0] < t + 150) | np.isnan(o[:, 0])) and np.all(
        (v[:, 0] < t + delay) | np.isnan(v[:, 0])
    )
    return args

# Reconcile actual costs and gate decisions
def run_case(
    args,
    feat,
    tab,
    k,
    rates,
    rand,
    a,
    case,
    model,
    expected,
    actual,
    fee=0.25,
    limit=5,
    buffer=0.05,
    log=False, taker=None, variant=0, budget=50000., share=.1, dynamic_size=False, loss=DAILY_STOP,
):
    if taker is None: taker=fee
    assert loss in (50.,125.,250.)
    clip = budget/limit if dynamic_size else 10000.
    if fee not in FEES or limit not in LIMITS:
        raise ValueError("Unsupported fee or limit")
    h = np.flatnonzero(HORIZON == AGE[case] // 300 + 1).item()
    audit = counters()
    state = expected, actual, model[h], audit, buffer
    values, dd, low, trace, demand, db, rb = replay(
        *args,
        feat,
        tab,
        k,
        rates,
        rand,
        TICKS[a],
        STEPS[a],
        limit,
        0,
        float(fee),
        6,
        log,
        float(loss),
        float(clip),
        AGE[case],
        case,
        None,
        None,
        state, int(variant), float(taker), float(budget), float(share), bool(dynamic_size),
    )
    record = dict(zip(FIELDS, values, strict=True))
    record["ev_skips"] = record.pop("passed_ev")
    audit[10] = audit[5] - audit[8]
    if (
        audit[0] != audit[1:6].sum()
        or (variant not in (2,3,4) and audit[10] < 0)
        or (variant!=5 and audit[6] <= 0)
        or (variant!=5 and audit[7] <= 0)
        or audit[8] + audit[9] != record["submitted"]
        or audit[0] - audit[5] != record["ev_skips"]
    ):
        raise ArithmeticError("Entry audit failed")
    if variant in (2,3,4):
        audit[:8]=np.nan
        audit[10:]=np.nan
    audit[~np.isfinite(audit)] = np.nan
    record.update(zip(AUDIT, audit, strict=True))
    record.update(
        policy=NAMES[case],
        mode="strict",
        limit=limit,
        fee_bp=fee,
        buffer_bp=buffer,
        skew_unit=SKEW_UNIT, stop_loss_usdt=loss, clip=clip, taker_bp=taker, inventory_ceiling=budget, share=share,
        requested_entry_usdt=demand, depth_binds=db, room_binds=rb,
        drawdown=dd[FEES.index(fee)],
        low=low[FEES.index(fee)],
        fees=(record["turnover"]*fee + record["ioc_turn"]*(taker-fee))/10000,
        ioc_fees=record["ioc_turn"]*taker/10000,
    )
    record["net"] = record["gross"] + record["funding"] - record["fees"]
    return record, trace

CASE = NAMES.index("wider")


def prepare_models():
    stamp = HOME / "trained.json"
    if not stamp.exists() or json.loads(stamp.read_text()) != {
        "key": cfg.key,
        "dates": DS,
        "clock": digest(HOME / "deployment_clock.json"),
    }:
        raise RuntimeError("Complete notebook 02 before backtesting.")
    return {(f, a): load_model(cfg, f, a) for a in ASSETS for f in FAMILIES}

def load_source(source, date):
    key = f"{FAMILY}_{source}"
    curve = load_execution_model(source, FAMILY, date, CURVES)
    controller = cpu_model(source, FAMILY, CONTROLLERS)
    left = json.loads((CONTROLLERS / f"{key}.json").read_text())
    right = json.loads((CURVES / f"{key}.json").read_text())
    if any(left[k] != right[k] for k in ("source", "family", "train", "validation")):
        raise ValueError(f"Incompatible checkpoints for {key}")
    return controller, curve


def prepare_quote_inputs(grid, source, target, controller):
    x, public, table, kappa = network_inputs(grid, FAMILY, source, AUX, LEGACY)
    hidden = encode(x, controller)
    del x
    return public, table, kappa, hidden


def quote_inputs(grid, target, controller, prepared, fee):
    public, table, kappa, hidden = prepared
    features = score_case(
        grid["obs"],
        public,
        table,
        kappa,
        TICKS[target],
        CASE,
        hidden,
        controller,
        fee,
    )
    return features, table, kappa

def preflight(check_dates):
    """Run in a fresh process before dispatch. No market archives are downloaded."""
    import pyarrow.parquet as pq
    import matplotlib.pyplot
    from IPython.display import display
    if not __debug__:
        raise RuntimeError("Disable PYTHONOPTIMIZE so integrity assertions run.")
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Two working CUDA GPUs are required. Check nvidia-smi and PyTorch.")
    for i in range(2):
        sample = torch.ones(8, device=f"cuda:{i}")
        if sample.sum().item() != 8:
            raise RuntimeError(f"CUDA arithmetic failed on {i}")
        print("GPU", i, torch.cuda.get_device_name(i), "free GiB", round(torch.cuda.mem_get_info(i)[0]/2**30,1))
    disk_guard()
    if DS["test"] != dates("2023-12-31", "2024-03-30"):
        raise ValueError("Test period differs from audited calendar.")
    profile = json.loads((HOME/"deployment_clock.json").read_text())
    models = prepare_models()
    if profile["meta"]["run"] != cfg.key or profile["meta"]["params"] != DEFAULT:
        raise RuntimeError("Unexpected deployment clock")
    hashes = []
    for a in ASSETS:
        for f in FAMILIES:
            key = f"{f}_{a}"
            for p in (cfg.model(f,a)/"model.json", CONTROLLERS/f"{key}.npz", CURVES/f"{key}.json"):
                hashes.append(digest(p))
            cpu_model(a,f,CONTROLLERS)
            load_execution_model(a,f,DS["test"][0],CURVES)
            for folder in (CONTROLLERS, CURVES):
                m = json.loads((folder/f"{key}.json").read_text())
                if m["train"] != [d for d in DS["train"] if d != "2023-11-21"] or m["validation"] != VALID:
                    raise ValueError(f"Unexpected dates for {folder}/{key}")
            with np.load(AUX/f"{key}.npz") as aux:
                for field in ("table","k","rv_med","rv_scale","flow_med","flow_scale"):
                    if not np.isfinite(aux[field]).all():
                        raise ValueError(f"Nonfinite auxiliary parameter {key}/{field}")
            if lgb.Booster(model_file=str(LEGACY/f"{key}.txt")).feature_name()!=CONDITIONAL_FEATURES:
                raise ValueError(f"Invalid conditional model {key}")
            if key not in profile["models"]:
                raise ValueError(f"Missing latency profile {key}")
    if hashes != profile["meta"]["hashes"]:
        raise ValueError("Model fingerprints differ from the deployment profile.")
    schedule(32,profile,DS["test"][0],ASSETS[0])
    print("All six model sets, training dates and latency profile passed.")
    problems = []
    for a,d in product(ASSETS,check_dates):
        try:
            folder = location(a,d)
            info = json.loads((folder/"info.json").read_text())
            if (info["asset"],info["date"])!=(a,d):
                raise ValueError("Wrong asset/date metadata")
            pf = pq.ParquetFile(folder/"features.parquet")
            required = set("t qt bid ask bq aq flow mass sign qty matched ready".split())
            if pf.metadata.num_rows!=info["rows"] or required.difference(pf.schema.names):
                raise ValueError("Feature row count or schema mismatch")
            with np.load(folder/"book.npz") as z:
                if not {"ts","ids"}.issubset(z.files):
                    raise ValueError("Missing trigger arrays")
            for sub,kind,field in [("raw","bookTicker","book_sha256"),("prints","trades","prints_sha256")]:
                path = HOME/sub/f"{a}USDT-{kind}-{d}.zip"
                if not path.is_file() or not zipfile.is_zipfile(path):
                    raise ValueError(f"Missing or truncated {path}")
                if Path(str(path)+".CHECKSUM").read_text().split()[0]!=info[field]:
                    raise ValueError(f"Checksum metadata mismatch for {path}")
        except Exception as err:
            problems.append(f"{a} {d} {err}")
    if problems:
        report = HOME/"replay_logs"/"input_errors.txt"
        report.write_text("\n".join(problems))
        raise RuntimeError(f"{len(problems)} incomplete asset-days. See {report}\n"+"\n".join(problems[:8]))
    print(len(check_dates)*len(ASSETS),"asset-days passed structural checks. Full archive hashes are checked during replay.")
    offsets = np.arange(150,86400000-450,STEP)
    for a,d in product(ASSETS,check_dates):
        try:
            ts = pd.Timestamp(d,tz="UTC").value//10**6 + offsets
            funding_for(a,d,ts)
        except Exception as err:
            raise RuntimeError(f"Check funding archive for {a} {d}: {err}") from err
    print("Funding data passed for selected days.",flush=True)


