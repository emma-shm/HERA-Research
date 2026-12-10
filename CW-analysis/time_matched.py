"""
Std-across-scintillators vs mean-across-scintillators 2D histograms, built from the single
time-corrected CSV (Top_Middle_Bottom_mapped.csv).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ============================== Config ==============================
DATA_DIR    = './Data'
CSV_FP      = f'{DATA_DIR}/May_31st_Flight/Top_Middle_Bottom_mapped.csv'
RESULTS_DIR = './Results/May31st_Flight'

SENSORS = ["Top", "Middle", "Bottom"]      # order = scint1..scintN; use ["Top", "Middle"] for CW1&2
MPVs    = {"Top": 56.78344621184912, "Middle": 57.002885606912805, "Bottom": 54.6370444867040}  # mV

NOISE_THRESHOLD = 0.1     # MIP; keep events whose mean MIP >= this (same cut as two_dimensional_histograms)
WINDOW_S   = 0.004        # half-width (s) of the pairing window around the tracked offset
CONTROL_SHIFTS = (0.25, -0.25, 0.5, -0.5)   # s; windows moved off the real offset to estimate accidentals
CHUNK_S    = 200.0        # time chunk (s) used to track the clock offset
SEARCH_S   = 0.3          # search range (+/- s) for the offset peak
NBINS      = 50
RANGE_X = RANGE_Y = None  # e.g. (0, 8) to fix the MIP plot range

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================== Coincidence finding ==============================
def _pair_offsets(a, b, w):
    """All (b - a) differences with |b - a| <= w (a, b sorted)."""
    lo, hi = np.searchsorted(b, a - w), np.searchsorted(b, a + w)
    parts = [b[l:h] - a[i] for i, (l, h) in enumerate(zip(lo, hi)) if h > l]
    return np.concatenate(parts) if parts else np.array([])


def track_offset(ref, other, chunk=CHUNK_S, search=SEARCH_S, binw=0.0025, min_sig=5.0):
    """
    Offset of `other` relative to `ref` vs time. In each time chunk, histogram all pair
    offsets within +/-search; the coincidence peak sits on a flat accidental background.
    Returns (times, offsets) for chunks where the peak is significant.
    """
    edges = np.arange(-search, search + binw, binw)
    cen = 0.5 * (edges[1:] + edges[:-1])
    ts, offs = [], []
    for t0 in np.arange(ref.min(), ref.max(), chunk):
        sel = (ref >= t0) & (ref < t0 + chunk)
        if sel.sum() < 30:
            continue
        h, _ = np.histogram(_pair_offsets(ref[sel], other, search), bins=edges)
        hs = np.convolve(h, np.ones(3) / 3, mode='same')
        bg = np.median(h)
        if (hs.max() - bg) / np.sqrt(bg + 1) < min_sig:
            continue
        pk = cen[hs.argmax()]
        m = np.abs(cen - pk) < 0.01                       # centroid refinement of the peak
        w = np.clip(h[m] - bg, 0, None)
        ts.append(ref[sel].mean())
        offs.append((cen[m] * w).sum() / w.sum() if w.sum() > 0 else pk)
    ts, offs = np.array(ts), np.array(offs)
    med = pd.Series(offs).rolling(5, center=True, min_periods=1).median().values
    ok = np.abs(offs - med) < 0.02                        # drop outlier chunks
    return ts[ok], offs[ok]


def nearest_within(expected, other, w):
    """For each expected time, index of the nearest `other` event within +/-w, else -1."""
    i = np.clip(np.searchsorted(other, expected), 1, len(other) - 1)
    left, right = other[i - 1], other[i]
    j = np.where(np.abs(expected - left) <= np.abs(right - expected), i - 1, i)
    return np.where(np.abs(other[j] - expected) <= w, j, -1)


def build_coincident_df(csv_fp, sensors=SENSORS, mpvs=MPVs, w=WINDOW_S, shift=0.0):
    """
    One row per coincident event (a Top event paired with a partner in every other scint).
    Columns mirror the original master_df: SiPM_scints_avg(_MIP), SiPM_scints_std(_MIP), ...
    shift != 0 offsets the pairing window by `shift` seconds -> an accidental-rate control.
    """
    df = pd.read_csv(csv_fp).dropna(subset=["Time[s]"])
    ev = {s: df[df.Sensor == s].sort_values("Time[s]").reset_index(drop=True) for s in sensors}
    t = {s: ev[s]["Time[s]"].to_numpy() for s in sensors}

    # chain: scint1 -> scint2 -> scint3 ..., each link's offset tracked separately
    idx = {sensors[0]: np.arange(len(t[sensors[0]]))}
    cur_t = t[sensors[0]]
    keep = np.ones(len(cur_t), bool)
    link_info = {}
    for a, b in zip(sensors[:-1], sensors[1:]):
        ts, off = track_offset(t[a], t[b])
        link_info[(a, b)] = (ts, off)
        t_a = t[a][idx[a]]
        expected = t_a + np.interp(t_a, ts, off) + (shift if a == sensors[0] else 0.0)
        j = nearest_within(expected, t[b], w)
        keep &= j >= 0
        idx[b] = j
    # keep only rows matched in every link
    rows = {s: idx[s][keep] for s in sensors}

    out = pd.DataFrame({"Absolute Timer (S)": t[sensors[0]][rows[sensors[0]]]})
    mv_cols, mip_cols = [], []
    for k, s in enumerate(sensors, start=1):
        mv = ev[s]["SiPM[mV]"].to_numpy()[rows[s]]
        out[f"SiPM_mV_scint{k}"] = mv
        out[f"SiPM_MIP_scint{k}"] = mv / mpvs[s]
        mv_cols.append(f"SiPM_mV_scint{k}"); mip_cols.append(f"SiPM_MIP_scint{k}")
    out["SiPM_scints_avg"]     = out[mv_cols].mean(axis=1)
    out["SiPM_scints_std"]     = out[mv_cols].std(axis=1, ddof=1)
    out["SiPM_scints_avg_MIP"] = out[mip_cols].mean(axis=1)
    out["SiPM_scints_std_MIP"] = out[mip_cols].std(axis=1, ddof=1)
    return out, link_info


# ============================== Plotting ==============================
def heatmap2d(H, xe, ye, xlabel, ylabel, title, fp, tick_step=None):
    """Draw a 2D count grid in the style of the original: linear counts, Inferno, black background."""
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_facecolor('black')
    m = ax.pcolormesh(xe, ye, H.T, cmap='inferno', vmin=0)
    fig.colorbar(m, ax=ax, label='Counts')
    if tick_step:
        ax.xaxis.set_major_locator(MultipleLocator(tick_step))
        ax.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    fig.savefig(fp, dpi=150, bbox_inches='tight')
    plt.close(fig)


def hist_pair(real, controls, x, y, nbins=NBINS, rng_x=None, rng_y=None):
    """Real-coincidence grid and mean accidental grid on identical bin edges."""
    xe = np.linspace(*(rng_x or (0, float(real[x].max()))), nbins + 1)
    ye = np.linspace(*(rng_y or (0, float(real[y].max()))), nbins + 1)
    H = np.histogram2d(real[x], real[y], bins=[xe, ye])[0]
    Hc = np.mean([np.histogram2d(c[x], c[y], bins=[xe, ye])[0] for c in controls], axis=0)
    return H, Hc, xe, ye


# ============================== Run ==============================
n = len(SENSORS)
label = '&'.join(str(i) for i in range(1, n + 1))

master_df, links = build_coincident_df(CSV_FP)
controls = [build_coincident_df(CSV_FP, shift=s)[0] for s in CONTROL_SHIFTS]
acc = np.mean([len(c) for c in controls])
print(f"CW{label} coincident events: {len(master_df)}")
print(f"  expected accidentals (mean of {len(controls)} shifted-window controls): {acc:.0f} "
      f"-> ~{acc/max(len(master_df),1)*100:.0f}% of the sample; estimated true coincidences ~{len(master_df)-acc:.0f}")

# offset-tracking diagnostic
fig, ax = plt.subplots(figsize=(10, 4))
for (a, b), (ts, off) in links.items():
    ax.plot(ts, off * 1e3, 'o-', ms=3, label=f"{b} - {a}")
ax.set_xlabel('Time [s]'); ax.set_ylabel('Clock offset [ms]'); ax.legend(); ax.grid(alpha=.3)
ax.set_title('Tracked inter-scintillator clock offsets')
fig.savefig(os.path.join(RESULTS_DIR, 'offset_tracking.png'), dpi=150, bbox_inches='tight')
plt.close(fig)

# noise cut on the mean amplitude (same cut as two_dimensional_histograms)
min_mv = NOISE_THRESHOLD * np.mean([MPVs[s] for s in SENSORS])
cuts = {"MIP": ("SiPM_scints_avg_MIP", "SiPM_scints_std_MIP", NOISE_THRESHOLD, "MIP-normalized", "MIP", RANGE_X, RANGE_Y, None),
        "mV":  ("SiPM_scints_avg",     "SiPM_scints_std",     min_mv,          "raw mV",         "mV",  (0, 320), (0, 220), 50)}

for key, (xc, yc, thr, desc, unit, rx, ry, step) in cuts.items():
    real = master_df[master_df[xc] >= thr]
    ctls = [c[c[xc] >= thr] for c in controls]
    H, Hc, xe, ye = hist_pair(real, ctls, xc, yc, rng_x=rx, rng_y=ry)
    xl, yl = f"Mean across {n} scints [{unit}]", f"Std across {n} scints [{unit}]"
    suffix = "" if key == "MIP" else "_mV"
    heatmap2d(H, xe, ye, xl, yl,
              f"CW{label} coincidence: cross-scint spread vs. mean ({desc})\n(N={int(H.sum())} events)",
              os.path.join(RESULTS_DIR, f"density_heatmap{suffix}.png"), step)
    heatmap2d(np.clip(H - Hc, 0, None), xe, ye, xl, yl,
              f"CW{label} coincidence, accidentals subtracted ({desc})\n(~{H.sum()-Hc.sum():.0f} true events)",
              os.path.join(RESULTS_DIR, f"density_heatmap{suffix}_accsub.png"), step)
    print(f"[{key}] {int(H.sum())} events above threshold, ~{Hc.sum():.0f} accidental")