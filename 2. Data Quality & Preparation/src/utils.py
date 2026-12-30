"""
new_utils.py
------------
Builds the CGM datasets and multilabel day/night sequences for
Replace, AIDE and Granada, and exports them as parquet files to the
__pycache__ folder next to this file.

Pipeline per source:
    1. Load + standardize raw data (DatasetLoader)
    2. remove_extra_readings   -> drops readings that break the sampling pattern
    3. fill_cgm_gaps           -> linear interpolation of short gaps
    4. get_sequences_multilabel_labels -> week t (X) / week t+1 (targets)

Outputs (per source), written to OUTPUT_DIR. Nothing else is cached:
every run reads the raw files and every consumer reads these parquet files.
    <Source>_clean.parquet          readings after remove_extra_readings,
                                    before interpolation (id, ts, gl)
    <Source>_cgm.parquet            readings after interpolation (id, ts, gl)
    <Source>_sequences_<thr>.parquet one row per sequence, one file per
                                    threshold in THRESHOLDS (e.g. _70, _54)
    <Source>_preprocessing.parquet  one row: rows loaded / removed / interpolated

Usage:
    python new_utils.py                      # builds all sources
    python new_utils.py Replace AIDE         # builds only the ones listed

    or from Python:
    from new_utils import build_source, build_all
"""

import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit


# =============================================================================
# CONFIGURATION
# =============================================================================

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "datasets"

_BASE = (r"C:\Users\Mosqu\universidadean.edu.co"
         r"\MAIRA ALEJANDRA GARCIA JARAMILLO - ML_Analitica_Diabetes")

SOURCES = {
    "Replace": {
        "loader": "get_replace",
        "raw_path": _BASE + r"\REPLACE-BG Dataset-79f6bdc8-3c51-4736-a39f-c4c0f71d45e5"
                            r"\Data Tables\HDeviceCGM.txt",
        "sampling_rate": 5,
    },
    "AIDE": {
        "loader": "get_aide",
        # Two files: Dexcom CGM + Tandem pump CGM, merged and deduplicated
        "raw_path": {
            "dexcom": _BASE + r"\AIDE T1D\Data Tables\AIDEDeviceCGM.txt",
            "tandem": _BASE + r"\AIDE T1D\Data Tables\AIDETandemCGMDATAGXB.txt",
        },
        "sampling_rate": 5,
    },
    "Granada": {
        "loader": "get_granada",
        "raw_path": _BASE + r"\Dataset T1D Granada\T1DiabetesGranada\Glucose_measurements.csv",
        "sampling_rate": 15,   # native 15-min sampling
    },
}

# Hypoglycemia thresholds (mg/dL): one set of sequences per threshold
THRESHOLDS = [70, 54]

# Sequence / label parameters (shared by all sources)
SEQ_PARAMS = {
    "days_week": 7,
    "target_duration": 15,
}

# remove_extra_readings tolerance (minutes)
EXTRA_TOL_MIN = 1.0

# fill_cgm_gaps: only gaps shorter than this (minutes) are interpolated
FILL_MAX_GAP = 30.0


# =============================================================================
# 1. LOADING
# =============================================================================

class DatasetLoader:
    def _clean_and_standardize(self, df, id_col, ts_col, gl_col):
        """Standardizes columns and applies 40-400 mg/dL clinical filter."""
        df = df[[id_col, ts_col, gl_col]].copy()
        df.columns = ['id', 'ts', 'gl']

        df['ts'] = pd.to_datetime(df['ts'], errors='coerce')

        # Clinical filtering (Removing extreme outliers/errors)
        df = df[(df['gl'] >= 40) & (df['gl'] <= 400)]

        return df.dropna().sort_values(['id', 'ts'])

    def get_replace(self, raw_path):
        print("Processing raw Replace data...")
        MasterDF = pd.read_csv(raw_path, sep='|', header=0, low_memory=False)
        MasterDF = MasterDF[MasterDF['RecordType'] == 'CGM']
        MasterDF['Today'] = datetime.today().date()
        MasterDF['Date'] = MasterDF['Today'] + pd.to_timedelta(MasterDF['DeviceDtTmDaysFromEnroll'], unit='d')
        MasterDF['DeviceTm'] = MasterDF.DeviceTm.astype('str')
        MasterDF['DeviceTm'] = MasterDF['DeviceTm'].str[:-2] + '00'
        MasterDF['DateTime'] = MasterDF.Date.astype('str') + ' ' + MasterDF.DeviceTm
        MasterDF['DateTime'] = pd.to_datetime(MasterDF.DateTime, format='%Y-%m-%d %H:%M:%S')

        df = self._clean_and_standardize(MasterDF, 'PtID', 'DateTime', 'GlucoseValue')
        df = df.drop_duplicates(subset=['ts', 'id']).reset_index(drop=True)

        return df

    def get_aide(self, raw_path):
        """raw_path: dict with the 'dexcom' and 'tandem' file paths."""
        print("Processing raw AIDE data (Dexcom + Tandem)...")

        # --- Dexcom ---
        dexcom = pd.read_csv(raw_path["dexcom"], sep='|', header=0, low_memory=False)
        dexcom = dexcom[dexcom['RecordType'] == 'CGM']
        dexcom['DateTime'] = pd.to_datetime(dexcom['DataDtTm'], errors='coerce')
        dexcom = self._clean_and_standardize(dexcom, 'PtID', 'DateTime', 'GlucValue')

        # --- Tandem ---
        tandem = pd.read_csv(raw_path["tandem"], sep='|', header=0, low_memory=False)
        status = pd.to_numeric(tandem['glucoseValueStatus'], errors='coerce')
        tandem['GlucoseValue'] = pd.to_numeric(tandem['currentGlucoseDisplayValue'],
                                               errors='coerce')
        tandem = tandem[(status == 0) & (tandem['GlucoseValue'] != 0)]
        tandem['DateTime'] = pd.to_datetime(tandem['DataDtTm'], errors='coerce')
        tandem = self._clean_and_standardize(tandem, 'PtID', 'DateTime', 'GlucoseValue')

        # --- Merge + deduplicate by patient and timestamp ---
        df = pd.concat([dexcom, tandem], ignore_index=True)
        n_merged = len(df)
        df = df.drop_duplicates(subset=['id', 'ts'], keep='first')

        print(f"AIDE: Dexcom {len(dexcom):,} + Tandem {len(tandem):,} = {n_merged:,} rows; "
              f"duplicates removed {n_merged - len(df):,}; final {len(df):,}")

        return df.sort_values(['id', 'ts']).reset_index(drop=True)

    def get_granada(self, raw_path):
        print("Processing raw Granada data...")
        MasterDF = pd.read_csv(raw_path, sep=',', header=0, low_memory=False)
        MasterDF['DateTime'] = (MasterDF.Measurement_date.astype('str') + ' '
                                + MasterDF.Measurement_time.astype('str'))
        MasterDF['DateTime'] = pd.to_datetime(MasterDF.DateTime, format='%Y-%m-%d %H:%M:%S')

        df = self._clean_and_standardize(MasterDF, 'Patient_ID', 'DateTime', 'Measurement')

        return df


# =============================================================================
# 2. REMOVE EXTRA READINGS
# =============================================================================

@njit
def _keep_mask(ids, ts_ns, min_gap_ns):
    n = len(ids)
    keep = np.zeros(n, dtype=np.bool_)
    last_id = -1
    last_kept = 0
    for i in range(n):
        if ids[i] != last_id:
            keep[i] = True
            last_id = ids[i]
            last_kept = ts_ns[i]
        elif ts_ns[i] - last_kept >= min_gap_ns:
            keep[i] = True
            last_kept = ts_ns[i]
    return keep


def remove_extra_readings(df, id_col='id', ts_col='ts', interval_min=5, tol_min=1.0):
    """Drop readings that arrive less than (interval - tol) minutes after the
    last kept reading of the same patient. Gaps (missing data) are left untouched."""
    df = df.sort_values([id_col, ts_col], kind='mergesort').reset_index(drop=True)
    min_gap = int(pd.Timedelta(minutes=interval_min - tol_min).value)
    mask = _keep_mask(pd.factorize(df[id_col])[0],   # integer codes (Granada ids are strings)
                      df[ts_col].to_numpy().astype('datetime64[ns]').view('int64'),
                      min_gap)
    print(f'remove_extra_readings: removed {(~mask).sum():,} of {len(df):,} rows '
          f'({(~mask).mean():.2%})')
    return df.loc[mask].reset_index(drop=True)


# =============================================================================
# 3. FILL GAPS
# =============================================================================

def fill_cgm_gaps(df, id_col="id", time_col="ts", glucose_col="gl",
                  distance_col="distance", min_gap=5.0, max_gap=30.0,
                  target_spacing=5.0, spacing="even"):
    """
    Insert linearly interpolated readings inside gaps where
    min_gap < distance < max_gap, per patient.

    spacing="even" : n = round(gap/5) - 1 points, evenly spaced, so no
                     awkward remainder (a 12-min gap becomes 6 + 6).
    spacing="grid" : strict 5-min steps from the left point; the last
                     interval absorbs the remainder (12 -> 5 + 5 + 2).

    Returns (filled_df, summary). Adds an `interpolated` flag column and
    recomputes `distance_col` from the timestamps.
    """
    def _dist(d):
        return d.groupby(id_col)[time_col].diff().dt.total_seconds().div(60)

    d = df.copy()
    d[time_col] = pd.to_datetime(d[time_col])
    d = d.sort_values([id_col, time_col]).reset_index(drop=True)
    d["interpolated"] = False

    t = d[time_col].values.astype("datetime64[ns]")
    g = d[glucose_col].values.astype(float)
    pid = d[id_col].values

    # candidate gaps: same patient, right size, both endpoints non-null
    same = pid[:-1] == pid[1:]
    gap = (t[1:] - t[:-1]) / np.timedelta64(1, "m")
    ok = ~np.isnan(g[:-1]) & ~np.isnan(g[1:])
    idx = np.flatnonzero(same & (gap > min_gap) & (gap < max_gap) & ok)

    def _finish(out):
        out[distance_col] = _dist(out)
        summary = pd.Series({
            "rows_before": int(len(df)),
            "rows_after": int(len(out)),
            "pct_interpolated": round(100 * out["interpolated"].mean(), 2),
        })
        return out

    if len(idx) == 0:
        return _finish(d)

    g0, g1, t0, gp = g[idx], g[idx + 1], t[idx], gap[idx]

    if spacing == "even":
        n = np.maximum(np.rint(gp / target_spacing).astype(int) - 1, 0)
        step = np.divide(gp, n + 1, out=np.zeros_like(gp), where=(n + 1) > 0)
    else:
        n = np.maximum(np.ceil(gp / target_spacing).astype(int) - 1, 0)
        step = np.full_like(gp, target_spacing)

    keep = n > 0
    idx, g0, g1, t0, gp, n, step = (a[keep] for a in (idx, g0, g1, t0, gp, n, step))

    if len(idx) == 0:
        return _finish(d)

    # expand: k-th new point inside each gap
    k = np.concatenate([np.arange(1, m + 1) for m in n])
    rep = np.repeat(np.arange(len(idx)), n)
    offset = k * step[rep]                          # minutes past the left point

    new_t = t0[rep] + (offset * 60 * 1e9).astype("timedelta64[ns]")
    frac = offset / gp[rep]
    new_g = g0[rep] + frac * (g1[rep] - g0[rep])    # linear interpolation

    new = pd.DataFrame({id_col: pid[idx][rep], time_col: new_t,
                        glucose_col: new_g, "interpolated": True})
    for c in d.columns:
        if c not in new.columns:
            new[c] = np.nan

    out = pd.concat([d, new[d.columns]], ignore_index=True)
    out = out.sort_values([id_col, time_col]).reset_index(drop=True)

    return _finish(out)


# =============================================================================
# 4. MULTILABEL SEQUENCES
# =============================================================================

def detect_events_by_week(
    p_data,
    week_idx,
    threshold=54,
    sampling_rate=5,
    target_duration=15,
    max_gap_min=None
):
    """
    Detect qualifying hypoglycemia events over a patient's full timeline and
    assign each one to the week(s) it belongs to.

    Event:
        glucose < threshold for at least target_duration consecutive MINUTES.
        A gap that was not interpolated (>= max_gap_min, default
        FILL_MAX_GAP) means there are no readings there, so it ends the run;
        the next low reading starts a new one.
        Duration = t_last - t_first + sampling_rate.

    Week-boundary rule (event crossing from week w into week w+1):
        - the part in w+1 qualifies on its own -> event in w+1
          (and also in w if the part in w qualifies on its own)
        - the part in w+1 does NOT qualify      -> event in w only
          (the week where it started), even if the part in w alone is short

    Day/night:
        Night 00:00-05:59, Day 06:00-23:59. A qualifying run can count as
        day, night or both. The hours used are those of the run's part inside
        the week it is assigned to; when the event is assigned to its start
        week only because the part in the next week was too short, the hours
        of the whole run are used.

    Args:
        p_data:   one patient's readings, sorted by ts.
        week_idx: week index of each row of p_data (same length).

    Returns:
        dict {week_index: [day_event_count, night_event_count]}
    """
    if max_gap_min is None:
        max_gap_min = FILL_MAX_GAP

    t = p_data["ts"].to_numpy().astype("datetime64[ns]").view("int64") / 6e10  # minutes
    is_low = p_data["gl"].to_numpy() < threshold
    hours = p_data["ts"].dt.hour.to_numpy()
    week_idx = np.asarray(week_idx)

    if not is_low.any():
        return {}

    # contiguous[i]: no un-interpolated gap between reading i-1 and reading i
    contiguous = np.r_[False, np.diff(t) < max_gap_min]
    prev_low = np.r_[False, is_low[:-1]]
    next_low = np.r_[is_low[1:], False]
    next_contig = np.r_[contiguous[1:], False]

    run_starts = np.flatnonzero(is_low & ~(prev_low & contiguous))
    run_ends = np.flatnonzero(is_low & ~(next_low & next_contig))

    def _duration(tt):
        return tt[-1] - tt[0] + sampling_rate

    counts = {}

    def _add(week, hrs):
        c = counts.setdefault(int(week), [0, 0])
        if np.any(hrs >= 6):
            c[0] += 1
        if np.any(hrs < 6):
            c[1] += 1

    for s, e in zip(run_starts, run_ends):
        tt = t[s:e + 1]
        if _duration(tt) < target_duration:
            continue

        wk = week_idx[s:e + 1]
        hrs = hours[s:e + 1]
        weeks = np.unique(wk)

        qualifies = {}
        for w in weeks:
            m = wk == w
            qualifies[w] = _duration(tt[m]) >= target_duration
            if qualifies[w]:
                _add(w, hrs[m])

        # Part in the last week too short -> event belongs to its start week
        if not qualifies[weeks[-1]] and not qualifies[weeks[0]]:
            _add(weeks[0], hrs)

    return counts


def multilabel_to_state_single(y_day, y_night):
    """
    Converts day/night multilabel target to 4-state label.

    State mapping:
        0 = no event       [0, 0]
        1 = day only       [1, 0]
        2 = night only     [0, 1]
        3 = day and night  [1, 1]
    """

    if y_day == 0 and y_night == 0:
        return 0
    elif y_day == 1 and y_night == 0:
        return 1
    elif y_day == 0 and y_night == 1:
        return 2
    elif y_day == 1 and y_night == 1:
        return 3
    else:
        raise ValueError(f"Invalid multilabel combination: y_day={y_day}, y_night={y_night}")


def get_sequences_multilabel_labels(
    data,
    name="Replace",
    threshold=54,
    days_week=7,
    sampling_rate=5,
    target_duration=15,
    max_gap_min=None
):
    """
    Multilabel sequence generation for Experiment 9.

    Events are detected with detect_events_by_week (time-based runs,
    week-boundary rule). max_gap_min: gaps this long or longer were not
    interpolated and end a low run (default FILL_MAX_GAP).

    X:
        CGM values from week t.

    Target:
        Events in week t+1.

    Multilabel target:
        Y_day   = 1 if at least one qualifying day event occurs in week t+1.
        Y_night = 1 if at least one qualifying night event occurs in week t+1.

    State mapping:
        Y_state = 0 -> no event       [0, 0]
        Y_state = 1 -> day only       [1, 0]
        Y_state = 2 -> night only     [0, 1]
        Y_state = 3 -> day and night  [1, 1]

    Also stores:
        Y_priority_3class:
            0 = no event
            1 = day event only
            2 = night-related event, including night only or day+night

        This is kept only for comparison with older experiments.
    """

    print(f"Generating multilabel day/night sequences for {name}...")

    df = data[(data["gl"] >= 40) & (data["gl"] <= 400)].copy()
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values(["id", "ts"])

    sequences = []

    expected_readings = int(days_week * 24 * 60 // sampling_rate)

    for pid, p_data in df.groupby("id"):
        p_data = p_data.sort_values("ts").copy()
        p_dates = p_data["ts"].dt.date.values

        current_start = p_dates.min()
        max_date = p_dates.max()

        # Week index of every reading (same weeks as the loop below)
        day_offset = (p_data["ts"].dt.normalize() - pd.Timestamp(current_start)).dt.days
        week_idx = (day_offset // days_week).to_numpy()

        # Events detected on the full timeline, assigned to weeks
        events_by_week = detect_events_by_week(
            p_data=p_data,
            week_idx=week_idx,
            threshold=threshold,
            sampling_rate=sampling_rate,
            target_duration=target_duration,
            max_gap_min=max_gap_min
        )
        y_week = 1   # index of the target week (week t+1)

        while current_start + pd.Timedelta(days=days_week * 2) < max_date:
            current_end = current_start + pd.Timedelta(days=days_week)
            next_end = current_end + pd.Timedelta(days=days_week)

            mask_x = (p_dates >= current_start) & (p_dates < current_end)
            mask_y = (p_dates >= current_end) & (p_dates < next_end)

            week_x = p_data[mask_x]
            week_y = p_data[mask_y]

            if (
                len(week_x) >= expected_readings * 0.7
                and len(week_y) >= expected_readings * 0.7
            ):
                day_event_count, night_event_count = events_by_week.get(y_week, [0, 0])

                y_day = int(day_event_count > 0)
                y_night = int(night_event_count > 0)

                y_multilabel = [y_day, y_night]

                y_state = multilabel_to_state_single(
                    y_day=y_day,
                    y_night=y_night
                )

                # Old 3-class priority label kept for comparison only.
                if y_day == 0 and y_night == 0:
                    y_priority_3class = 0
                elif y_night == 1:
                    y_priority_3class = 2
                else:
                    y_priority_3class = 1

                sequences.append({
                    "patient": pid,

                    "start": week_x["ts"].min(),
                    "end": week_x["ts"].max(),

                    "target_start": week_y["ts"].min(),
                    "target_end": week_y["ts"].max(),

                    # Experiment 9 multilabel targets
                    "Y_day": y_day,
                    "Y_night": y_night,
                    "Y_multilabel": y_multilabel,
                    "Y_state": y_state,

                    # Old-style 3-class label for comparison/backward compatibility
                    "Y": y_priority_3class,
                    "Y_priority_3class": y_priority_3class,

                    # Event counts
                    "day_event_count": day_event_count,
                    "night_event_count": night_event_count,

                    # Input week
                    "X": week_x["gl"].tolist(),
                    "L": len(week_x)
                })

            current_start = current_end
            y_week += 1

    print("Total sequences:", len(sequences))

    print("\nPriority 3-class distribution:")
    print(Counter([s["Y_priority_3class"] for s in sequences]))

    print("\nMultilabel 4-state distribution:")
    print(Counter([s["Y_state"] for s in sequences]))

    print("\nDay-event marginal distribution:")
    print(Counter([s["Y_day"] for s in sequences]))

    print("\nNight-event marginal distribution:")
    print(Counter([s["Y_night"] for s in sequences]))

    return sequences


# =============================================================================
# 5. BUILD + EXPORT
# =============================================================================

def build_source(name, output_dir=OUTPUT_DIR, loader=None):
    """Run the full pipeline for one source and write its parquet files."""
    cfg = SOURCES[name]
    sr = cfg["sampling_rate"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ {name} ({sr}-min) ================")

    # 1. Complete dataset
    loader = loader or DatasetLoader()
    df = getattr(loader, cfg["loader"])(cfg["raw_path"])
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values(["id", "ts"]).reset_index(drop=True)
    print("Loaded:", df.shape)
    n_loaded = len(df)

    # 2. Remove extra readings
    clean = remove_extra_readings(df, interval_min=sr, tol_min=EXTRA_TOL_MIN)
    clean = clean[["id", "ts", "gl"]]

    # 3. Fill gaps
    df = fill_cgm_gaps(clean, min_gap=float(sr), max_gap=FILL_MAX_GAP,
                       target_spacing=float(sr))
    df = df[["id", "ts", "gl"]]

    # 4. Sequences (one set per threshold)
    sequences = {
        thr: get_sequences_multilabel_labels(
            data=df,
            name=f"{name} ({thr} mg/dL)",
            sampling_rate=sr,
            threshold=thr,
            **SEQ_PARAMS,
        )
        for thr in THRESHOLDS
    }

    # 5. Export
    preprocessing = pd.DataFrame([{
        "source": name,
        "sampling_rate": sr,
        "rows_loaded": n_loaded,
        "extra_readings_removed": n_loaded - len(clean),
        "rows_before_interpolation": len(clean),
        "interpolated_rows_added": len(df) - len(clean),
        "rows_after_interpolation": len(df),
    }])

    outputs = {
        "clean": clean, #sin extra readings
        "cgm": df, # con interpolacion
        **{f"sequences_{thr}": pd.DataFrame(seqs)   #sequences con interpolacion y sin extra readings
           for thr, seqs in sequences.items()},
        "preprocessing": preprocessing, #sequences con datos adicionales de lo que quito y lo que quedo
    }
    print()
    for suffix, table in outputs.items():
        path = output_dir / f"{name}_{suffix}.parquet"
        table.to_parquet(path, engine="pyarrow", index=False)
        print(f"Wrote {path}")

    return df, sequences


def build_all(names=None, output_dir=OUTPUT_DIR):
    loader = DatasetLoader()
    for name in (names or SOURCES):
        build_source(name, output_dir=output_dir, loader=loader)


if __name__ == "__main__":
    build_all(sys.argv[1:] or None)
