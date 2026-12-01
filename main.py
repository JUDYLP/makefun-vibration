"""Vibration trend classification and onset estimation.

Reads one JSON case ({"timestamps": [...], "values": [...]}) per .in file from
MAKEFUN_INPUT_DIR and writes {"label": ..., "onset_time": ...} per .out file
to MAKEFUN_OUTPUT_DIR.  Python 3.13 standard library only, deterministic.

Method (all work in log space, budgets counted in readings, never wall clock):
  1. Split off low inactive "floor" readings at the largest multiplicative
     gap in the sorted values; the rest are the active readings.
  2. Rules A/B for insufficient_data use the active readings (glitches kept).
  3. For shape analysis, drop isolated glitches and short restart-transient
     runs (brief elevation that returns to the prior level).
  4. Bin the cleaned series (median + 80th percentile per bin, bins break at
     long time gaps) and scan splits with a piecewise model (constant pre,
     constant-or-linear post).  A separate window scan over the percentile
     profile finds spikes that rise and recover.
  5. Rule C: a clear upward tail departure with only 2-5 elevated readings
     and <7 days from its midpoint to the last active reading is
     insufficient_data.  Confirmed changes need >=6 pre-onset readings
     spanning >=10 days and >=7 post-onset readings spanning >=14 days.
  6. Onset is refined at reading level as the first crossing of a level
     between the pre baseline and the post level; the reported onset is the
     midpoint between the bracketing cleaned readings.
"""

import json
import math
import os
import statistics as st

LABELS_CHANGE = ("sustained_rise", "step_stable", "spike_recovery")


def med(xs):
    return st.median(xs)


def q80(xs):
    s = sorted(xs)
    return s[min(len(s) - 1, int(0.8 * (len(s) - 1) + 0.5))]


def active_indices(values):
    """Indices of active readings: split at the largest sorted-value gap."""
    n = len(values)
    sv = sorted(values)
    best = None
    for i in range(n - 1):
        if sv[i] <= 0:
            continue
        r = sv[i + 1] / sv[i]
        lc = i + 1
        if r > 2.0 and (lc <= 0.62 * n or (r > 4.0 and lc <= 0.85 * n)):
            if best is None or r > best[0]:
                best = (r, i)
    if best is None:
        return list(range(n))
    thr = math.sqrt(sv[best[1]] * sv[best[1] + 1])
    return [i for i, x in enumerate(values) if x > thr]


def clean_series(ta, va):
    """Drop isolated glitches and short restart-transient runs."""
    keep = []
    for j, x in enumerate(va):
        nb = va[max(0, j - 4):j] + va[j + 1:j + 5]
        if len(nb) >= 3:
            m = med(nb)
            if x > 3.5 * m or x < m / 3.5:
                continue
        keep.append(j)
    t2 = [ta[i] for i in keep]
    v2 = [va[i] for i in keep]
    drop = set()
    j = 0
    while j < len(v2):
        before = v2[max(0, j - 6):j]
        if len(before) >= 2:
            base = med(before)
            k = j
            while k < len(v2) and v2[k] > 1.35 * base:
                k += 1
            if 1 <= k - j <= 5:
                after = v2[k:k + 6]
                if len(after) >= 2 and med(after) < 1.25 * base:
                    drop.update(range(j, k))
                    j = k
                    continue
        j += 1
    keep2 = [i for n, i in enumerate(keep) if n not in drop]
    return [ta[i] for i in keep2], [va[i] for i in keep2]


def make_bins(tc, yc):
    """Bins of ~equal reading counts; a bin never spans a long time gap."""
    m = len(yc)
    per = max(5, m // 48)
    gaps = [tc[i + 1] - tc[i] for i in range(m - 1)]
    gmed = med(gaps) if gaps else 0.0
    gbreak = max(7.0, 4.0 * gmed)
    bins = []  # (t_med, y_med, y_q80, count, start_idx)
    start = 0
    for i in range(1, m + 1):
        close = False
        if i == m:
            close = True
        elif tc[i] - tc[i - 1] > gbreak and i - start >= 2:
            close = True
        elif i - start >= per:
            close = True
        if close:
            seg = yc[start:i]
            bins.append((med(tc[start:i]), med(seg), q80(seg), i - start, start))
            start = i
    return bins


def prefix(bins, key):
    out = [0.0]
    for b in bins:
        out.append(out[-1] + b[key] * b[3])
    return out


def classify(t, v):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    ai = active_indices(v)
    ta = [t[i] for i in ai]
    va = [v[i] for i in ai]
    # Rules A and B (active readings, glitches included).
    if len(ta) < 15 or ta[-1] - ta[0] < 14:
        return "insufficient_data", None
    tc, vc = clean_series(ta, va)
    m = len(tc)
    if m < 12:
        return "no_change", None
    yc = [math.log(x) for x in vc]
    bins = make_bins(tc, yc)
    nb = len(bins)
    if nb < 4:
        return "no_change", None
    C = [0]
    for b in bins:
        C.append(C[-1] + b[3])
    Y = prefix(bins, 1)
    Y2 = [0.0]
    for b in bins:
        Y2.append(Y2[-1] + b[1] * b[1] * b[3])
    TT = prefix(bins, 0)
    TY = [0.0]
    for b in bins:
        TY.append(TY[-1] + b[0] * b[1] * b[3])
    TT2 = [0.0]
    for b in bins:
        TT2.append(TT2[-1] + b[0] * b[0] * b[3])
    Q = prefix(bins, 2)

    def sse_const(a, b):
        c = C[b] - C[a]
        s = Y[b] - Y[a]
        return max(0.0, (Y2[b] - Y2[a]) - s * s / c)

    def sse_lin(a, b):
        c = C[b] - C[a]
        sx = TT[b] - TT[a]
        sy = Y[b] - Y[a]
        sxx = TT2[b] - TT2[a]
        sxy = TY[b] - TY[a]
        den = c * sxx - sx * sx
        if den <= 0:
            return sse_const(a, b)
        beta = (c * sxy - sx * sy) / den
        alpha = (sy - beta * sx) / c
        syy = Y2[b] - Y2[a]
        return max(0.0, syy - 2 * alpha * sy - 2 * beta * sxy
                   + alpha * alpha * c + 2 * alpha * beta * sx + beta * beta * sxx)

    def post_stats(k_idx):
        """Active readings at/after clean index k_idx: (count, span)."""
        t0 = tc[k_idx]
        cnt = 0
        first = None
        for x in ta:
            if x >= t0:
                if first is None:
                    first = x
                cnt += 1
        if cnt == 0:
            return 0, 0.0
        return cnt, ta[-1] - first

    def refine_onset(k_guess, pre_level, effect, frac, wide=False):
        """First raw index near k_guess whose next-5 mean crosses the level
        pre_level + frac*effect and stays near it for the next 5 readings;
        falls back to k_guess.  With wide=True (a rise, whose split point
        may sit well after the true onset) the search starts at the
        earliest confirmable index."""
        if effect <= 0:
            return k_guess
        thr = pre_level + frac * effect
        per = max(5, m // 48)
        lo = 6
        while lo < m - 5 and tc[lo - 1] - tc[0] < 10:
            lo += 1
        start = lo if wide else max(lo, k_guess - 3 * per)
        end = min(m - 5, k_guess + 3 * per)
        if end < start:
            return k_guess
        for k in range(start, end + 1):
            if med(yc[k:k + 5]) > thr:
                if k + 10 <= m:
                    nxt = med(yc[k + 5:k + 10])
                    if nxt <= thr - 0.15 * effect:
                        continue
                return k
        return k_guess

    def onset_time(k):
        if k <= 0:
            return tc[0]
        if k >= m:
            return tc[-1]
        return (tc[k - 1] + tc[k]) / 2.0

    def tail_c():
        """Rule C: clear upward tail departure, 2-5 elevated readings."""
        for j in range(2, 6):
            if m - j < 8:
                continue
            if med(yc[m - j:]) - med(yc[:m - j]) > 0.30:
                mid = (tc[m - j - 1] + tc[m - j]) / 2.0
                if ta[-1] - mid < 7:
                    return True
        return False

    # ---- spike scan over the q80 profile ---------------------------------
    spike = None  # (score, bin_start, bin_end)
    for i in range(nb):
        if C[i] < 6:
            continue
        lev_before = Q[i] / C[i]
        for j in range(i + 1, min(nb, i + max(2, nb // 2)) + 1):
            cin = C[j] - C[i]
            if cin < 3:
                continue
            caft = C[nb] - C[j]
            if caft < 5:
                continue
            lev_in = (Q[j] - Q[i]) / cin
            lev_after = (Q[nb] - Q[j]) / caft
            score = min(lev_in - lev_before, lev_in - lev_after)
            if spike is None or score > spike[0]:
                spike = (score, i, j)
    if spike and spike[0] > 0.30:
        _, bi, bj = spike
        k_guess = bins[bi][4]
        pre_seg = yc[max(0, k_guess - 20):k_guess]
        pre_level = q80(pre_seg) if pre_seg else Q[bi] / C[bi]
        peak = (Q[bj] - Q[bi]) / (C[bj] - C[bi])
        k = refine_onset(k_guess, pre_level, peak - pre_level, 0.35)
        cnt, span = post_stats(k)
        if cnt >= 7 and span >= 14:
            return "spike_recovery", onset_time(k)
        if 2 <= cnt <= 5 and tail_c():
            return "insufficient_data", None
        # Not confirmable as a spike; fall through to the split scan.

    # ---- split scan: constant pre, constant-or-linear post ----------------
    sse0 = sse_const(0, nb)
    best = None
    for b in range(1, nb):
        if C[b] < 6 or C[nb] - C[b] < 5:
            continue
        if bins[b - 1][0] - bins[0][0] < 10:
            continue
        sc = sse_const(0, b) + sse_const(b, nb)
        sl = sse_const(0, b) + sse_lin(b, nb) * (1 + 3.0 / max(1, C[nb] - C[b]))
        s = min(sc, sl)
        if best is None or s < best[0]:
            best = (s, b, sc, sl)
    if best is not None:
        s, b, sc, sl = best
        imp = (sse0 - s) / sse0 if sse0 > 0 else 0.0
        mp = Y[b] / C[b]
        mq = (Y[nb] - Y[b]) / (C[nb] - C[b])
        d = mq - mp
        post_bins = [bb[1] for bb in bins[b:]]
        third = max(1, len(post_bins) // 3)
        p1 = med(post_bins[:third])
        p3 = med(post_bins[-third:])
        fin = med(yc[m - max(5, m // 6):])
        res = []
        for idx, bb in enumerate(bins):
            res.append(abs(bb[1] - (mp if idx < b else mq)))
        s_bin = 1.4826 * med(res) + 1e-6
        se = s_bin * math.sqrt(1.0 / max(1, b) + 1.0 / max(1, nb - b))
        rise_effect = p3 - p1
        is_rise = sl < sc and rise_effect > max(0.22, 0.35 * max(d, 0.0)) and fin - mp > 0.30
        accept = imp >= 0.30 and d >= 3.0 * se and (d >= 0.13 or is_rise)
        if accept and d > 0:
            k_guess = bins[b][4]
            if is_rise:
                k = refine_onset(k_guess, mp, fin - mp, 0.12, wide=True)
                label = "sustained_rise"
            else:
                k = refine_onset(k_guess, mp, d, 0.5)
                label = "step_stable"
            cnt, span = post_stats(k)
            if cnt >= 7 and span >= 14:
                return label, onset_time(k)
            if 2 <= cnt <= 5 and tail_c():
                return "insufficient_data", None
            # Unconfirmable split: fall through.

    if tail_c():
        return "insufficient_data", None
    return "no_change", None


def main():
    ind = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outd = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outd, exist_ok=True)
    for name in sorted(os.listdir(ind)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(ind, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        label, onset = classify(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(outd, name[:-3] + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
