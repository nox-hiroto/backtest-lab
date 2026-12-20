"""Desktop charts. All time axes use bar timestamps, including the hover readout."""
from __future__ import annotations

from dataclasses import dataclass
import math
import tkinter as tk

import numpy as np
import pandas as pd

from app.market.desktop_widgets import C, dp, font


def demo_prices() -> pd.DataFrame:
    """A reproducible one-hour toy market. Never downloads or saves exchange data."""
    rng = np.random.default_rng(27)
    idx = pd.date_range("2025-01-01", periods=24 * 60, freq="h", name="time")
    t = np.arange(len(idx))
    close = 100 + 4.6 * np.sin(t / 36) + 2.1 * np.sin(t / 12) + rng.normal(0, .49, t.size).cumsum()
    opening = np.r_[100, close[:-1]]
    return pd.DataFrame({
        "open": opening, "close": close,
        "high": np.maximum(opening, close) + rng.uniform(.02, .7, len(t)),
        "low": np.minimum(opening, close) - rng.uniform(.02, .7, len(t)),
        "volume": rng.uniform(200, 3000, len(t)),
    }, index=idx).round(4)[["open", "high", "low", "close", "volume"]]


def draw_demo(canvas: tk.Canvas):
    """Illustrate the example with a slice of the actual synthetic OHLC and its averages."""
    w, h = canvas.winfo_width(), canvas.winfo_height()
    canvas.delete("all")
    if w < 80 or h < 80:
        return
    data = demo_prices()
    stop, start = 445, 398
    slow = data.close.rolling(80).mean().iloc[start:stop]
    fast = data.close.rolling(20).mean().iloc[start:stop]
    view = data.iloc[start:stop]
    lo = min(view.low.min(), slow.min(), fast.min())
    hi = max(view.high.max(), slow.max(), fast.max())
    dx = w / (len(view)+2)
    x = lambda i: dx * (i+1.5)
    y = lambda v: h * (.86 - .72 * (v-lo)/(hi-lo))
    for i in range(1, 6):
        canvas.create_line(0, h*i/6, w, h*i/6, fill="#20374a", dash=(2, 5))
    for i in range(0, len(view), 6):
        canvas.create_line(x(i), h*.06, x(i), h*.94, fill="#20374a", dash=(2, 5))
    for i, bar in enumerate(view.itertuples()):
        color = "#4ddac8" if bar.close >= bar.open else "#ec8298"
        canvas.create_line(x(i), y(bar.high), x(i), y(bar.low), fill=color, width=dp(canvas, 1))
        a, b = sorted([y(bar.open), y(bar.close)])
        canvas.create_rectangle(x(i)-dx*.30, a, x(i)+dx*.30, max(b, a+1), fill=color, outline="")
    for series, color in ((fast, "#82bfff"), (slow, "#c1a5ff")):
        path = [(x(i), y(v)) for i, v in enumerate(series)]
        canvas.create_line(path, fill=color, width=dp(canvas, 2), smooth=True, splinesteps=5)


def plot_indices(values, width):
    """Keep both extrema in every bin in time order, plus both endpoints."""
    n = len(values)
    width = max(1, int(width))
    if n <= width * 2:
        return np.arange(n)
    size = math.ceil(n / width)
    end = n - n % size
    bins = values[:end].reshape(-1, size)
    base = np.arange(0, end, size)
    low = base + np.argmin(bins, axis=1)
    high = base + np.argmax(bins, axis=1)
    keep = [np.array([0, n-1]), low, high]
    if end < n:
        tail = values[end:]
        keep.append(end + np.array([np.argmin(tail), np.argmax(tail)]))
    return np.unique(np.concatenate(keep))


@dataclass
class Line:
    name: str
    color: str
    time: np.ndarray
    values: np.ndarray

    @classmethod
    def read(cls, frame, column, name, color):
        times = frame["time"].to_numpy(dtype="datetime64[ns]").astype("int64")
        values = frame[column].to_numpy(dtype=float)
        valid = np.isfinite(values) & (times != np.iinfo("int64").min)
        return cls(name, color, times[valid], values[valid])


def short_number(value, digits=2):
    return f"{value:,.{digits}f}" if abs(value) >= .01 or value == 0 else f"{value:.4g}"


def price_ticks(low, high, target=6):
    """Round the grid, not the data. Keep small price changes and drawdown near zero legible."""
    rough = (high - low) / max(1, target-1)
    if not math.isfinite(rough) or rough <= 0:
        return np.linspace(low, high, target)
    base = 10.0 ** math.floor(math.log10(rough))
    spacing = min((base*k for k in (1, 2, 2.5, 5, 10)), key=lambda v: abs(rough-v))
    start, stop = math.ceil(low/spacing), math.floor(high/spacing)
    return np.arange(stop, start-1, -1, dtype=float) * spacing


class TimeChart(tk.Canvas):
    """One large active chart. Resize only repaints the current series."""
    def __init__(self, parent, height=300):
        super().__init__(parent, width=1, height=dp(parent, height), highlightthickness=0, bd=0,
                         bg=C["panel"], cursor="crosshair")
        self.lines = []
        self.geometry_info = None
        self.pending = None
        self.bind("<Configure>", self.schedule)
        self.bind("<Motion>", self.hover)
        self.bind("<Leave>", lambda _: self.delete("pointer"))
        self.bind("<Destroy>", self.cancel)

    def cancel(self, _event=None):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None

    def schedule(self, _event=None):
        self.cancel()
        self.pending = self.after(45, self.draw)

    def set_lines(self, lines, *, baseline=None, percent=False, markers=()):
        self.lines = [ln for ln in lines if ln.time.size]
        self.baseline, self.percent, self.markers = baseline, percent, markers
        self.cancel()
        self.draw()

    def draw(self):
        self.pending = None
        self.geometry_info = None
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 100 or h < 60:
            return
        p = lambda n: dp(self, n)
        if not self.lines:
            self.create_text(w/2, h/2, text="表示できるデータがありません", fill=C["muted"], font=font(self))
            return

        first = min(int(ln.time[0]) for ln in self.lines)
        last = max(int(ln.time[-1]) for ln in self.lines)
        span = max(1, last-first)
        lo = min(ln.values.min() for ln in self.lines)
        hi = max(ln.values.max() for ln in self.lines)
        if self.baseline is not None:
            lo, hi = min(lo, self.baseline), max(hi, self.baseline)
        markers = []
        for m in self.markers:
            t = pd.Timestamp(m["time"]).value
            v = m["value"]
            if first <= t <= last and math.isfinite(v):
                lo, hi = min(v, lo), max(v, hi)
                markers.append((m, t, v))
        pad = (hi-lo) * .075 if hi > lo else max(abs(hi)*.05, .01)
        lo, hi = lo-pad, hi+pad
        suffix = "%" if self.percent else ""
        y_ticks = price_ticks(lo, hi, 6 if h > p(230) else 4)
        digits = 0
        while digits < 8 and not all(abs(v - round(v, digits)) < 1e-10 for v in y_ticks):
            digits += 1
        labels = [short_number(t, digits) + suffix for t in y_ticks]
        left = max(p(56), p(14 + 8 * max(map(len, labels))))
        right = w-p(12)
        top, bottom = p(14), h-p(34)
        if right <= left or bottom <= top:
            return
        x = lambda t: left + (t-first)/span * (right-left)
        y = lambda v: top + (hi-v)/(hi-lo)*(bottom-top)
        self.geometry_info = (left, right, top, bottom, first, span, x, y)
        if len(self.lines) == 1 and not markers:
            line = self.lines[0]
            keep = plot_indices(line.values, right-left)
            points = [(x(t), y(v)) for t, v in zip(line.time[keep], line.values[keep])]
            if len(points) > 1:
                base = y(self.baseline) if self.percent and self.baseline is not None else bottom
                self.create_polygon([(left, base), *points, (right, base)], outline="",
                                    fill="#332533" if self.percent else "#123039")

        for tick, lbl in zip(y_ticks, labels):
            self.create_line(left, y(tick), right, y(tick), fill=C["border"], dash=(3, 5))
            self.create_text(left-p(10), y(tick), text=lbl, fill=C["muted"], anchor="e", font=font(self, 12))
        days = span / 86_400_000_000_000
        pattern = "%Y/%m/%d" if days > 270 else ("%m/%d" if days > 7 else
                    ("%m/%d %H:%M" if days > 1 else "%H:%M"))
        count = 1 if last == first else max(2, min(7, int((right-left)/p(110))+1))
        for i, tick in enumerate(np.linspace(first, last, count, dtype=np.int64)):
            date = pd.Timestamp(tick).strftime(pattern)
            anchor = "w" if i == 0 else ("e" if i == count-1 else "center")
            self.create_text(x(tick), bottom+p(19), text=date, fill=C["muted"], anchor=anchor, font=font(self, 12))
        if self.baseline is not None:
            self.create_line(left, y(self.baseline), right, y(self.baseline), fill="#53667d", dash=(5, 4))
        for line in reversed(self.lines):
            keep = plot_indices(line.values, right-left)
            points = [(x(t), y(v)) for t, v in zip(line.time[keep], line.values[keep])]
            if len(points) > 1:
                self.create_line(points, fill=line.color, width=p(1.65), joinstyle="round", capstyle="round")
            a, b = points[-1]
            r = p(3)
            self.create_oval(a-r, b-r, a+r, b+r, fill=line.color, outline="")
        for m, t, value in markers:
            a, b, r = x(t), y(value), p(4)
            if m["kind"].startswith("triangle"):
                sign = 1 if m["kind"] == "triangle_up" else -1
                self.create_polygon(a, b-1.6*r*sign, a-r*1.4, b+r*sign, a+r*1.4, b+r*sign,
                                    fill=m["color"], outline=C["bg"])
            else:
                self.create_oval(a-r, b-r, a+r, b+r, fill=m["color"], outline=C["bg"])

    def hover(self, event):
        self.delete("pointer")
        if not self.geometry_info:
            return
        left, right, top, bottom, first, span, x, y = self.geometry_info
        if not left <= event.x <= right or not top <= event.y <= bottom:
            return
        p = lambda n: dp(self, n)
        when = first + int((event.x-left)/(right-left)*span)
        found = []
        for line in self.lines:
            if not line.time[0] <= when <= line.time[-1]:
                continue
            if not found:
                i = min(int(np.searchsorted(line.time, when)), len(line.time)-1)
                if i > 0 and abs(line.time[i-1]-when) < abs(line.time[i]-when):
                    i -= 1
                when = int(line.time[i])
            else:
                # Do not present a price from a different candle as the chosen instant.
                i = int(np.searchsorted(line.time, when))
                if i == len(line.time) or line.time[i] != when:
                    continue
            found.append((line, line.time[i], line.values[i]))
        if not found:
            return
        chosen = found[0][1]
        a = x(chosen)
        self.create_line(a, top, a, bottom, fill=C["muted"], dash=(3, 3), tags="pointer")
        w, h = p(208), p(40+len(found)*24)
        tx = a+p(12) if a+w+p(12) < right else a-p(12)-w
        tx = max(p(2), tx)
        ty = max(top, min(bottom-h, event.y-h/2))
        self.create_rectangle(tx, ty, tx+w, ty+h, fill=C["panel_soft"], outline=C["border_soft"], tags="pointer")
        self.create_text(tx+p(12), ty+p(17), text=pd.Timestamp(chosen).strftime("%Y/%m/%d  %H:%M"),
                         anchor="w", fill=C["text_secondary"], font=font(self, 13), tags="pointer")
        for j, (line, dt, value) in enumerate(found):
            cx, cy, r = x(dt), y(value), p(4)
            self.create_oval(cx-r, cy-r, cx+r, cy+r, fill=line.color, outline=C["panel"], tags="pointer")
            ly = ty + p(42+j*24)
            self.create_text(tx+p(12), ly, text=line.name, anchor="w", fill=line.color,
                             font=font(self, 13), tags="pointer")
            self.create_text(tx+w-p(12), ly, text=short_number(value) + ("%" if self.percent else ""),
                             anchor="e", fill=C["text"], font=font(self, 14, "bold"), tags="pointer")
