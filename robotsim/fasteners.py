"""Fastener standards: thread sizes and the dimensions of the hardware made to them.

Everything here is data and the small amount of code that reads it. Sizes are
named the way a parts bin is labelled: ``M8``, ``M8x1.0``, ``1/4-20``,
``#10-32``, ``1-1/8-7``. :func:`thread` turns such a name into a
:class:`Thread`; the tables give what is built around that thread: hex heads
and nuts (width across flats, height), machine screw heads, socket heads and
their keys, washers, shoulder bolts.

Where the numbers come from. US sizes follow the unified inch standards as
they are commonly tabulated (ASME B1.1 threads, B18.2.1 hex bolts, B18.2.2
nuts, B18.6.3 machine screws, B18.3 socket screws, B18.21.1 and B18.22.1
washers). Metric sizes follow DIN/ISO (DIN 933 and 934 hex, with the DIN
wrench sizes 17, 19 and 22 mm for M10, M12 and M14; ISO 4762, 7380 and 10642
socket screws; ISO 7045 and 7046 machine screws; DIN 125, 127 and 9021
washers; ISO 7379 shoulder bolts). The set of sizes is the one on Bolt Depot's
printable sizing charts, widened to the neighbouring standard sizes. These are
nominal dimensions for building scenes, not tolerances for making parts.

Inside the tables US dimensions are inches and metric ones millimetres, as in
the standards. Every function returns metres.
"""
from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

INCH = 0.0254
MM = 0.001


def _f(text: Any) -> float:
    """'1-5/16' -> 1.3125 (inches as they are written on a wrench)."""
    if isinstance(text, (int, float)):
        return float(text)
    total = 0.0
    for piece in str(text).replace("-", " ").split():
        total += float(Fraction(piece))
    return total


class SizeError(ValueError):
    """A size that cannot be read or is not in a table. ``hint`` says what to write instead."""

    def __init__(self, message: str, hint: str = "", param: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint
        self.param = param            # the setting of a catalog type it was read from, when known


# ------------------------------------------------------------------ threads --
# name: (major diameter in inches, coarse threads per inch, fine, extra)
_US_THREADS: Dict[str, Tuple[float, Optional[int], Optional[int], Tuple[int, ...]]] = {
    "#0": (0.060, None, 80, ()),
    "#1": (0.073, 64, 72, ()),
    "#2": (0.086, 56, 64, ()),
    "#3": (0.099, 48, 56, ()),
    "#4": (0.112, 40, 48, ()),
    "#5": (0.125, 40, 44, ()),
    "#6": (0.138, 32, 40, ()),
    "#8": (0.164, 32, 36, ()),
    "#10": (0.190, 24, 32, ()),
    "#12": (0.216, 24, 28, ()),
    "1/4": (0.250, 20, 28, ()),
    "5/16": (0.3125, 18, 24, ()),
    "3/8": (0.375, 16, 24, ()),
    "7/16": (0.4375, 14, 20, ()),
    "1/2": (0.500, 13, 20, ()),
    "9/16": (0.5625, 12, 18, ()),
    "5/8": (0.625, 11, 18, ()),
    "3/4": (0.750, 10, 16, ()),
    "7/8": (0.875, 9, 14, ()),
    "1": (1.000, 8, 12, (14,)),
    "1-1/8": (1.125, 7, 12, ()),
    "1-1/4": (1.250, 7, 12, ()),
    "1-3/8": (1.375, 6, 12, ()),
    "1-1/2": (1.500, 6, 12, ()),
}
# name: (major diameter in mm, coarse pitch in mm, finer pitches)
_METRIC_THREADS: Dict[str, Tuple[float, float, Tuple[float, ...]]] = {
    "M1.6": (1.6, 0.35, ()),
    "M2": (2.0, 0.4, ()),
    "M2.5": (2.5, 0.45, ()),
    "M3": (3.0, 0.5, ()),
    "M3.5": (3.5, 0.6, ()),
    "M4": (4.0, 0.7, ()),
    "M5": (5.0, 0.8, ()),
    "M6": (6.0, 1.0, ()),
    "M7": (7.0, 1.0, ()),
    "M8": (8.0, 1.25, (1.0,)),
    "M10": (10.0, 1.5, (1.25, 1.0)),
    "M12": (12.0, 1.75, (1.5, 1.25)),
    "M14": (14.0, 2.0, (1.5,)),
    "M16": (16.0, 2.0, (1.5,)),
    "M18": (18.0, 2.5, (1.5,)),
    "M20": (20.0, 2.5, (1.5,)),
    "M22": (22.0, 2.5, (1.5,)),
    "M24": (24.0, 3.0, (2.0,)),
}
US_SIZES: Tuple[str, ...] = tuple(_US_THREADS)
METRIC_SIZES: Tuple[str, ...] = tuple(_METRIC_THREADS)
# Wood and sheet metal screws go by gauge number: the diameter is 0.060 + 0.013 x gauge inches.
# name: (major diameter in inches, threads per inch of a sheet metal screw, of a wood screw)
_GAUGES: Dict[str, Tuple[float, int, int]] = {
    "#2": (0.086, 32, 26), "#4": (0.112, 24, 22), "#6": (0.138, 20, 18), "#8": (0.164, 18, 15),
    "#10": (0.190, 16, 13), "#12": (0.216, 14, 11), "#14": (0.242, 14, 10),
}
GAUGE_SIZES: Tuple[str, ...] = tuple(_GAUGES)
# Lag bolts: coarse wood threads. name: threads per inch.
_LAG_TPI: Dict[str, float] = {"1/4": 10, "5/16": 9, "3/8": 7, "7/16": 7, "1/2": 6, "5/8": 5, "3/4": 4.5}


@dataclass(frozen=True)
class Thread:
    """One thread size."""

    name: str            # "M8x1.25", "1/4-20", "#10-32"
    size: str            # "M8", "1/4", "#10": the key the dimension tables use
    system: str          # "metric" | "us"
    diameter: float      # major diameter, metres
    pitch: float         # metres from one crest to the next
    series: str          # "coarse" | "fine" | "extra fine"
    tpi: Optional[float] = None   # threads per inch (US only)

    @property
    def metric(self) -> bool:
        return self.system == "metric"

    @property
    def pitch_diameter(self) -> float:
        """Where thread and groove are equally wide: the diameter a threaded rod weighs like."""
        return self.diameter - 0.649519 * self.pitch

    @property
    def minor_diameter(self) -> float:
        return self.diameter - 1.226869 * self.pitch

    @property
    def label(self) -> str:
        """The size as it is said: 'M8 x 1.25', '1/4"-20', '#10-32'."""
        if self.metric:
            return f"{self.size} x {_g(self.pitch / MM)}"
        return f"{self.size}{'' if self.size.startswith('#') else chr(34)}-{_g(self.tpi)}"

    def describe(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "thread": self.name, "size": self.size, "system": self.system, "series": self.series,
            "diameter_mm": round(self.diameter / MM, 4), "pitch_mm": round(self.pitch / MM, 4),
            "diameter_in": round(self.diameter / INCH, 4),
        }
        if self.tpi:
            out["threads_per_inch"] = self.tpi
        return out


def _g(v: Any) -> str:
    return f"{float(v):g}"


_UNITS = re.compile(r'\s*(mm|millimet(er|re)s?|in(ch(es)?)?|"|”|″)\s*$')
_FRACTIONS = {"¼": "1/4", "½": "1/2", "¾": "3/4", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}


def _clean(text: Any) -> str:
    s = str(text).strip()
    for k, v in _FRACTIONS.items():
        s = s.replace(k, ("-" if s and s[0].isdigit() and not s.startswith(k) else "") + v)
    s = s.replace("”", '"').replace("″", '"').replace("×", "x").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s)


def _us_key(text: str) -> Optional[str]:
    """'1/4"', '1/4 in', '.25', 'no. 10', '10', '1 1/8' -> the key in the US table."""
    s = text.strip().lower().replace('"', "").replace("inch", "").replace("in.", "").replace(" in", "").strip()
    m = re.match(r"^(#|no\.?|number)\s*(\d+)$", s)
    if m:
        return f"#{int(m.group(2))}" if f"#{int(m.group(2))}" in _US_THREADS or f"#{int(m.group(2))}" in _GAUGES else None
    s = re.sub(r"^(\d+)\s+(\d+/\d+)$", r"\1-\2", s)
    if s in _US_THREADS:
        return s
    try:
        value = _f(s)
    except (ValueError, ZeroDivisionError):
        return None
    for key, row in _US_THREADS.items():
        if not key.startswith("#") and abs(row[0] - value) < 5e-4:
            return key
    return None


def _nearest(names: Sequence[str], diameters: Sequence[float], want: float, n: int = 2) -> List[str]:
    order = sorted(range(len(names)), key=lambda i: abs(diameters[i] - want))
    return [names[i] for i in sorted(order[:n])]


def thread(size: Any, series: Optional[str] = None) -> Thread:
    """Read a thread size.

    Metric: ``"M8"``, ``"M8x1.0"``, ``"8mm"``, ``"M10 fine"``. US: ``"1/4-20"``, ``'1/4"'``, ``"#10-32"``,
    ``"#8"``, ``"1-1/8-7"``. With no pitch given the coarse thread is meant, or the ``series`` asked for
    (``"coarse"`` or ``"fine"``).
    """
    if isinstance(size, Thread):
        return size
    if isinstance(size, bool) or size is None or (not isinstance(size, (str, int, float))):
        raise SizeError(f"{size!r} is not a thread size.", 'Write it as text: "M8", "1/4-20", "#10-32".')
    if isinstance(size, (int, float)):
        metric = f'"M{_g(size)}"' if 1 <= size <= 64 else '"M8"'
        raise SizeError(f"{_g(size)} could be millimetres, inches or a number size.",
                        f'Write the size as text: {metric} for metric, or "1/4-20" or "#10-32" for US sizes.')
    raw = _clean(size)
    if not raw:
        raise SizeError("The size is empty.", 'Write it as text: "M8", "1/4-20", "#10-32".')
    if re.match(r"^\d+$", raw) and (f"M{raw}" in _METRIC_THREADS or f"#{raw}" in _US_THREADS) and raw != "1":
        ways = [f'"{k}"' for k in (f"M{raw}", f"#{raw}") if k in _METRIC_THREADS or k in _US_THREADS]
        raise SizeError(f'"{raw}" could be millimetres or a number size.', f"Write {' or '.join(ways)}.")
    s = raw
    want_series = (series or "").strip().lower() or None
    m = re.search(r"\b(extra[ -]?fine|super[ -]?fine|coarse|fine|unc|unf)\b", s, re.I)
    if m:
        word = m.group(1).lower()
        want_series = {"unc": "coarse", "unf": "fine"}.get(word, "fine" if "fine" in word and word != "fine" else word)
        if "extra" in word or "super" in word:
            want_series = "extra fine"
        s = (s[:m.start()] + s[m.end():]).strip(" ,-")
    if want_series not in (None, "coarse", "fine", "extra fine"):
        raise SizeError(f'"{series}" is not a thread series.', 'Use "coarse" or "fine".')

    # ---- metric: M8, M8x1.25, M8-1.25, 8mm, 8 mm x 1.25
    m = re.match(r"^m\s*(\d+(?:\.\d+)?)\s*(?:mm)?\s*(?:[x\-*]\s*(\d+(?:\.\d+)?)\s*(?:mm)?)?$", s, re.I) or \
        re.match(r"^(\d+(?:\.\d+)?)\s*mm\s*(?:[x\-*]\s*(\d+(?:\.\d+)?)\s*(?:mm)?)?$", s, re.I)
    if m:
        d = float(m.group(1))
        key = f"M{_g(d)}"
        if key not in _METRIC_THREADS:
            near = _nearest(METRIC_SIZES, [r[0] for r in _METRIC_THREADS.values()], d)
            raise SizeError(f"There is no metric thread size {key} in the tables.",
                            f"The nearest are {' and '.join(near)}. Metric sizes: {', '.join(METRIC_SIZES)}.")
        major, coarse, finer = _METRIC_THREADS[key]
        if m.group(2) is not None:
            p = float(m.group(2))
            if all(abs(p - q) > 1e-6 for q in (coarse, *finer)):
                have = ", ".join(f"{key}x{_g(q)}" for q in (coarse, *finer))
                raise SizeError(f"{key} is not made with a {_g(p)} mm pitch.", f"{key} comes as {have}.")
        elif want_series in ("fine", "extra fine"):
            if not finer:
                raise SizeError(f"{key} has no fine thread in the tables.", f"It comes as {key}x{_g(coarse)}.")
            p = finer[-1] if want_series == "extra fine" else finer[0]
        else:
            p = coarse
        kind = "coarse" if abs(p - coarse) < 1e-6 else ("fine" if abs(p - finer[0]) < 1e-6 else "extra fine")
        return Thread(f"{key}x{_g(p)}", key, "metric", major * MM, p * MM, kind)

    # ---- US: 1/4-20, 1/4"-20, #10-32, 10-32, 1-1/8-7, 1-8, 1/4, #8, 1"
    tpi: Optional[float] = None
    body = s
    m = re.match(r'^(.*?)(?:\s*["]?\s*[-x]\s*|\s+)(\d+(?:\.\d+)?)\s*(?:tpi)?$', s, re.I)
    if m and _us_key(m.group(1)) is not None and not re.match(r"^\d+$", s.replace('"', "").strip()):
        candidate = float(m.group(2))
        key0 = _us_key(m.group(1))
        row = _US_THREADS.get(key0 or "")
        # "1-1/8" is a size, not a 1 inch thread with 1/8 threads per inch: only whole counts that exist.
        if row is not None and candidate in [t for t in (row[1], row[2], *row[3]) if t]:
            body, tpi = m.group(1), candidate
        elif row is not None and _us_key(s) is None:
            have = ", ".join(f"{key0}-{_g(t)}" for t in (row[1], row[2], *row[3]) if t)
            raise SizeError(f"{key0} is not made with {_g(candidate)} threads per inch.", f"{key0} comes as {have}.")
    if tpi is None and re.match(r"^\d+-\d+$", s) and _us_key(s) is None:
        # "10-32": a number size written without its sign.
        a, b = s.split("-")
        if f"#{int(a)}" in _US_THREADS:
            return thread(f"#{int(a)}-{b}", series)
    key = _us_key(body)
    if key is None or key not in _US_THREADS:
        hint = 'Metric sizes are written "M8" or "M8x1.25", US sizes "1/4-20", "#10-32" or "1/2".'
        try:
            value = _f(body.lower().replace('"', "").replace("in", "").strip())
            near = _nearest([k for k in US_SIZES if not k.startswith("#")],
                            [r[0] for k, r in _US_THREADS.items() if not k.startswith("#")], value)
            hint = f"The nearest US sizes are {' and '.join(near)}. " + hint
        except (ValueError, ZeroDivisionError):
            close = difflib.get_close_matches(raw, list(US_SIZES) + list(METRIC_SIZES), n=3, cutoff=0.5)
            if close:
                hint = f"Did you mean {', '.join(close)}? " + hint
        raise SizeError(f'"{raw}" is not a thread size in the tables.', hint)
    major, coarse, fine, extra = _US_THREADS[key]
    if tpi is None:
        if want_series == "fine":
            if fine is None:
                raise SizeError(f"{key} has no fine thread.", f"It comes as {key}-{coarse}.")
            tpi = fine
        elif want_series == "extra fine":
            tpi = extra[0] if extra else fine
        else:
            tpi = coarse if coarse is not None else fine
    kind = "coarse" if tpi == coarse else ("fine" if tpi == fine else "extra fine")
    return Thread(f"{key}-{_g(tpi)}", key, "us", major * INCH, INCH / float(tpi), kind, float(tpi))


def gauge(size: Any, wood: bool = False) -> Thread:
    """A wood or sheet metal screw size: ``"#8"``, ``"8"``, ``"#14"``."""
    raw = _clean(size) if isinstance(size, str) else size
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and float(raw) == int(raw) and f"#{int(raw)}" in _GAUGES:
        raw = f"#{int(raw)}"
    key = None
    if isinstance(raw, str):
        m = re.match(r"^(?:#|no\.?|number)?\s*(\d+)$", raw.strip(), re.I)
        if m:
            key = f"#{int(m.group(1))}"
    if key is None or key not in _GAUGES:
        raise SizeError(f"{size!r} is not a screw gauge." if not isinstance(size, str) else f'"{size}" is not a screw gauge.',
                        f"Wood and sheet metal screws come in {', '.join(GAUGE_SIZES)}.")
    d, sheet, wd = _GAUGES[key]
    tpi = wd if wood else sheet
    return Thread(key, key, "us", d * INCH, INCH / tpi, "coarse", float(tpi))


def lag(size: Any) -> Thread:
    """A lag bolt size: ``"1/4"``, ``"3/8"``, ``'1/2"'``."""
    key = _us_key(_clean(size)) if isinstance(size, str) else None
    if key is None or key not in _LAG_TPI:
        raise SizeError(f'"{size}" is not a lag bolt size.', f"Lag bolts come in {', '.join(_LAG_TPI)} inch.")
    tpi = _LAG_TPI[key]
    return Thread(key, key, "us", _US_THREADS[key][0] * INCH, INCH / tpi, "coarse", float(tpi))


def threads(system: Optional[str] = None) -> List[Thread]:
    """Every thread in the tables, coarse first for each size."""
    out: List[Thread] = []
    if system in (None, "metric"):
        for key, (_d, coarse, finer) in _METRIC_THREADS.items():
            out.extend(thread(f"{key}x{_g(p)}") for p in (coarse, *finer))
    if system in (None, "us"):
        for key, (_d, coarse, fine, extra) in _US_THREADS.items():
            out.extend(thread(f"{key}-{_g(t)}") for t in (coarse, fine, *extra) if t)
    return out


# ---------------------------------------------------------------- lengths --
def length(value: Any, what: str = "A length") -> float:
    """A length in metres from a number (metres) or text with a unit: ``"40 mm"``, ``"1-1/2 in"``, ``'3/4"'``."""
    if isinstance(value, bool) or value is None:
        raise SizeError(f"{what} has to be a number of metres or text with a unit.", 'For example 0.04, "40 mm" or "1-1/2 in".')
    if isinstance(value, (int, float)):
        return float(value)
    s = _clean(value).lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(mm|cm|m)$", s)
    if m:
        return float(m.group(1)) * {"mm": 0.001, "cm": 0.01, "m": 1.0}[m.group(2)]
    m = re.match(r'^(.+?)\s*(?:"|in|in\.|inch|inches)$', s)
    if m:
        try:
            return _f(m.group(1).strip()) * INCH
        except (ValueError, ZeroDivisionError):
            pass
    raise SizeError(f'{what}: "{value}" has no unit that can be read.',
                    'Give metres as a number (0.04), or text with a unit: "40 mm", "1-1/2 in", \'3/4"\'.')


def inch_text(metres: float, finest: int = 64) -> str:
    """0.0381 -> '1-1/2': the nearest fraction of an inch, as written on the box."""
    frac = Fraction(round(metres / INCH * finest), finest)
    whole, rest = divmod(frac, 1)
    if rest == 0:
        return str(int(whole))
    return f"{int(whole)}-{rest}" if whole else str(rest)


def length_text(metres: float, metric: bool) -> str:
    """How a fastener's length is written: '40 mm' or '1-1/2"'."""
    if metric:
        return f"{_g(round(metres / MM, 2))} mm"
    exact = Fraction(round(metres / INCH * 64), 64)
    if abs(float(exact) * INCH - metres) < 2e-5:
        return f'{inch_text(metres)}"'
    return f'{metres / INCH:.3f}"'


def about(metres: float, metric: bool) -> float:
    """A worked-out length the way it is quoted: to half a millimetre, or to a sixteenth of an inch."""
    step = 0.5 * MM if metric else INCH / 16
    return max(step, round(metres / step) * step)


# ---------------------------------------------------------------- hex heads --
# US hex head: width across flats, head height (inches). Number sizes are hex head machine screws.
_US_HEX: Dict[str, Tuple[Any, Any]] = {
    "#4": ("3/16", 0.060), "#6": ("1/4", 0.093), "#8": ("1/4", 0.110), "#10": ("5/16", 0.120), "#12": ("5/16", 0.155),
    "1/4": ("7/16", "5/32"), "5/16": ("1/2", "13/64"), "3/8": ("9/16", "15/64"), "7/16": ("5/8", "9/32"),
    "1/2": ("3/4", "5/16"), "9/16": ("13/16", "23/64"), "5/8": ("15/16", "25/64"), "3/4": ("1-1/8", "15/32"),
    "7/8": ("1-5/16", "35/64"), "1": ("1-1/2", "39/64"), "1-1/8": ("1-11/16", "11/16"),
    "1-1/4": ("1-7/8", "25/32"), "1-3/8": ("2-1/16", "27/32"), "1-1/2": ("2-1/4", "15/16"),
}
# Metric hex head and nut: width across flats, head height, nut height, jam nut, nylon insert lock nut (mm).
_METRIC_HEX: Dict[str, Tuple[float, float, float, float, float]] = {
    "M1.6": (3.2, 1.1, 1.3, 1.0, 2.0), "M2": (4.0, 1.4, 1.6, 1.2, 2.8), "M2.5": (5.0, 1.7, 2.0, 1.6, 3.5),
    "M3": (5.5, 2.0, 2.4, 1.8, 4.0), "M3.5": (6.0, 2.4, 2.8, 2.0, 4.5), "M4": (7.0, 2.8, 3.2, 2.2, 5.0),
    "M5": (8.0, 3.5, 4.0, 2.7, 5.0), "M6": (10.0, 4.0, 5.0, 3.2, 6.0), "M7": (11.0, 4.8, 5.5, 3.5, 7.5),
    "M8": (13.0, 5.3, 6.5, 4.0, 8.0), "M10": (17.0, 6.4, 8.0, 5.0, 10.0), "M12": (19.0, 7.5, 10.0, 6.0, 12.0),
    "M14": (22.0, 8.8, 11.0, 7.0, 14.0), "M16": (24.0, 10.0, 13.0, 8.0, 16.0), "M18": (27.0, 11.5, 15.0, 9.0, 18.5),
    "M20": (30.0, 12.5, 16.0, 10.0, 20.0), "M22": (32.0, 14.0, 18.0, 11.0, 22.0), "M24": (36.0, 15.0, 19.0, 12.0, 24.0),
}
# US nuts: width across flats, height, jam nut height, nylon insert lock nut height (inches).
# Under 1/4 inch they are hex machine screw nuts.
_US_NUT: Dict[str, Tuple[Any, Any, Any, Any]] = {
    "#0": ("5/32", "3/64", "3/64", 0.080), "#1": ("5/32", "3/64", "3/64", 0.080),
    "#2": ("3/16", "1/16", "1/16", 0.100), "#3": ("3/16", "1/16", "1/16", 0.100),
    "#4": ("1/4", "3/32", "3/32", "5/32"), "#5": ("5/16", "7/64", "7/64", "11/64"),
    "#6": ("5/16", "7/64", "7/64", "11/64"), "#8": ("11/32", "1/8", "1/8", "15/64"),
    "#10": ("3/8", "1/8", "1/8", "15/64"), "#12": ("7/16", "5/32", "5/32", "5/16"),
    "1/4": ("7/16", "7/32", "5/32", "5/16"), "5/16": ("1/2", "17/64", "3/16", "11/32"),
    "3/8": ("9/16", "21/64", "7/32", "29/64"), "7/16": ("11/16", "3/8", "1/4", "29/64"),
    "1/2": ("3/4", "7/16", "5/16", "19/32"), "9/16": ("7/8", "31/64", "5/16", "41/64"),
    "5/8": ("15/16", "35/64", "3/8", "23/32"), "3/4": ("1-1/8", "41/64", "27/64", "7/8"),
    "7/8": ("1-5/16", "3/4", "31/64", "63/64"), "1": ("1-1/2", "55/64", "35/64", "1-3/64"),
    "1-1/8": ("1-11/16", "31/32", "39/64", "1-11/64"), "1-1/4": ("1-7/8", "1-1/16", "23/32", "1-9/32"),
    "1-3/8": ("2-1/16", "1-11/64", "25/32", "1-13/32"), "1-1/2": ("2-1/4", "1-9/32", "27/32", "1-1/2"),
}
# US square nuts: width across flats, height (inches).
_US_SQUARE_NUT: Dict[str, Tuple[Any, Any]] = {
    "#4": ("1/4", "3/32"), "#6": ("5/16", "7/64"), "#8": ("11/32", "1/8"), "#10": ("3/8", "1/8"),
    "1/4": ("7/16", "7/32"), "5/16": ("9/16", "17/64"), "3/8": ("5/8", "21/64"), "7/16": ("3/4", "3/8"),
    "1/2": ("13/16", "7/16"), "5/8": ("1", "35/64"), "3/4": ("1-1/8", "21/32"),
}

_METRIC_SQUARE_NUT: Tuple[str, ...] = ("M5", "M6", "M8", "M10", "M12", "M16")   # DIN 557, same flats as the hex nut

# ------------------------------------------------------ machine screw heads --
# Head diameter and head height (inches) by head style. Wood and sheet metal screws use the same heads.
_US_SCREW_HEAD: Dict[str, Dict[str, Tuple[float, float]]] = {
    "pan": {"#0": (0.116, 0.039), "#1": (0.142, 0.046), "#2": (0.167, 0.053), "#3": (0.193, 0.060),
            "#4": (0.219, 0.068), "#5": (0.245, 0.075), "#6": (0.270, 0.082), "#8": (0.322, 0.096),
            "#10": (0.373, 0.110), "#12": (0.425, 0.125), "#14": (0.492, 0.144), "1/4": (0.492, 0.144),
            "5/16": (0.615, 0.178), "3/8": (0.740, 0.212)},
    "flat": {"#0": (0.119, 0.035), "#1": (0.146, 0.043), "#2": (0.172, 0.051), "#3": (0.199, 0.059),
             "#4": (0.225, 0.067), "#5": (0.252, 0.075), "#6": (0.279, 0.083), "#8": (0.332, 0.100),
             "#10": (0.385, 0.116), "#12": (0.438, 0.132), "#14": (0.507, 0.153), "1/4": (0.507, 0.153),
             "5/16": (0.635, 0.191), "3/8": (0.762, 0.230)},
    "round": {"#0": (0.113, 0.053), "#1": (0.138, 0.061), "#2": (0.162, 0.069), "#3": (0.187, 0.078),
              "#4": (0.211, 0.086), "#5": (0.236, 0.095), "#6": (0.260, 0.103), "#8": (0.309, 0.120),
              "#10": (0.359, 0.137), "#12": (0.408, 0.153), "#14": (0.472, 0.175), "1/4": (0.472, 0.175),
              "5/16": (0.590, 0.216), "3/8": (0.708, 0.256)},
    "truss": {"#2": (0.194, 0.053), "#3": (0.226, 0.061), "#4": (0.257, 0.069), "#5": (0.289, 0.078),
              "#6": (0.321, 0.086), "#8": (0.384, 0.102), "#10": (0.448, 0.118), "#12": (0.511, 0.134),
              "#14": (0.573, 0.150), "1/4": (0.573, 0.150), "5/16": (0.698, 0.183), "3/8": (0.823, 0.215)},
    # hex washer head: width across flats and head height; the washer is _US_HEX_WASHER
    "hex": {"#4": (0.1875, 0.060), "#6": (0.250, 0.093), "#8": (0.250, 0.110), "#10": (0.3125, 0.120),
            "#12": (0.3125, 0.155), "#14": (0.375, 0.190), "1/4": (0.375, 0.190), "5/16": (0.500, 0.230),
            "3/8": (0.5625, 0.295)},
}
_US_HEX_WASHER: Dict[str, float] = {      # washer diameter of a hex washer head (inches)
    "#4": 0.243, "#6": 0.328, "#8": 0.348, "#10": 0.414, "#12": 0.432, "#14": 0.520, "1/4": 0.520,
    "5/16": 0.676, "3/8": 0.780,
}
_METRIC_SCREW_HEAD: Dict[str, Dict[str, Tuple[float, float]]] = {
    "pan": {"M1.6": (3.2, 1.3), "M2": (4.0, 1.6), "M2.5": (5.0, 2.1), "M3": (5.6, 2.4), "M3.5": (7.0, 2.6),
            "M4": (8.0, 3.1), "M5": (9.5, 3.7), "M6": (12.0, 4.6), "M8": (16.0, 6.0), "M10": (20.0, 7.5)},
    "flat": {"M1.6": (3.0, 1.0), "M2": (3.8, 1.2), "M2.5": (4.7, 1.5), "M3": (5.5, 1.65), "M3.5": (7.3, 2.35),
             "M4": (8.4, 2.7), "M5": (9.3, 2.7), "M6": (11.3, 3.3), "M8": (15.8, 4.65), "M10": (18.3, 5.0)},
    "round": {"M1.6": (3.0, 1.2), "M2": (3.8, 1.5), "M2.5": (4.7, 1.9), "M3": (5.6, 2.3), "M3.5": (6.5, 2.6),
              "M4": (7.5, 3.0), "M5": (9.2, 3.7), "M6": (11.0, 4.4), "M8": (14.5, 5.8), "M10": (18.0, 7.2)},
    "truss": {"M2": (5.0, 1.3), "M2.5": (6.2, 1.6), "M3": (7.5, 1.9), "M3.5": (8.6, 2.2), "M4": (9.8, 2.5),
              "M5": (12.2, 3.1), "M6": (14.6, 3.7), "M8": (19.5, 4.9), "M10": (24.0, 6.0)},
    "hex": {"M3": (5.5, 2.0), "M4": (7.0, 2.8), "M5": (8.0, 3.5), "M6": (10.0, 4.0), "M8": (13.0, 5.3),
            "M10": (17.0, 6.4)},
}
SCREW_HEADS: Tuple[str, ...] = ("pan", "flat", "oval", "round", "truss", "hex", "hex_washer", "slotted_hex_washer")
DRIVES: Tuple[str, ...] = ("phillips", "slotted", "combination", "square", "star", "hex_socket", "frearson", "one_way",
                           "none")
# Which recess a driver bit has to be for a screw of that size. size: (phillips, square, star).
_US_BIT: Dict[str, Tuple[str, str, str]] = {
    "#0": ("#0", "#0", "T5"), "#1": ("#0", "#0", "T6"), "#2": ("#1", "#0", "T8"), "#3": ("#1", "#0", "T10"),
    "#4": ("#1", "#0", "T10"), "#5": ("#2", "#1", "T15"), "#6": ("#2", "#1", "T15"), "#8": ("#2", "#2", "T20"),
    "#10": ("#2", "#2", "T25"), "#12": ("#3", "#3", "T27"), "#14": ("#3", "#3", "T30"), "1/4": ("#3", "#3", "T30"),
    "5/16": ("#4", "#3", "T40"), "3/8": ("#4", "#4", "T45"),
}
_METRIC_BIT: Dict[str, Tuple[str, str, str]] = {
    "M1.6": ("#0", "#0", "T5"), "M2": ("#0", "#0", "T6"), "M2.5": ("#1", "#0", "T8"), "M3": ("#1", "#0", "T10"),
    "M3.5": ("#2", "#1", "T15"), "M4": ("#2", "#1", "T20"), "M5": ("#2", "#2", "T25"), "M6": ("#3", "#3", "T30"),
    "M8": ("#4", "#3", "T40"), "M10": ("#4", "#4", "T50"),
}
# Widths of driver tips, for drawing recesses and for telling whether a bit fits (mm).
PHILLIPS_MM: Dict[str, float] = {"#0": 2.5, "#1": 3.4, "#2": 5.0, "#3": 7.0, "#4": 9.0}
SQUARE_MM: Dict[str, float] = {"#0": 1.7, "#1": 2.3, "#2": 2.8, "#3": 3.3, "#4": 4.8}
STAR_MM: Dict[str, float] = {"T5": 1.42, "T6": 1.70, "T8": 2.31, "T10": 2.74, "T15": 3.27, "T20": 3.86,
                             "T25": 4.43, "T27": 4.99, "T30": 5.52, "T40": 6.65, "T45": 7.82, "T50": 8.83}

# ------------------------------------------------------------- socket heads --
# US socket screws: head diameter, head height, hex key (inches).
_US_SOCKET: Dict[str, Dict[str, Tuple[Any, Any, Any]]] = {
    "cap": {"#0": (0.096, 0.060, 0.050), "#1": (0.118, 0.073, "1/16"), "#2": (0.140, 0.086, "5/64"),
            "#3": (0.161, 0.099, "5/64"), "#4": (0.183, 0.112, "3/32"), "#5": (0.205, 0.125, "3/32"),
            "#6": (0.226, 0.138, "7/64"), "#8": (0.270, 0.164, "9/64"), "#10": (0.312, 0.190, "5/32"),
            "#12": (0.343, 0.216, "5/32"), "1/4": ("3/8", "1/4", "3/16"), "5/16": ("15/32", "5/16", "1/4"),
            "3/8": ("9/16", "3/8", "5/16"), "7/16": ("21/32", "7/16", "3/8"), "1/2": ("3/4", "1/2", "3/8"),
            "9/16": ("27/32", "9/16", "7/16"), "5/8": ("15/16", "5/8", "1/2"), "3/4": ("1-1/8", "3/4", "5/8"),
            "7/8": ("1-5/16", "7/8", "3/4"), "1": ("1-1/2", "1", "3/4"), "1-1/8": ("1-11/16", "1-1/8", "7/8"),
            "1-1/4": ("1-7/8", "1-1/4", "7/8"), "1-3/8": ("2-1/16", "1-3/8", "1"), "1-1/2": ("2-1/4", "1-1/2", "1")},
    "button": {"#2": (0.164, 0.046, 0.050), "#4": (0.213, 0.059, "1/16"), "#6": (0.262, 0.073, "5/64"),
               "#8": (0.312, 0.087, "3/32"), "#10": (0.361, 0.101, "1/8"), "#12": (0.412, 0.115, "1/8"),
               "1/4": (0.437, 0.132, "5/32"), "5/16": (0.547, 0.166, "3/16"), "3/8": (0.656, 0.199, "7/32"),
               "1/2": (0.875, 0.265, "5/16"), "5/8": (1.000, 0.331, "3/8")},
    "flat": {"#2": (0.172, 0.051, 0.050), "#4": (0.255, 0.083, "1/16"), "#6": (0.307, 0.097, "5/64"),
             "#8": (0.359, 0.112, "3/32"), "#10": (0.411, 0.127, "1/8"), "#12": (0.450, 0.140, "1/8"),
             "1/4": (0.531, 0.161, "5/32"), "5/16": (0.656, 0.198, "3/16"), "3/8": (0.781, 0.234, "7/32"),
             "7/16": (0.844, 0.234, "1/4"), "1/2": (0.938, 0.251, "5/16"), "5/8": (1.188, 0.324, "3/8"),
             "3/4": (1.438, 0.396, "1/2")},
}
# Metric socket screws: head diameter, head height, hex key (mm).
_METRIC_SOCKET: Dict[str, Dict[str, Tuple[float, float, float]]] = {
    "cap": {"M1.6": (3.0, 1.6, 1.5), "M2": (3.8, 2.0, 1.5), "M2.5": (4.5, 2.5, 2.0), "M3": (5.5, 3.0, 2.5),
            "M4": (7.0, 4.0, 3.0), "M5": (8.5, 5.0, 4.0), "M6": (10.0, 6.0, 5.0), "M8": (13.0, 8.0, 6.0),
            "M10": (16.0, 10.0, 8.0), "M12": (18.0, 12.0, 10.0), "M14": (21.0, 14.0, 12.0),
            "M16": (24.0, 16.0, 14.0), "M20": (30.0, 20.0, 17.0), "M24": (36.0, 24.0, 19.0)},
    "button": {"M3": (5.7, 1.65, 2.0), "M4": (7.6, 2.2, 2.5), "M5": (9.5, 2.75, 3.0), "M6": (10.5, 3.3, 4.0),
               "M8": (14.0, 4.4, 5.0), "M10": (17.5, 5.5, 6.0), "M12": (21.0, 6.6, 8.0), "M16": (28.0, 8.8, 10.0)},
    "flat": {"M3": (6.0, 1.7, 2.0), "M4": (8.0, 2.3, 2.5), "M5": (10.0, 2.8, 3.0), "M6": (12.0, 3.3, 4.0),
             "M8": (16.0, 4.4, 5.0), "M10": (20.0, 5.5, 6.0), "M12": (24.0, 6.5, 8.0), "M16": (30.0, 7.5, 10.0)},
}
# Set screws: hex key (US inches, metric mm).
_US_SET_KEY: Dict[str, Any] = {
    "#4": 0.050, "#5": "1/16", "#6": "1/16", "#8": "5/64", "#10": "3/32", "1/4": "1/8", "5/16": "5/32",
    "3/8": "3/16", "7/16": "7/32", "1/2": "1/4", "5/8": "5/16", "3/4": "3/8",
}
_METRIC_SET_KEY: Dict[str, float] = {
    "M3": 1.5, "M4": 2.0, "M5": 2.5, "M6": 3.0, "M8": 4.0, "M10": 5.0, "M12": 6.0, "M16": 8.0, "M20": 10.0,
}
# Shoulder bolts, by shoulder diameter: thread, head diameter, head height, hex key.
_US_SHOULDER: Dict[str, Tuple[str, Any, Any, Any]] = {
    "1/4": ("#10-24", "3/8", "3/16", "1/8"), "5/16": ("1/4-20", "7/16", "7/32", "5/32"),
    "3/8": ("5/16-18", "9/16", "1/4", "3/16"), "1/2": ("3/8-16", "3/4", "5/16", "1/4"),
    "5/8": ("1/2-13", "7/8", "3/8", "5/16"), "3/4": ("5/8-11", "1", "1/2", "3/8"),
    "1": ("3/4-10", "1-5/16", "5/8", "1/2"),
}
_METRIC_SHOULDER: Dict[str, Tuple[str, float, float, float]] = {
    "4": ("M3x0.5", 7.0, 3.0, 2.0), "5": ("M4x0.7", 9.0, 3.5, 2.5), "6": ("M5x0.8", 10.0, 4.5, 3.0),
    "8": ("M6x1", 13.0, 5.5, 4.0), "10": ("M8x1.25", 16.0, 7.0, 5.0), "12": ("M10x1.5", 18.0, 8.0, 6.0),
    "16": ("M12x1.75", 24.0, 10.0, 8.0), "20": ("M16x2", 30.0, 14.0, 10.0),
}
# Carriage bolts: head diameter, head height, depth of the square under the head (inches).
_US_CARRIAGE: Dict[str, Tuple[float, float, float]] = {
    "#10": (0.469, 0.114, 0.125), "1/4": (0.594, 0.145, 0.156), "5/16": (0.719, 0.176, 0.187),
    "3/8": (0.844, 0.208, 0.219), "7/16": (0.969, 0.239, 0.250), "1/2": (1.094, 0.270, 0.281),
    "5/8": (1.344, 0.344, 0.344), "3/4": (1.594, 0.406, 0.406),
}
_METRIC_CARRIAGE: Dict[str, Tuple[float, float, float]] = {
    "M5": (13.0, 3.3, 3.5), "M6": (16.0, 3.9, 4.0), "M8": (20.0, 4.9, 5.0), "M10": (24.0, 5.9, 6.0),
    "M12": (30.0, 6.9, 8.0), "M16": (38.0, 8.9, 12.0),
}

# ------------------------------------------------------------------ washers --
# Flat washers: inside diameter, outside diameter, thickness.
_USS_WASHER: Dict[str, Tuple[Any, Any, float]] = {
    "#10": ("1/4", "9/16", 0.049), "1/4": ("5/16", "47/64", 0.065), "5/16": ("3/8", "7/8", 0.083),
    "3/8": ("7/16", "1", 0.083), "7/16": ("1/2", "1-1/4", 0.083), "1/2": ("9/16", "1-3/8", 0.109),
    "9/16": ("5/8", "1-15/32", 0.109), "5/8": ("11/16", "1-3/4", 0.134), "3/4": ("13/16", "2", 0.148),
    "7/8": ("15/16", "2-1/4", 0.165), "1": ("1-1/16", "2-1/2", 0.165), "1-1/8": ("1-1/4", "2-3/4", 0.165),
    "1-1/4": ("1-3/8", "3", 0.165), "1-3/8": ("1-1/2", "3-1/4", 0.180), "1-1/2": ("1-5/8", "3-1/2", 0.180),
    "1-5/8": ("1-3/4", "3-3/4", 0.180), "1-3/4": ("1-7/8", "4", 0.180), "2": ("2-1/8", "4-1/2", 0.180),
}
_SAE_WASHER: Dict[str, Tuple[Any, Any, float]] = {
    "#2": ("3/32", "1/4", 0.020), "#4": ("1/8", "5/16", 0.032), "#6": ("5/32", "3/8", 0.049),
    "#8": ("3/16", "7/16", 0.049), "#10": ("7/32", "1/2", 0.049), "#12": ("1/4", "9/16", 0.065),
    "1/4": ("9/32", "5/8", 0.065), "5/16": ("11/32", "11/16", 0.065), "3/8": ("13/32", "13/16", 0.065),
    "7/16": ("15/32", "59/64", 0.065), "1/2": ("17/32", "1-1/16", 0.095), "9/16": ("19/32", "1-5/32", 0.095),
    "5/8": ("21/32", "1-5/16", 0.095), "3/4": ("13/16", "1-15/32", 0.134), "7/8": ("15/16", "1-3/4", 0.134),
    "1": ("1-1/16", "2", 0.134),
}
_METRIC_WASHER: Dict[str, Tuple[float, float, float]] = {
    "M1.6": (1.7, 4.0, 0.3), "M2": (2.2, 5.0, 0.3), "M2.5": (2.7, 6.0, 0.5), "M3": (3.2, 7.0, 0.5),
    "M3.5": (3.7, 8.0, 0.5), "M4": (4.3, 9.0, 0.8), "M5": (5.3, 10.0, 1.0), "M6": (6.4, 12.0, 1.6),
    "M7": (7.4, 14.0, 1.6), "M8": (8.4, 16.0, 1.6), "M10": (10.5, 20.0, 2.0), "M12": (13.0, 24.0, 2.5),
    "M14": (15.0, 28.0, 2.5), "M16": (17.0, 30.0, 3.0), "M18": (19.0, 34.0, 3.0), "M20": (21.0, 37.0, 3.0),
    "M22": (23.0, 39.0, 3.0), "M24": (25.0, 44.0, 4.0),
}
_US_FENDER: Dict[str, Tuple[Any, Any, float]] = {
    "#8": ("3/16", "3/4", 0.050), "#10": ("7/32", "1", 0.050), "1/4": ("9/32", "1-1/4", 0.063),
    "5/16": ("11/32", "1-1/4", 0.063), "3/8": ("13/32", "1-1/2", 0.063), "1/2": ("17/32", "2", 0.063),
}
_METRIC_FENDER: Dict[str, Tuple[float, float, float]] = {
    "M3": (3.2, 9.0, 0.8), "M4": (4.3, 12.0, 1.0), "M5": (5.3, 15.0, 1.2), "M6": (6.4, 18.0, 1.6),
    "M8": (8.4, 24.0, 2.0), "M10": (10.5, 30.0, 2.5), "M12": (13.0, 37.0, 3.0),
}
# Split lock washers: inside diameter, outside diameter, thickness.
_US_SPLIT: Dict[str, Tuple[float, float, float]] = {
    "#2": (0.088, 0.172, 0.020), "#4": (0.114, 0.209, 0.025), "#6": (0.141, 0.250, 0.031),
    "#8": (0.167, 0.293, 0.040), "#10": (0.193, 0.334, 0.047), "#12": (0.220, 0.377, 0.056),
    "1/4": (0.252, 0.487, 0.062), "5/16": (0.314, 0.583, 0.078), "3/8": (0.377, 0.680, 0.094),
    "7/16": (0.440, 0.776, 0.109), "1/2": (0.502, 0.869, 0.125), "9/16": (0.564, 0.965, 0.141),
    "5/8": (0.628, 1.073, 0.156), "3/4": (0.753, 1.265, 0.188), "7/8": (0.878, 1.459, 0.219),
    "1": (1.003, 1.656, 0.250),
}
_METRIC_SPLIT: Dict[str, Tuple[float, float, float]] = {
    "M3": (3.1, 6.2, 0.8), "M4": (4.1, 7.6, 0.9), "M5": (5.1, 9.2, 1.2), "M6": (6.1, 11.8, 1.6),
    "M8": (8.1, 14.8, 2.0), "M10": (10.2, 18.1, 2.2), "M12": (12.2, 21.1, 2.5), "M14": (14.2, 24.1, 3.0),
    "M16": (16.2, 27.4, 3.5), "M20": (20.2, 33.6, 4.0), "M24": (24.5, 40.0, 5.0),
}

# ------------------------------------------------------------ wire hardware --
# Screw eyes, by trade size: wire diameter, inside diameter of the eye, overall length (inches).
_SCREW_EYES: Dict[str, Tuple[float, float, float]] = {
    "217-1/2": (0.054, 0.156, 0.531), "216-1/2": (0.062, 0.188, 0.625), "215-1/2": (0.062, 0.188, 0.750),
    "214-1/2": (0.072, 0.203, 0.813), "214": (0.080, 0.219, 0.938), "212-1/2": (0.080, 0.203, 0.875),
    "212": (0.105, 0.250, 1.063), "210": (0.135, 0.313, 1.375), "208": (0.162, 0.375, 1.625),
    "114": (0.080, 0.281, 1.125), "112": (0.105, 0.344, 1.313), "110": (0.135, 0.406, 1.625),
    "108": (0.162, 0.500, 1.938), "106": (0.192, 0.563, 2.188), "104": (0.225, 0.625, 2.500),
    "14": (0.080, 0.375, 1.375), "12": (0.105, 0.438, 1.563), "10": (0.135, 0.500, 1.938),
    "8": (0.162, 0.563, 2.188), "6": (0.192, 0.625, 2.500), "4": (0.225, 0.750, 2.875),
    "2": (0.264, 0.875, 3.375), "0": (0.307, 1.000, 3.875), "00": (0.331, 1.063, 4.063),
    "000": (0.365, 1.125, 4.250),
}
# S-hooks: wire diameter and overall length (inches), as on the chart, by style.
_S_HOOKS: Dict[str, Tuple[Tuple[float, Any], ...]] = {
    "light_closed": ((0.092, "7/8"), (0.105, "1-1/8"), (0.115, "1-1/4"), (0.120, "1-1/4"), (0.135, "1-5/8"),
                     (0.141, "2-1/8"), (0.148, "2-1/8")),
    "light_open": ((0.080, "3/4"), (0.092, "7/8"), (0.092, "1"), (0.105, "1-1/4"), (0.105, "1-1/2"),
                   (0.105, "1-3/4")),
    "medium_open": ((0.141, "1-1/2"), (0.160, "1-7/8"), (0.177, "2-1/8"), (0.214, "2-1/2"), (0.272, "2-3/4"),
                    (0.331, "3-1/4")),
    "heavy_open": ((0.092, "3/4"), (0.120, "1"), (0.148, "1-1/4"), (0.177, "1-1/2"), (0.177, "1-3/4"),
                   (0.192, "1-3/4"), (0.250, "2"), (0.250, "2-1/4"), (0.307, "2-1/2"), (0.307, "3")),
}
# Hitch pin clips: wire diameter (inches), the shafts they fit (inches), overall length (inches).
_HITCH_PINS: Tuple[Tuple[float, Any, Any, float], ...] = (
    (0.062, "1/4", "3/8", 1.19), (0.080, "1/4", "1/2", 1.63), (0.093, "3/8", "5/8", 1.94),
    (0.093, "1/4", "1/2", 1.63), (0.125, "1/2", "3/4", 2.56), (0.125, "7/16", "3/4", 2.69),
    (0.148, "5/8", "1", 2.94), (0.148, "3/4", "1-1/8", 3.25), (0.177, "5/8", "1", 3.25),
    (0.177, "7/8", "1-1/4", 3.75),
)

# ------------------------------------------------------------------ wrenches --
WRENCH_INCH: Tuple[str, ...] = ("5/32", "3/16", "7/32", "1/4", "9/32", "5/16", "11/32", "3/8", "7/16", "1/2", "9/16",
                                "5/8", "11/16", "3/4", "13/16", "7/8", "15/16", "1", "1-1/16", "1-1/8", "1-1/4",
                                "1-5/16", "1-3/8", "1-7/16", "1-1/2", "1-11/16", "1-7/8", "2-1/16", "2-1/4")
WRENCH_MM: Tuple[float, ...] = (3.2, 4, 5, 5.5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 24,
                                27, 30, 32, 34, 36)
HEX_KEY_INCH: Tuple[Any, ...] = (0.050, "1/16", "5/64", "3/32", "7/64", "1/8", "9/64", "5/32", "3/16", "7/32", "1/4",
                                 "5/16", "3/8", "7/16", "1/2", "9/16", "5/8", "3/4", "7/8", "1")
HEX_KEY_MM: Tuple[float, ...] = (1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 14, 17, 19)


def opening(value: Any, what: str = "wrench") -> Tuple[float, str]:
    """The width a wrench or key is made for, as (metres, label).

    Accepts ``"13 mm"``, ``"13mm"``, ``'1/2"'``, ``"1/2 in"``, ``"1/2"`` (a fraction is inches) and
    ``0.013`` (a number is metres).
    """
    if isinstance(value, bool) or value is None:
        raise SizeError(f"The size of a {what} is text such as \"13 mm\" or '1/2\"'.")
    if isinstance(value, (int, float)):
        v = float(value)
        if not 0.0005 <= v <= 0.08:
            raise SizeError(f"{_g(v)} m is not a size a {what} comes in.",
                            f'A number is metres here. Write "{_g(v)} mm" or \'{_g(v)}"\' if that is what you mean.')
        mm = v / MM
        label = f"{_g(round(mm, 2))} mm" if abs(mm - round(mm * 2) / 2) < 1e-6 else f'{inch_text(v)}"'
        return v, label
    s = _clean(value).lower()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*mm$", s)
    if m:
        return float(m.group(1)) * MM, f"{_g(float(m.group(1)))} mm"
    m = re.match(r'^(.+?)\s*(?:"|in|in\.|inch|inches)?$', s)
    if m and ("/" in s or '"' in s or "in" in s or s.startswith(".") or s.startswith("0.")):
        try:
            v = _f(m.group(1).strip())
            return v * INCH, f'{inch_text(v * INCH)}"' if abs(v * 64 - round(v * 64)) < 1e-6 else f'{v:g}"'
        except (ValueError, ZeroDivisionError):
            pass
    raise SizeError(f'"{value}" is not a size a {what} comes in.',
                    f'Say the unit: "13 mm", \'1/2"\' or "1/2 in".')


# ---------------------------------------------------------------- look-ups --
@dataclass(frozen=True)
class Hex:
    """A hex head or nut."""

    flats: float       # width across flats: the wrench it takes (m)
    height: float      # (m)
    wrench: str        # '13 mm' or '1/2"'

    @property
    def corners(self) -> float:
        """Width across corners (m)."""
        return self.flats / math.cos(math.pi / 6)


def _wrench_label(flats_m: float, metric: bool) -> str:
    return f"{_g(round(flats_m / MM, 2))} mm" if metric else f'{inch_text(flats_m)}"'


def _need(table: Dict[str, Any], t: Thread, what: str) -> Any:
    if t.size not in table:
        sizes = ", ".join(table)
        raise SizeError(f"There is no {what} in size {t.size}.", f"It comes in {sizes}.")
    return table[t.size]


def hex_head(t: Thread) -> Hex:
    """The head of a hex bolt of that thread."""
    if t.metric:
        row = _need(_METRIC_HEX, t, "hex bolt")
        return Hex(row[0] * MM, row[1] * MM, _wrench_label(row[0] * MM, True))
    af, h = _need(_US_HEX, t, "hex bolt")
    return Hex(_f(af) * INCH, _f(h) * INCH, _wrench_label(_f(af) * INCH, False))


NUT_STYLES: Tuple[str, ...] = ("hex", "jam", "heavy", "nylon_lock", "nylon_jam_lock", "flange", "prevailing_torque",
                               "two_way_lock", "k_lock", "slotted", "castle")


def hex_nut(t: Thread, style: str = "hex") -> Hex:
    """A hex nut of that thread. ``style`` is one of :data:`NUT_STYLES`."""
    if t.metric:
        af, _k, m, jam, nylon = _need(_METRIC_HEX, t, "hex nut")
        d = t.diameter / MM
        if style == "heavy":
            af = {10: 16, 12: 21, 14: 24, 16: 27, 18: 30, 20: 34, 22: 36, 24: 41}.get(int(d), af)
            m = d
        height = {"jam": jam, "nylon_lock": nylon, "nylon_jam_lock": (jam + nylon) / 2, "flange": d,
                  "prevailing_torque": m * 1.1, "two_way_lock": m * 1.1, "k_lock": m, "slotted": m * 1.3,
                  "castle": m * 1.5}.get(style, m)
        return Hex(af * MM, height * MM, _wrench_label(af * MM, True))
    af_t, h_t, jam_t, nylon_t = _need(_US_NUT, t, "hex nut")
    af, h, jam, nylon = _f(af_t), _f(h_t), _f(jam_t), _f(nylon_t)
    d = t.diameter / INCH
    if style == "heavy":
        if d < 0.25:
            raise SizeError(f"There is no heavy hex nut in size {t.size}.", "Heavy hex nuts start at 1/4 inch.")
        af, h = 1.5 * d + 0.125, d - 1 / 64
    height = {"jam": jam, "nylon_lock": nylon, "nylon_jam_lock": (jam + nylon) / 2, "flange": max(h, d * 0.95),
              "prevailing_torque": h * 1.1, "two_way_lock": h * 1.1, "k_lock": h, "slotted": h * 1.3,
              "castle": h * 1.5}.get(style, h)
    return Hex(af * INCH, height * INCH, _wrench_label(af * INCH, False))


def square_nut(t: Thread) -> Hex:
    """A square nut of that thread."""
    if t.metric:
        af, _k, m, _jam, _nylon = _need({k: _METRIC_HEX[k] for k in _METRIC_SQUARE_NUT}, t, "square nut")
        return Hex(af * MM, m * MM, _wrench_label(af * MM, True))
    af, h = _need(_US_SQUARE_NUT, t, "square nut")
    return Hex(_f(af) * INCH, _f(h) * INCH, _wrench_label(_f(af) * INCH, False))


@dataclass(frozen=True)
class Head:
    """A screw head that is turned from above."""

    style: str
    diameter: float    # across the head, or across the flats of a hex head (m)
    height: float      # (m); for a flat head, how deep the countersink goes
    washer: float = 0.0  # diameter of the washer of a hex washer head (m)


def screw_head(t: Thread, style: str) -> Head:
    """The head of a machine, wood or sheet metal screw of that size."""
    base = {"oval": "flat", "hex_washer": "hex", "slotted_hex_washer": "hex"}.get(style, style)
    table = (_METRIC_SCREW_HEAD if t.metric else _US_SCREW_HEAD).get(base)
    if table is None:
        raise SizeError(f'"{style}" is not a head style.', f"Head styles: {', '.join(SCREW_HEADS)}.")
    dia, h = _need(table, t, f"{style.replace('_', ' ')} head screw")
    unit = MM if t.metric else INCH
    washer = 0.0
    if style in ("hex_washer", "slotted_hex_washer"):
        washer = (dia * 1.32 * MM) if t.metric else _US_HEX_WASHER[t.size] * INCH
    return Head(style, dia * unit, h * unit, washer)


def bit(t: Thread, drive: str) -> Tuple[str, float]:
    """The driver a screw of that size takes: ('#2', 0.005) for a phillips, ('T25', ...), ('slotted', width)."""
    table = _METRIC_BIT if t.metric else _US_BIT
    row = table.get(t.size)
    if row is None:
        # A size outside the table takes the bit of the nearest size in it.
        unit = MM if t.metric else INCH
        sizes = _METRIC_THREADS if t.metric else {**{k: (v[0],) for k, v in _GAUGES.items()}, **_US_THREADS}
        row = table[min(table, key=lambda k: abs(sizes[k][0] * unit - t.diameter))]
    if drive in ("phillips", "frearson", "combination"):
        return row[0], PHILLIPS_MM[row[0]] * MM
    if drive == "square":
        return row[1], SQUARE_MM[row[1]] * MM
    if drive == "star":
        return row[2], STAR_MM[row[2]] * MM
    return "slotted", t.diameter * 1.6


@dataclass(frozen=True)
class Socket:
    style: str         # cap | button | flat
    diameter: float    # head diameter (m)
    height: float      # head height (m)
    key: float         # hex key, across flats (m)
    key_label: str


def _key_label(metres: float, metric: bool) -> str:
    if metric:
        return f"{_g(round(metres / MM, 2))} mm"
    return '0.050"' if abs(metres / INCH - 0.050) < 1e-4 else f'{inch_text(metres)}"'


def socket_head(t: Thread, style: str = "cap") -> Socket:
    table = (_METRIC_SOCKET if t.metric else _US_SOCKET).get(style)
    if table is None:
        raise SizeError(f'"{style}" is not a socket head style.', "Socket heads: cap, button, flat.")
    dia, h, key = _need(table, t, f"socket {style} screw")
    unit = MM if t.metric else INCH
    k = _f(key) * unit
    return Socket(style, _f(dia) * unit, _f(h) * unit, k, _key_label(k, t.metric))


def set_screw_key(t: Thread) -> Tuple[float, str]:
    if t.metric:
        k = _need(_METRIC_SET_KEY, t, "set screw") * MM
    else:
        k = _f(_need(_US_SET_KEY, t, "set screw")) * INCH
    return k, _key_label(k, t.metric)


@dataclass(frozen=True)
class Shoulder:
    name: str          # '3/8"' or '10 mm'
    diameter: float    # shoulder diameter (m)
    thread: Thread
    head_diameter: float
    head_height: float
    key: float
    key_label: str
    metric: bool


def shoulder_bolt(size: Any) -> Shoulder:
    """A shoulder bolt by the diameter of its shoulder: ``"3/8"``, ``'1/2"'``, ``"10 mm"``, ``"M10"``."""
    raw = _clean(size) if isinstance(size, str) else size
    if isinstance(raw, str):
        m = re.match(r"^m?\s*(\d+(?:\.\d+)?)\s*(mm)?$", raw, re.I)
        if m and (raw.lower().startswith("m") or m.group(2)):
            key = _g(float(m.group(1)))
            if key in _METRIC_SHOULDER:
                th, hd, hh, k = _METRIC_SHOULDER[key]
                return Shoulder(f"{key} mm", float(key) * MM, thread(th), hd * MM, hh * MM, k * MM, _key_label(k * MM, True), True)
            raise SizeError(f"There is no {key} mm shoulder bolt in the tables.",
                            f"Metric shoulders: {', '.join(k + ' mm' for k in _METRIC_SHOULDER)}.")
        key2 = _us_key(raw)
        if key2 in _US_SHOULDER:
            th, hd, hh, k = _US_SHOULDER[key2]
            return Shoulder(f'{key2}"', _f(key2) * INCH, thread(th), _f(hd) * INCH, _f(hh) * INCH, _f(k) * INCH,
                            _key_label(_f(k) * INCH, False), False)
    raise SizeError(f'"{size}" is not a shoulder bolt size.',
                    f"A shoulder bolt goes by the diameter of its shoulder. US: {', '.join(_US_SHOULDER)} inch. "
                    f"Metric: {', '.join(k + ' mm' for k in _METRIC_SHOULDER)}.")


def carriage_head(t: Thread) -> Tuple[float, float, float]:
    """Head diameter, head height and depth of the square neck of a carriage bolt (m)."""
    if t.metric:
        a, h, sq = _need(_METRIC_CARRIAGE, t, "carriage bolt")
        return a * MM, h * MM, sq * MM
    a, h, sq = _need(_US_CARRIAGE, t, "carriage bolt")
    return a * INCH, h * INCH, sq * INCH


@dataclass(frozen=True)
class Washer:
    inner: float       # diameter of the hole (m)
    outer: float       # outside diameter (m)
    thickness: float   # (m)


WASHER_STANDARDS: Tuple[str, ...] = ("auto", "uss", "sae", "metric", "fender")


def flat_washer(t: Thread, standard: str = "auto") -> Washer:
    """A flat washer for that size. ``auto`` is the metric washer for metric sizes, SAE under 1/4 inch and USS from there."""
    if standard == "auto":
        standard = "metric" if t.metric else ("uss" if t.size in _USS_WASHER and not t.size.startswith("#") else "sae")
    if standard == "fender":
        table: Dict[str, Any] = _METRIC_FENDER if t.metric else _US_FENDER
    elif standard == "metric":
        if not t.metric:
            raise SizeError(f"{t.size} is a US size and a metric washer does not fit it.", 'Use "uss" or "sae".')
        table = _METRIC_WASHER
    elif standard in ("uss", "sae"):
        if t.metric:
            raise SizeError(f"{t.size} is a metric size and {standard.upper()} washers are made for US sizes.", 'Use "metric".')
        table = _USS_WASHER if standard == "uss" else _SAE_WASHER
    else:
        raise SizeError(f'"{standard}" is not a kind of flat washer.', f"Kinds: {', '.join(WASHER_STANDARDS)}.")
    inner, outer, thick = _need(table, t, f"{standard} washer" if standard != "metric" else "metric flat washer")
    unit = MM if t.metric else INCH
    return Washer(_f(inner) * unit, _f(outer) * unit, _f(thick) * unit)


def washer_size(size: Any) -> Thread:
    """The bolt a washer is for. Washers are also made for bolts larger than the thread tables go (to 2 inch)."""
    try:
        return thread(size)
    except SizeError:
        key = _us_big(size)
        if key is None:
            raise
        return Thread(key, key, "us", _f(key) * INCH, INCH / 4.5, "coarse", 4.5)


def _us_big(size: Any) -> Optional[str]:
    if not isinstance(size, str):
        return None
    s = _clean(size).lower().replace('"', "").replace("inch", "").replace(" in", "").strip()
    s = re.sub(r"^(\d+)\s+(\d+/\d+)$", r"\1-\2", s)
    return s if s in ("1-5/8", "1-3/4", "2") else None


def split_washer(t: Thread) -> Washer:
    table: Dict[str, Tuple[float, float, float]] = _METRIC_SPLIT if t.metric else _US_SPLIT
    unit = MM if t.metric else INCH
    if t.size in table:
        a, b, c = table[t.size]
        return Washer(a * unit, b * unit, c * unit)
    return Washer(t.diameter * 1.02, t.diameter * 1.75, t.diameter * 0.25)


def screw_eye(size: Any) -> Tuple[str, float, float, float]:
    """A screw eye by trade size ("112", "8", "214-1/2"): (size, wire diameter, eye inside diameter, length) in metres."""
    key = str(size).strip().lstrip("#")
    key = re.sub(r"\s+", "-", key)
    if isinstance(size, bool) or key not in _SCREW_EYES:
        raise SizeError(f'"{size}" is not a screw eye size.',
                        f"Screw eyes go by trade size: {', '.join(_SCREW_EYES)}. A smaller number is a larger eye.")
    w, eye, total = _SCREW_EYES[key]
    return key, w * INCH, eye * INCH, total * INCH


S_HOOK_STYLES: Tuple[str, ...] = tuple(_S_HOOKS)


def s_hook(style: str, length_value: Any, wire: Any = None) -> Tuple[float, float]:
    """An S-hook from the chart: (wire diameter, overall length) in metres."""
    if style not in _S_HOOKS:
        raise SizeError(f'"{style}" is not an S-hook style.', f"Styles: {', '.join(_S_HOOKS)}.")
    want = length(length_value, "The length of an S-hook")
    rows = [(w * INCH, _f(ln) * INCH) for w, ln in _S_HOOKS[style]]
    if wire is not None:
        wv = length(wire, "The wire of an S-hook")
        return min(rows, key=lambda r: (abs(r[1] - want), abs(r[0] - wv)))
    return min(rows, key=lambda r: abs(r[1] - want))


def s_hooks(style: str) -> List[Tuple[float, float]]:
    return [(w * INCH, _f(ln) * INCH) for w, ln in _S_HOOKS[style]]


def hitch_pin(wire: Any, shaft: Any = None) -> Tuple[float, float, float, float]:
    """A hitch pin clip: (wire diameter, smallest shaft, largest shaft, length) in metres."""
    w = length(wire, "The wire of a hitch pin clip")
    rows = [(a * INCH, _f(lo) * INCH, _f(hi) * INCH, ln * INCH) for a, lo, hi, ln in _HITCH_PINS]
    if shaft is not None:
        sh = length(shaft, "The shaft of a hitch pin clip")
        fit = [r for r in rows if r[1] - 1e-6 <= sh <= r[2] + 1e-6]
        if fit:
            return min(fit, key=lambda r: abs(r[0] - w))
    return min(rows, key=lambda r: abs(r[0] - w))


def hitch_pins() -> List[Tuple[float, float, float, float]]:
    return [(a * INCH, _f(lo) * INCH, _f(hi) * INCH, ln * INCH) for a, lo, hi, ln in _HITCH_PINS]


def thread_length(t: Thread, total: float) -> float:
    """How much of a bolt of that length is threaded: all of it when it is short, else twice the diameter and a bit."""
    if t.metric:
        std = 2 * t.diameter + (0.006 if total <= 0.125 else 0.012)
    else:
        std = 2 * t.diameter + (0.25 if total <= 6 * INCH else 0.5) * INCH
    return total if total <= std * 1.25 else std


def sizes_for(what: str) -> List[str]:
    """The sizes one kind of hardware comes in, as they are written in a scenario."""
    def both(us: Sequence[str], metric: Sequence[str]) -> List[str]:
        return list(metric) + list(us)
    tables: Dict[str, List[str]] = {
        "thread": both(US_SIZES, METRIC_SIZES),
        "hex_bolt": both(_US_HEX, _METRIC_HEX),
        "hex_nut": both(_US_NUT, _METRIC_HEX),
        "square_nut": both(_US_SQUARE_NUT, _METRIC_SQUARE_NUT),
        "machine_screw": both([k for k in _US_SCREW_HEAD["pan"] if k in _US_THREADS], _METRIC_SCREW_HEAD["pan"]),
        "gauge": list(GAUGE_SIZES),
        "lag": list(_LAG_TPI),
        "socket_cap": both(_US_SOCKET["cap"], _METRIC_SOCKET["cap"]),
        "socket_button": both(_US_SOCKET["button"], _METRIC_SOCKET["button"]),
        "socket_flat": both(_US_SOCKET["flat"], _METRIC_SOCKET["flat"]),
        "set_screw": both(_US_SET_KEY, _METRIC_SET_KEY),
        "shoulder": [k + " mm" for k in _METRIC_SHOULDER] + list(_US_SHOULDER),
        "carriage": both(_US_CARRIAGE, _METRIC_CARRIAGE),
        "washer": both(dict.fromkeys(list(_SAE_WASHER) + list(_USS_WASHER)), _METRIC_WASHER),
        "screw_eye": list(_SCREW_EYES),
    }
    return tables[what]


def describe_size(size: Any) -> Dict[str, Any]:
    """Everything the tables hold for one thread size: the card ``catalog M8`` prints."""
    t = thread(size)
    unit, name = (MM, "mm") if t.metric else (INCH, "in")
    r = (lambda v: round(v / unit, 3 if t.metric else 4))
    out: Dict[str, Any] = {"kind": "size", **t.describe(), "units": name}
    if t.metric:
        d, coarse, finer = _METRIC_THREADS[t.size]
        out["threads"] = [f"{t.size}x{_g(p)}" for p in (coarse, *finer)]
    else:
        d, coarse, fine, extra = _US_THREADS[t.size]
        out["threads"] = [f"{t.size}-{_g(p)}" for p in (coarse, fine, *extra) if p]
    parts: Dict[str, Any] = {}

    def attempt(key: str, fn: Any) -> None:
        try:
            parts[key] = fn()
        except SizeError:
            pass
    attempt("hex_bolt", lambda: {"wrench": hex_head(t).wrench, "head_height": r(hex_head(t).height)})
    attempt("hex_nut", lambda: {"wrench": hex_nut(t).wrench, "height": r(hex_nut(t).height),
                                "jam_height": r(hex_nut(t, "jam").height),
                                "nylon_lock_height": r(hex_nut(t, "nylon_lock").height)})
    for style in ("pan", "flat", "round", "truss"):
        attempt(f"{style}_head_screw", lambda s=style: {"head_diameter": r(screw_head(t, s).diameter),
                                                        "head_height": r(screw_head(t, s).height),
                                                        "phillips": bit(t, "phillips")[0], "star": bit(t, "star")[0],
                                                        "square": bit(t, "square")[0]})
    for style in ("cap", "button", "flat"):
        attempt(f"socket_{style}_screw", lambda s=style: {"head_diameter": r(socket_head(t, s).diameter),
                                                          "head_height": r(socket_head(t, s).height),
                                                          "hex_key": socket_head(t, s).key_label})
    attempt("set_screw", lambda: {"hex_key": set_screw_key(t)[1]})
    attempt("carriage_bolt", lambda: {"head_diameter": r(carriage_head(t)[0]), "head_height": r(carriage_head(t)[1])})
    for std in (("metric", "fender") if t.metric else ("sae", "uss", "fender")):
        attempt(f"{std}_washer", lambda s=std: {"inside": r(flat_washer(t, s).inner), "outside": r(flat_washer(t, s).outer),
                                                "thickness": r(flat_washer(t, s).thickness)})
    attempt("split_lock_washer", lambda: {"inside": r(split_washer(t).inner), "outside": r(split_washer(t).outer),
                                          "thickness": r(split_washer(t).thickness)})
    out["hardware"] = parts
    out["note"] = NOMINAL
    return out


NOMINAL = ("Dimensions are the nominal ones of the usual standards (ASME B18 and B1.1 for inch sizes, "
           "ISO and DIN for metric): good for building scenes, not for inspecting parts.")


def size_chart() -> Dict[str, Any]:
    """Every size the hardware comes in, as it is written in a scenario: what ``catalog sizes`` prints."""
    def series(system: str) -> List[str]:
        return [t.label for t in threads(system)]
    return {
        "kind": "sizes",
        "how": 'Write a size as text: "M8" or "1/4-20" for a thread ("M8x1.0", "1/4-28" for a fine one), "#8" for '
               'a wood or sheet metal screw, "13 mm" or "1/2 in" for a wrench or a length.',
        "threads": {"metric": series("metric"), "inch": series("us")},
        "screw_gauges": list(GAUGE_SIZES),
        "lag_bolts": list(_LAG_TPI),
        "wrenches": {"metric": [f"{_g(v)} mm" for v in WRENCH_MM], "inch": [f"{v} in" for v in WRENCH_INCH]},
        "hex_keys": {"metric": [f"{_g(v)} mm" for v in HEX_KEY_MM],
                     "inch": [f"{v} in" for v in HEX_KEY_INCH if isinstance(v, str)]},
        "next": "catalog with one size (\"M8\", \"1/4-20\") gives its card: the wrench, key and bit it takes "
                "and what its bolts, nuts, screws and washers measure.",
        "note": NOMINAL,
    }


def is_size(text: Any) -> bool:
    """Does this read as a thread size? (So ``catalog M8`` can answer with its card.)"""
    if not isinstance(text, str):
        return False
    try:
        thread(text)
        return True
    except SizeError:
        return False


__all__: Sequence[str] = (
    "Thread", "SizeError", "thread", "gauge", "lag", "threads", "length", "length_text", "inch_text", "about",
    "opening",
    "Hex", "hex_head", "hex_nut", "square_nut", "Head", "screw_head", "bit", "Socket", "socket_head",
    "set_screw_key", "Shoulder", "shoulder_bolt", "carriage_head", "Washer", "flat_washer", "split_washer",
    "washer_size", "screw_eye", "s_hook", "s_hooks", "hitch_pin", "hitch_pins", "thread_length", "sizes_for",
    "describe_size", "size_chart", "is_size", "NOMINAL", "US_SIZES", "METRIC_SIZES", "GAUGE_SIZES", "NUT_STYLES", "SCREW_HEADS", "DRIVES",
    "WASHER_STANDARDS", "S_HOOK_STYLES", "WRENCH_INCH", "WRENCH_MM", "HEX_KEY_INCH", "HEX_KEY_MM", "INCH", "MM",
)
