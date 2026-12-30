"""Render README animations from the archived acquisition study.

Pass the directory containing the two diagnostic NPZ files produced by the
measured acquisition workflow in docs/ACQUISITION_FAILURES.md.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/acquisition-20261105"
BG, CARD, TEXT, MUTED = "#101a2c", "#16243b", "#f2f7ff", "#b1c0d5"
TEAL, GOLD, LINE = "#62d4bd", "#f7c477", "#405371"
SIZE = (1040, 414)
STRESS = (
    ("clean", "Clean measurements", "Start with the untouched detector traces."),
    ("bandlimit_20mhz", "Added 20 MHz low-pass", "This filter attenuates high frequencies. The augmented arm fares worse."),
    ("channel_jitter_5ns", "5 ns channel timing jitter", "Independent timing shifts raise error in both arms."),
    ("sparse_every_second", "Half the detectors retained", "Keeping every second channel raises error in both arms."),
    ("combined", "Combined stress", "Bandwidth loss, timing delay, channel outage, and noise act together."),
)
DAS = (
    ("nominal", "Nominal assumptions", "Sound speed 1,500 m/s and time origin 0 s are assumed."),
    ("sparse_half", "Half the detectors retained", "Every second detector trace is zero-filled."),
    ("contiguous_outage", "Central detector outage", "The middle quarter of detector traces is zero-filled."),
    ("trigger_two_samples", "Trigger delayed by 50 ns", "Recorded waveforms are shifted by two time samples."),
    ("sound_speed_minus_5pct", "Assumed sound speed reduced by 5%", "The same traces are reconstructed at 1,425 m/s."),
)


def text(draw, xy, value, size=20, color=TEXT):
    draw.text(xy, value, font=ImageFont.load_default(size=size), fill=color)


def panel(title, subtitle, step, length):
    frame = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(frame)
    text(draw, (28, 24), title, 33)
    text(draw, (29, 66), subtitle, 19, MUTED)
    for index in range(length):
        x = SIZE[0] - 28 - (length - index) * 20
        draw.rounded_rectangle((x, 37, x + 13, 42), radius=2, fill=TEAL if index == step else LINE)
    return frame, draw


def synthetic_frames():
    plot = json.loads((ARCHIVE / "synthetic/failures.json").read_text(encoding="utf-8"))
    scores = {(row["case"], row["checkpoint_index"]): row for row in plot["summary"]}
    for step, (key, title, note) in enumerate(STRESS):
        frame, draw = panel("How acquisition stress changes error", "SYNTHETIC PILOT  /  10 DEVELOPMENT SOURCES", step, len(STRESS))
        draw.rounded_rectangle((28, 108, 1012, 332), radius=15, fill=CARD)
        text(draw, (49, 127), title, 29)
        text(draw, (49, 169), "Macro RMSE (lower is better)", 19, MUTED)
        for index, (name, color) in enumerate((("Unaugmented", GOLD), ("Augmented", TEAL))):
            row = scores[key, index]
            if row["source_count"] != 10:
                raise ValueError(f"Unexpected source count for {key}")
            score = row["macro_rmse"]
            if not 0 <= score <= .12:
                raise ValueError(f"RMSE for {key} falls outside the fixed chart scale")
            y = 212 + index * 58
            text(draw, (49, y + 2), name, 20)
            draw.rounded_rectangle((234, y, 852, y + 28), radius=5, fill=BG)
            draw.rounded_rectangle((234, y, 234 + round(618 * score / .12), y + 28), radius=5, fill=color)
            text(draw, (879, y), f"{score:.5f}", 22)
        text(draw, (29, 347), note, 20)
        text(draw, (29, 378), "Fixed scale across frames  /  Same two checkpoints in every condition", 17, MUTED)
        yield frame


def measured_frames(folder):
    source = json.loads((ARCHIVE / "measured/audit.json").read_text(encoding="utf-8"))
    stats = {row["device"]: {case["case"]: case for case in row["cases"]} for row in source}
    palette = matplotlib.colormaps["RdBu_r"]
    with np.load(folder / "invision_diagnostics.npz") as invision, np.load(folder / "tropus_diagnostics.npz") as tropus:
        maps = (("invision", "InVision", invision), ("tropus", "TROPUS", tropus))
        limits = {device: max(float(np.max(np.abs(data[key]))) for key, _, _ in DAS) for device, _, data in maps}
        for step, (key, title, note) in enumerate(DAS):
            frame, draw = panel("What changes on a measured phantom?", "DIAGNOSTIC DELAY-AND-SUM  /  ONE RECORD PER DEVICE", step, len(DAS))
            for (device, name, data), x in zip(maps, (28, 531)):
                draw.rounded_rectangle((x, 108, x + 481, 326), radius=15, fill=CARD)
                values = data[key]
                if not np.all(np.isfinite(values)) or limits[device] <= 0:
                    raise ValueError(f"Invalid map for {device}/{key}")
                nominal = data["nominal"]
                observed = float(np.linalg.norm(values - nominal) / np.linalg.norm(nominal))
                expected = stats[device][key]["relative_change_from_nominal_das"]
                if not np.isclose(observed, expected, atol=1e-6):
                    raise ValueError(f"Map differs from the archived audit for {device}/{key}")
                rgb = palette((values / limits[device] + 1) / 2, bytes=True)[:, :, :3]
                frame.paste(Image.fromarray(rgb).resize((182, 182), Image.Resampling.NEAREST), (x + 17, 126))
                text(draw, (x + 220, 139), name, 26)
                text(draw, (x + 220, 190), f"{expected:.3f}", 32, TEAL)
                text(draw, (x + 220, 232), "Relative map change", 19, MUTED)
                text(draw, (x + 220, 259), "from nominal", 19, MUTED)
            text(draw, (29, 340), title, 25)
            text(draw, (29, 371), note + "  Sensitivity only.", 17, MUTED)
            text(draw, (29, 393), "OpenQPAIData / CC BY 4.0 / doi.org/10.5281/zenodo.14044853", 14, MUTED)
            yield frame


def save(frames, path):
    frames = [frame.quantize(colors=128, dither=Image.Dither.NONE) for frame in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=2200, loop=0, disposal=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measured-run", type=Path, required=True)
    args = parser.parse_args()
    output = ROOT / "docs/assets"
    save(synthetic_frames(), output / "synthetic-stress.gif")
    save(measured_frames(args.measured_run), output / "measured-sensitivity.gif")


if __name__ == "__main__":
    main()
