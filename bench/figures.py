"""Draws the README figures.

    python bench/figures.py record   # run the three builds and save token timings
    python bench/figures.py race     # assets/race.gif, replayed in real time
    python bench/figures.py ladder   # assets/ladder-{light,dark}.svg
"""
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
RACE = ROOT / "bench/results/race.json"
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."
TOKENS = 280
LANES = [
    ("Plain C++", "1 thread, f32", ["--kernel", "scalar", "-t", "1"], "f32", 30),
    ("+ NEON, 4 threads", "f32", [], "f32", TOKENS),
    ("+ 4-bit weights", "4 threads, q4_0", [], "q4_0", TOKENS),
]


def record():
    out = []
    for title, detail, flags, kind, n in LANES:
        cmd = [ROOT / "build/barelm", "run", "-m", ROOT / f"models/smollm2-360m-{kind}.gguf", "--chat", "-p", PROMPT, "-n", n, *flags]
        p = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        events, start = [], None
        while chunk := os.read(p.stdout.fileno(), 4096):
            now = time.perf_counter()
            start = start or now
            events.append([round(now - start, 4), chunk.decode(errors="replace")])
        p.wait()
        events[-1][1] = events[-1][1].rstrip("\n")
        events = [e for e in events if e[1]]
        out.append({"title": title, "detail": detail, "events": events})
        print(f"{title}: {len(events)} tokens in {events[-1][0]:.2f} s")
    RACE.write_text(json.dumps(out) + "\n")


def race():
    from PIL import Image, ImageDraw, ImageFont

    S = 2  # drawn at twice the size, then scaled down for smooth text
    W, H, PAD, TOP = 1200, 600, 24, 92
    BG, PANEL, INK, DIM, ACCENT, TRACK = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#3fb950", "#30363d"
    font = lambda size, bold=False: ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", size * S, index=1 if bold else 0)
    title_f, small_f, body_f, big_f = font(18, True), font(13), font(13), font(24, True)
    lanes = json.loads(RACE.read_text())
    pane = (W - PAD * 4) / 3
    chars = int((pane - 32) * S / body_f.getlength("x"))
    line_h, max_lines = 18, (H - TOP - 74) // 18

    def wrap(text):
        lines = []
        for paragraph in text.split("\n"):
            line = ""
            for word in paragraph.split(" "):
                if line and len(line) + 1 + len(word) > chars:
                    lines.append(line)
                    line = word
                else:
                    line = f"{line} {word}" if line else word
            lines.append(line)
        return lines[-max_lines:]

    def frame(t):
        img = Image.new("RGB", (W * S, H * S), BG)
        d = ImageDraw.Draw(img)
        for i, lane in enumerate(lanes):
            x = PAD + i * (pane + PAD)
            d.rounded_rectangle([x * S, PAD * S, (x + pane) * S, (H - PAD) * S], 10 * S, fill=PANEL)
            shown = [e for e in lane["events"] if e[0] <= t]
            total = len(lane["events"])
            done = len(shown) == total and total >= TOKENS - 1
            rate = (total - 1) / lane["events"][-1][0]
            d.text(((x + 16) * S, 38 * S), lane["title"], font=title_f, fill=INK)
            d.text(((x + 16) * S, 64 * S), lane["detail"], font=small_f, fill=DIM)
            label = f"{rate:.0f}" if rate >= 10 else f"{rate:.1f}"
            d.text(((x + pane - 16) * S, 38 * S), label, font=big_f, fill=ACCENT if done else INK, anchor="ra")
            d.text(((x + pane - 16) * S, 66 * S), "tokens/s", font=small_f, fill=DIM, anchor="ra")
            for k, line in enumerate(wrap("".join(e[1] for e in shown))):
                d.text(((x + 16) * S, (TOP + 6 + k * line_h) * S), line, font=body_f, fill=INK)
            y = H - PAD - 26
            d.rounded_rectangle([(x + 16) * S, y * S, (x + pane - 16) * S, (y + 6) * S], 3 * S, fill=TRACK)
            width = (pane - 32) * min(1, len(shown) / TOKENS)
            if width > 6:
                d.rounded_rectangle([(x + 16) * S, y * S, (x + 16 + width) * S, (y + 6) * S], 3 * S, fill=ACCENT)
        return img.resize((W, H), Image.LANCZOS)

    end = max(l["events"][-1][0] for l in lanes if len(l["events"]) >= TOKENS - 1) + 0.1
    step = 0.05
    frames = [frame(k * step) for k in range(int(end / step) + 1)]
    palette = frames[-1].quantize(64)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [int(step * 1000)] * (len(frames) - 1) + [2000]
    path = ROOT / "assets/race.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    frames[len(frames) // 4].convert("RGB").save(ROOT / "build/race-frame.png")
    print(f"{path.name}: {len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB")


def ladder():
    import matplotlib

    matplotlib.use("svg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    plt.rcParams["svg.hashsalt"] = "barelm"
    steps = json.loads((ROOT / "bench/results/ladder.json").read_text())["results"]
    names = [s["step"] for s in steps]
    for mode, ink, dim, bar, base in (("light", "#191919", "#666666", "#257de0", "#d0d7de"), ("dark", "#efefef", "#9c9c9c", "#338ced", "#30363d")):
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.1), sharey=True)
        for ax, key, title in ((axes[0], "generate", "Generating text"), (axes[1], "prompt", "Reading a prompt")):
            values = [s[key]["median"] for s in steps]
            ax.barh(range(len(steps)), values, height=0.56, color=bar)
            for y, v in enumerate(values):
                ax.text(v + max(values) * 0.015, y, f"{v:,.0f}" if v >= 10 else f"{v:.1f}", va="center", color=ink, fontsize=11)
            ax.set_title(title, loc="left", color=ink, fontsize=12.5, fontweight="bold", pad=12)
            ax.text(1, 1.055, "tokens per second", transform=ax.transAxes, ha="right", color=dim, fontsize=10)
            ax.set_xlim(0, max(values) * 1.13)
            ax.set_xticks([])
            ax.set_yticks(range(len(steps)), names)
            ax.tick_params(axis="y", length=0, labelcolor=ink, labelsize=11)
            for side in ("top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.spines["left"].set_color(base)
        axes[0].invert_yaxis()
        fig.tight_layout(w_pad=2.5)
        fig.savefig(ROOT / f"assets/ladder-{mode}.svg", transparent=True, metadata={"Date": None})
        plt.close(fig)


if __name__ == "__main__":
    jobs = {"record": record, "race": race, "ladder": ladder}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    jobs[sys.argv[1]]()
