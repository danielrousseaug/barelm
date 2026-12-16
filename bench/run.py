"""Benchmarks barelm against llama.cpp and measures each optimization on its own.

    python bench/run.py compare     # both engines, same files, 4 threads, CPU only
    python bench/run.py ladder      # one optimization added at a time
    python bench/run.py startup     # cold process to first token, and peak memory

Needs `make`, `make model` and `scripts/get_llamacpp.sh`. Writes bench/results/.
Engines take turns one short run at a time, and every run waits for the machine to
be mostly idle, so background load does not favor either one. Tables use medians.
"""
import json
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
BARELM = ROOT / "build/barelm"
LLAMA = ROOT / "third_party/llama.cpp/build/bin"
LLAMA_ACCELERATE = ROOT / "third_party/llama.cpp/build-accelerate/bin"
THREADS = 4
TYPES = ["f32", "q8_0", "q4_0"]


def model(kind):
    return str(ROOT / f"models/smollm2-360m-{kind}.gguf")


def output(cmd):
    return subprocess.run([str(c) for c in cmd], check=True, capture_output=True, text=True).stdout


def barelm(kind, prompt, gen, reps, *extra):
    return json.loads(output([BARELM, "bench", "-m", model(kind), "-p", prompt, "-n", gen, "-r", reps, "--json", *extra]))


def llama(kind, prompt, gen, reps, bin_dir=LLAMA):
    runs = json.loads(output([bin_dir / "llama-bench", "-m", model(kind), "-t", THREADS, "-ngl", 0,
                              "-p", prompt, "-n", gen, "-r", reps, "-o", "json"]))
    return {"prompt" if r["n_prompt"] else "generate": r["samples_ts"] for r in runs}


def summary(samples):
    return {"median": round(statistics.median(samples), 1), "min": round(min(samples), 1), "max": round(max(samples), 1)}


def wait_for_idle(percent=80, attempts=20):
    """Blocks until the CPU is mostly idle over a one-second window (macOS only)."""
    if platform.system() != "Darwin":
        return
    for _ in range(attempts):
        top = output(["top", "-l", "2", "-s", "1", "-n", "0", "-stats", "cpu"])
        if float(re.findall(r"([\d.]+)% idle", top)[-1]) >= percent:
            return
    print("warning: machine stayed busy", file=sys.stderr)


def compare(rounds=8, reps=1):
    engines = {"barelm": barelm, "llama.cpp": llama}
    if LLAMA_ACCELERATE.exists():
        engines["llama.cpp + Accelerate"] = lambda *a: llama(*a, bin_dir=LLAMA_ACCELERATE)
    samples = {}
    for r in range(rounds):
        order = list(engines.items())
        for kind in TYPES:
            for name, run in order if r % 2 == 0 else reversed(order):
                wait_for_idle()
                for phase, values in run(kind, 512, 64, reps).items():
                    samples.setdefault((name, kind, phase), []).extend(values)
    out = {}
    for (name, kind, phase), values in samples.items():
        out.setdefault(name, {}).setdefault(kind, {})[phase] = summary(values)
        print(f"{name:24} {kind:5} {phase:9} {out[name][kind][phase]}")
    return out


def ladder():
    steps = [
        ("Plain C++", "f32", "scalar", 1),
        ("+ NEON vectors", "f32", "neon", 1),
        ("+ packing and blocking", "f32", "packed", 1),
        ("+ 4 threads", "f32", "packed", THREADS),
        ("+ 8-bit weights", "q8_0", "packed", THREADS),
        ("+ 4-bit weights", "q4_0", "packed", THREADS),
    ]
    out = []
    for name, kind, kernel, threads in steps:
        gen, reps = (16, 2) if kernel == "scalar" else (64, 7)
        wait_for_idle()
        r = barelm(kind, 128, gen, reps, "--kernel", kernel, "-t", threads)
        out.append({"step": name, "type": kind, "kernel": kernel, "threads": threads,
                    "prompt": summary(r["prompt"]), "generate": summary(r["generate"])})
        print(f"{name:24} prompt {out[-1]['prompt']['median']:8} generate {out[-1]['generate']['median']:8}")
    return out


def startup(rounds=5):
    """Whole-process time to print one token after a 512-token prompt, with the model
    file already in the OS cache, and the peak memory the process owns."""
    text = (ROOT / "models/wikitext/wikitext-2-raw/wiki.test.raw").read_text()[:4000]
    lo, hi = 0, len(text)
    tmp = ROOT / "build/prompt.txt"
    while lo < hi:  # longest prefix that is at most 512 tokens
        mid = (lo + hi + 1) // 2
        tmp.write_text(text[:mid])
        lo, hi = (mid, hi) if len(output([BARELM, "tokenize", "-m", model("q8_0"), "-f", tmp]).split()) <= 512 else (lo, mid - 1)
    tmp.write_text(text[:lo])

    out = {}
    for kind in TYPES:
        cmds = {
            "barelm": [BARELM, "run", "-m", model(kind), "-p", text[:lo], "-n", 1, "-c", 1024, "-t", THREADS],
            "llama.cpp": [LLAMA / "llama-completion", "-m", model(kind), "-f", tmp, "-n", 1, "-c", 1024, "-t", THREADS,
                          "-ngl", 0, "--no-warmup", "--temp", 0, "-no-cnv"],
        }
        for name, cmd in cmds.items():
            subprocess.run([str(c) for c in cmd], check=True, capture_output=True, stdin=subprocess.DEVNULL)
        times, memory = {n: [] for n in cmds}, {n: [] for n in cmds}
        for _ in range(rounds):
            for name, cmd in cmds.items():
                wait_for_idle()
                t0 = time.perf_counter()
                p = subprocess.run(["/usr/bin/time", "-l", *map(str, cmd)], check=True, capture_output=True,
                                   text=True, stdin=subprocess.DEVNULL)
                times[name].append((time.perf_counter() - t0) * 1e3)
                memory[name].append(int(re.search(r"(\d+)\s+peak memory footprint", p.stderr)[1]) / 1e6)
        for name in cmds:
            out.setdefault(name, {})[kind] = {"first_token_ms": summary(times[name]), "memory_mb": summary(memory[name])}
            print(f"{name:10} {kind:5} first token {out[name][kind]['first_token_ms']} ms, memory {out[name][kind]['memory_mb']} MB")
    return out


def machine():
    cpu = output(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() if platform.system() == "Darwin" else platform.processor()
    commit = output(["git", "-C", ROOT / "third_party/llama.cpp", "describe", "--tags", "--always"]).strip()
    return {"cpu": cpu, "os": platform.platform(), "threads": THREADS, "llama.cpp": commit}


if __name__ == "__main__":
    jobs = {"compare": compare, "ladder": ladder, "startup": startup}
    if len(sys.argv) != 2 or sys.argv[1] not in jobs:
        sys.exit(__doc__)
    name = sys.argv[1]
    result = {"machine": machine(), "results": jobs[name]()}
    path = ROOT / f"bench/results/{name}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path.relative_to(ROOT)}")
