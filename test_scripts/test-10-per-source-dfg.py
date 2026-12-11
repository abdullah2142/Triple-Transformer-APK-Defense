"""
Test 10 -- text-only vs DFG-aware attention, broken down by data source.

The paper's per-source table (tab:per_source) covers one text-only model only.
This script asks the question a reviewer will ask: does the DFG help on the
parts of the corpus where the graph is well formed (Draper, Devign, Juliet:
97-100% brace-balanced, human-written names), even if it does not help on
LVDAndro (16.7% brace-balanced)?

No retraining and no dataset change. It reads the corpus once, read-only, to
recover each test sample's source and whether its braces balance, then
rescores prediction files that already exist.

Two steps, so only step 1 needs the corpus:
  1. On Kaggle, with the dataset attached, export per-sample metadata:
       python test-10-per-source-dfg.py --data <dataset_graphcodebert.jsonl> --out <dir>
  2. Anywhere, with no corpus, run the analysis on the exported metadata:
       python test-10-per-source-dfg.py --meta <dir> --manifest <manifest.json> --out <dir>
  (--data and --manifest together do both in one run.)

The manifest is a JSON list of runs:
    [{"backbone": "GraphCodeBERT", "arm": "text", "seed": 42, "path": ".../probs.npy"},
     {"backbone": "GraphCodeBERT", "arm": "dfg",  "seed": 42, "path": ".../probs.npy"}, ...]
Each probs file is either shape (N,) = P(vulnerable) or (N, 2) = softmax, with
N = 18,541 rows in the canonical duplicate-filtered test order. A text and a
DFG run with the same backbone and seed form one pair.

Outputs (in --out):
    test10_per_source_dfg.txt   the report
    test10_per_source_dfg.json  the same numbers, machine-readable
    test_sources.npy            source of each of the 18,541 test samples
    test_brace_balanced.npy     brace balance of each test sample
The two .npy files let later analyses run without the corpus.
"""

import argparse, json, math, os, sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from split_and_filter import get_split_indices  # canonical split, unchanged

THRESHOLD = 0.50          # the paper's decision threshold (sec:metrics)
EXPECTED_N = 18541
EXPECTED_SOURCES = {"LVDAndro": 7482, "Draper": 6856, "Juliet": 1815, "Devign": 2388}
SOURCE_ORDER = ["LVDAndro", "Draper", "Devign", "Juliet"]


# ---- distributions, numpy-only so the script runs without SciPy ------------
def chi2_sf_df1(x):
    """Upper tail of chi-square with 1 df."""
    return math.erfc(math.sqrt(x / 2.0))


def binom_two_sided_p(k, n):
    """Exact two-sided binomial test at p = 0.5 (symmetric, so 2 x lower tail)."""
    k = min(k, n - k)
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
            for i in range(k + 1)]
    m = max(logs)
    tail = math.exp(m) * sum(math.exp(v - m) for v in logs)
    return min(1.0, 2.0 * tail)


def t_sf(t, df):
    """Upper tail of Student's t, by Simpson integration of the density."""
    t = abs(t)
    if math.isinf(t):
        return 0.0
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    steps = 20000
    h = t / steps
    xs = np.linspace(0.0, t, steps + 1)
    ys = c * (1 + xs ** 2 / df) ** (-(df + 1) / 2)
    area = h / 3 * (ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-1:2].sum())
    return max(0.0, 0.5 - area)


def t_ppf_975(df):
    """Two-sided 95% critical value, by bisection on t_sf."""
    lo, hi = 0.0, 100.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf(mid, df) > 0.025 else (lo, mid)
    return (lo + hi) / 2


def braces_balanced(code):
    """True when every '}' closes an earlier '{' and none is left open."""
    depth = 0
    for ch in code:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def braces_count_equal(code):
    """Weaker check: same number of '{' and '}'. Reported for comparison."""
    return code.count("{") == code.count("}")


def load_test_metadata(data_path):
    _, _, test_idx, report_sources = get_split_indices(data_path)
    wanted = {i: k for k, i in enumerate(test_idx)}
    n = len(test_idx)
    labels = np.full(n, -1, dtype=np.int64)
    balanced = np.zeros(n, dtype=bool)
    count_equal = np.zeros(n, dtype=bool)
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            k = wanted.get(i)
            if k is None:
                continue
            e = json.loads(line)
            code = str(e.get("code", ""))
            labels[k] = int(e["label"])
            balanced[k] = braces_balanced(code)
            count_equal[k] = braces_count_equal(code)
    sources = np.array([report_sources[i] for i in test_idx])
    return labels, sources, balanced, count_equal


def load_probs(path):
    a = np.load(path, allow_pickle=False)
    if a.ndim == 2 and a.shape[1] == 2:
        a = a[:, 1]
    if a.ndim != 1:
        raise ValueError(f"{path}: unexpected shape {a.shape}")
    return a.astype(np.float64)


def mcnemar_p(correct_a, correct_b):
    """Chi-square with continuity correction, as in test-8 (statsmodels
    exact=False, correction=True). Exact binomial p alongside, since some
    subsets are small."""
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    if b + c == 0:
        return 1.0, 1.0, b, c
    chi = (abs(b - c) - 1) ** 2 / (b + c)
    return chi2_sf_df1(chi), binom_two_sided_p(min(b, c), b + c), b, c


def paired_summary(deltas):
    """Mean, 95% CI and paired t-test over seeds (df = n - 1), as in the paper."""
    d = np.asarray(deltas, dtype=np.float64)
    n = len(d)
    mean = float(d.mean())
    if n < 2:
        return {"n": n, "mean": mean}
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    tcrit = t_ppf_975(n - 1)
    if se == 0:
        t, p = float("inf") if mean else 0.0, 0.0 if mean else 1.0
    else:
        t = mean / se
        p = 2 * t_sf(t, n - 1)
    return {"n": n, "mean": mean, "sd": sd, "ci_low": mean - tcrit * se,
            "ci_high": mean + tcrit * se, "t": t, "p": p}


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="dataset_graphcodebert.jsonl (reads the corpus)")
    src.add_argument("--meta", help="folder with test_labels.npy, test_sources.npy, "
                                    "test_brace_balanced.npy, test_brace_count_equal.npy "
                                    "from an earlier --data run (no corpus needed)")
    ap.add_argument("--manifest", default=None,
                    help="JSON list of runs; omit to only export the per-sample metadata")
    ap.add_argument("--out", default=".")
    ap.add_argument("--labels", default=None,
                    help="optional test_labels.npy, checked against the corpus labels")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.data:
        labels, sources, balanced, count_equal = load_test_metadata(args.data)
    else:
        ld = lambda f: np.load(os.path.join(args.meta, f), allow_pickle=False)
        labels, sources = ld("test_labels.npy"), ld("test_sources.npy")
        balanced, count_equal = ld("test_brace_balanced.npy"), ld("test_brace_count_equal.npy")

    # ---- fail closed on anything that would make the numbers meaningless ----
    assert len(labels) == EXPECTED_N, f"test set has {len(labels)} rows, expected {EXPECTED_N}"
    assert (labels >= 0).all(), "some test rows were not found in the corpus"
    got = dict(Counter(sources.tolist()))
    assert got == EXPECTED_SOURCES, f"per-source counts {got} != {EXPECTED_SOURCES}"
    if args.labels:
        saved = np.load(args.labels)
        assert np.array_equal(saved, labels), "saved test_labels.npy disagrees with the corpus order"

    if args.data:
        np.save(os.path.join(args.out, "test_labels.npy"), labels)
        np.save(os.path.join(args.out, "test_sources.npy"), sources.astype("U8"))
        np.save(os.path.join(args.out, "test_brace_balanced.npy"), balanced)
        np.save(os.path.join(args.out, "test_brace_count_equal.npy"), count_equal)
        print("Exported per-sample metadata (4 .npy files, about 0.9 MB in total) to",
              os.path.abspath(args.out))
        for s in SOURCE_ORDER:
            m = sources == s
            print(f"  {s:9s} n={m.sum():5,d}  brace-balanced {balanced[m].mean():6.1%}"
                  f"   equal counts {count_equal[m].mean():6.1%}")
    if not args.manifest:
        return

    runs = json.load(open(args.manifest, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(args.manifest))
    for r in runs:  # relative paths are relative to the manifest file
        if not os.path.isabs(r["path"]):
            r["path"] = os.path.join(base, r["path"])
    correct = {}
    lines = []
    out = {"threshold": THRESHOLD, "subsets": {}, "pairs": {}, "summary": {}}

    def say(s=""):
        print(s)
        lines.append(s)

    say("Test 10 -- text-only vs DFG-aware attention, by data source")
    say("=" * 78)
    say(f"Test set: {len(labels):,} duplicate-filtered samples, threshold {THRESHOLD:.2f}")
    say("Delta = text accuracy minus DFG accuracy, in points. Positive favours text.")
    say("")
    say("Brace balance of the test set (paper, sec:quality: LVDAndro 16.7%, Draper 99.5%,")
    say("Devign 97.4%, Juliet 100%). Two definitions, to show which one the paper used:")
    for s in SOURCE_ORDER:
        m = sources == s
        say(f"  {s:9s} n={m.sum():5,d}  balanced (proper nesting) {balanced[m].mean():6.1%}"
            f"   equal counts {count_equal[m].mean():6.1%}")
    say("")

    # ---- subsets: each source, plus the LVDAndro split by brace balance ----
    subsets = {s: sources == s for s in SOURCE_ORDER}
    subsets["LVDAndro, balanced"] = (sources == "LVDAndro") & balanced
    subsets["LVDAndro, unbalanced"] = (sources == "LVDAndro") & ~balanced
    subsets["Draper+Devign (named C/C++)"] = np.isin(sources, ["Draper", "Devign"])
    subsets["All balanced code"] = balanced
    subsets["All"] = np.ones(len(labels), dtype=bool)
    for name, m in subsets.items():
        out["subsets"][name] = int(m.sum())

    # ---- per-run accuracy, checked against what the paper reports ----
    say("Runs loaded (overall accuracy -- compare with the paper's tables):")
    for r in runs:
        p = load_probs(r["path"])
        assert len(p) == len(labels), f"{r['path']}: {len(p)} rows, expected {len(labels)}"
        # Strict ">" so that a probability of exactly 0.5 goes to class 0, as argmax
        # does in the training notebooks (two CodeBERT+DFG runs have one such tie each).
        pred = (p > THRESHOLD).astype(np.int64)
        key = (r["backbone"], r["arm"], int(r["seed"]))
        assert key not in correct, f"duplicate run in manifest: {key}"
        correct[key] = pred == labels
        say(f"  {r['backbone']:14s} {r['arm']:4s} seed {int(r['seed']):5d}  "
            f"{correct[key].mean():.4%}   {r['path']}")
    say("")

    pairs = defaultdict(dict)
    for (bb, arm, seed), c in correct.items():
        pairs[(bb, seed)][arm] = c
    pairs = {k: v for k, v in pairs.items() if "text" in v and "dfg" in v}
    backbones = sorted({bb for bb, _ in pairs})

    for bb in backbones:
        seeds = sorted(s for b, s in pairs if b == bb)
        say("-" * 78)
        say(f"{bb}  (seeds: {', '.join(map(str, seeds))})")
        say("-" * 78)
        say(f"  {'subset':28s} {'n':>6s} {'seed':>5s} {'text':>9s} {'DFG':>9s} "
            f"{'delta':>8s} {'b/c':>11s} {'McN p':>7s} {'exact p':>8s}")
        for name, m in subsets.items():
            deltas = []
            for seed in seeds:
                ct, cd = pairs[(bb, seed)]["text"][m], pairs[(bb, seed)]["dfg"][m]
                at, ad = ct.mean() * 100, cd.mean() * 100
                p_chi, p_exact, b, c = mcnemar_p(ct, cd)
                deltas.append(at - ad)
                say(f"  {name:28s} {m.sum():6,d} {seed:5d} {at:8.3f}% {ad:8.3f}% "
                    f"{at - ad:+8.3f} {b:5d}/{c:<5d} {p_chi:7.3f} {p_exact:8.3f}")
                out["pairs"].setdefault(bb, {}).setdefault(name, []).append(
                    {"seed": seed, "n": int(m.sum()), "text": at, "dfg": ad,
                     "delta": at - ad, "b": b, "c": c, "mcnemar_p": p_chi,
                     "exact_p": p_exact})
            s = paired_summary(deltas)
            out["summary"].setdefault(bb, {})[name] = s
            if s["n"] >= 2:
                say(f"  {'':28s} {'':6s} {'mean':>5s} {'':9s} {'':9s} {s['mean']:+8.3f}"
                    f"  95% CI [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}]"
                    f"  t({s['n'] - 1})={s['t']:.2f} p={s['p']:.3f}")
            say("")

    # ---- one compact table: mean delta per subset per backbone ----
    say("=" * 78)
    say("Mean delta (text - DFG, points) per subset; [seeds favouring text / seeds]")
    say("=" * 78)
    for i, bb in enumerate(backbones):
        say(f"  ({chr(65 + i)}) {bb}")
    say(f"  {'subset':28s}" + "".join(f"{'(' + chr(65 + i) + ')':>16s}" for i in range(len(backbones))))
    for name in subsets:
        row = f"  {name:28s}"
        for bb in backbones:
            ds = [x["delta"] for x in out["pairs"][bb][name]]
            row += f"{np.mean(ds):+10.3f} [{sum(d > 0 for d in ds)}/{len(ds)}]"
        say(row)
    say("")
    say("Reading guide: Juliet is near 100% for every model, so its delta carries")
    say("no information. Subsets under ~1,000 samples give wide intervals; use the")
    say("exact p there. These are exploratory comparisons, not new hypothesis tests.")

    with open(os.path.join(args.out, "test10_per_source_dfg.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "test10_per_source_dfg.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nWritten to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
