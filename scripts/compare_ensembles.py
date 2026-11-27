"""Score ensemble rules for MN3 + MiniFASNet from evaluate_axondata.py's CSV, per file and per frame.
usage: python3 scripts/compare_ensembles.py var/axondata_frames.csv"""
import csv, sys, math
from collections import defaultdict
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["face"] == "1"]
for r in rows: r["a"], r["b"], r["g"] = float(r["p_real_lightweight"]), float(r["p_real_minifasnet"]), r["genuine"] == "1"
CATS = ["3D_paper_mask","Cutout_attacks","Latex_mask","Replay_display_attacks","Replay_mobile_attacks",
        "Silicone_mask","Textile 3D Face Mask Attack Sample","Wrapped_3D_paper_mask"]
def evaluate(name, real):
    files = defaultdict(list)
    for r in rows: files[(r["category"], r["file"], r["g"])].append(real(r))
    caught = defaultdict(lambda: [0, 0]); gen = [0, 0]
    for (c, f, g), v in files.items():
        verdict = sum(v) * 2 > len(v)
        if g: gen[0] += verdict; gen[1] += 1
        else: caught[c][0] += not verdict; caught[c][1] += 1
    ap = sum(real(r) for r in rows if not r["g"]) / sum(not r["g"] for r in rows)
    bp = sum(not real(r) for r in rows if r["g"]) / sum(r["g"] for r in rows)
    att = sum(x[0] for x in caught.values())
    print(f"{name:34s} attacks {att:3d}/120  genuine {gen[0]:2d}/{gen[1]}  frame APCER {ap:5.1%} BPCER {bp:5.1%}  | "
          + " ".join(f"{caught[c][0]}" for c in CATS))
print(f"{'rule':34s} {'':41s}                    | 3Dp Cut Lat Disp Mob Sil Tex Wrap")
evaluate("MN3 alone (>0.5)", lambda r: r["a"] > .5)
evaluate("MiniFASNet alone (>0.5)", lambda r: r["b"] > .5)
evaluate("AND: both must say real", lambda r: r["a"] > .5 and r["b"] > .5)
evaluate("OR: either says real", lambda r: r["a"] > .5 or r["b"] > .5)
for w in (.3, .5, .7):
    evaluate(f"weighted mean {w:.1f}*MN3 (>0.5)", lambda r, w=w: w * r["a"] + (1 - w) * r["b"] > .5)
evaluate("geometric mean (>0.5)", lambda r: math.sqrt(r["a"] * r["b"]) > .5)
for t in (.2, .1, .05, .02):
    evaluate(f"MiniFAS real AND MN3 p_real>{t}", lambda r, t=t: r["b"] > .5 and r["a"] > t)
