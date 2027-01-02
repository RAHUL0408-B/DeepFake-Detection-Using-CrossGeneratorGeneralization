"""Compare models on the videos that check_videos.py has scored (video AUC + verdict counts).

    python prototype/compare_heads.py                      # every head found in results/video_check_results.json
    python prototype/compare_heads.py video_head_v1 video_head_v2

Labels come from the file names (Celeb-real*, YouTube-real* = real; Celeb-synthesis* = fake; or 'real'/'fake' in the name).
Only videos scored by ALL compared heads are used, so the numbers are comparable. Read-only: changes nothing.
"""
import json
import sys
from pathlib import Path

from sklearn.metrics import roc_auc_score

CACHE = Path(__file__).parent / "results" / "video_check_results.json"
AGGS = ("p_mean", "p_max", "p_top20")


def label_of(name: str):
    n = name.lower()
    if n.startswith(("celeb-real", "youtube-real")) or "real" in n:
        return 0
    if n.startswith("celeb-synthesis") or "fake" in n or "synth" in n:
        return 1
    return None


def main(heads: list[str]) -> None:
    d = json.loads(CACHE.read_text(encoding="utf-8"))
    by_head: dict[str, dict[str, dict]] = {}
    for key, rec in d.items():
        by_head.setdefault(rec["head"], {})[key.split("|")[0]] = rec
    heads = heads or sorted(by_head)
    common = set.intersection(*(set(by_head[h]) for h in heads)) if heads else set()
    common = {n for n in common if label_of(n) is not None}
    y = {n: label_of(n) for n in common}
    print(f"{len(common)} videos scored by all of {heads} ({sum(y.values())} fake, {len(y) - sum(y.values())} real)\n")
    print("| Model | AUC mean | AUC max | AUC top20 | real correct | fake flagged | fake called authentic |")
    print("|---|---|---|---|---|---|---|")
    for h in heads:
        recs = {n: by_head[h][n] for n in common}
        aucs = [roc_auc_score([y[n] for n in common], [recs[n][a] for n in common]) for a in AGGS]
        real = [r for n, r in recs.items() if y[n] == 0]
        fake = [r for n, r in recs.items() if y[n] == 1]
        ok_real = sum(r["verdict"].startswith("Likely Authentic") for r in real)
        flagged = sum("Manipulated" in r["verdict"] or "AI" in r["verdict"] for r in fake)
        missed = sum(r["verdict"].startswith("Likely Authentic") for r in fake)
        print(f"| {h} | {aucs[0]:.3f} | {aucs[1]:.3f} | {aucs[2]:.3f} | {ok_real}/{len(real)} | {flagged}/{len(fake)} | {missed}/{len(fake)} |")
    print("\nAUC of 0.5 = coin flip. With ~100 videos treat differences under 0.05 as noise.")


if __name__ == "__main__":
    main(sys.argv[1:])
