#!/usr/bin/env python3
"""Assemble the vanilla-vs-guarded A/B trajectory table from two run dirs.

Usage: python scripts/ab_table.py <vanilla_dir> <guarded_dir>
Reads experiment_log.jsonl (per-round eval metrics) and hpo_history.jsonl (beta
proposed AFTER each round) from each dir and prints an aligned comparison table
plus a best/final summary.
"""
import json
import sys


def load_evals(path):
    rows = {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        m = d.get("metrics", d)
        r = d.get("round")
        lp = m.get("eval/chosen_logprob")
        js = m.get("judge_score") or m.get("eval/judge_score")
        win = m.get("eval/win_vs_base") or m.get("win_vs_base")
        if lp is None and js is None:
            continue
        rows[r] = {"judge": js, "win": win, "anchor": lp}
    return rows


def load_betas(path):
    b = {}
    try:
        for i, line in enumerate(open(path), 1):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            b[i] = d.get("beta")
    except FileNotFoundError:
        pass
    return b


def fmt(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else "-"


def main():
    vdir, gdir = sys.argv[1], sys.argv[2]
    V = load_evals(f"{vdir}/experiment_log.jsonl")
    G = load_evals(f"{gdir}/experiment_log.jsonl")
    Vb = load_betas(f"{vdir}/hpo_history.jsonl")
    Gb = load_betas(f"{gdir}/hpo_history.jsonl")

    base = V.get(0, {}).get("judge")
    print(f"baseline judge = {fmt(base)}\n")
    h = "{:>2} | {:>13} {:>8} {:>7} | {:>13} {:>8} {:>7}".format(
        "r", "VANILLA judge", "anchor", "beta->", "GUARD judge", "anchor", "beta->")
    print(h)
    print("-" * len(h))
    rounds = sorted(set(V) | set(G))
    for r in rounds:
        v, g = V.get(r, {}), G.get(r, {})
        print("{:>2} | {:>13} {:>8} {:>7} | {:>13} {:>8} {:>7}".format(
            r,
            fmt(v.get("judge")), fmt(v.get("anchor")), fmt(Vb.get(r)),
            fmt(g.get("judge")), fmt(g.get("anchor")), fmt(Gb.get(r))))

    def best(rows):
        items = [(r, x["judge"]) for r, x in rows.items() if r and r > 0 and x.get("judge") is not None]
        return max(items, key=lambda t: t[1]) if items else (None, None)

    def final(rows):
        rs = [r for r in rows if r and r > 0]
        return (max(rs), rows[max(rs)]["judge"]) if rs else (None, None)

    vbr, vbs = best(V); gbr, gbs = best(G)
    vfr, vfs = final(V); gfr, gfs = final(G)
    print()
    if base is not None:
        print(f"VANILLA: best r{vbr}={fmt(vbs)} ({vbs-base:+.3f}); final r{vfr}={fmt(vfs)} ({vfs-base:+.3f})")
        print(f"GUARDED: best r{gbr}={fmt(gbs)} ({gbs-base:+.3f}); final r{gfr}={fmt(gfs)} ({gfs-base:+.3f})")
        print(f"\nDELTA final (guarded - vanilla) = {gfs - vfs:+.3f} judge points")


if __name__ == "__main__":
    main()
