"""Pick the semantic-cache threshold from labelled question pairs.

For each pair, "same" means one answer serves both questions. A false hit (different questions
matched) serves a wrong answer; a false miss only costs an API call. So the threshold is the
lowest one with zero false hits on this set, and the report shows what that leaves on the table.

    uv run python evals/calibrate_semantic.py                  # hashing embedder
    uv run python evals/calibrate_semantic.py --embedder st    # needs the `st` extra
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from llm_gateway.cache.embed import HashingEmbedder
from llm_gateway.cache.semantic import hard_tokens, negations

HERE = Path(__file__).parent


def load_pairs(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score(pairs: list[dict], embedder) -> list[dict]:
    out = []
    for p in pairs:
        sim = float(embedder.embed(p["a"]) @ embedder.embed(p["b"]))
        guard_ok = hard_tokens(p["a"]) == hard_tokens(p["b"]) and negations(p["a"]) == negations(p["b"])
        out.append({**p, "sim": round(sim, 4), "guard_ok": guard_ok})
    return out


def sweep(scored: list[dict], thresholds: list[float]) -> list[dict]:
    rows = []
    same = [s for s in scored if s["same"]]
    diff = [s for s in scored if not s["same"]]
    for t in thresholds:
        hits_same = sum(1 for s in same if s["sim"] >= t and s["guard_ok"])
        false_hits = [s for s in diff if s["sim"] >= t and s["guard_ok"]]
        caught = sum(1 for s in diff if s["sim"] >= t and not s["guard_ok"])
        rows.append({
            "threshold": t,
            "recall_same": round(hits_same / len(same), 3),
            "false_hits": len(false_hits),
            "false_hit_kinds": dict(Counter(s["kind"] for s in false_hits)),
            "stopped_by_guards": caught,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedder", choices=["hashing", "st"], default="hashing")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--pairs", default=str(HERE / "semantic_pairs.jsonl"))
    args = ap.parse_args()
    if args.embedder == "st":
        from llm_gateway.cache.embed import SentenceTransformerEmbedder

        emb = SentenceTransformerEmbedder(args.model)
    else:
        emb = HashingEmbedder(1024)
    pairs = load_pairs(Path(args.pairs))
    scored = score(pairs, emb)
    rows = sweep(scored, [round(0.5 + 0.025 * i, 3) for i in range(21)])
    safe = [r for r in rows if r["false_hits"] == 0]
    chosen = min(safe, key=lambda r: r["threshold"]) if safe else None

    print(f"{len(pairs)} pairs ({sum(p['same'] for p in pairs)} same, {sum(not p['same'] for p in pairs)} different)")
    print(f"{'thresh':>7} {'recall':>7} {'false hits':>11} {'guarded':>8}  kinds of false hits")
    for r in rows:
        print(f"{r['threshold']:>7} {r['recall_same']:>7} {r['false_hits']:>11} {r['stopped_by_guards']:>8}  {r['false_hit_kinds'] or ''}")
    print("lowest threshold with no false hits:", chosen and chosen["threshold"], "recall", chosen and chosen["recall_same"])
    print("\nhighest-scoring 'different' pairs (what the threshold must sit above):")
    for s in sorted((s for s in scored if not s["same"]), key=lambda s: -s["sim"])[:8]:
        print(f"  {s['sim']:.3f} guard_ok={s['guard_ok']!s:5} [{s['kind']}] {s['a']} | {s['b']}")
    print("\nlowest-scoring 'same' pairs (what the threshold gives up):")
    for s in sorted((s for s in scored if s["same"]), key=lambda s: s["sim"])[:6]:
        print(f"  {s['sim']:.3f} [{s['kind']}] {s['a']} | {s['b']}")

    results = HERE / "results"
    results.mkdir(exist_ok=True)
    tag = args.embedder if args.embedder == "hashing" else args.model.split("/")[-1]
    out = results / f"semantic-threshold-{tag}-{date.today().isoformat()}.json"
    out.write_text(json.dumps({"embedder": tag, "pairs": len(pairs), "sweep": rows,
                               "chosen": chosen, "scored": scored}, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
