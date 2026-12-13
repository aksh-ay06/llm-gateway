# Decision Log

Each entry records a decision that changes how the gateway behaves or how it is measured: what I
chose, why, and the result. I built this with Claude Code as a pair programmer. Claude drafted the
code, the plan and these entries; the decisions are mine.

---

## 2026-12-13: Speak the Anthropic Messages API, not a generic one

- **The gateway exposes `POST /v1/messages` in Anthropic's shape.** Projects 1–3 all use the
  Anthropic Python SDK, so pointing them at the gateway is two environment variables:
  `ANTHROPIC_BASE_URL` and `ANTHROPIC_API_KEY` (set to the app's gateway key). No code changes.
- **Upstream calls use httpx, not the SDK.** A proxy must forward fields, beta headers and stream
  events it doesn't know about, unchanged. The SDK would parse them into its own types first.
  The SDK is still used in the tests, as the client, to prove compatibility.
- **The other "provider" is an OpenAI-compatible server (vLLM, Ollama), for plain text only.**
  Translating tools, structured output, images or citations would change what the client gets
  back, so those requests skip it. A wrong-shaped answer is worse than a failed request.
- **The SDK honours `x-should-retry: false`.** The gateway sends it on errors that retrying can't
  fix (budget exhausted, bad key), so a client doesn't burn its retries on them.

## 2026-12-13: The semantic cache threshold, from labelled pairs

I first set the threshold at 0.92 by feel. Then I measured it.

- **The set:** 54 pairs of coverage questions (`evals/semantic_pairs.jsonl`). 24 can share one
  answer. 30 can't, and are built to be hard: they swap a code, a population, a setting, a device
  or a negation, and keep the rest of the wording.
- **Two guards:** every token containing a digit (codes, claim IDs, amounts, dates) must match
  exactly, and so must the negation words.
- **Results, at the lowest threshold with zero false hits:**

  | Embedder | Threshold | Paraphrases caught | Different pairs the guards stopped |
  |---|---|---|---|
  | Hashing (no model) | 0.90 | 33% (8/24) | 1 |
  | all-MiniLM-L6-v2 | 0.975 | 46% (11/24) | 3 |
  | bge-small-en-v1.5 | 0.975 | 58% (14/24) | 2 |

- **What I learned:**
  - Neural embedders score the most dangerous pairs higher than real paraphrases: "covered"
    vs "not covered" scores 0.98–0.99, and CPT 99213 vs 99214 scores 0.96–0.99. Without the
    guards, no threshold below 0.99 would be safe.
  - Added qualifiers ("…in children", "…replacement", "continuous glucose monitor") pass both
    guards and score 0.90–0.96. They set the threshold, not the paraphrases.
  - My 0.92 guess was wrong in both directions: too strict for the hashing embedder (it scores
    real paraphrases 0.53–0.81) and too loose for the neural ones.
- **Decision:** hashing at 0.90 by default (no extra dependencies); bge-small at 0.975 with the
  `st` extra. The semantic cache stays opt-in per app, and only for one-turn text questions.
  Projects 2 and 3 keep it off: a near-match on a different claim is a wrong answer.
- **Limit:** zero false hits on 30 pairs is not proof of safety. The pair set should grow from
  real traffic: log near-misses (similarity just under the threshold) and label them.
- **A regression test** (`test_calibrated_default_threshold_has_no_false_hits_on_the_pair_set`)
  fails if a change to the embedder brings back a false hit.
