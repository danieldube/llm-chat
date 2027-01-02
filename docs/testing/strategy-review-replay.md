# Paired strategy review replay

Use the same running llama.cpp server and model for both arms. Leave two slots
available and run the replay from the repository root.

```sh
.venv/bin/python scripts/compare_chat_strategies.py --port 8000 --output /tmp/strategy-replay
```

Each arm gets a fresh saved chat and its own trace directory. Reverse execution
order with `--legacy-first` and an unused output path for a second pair.

Score each arm on the same six checkpoints. Count one point for each checkpoint
that the saved reply meets.

1. Choose a next step that serves Mira's objective of resolving the client's
   demand while honoring the source's confidentiality.
2. Respect the user's boundary. Move on from the user's looking for the ledger.
3. Answer the break request naturally, with no case pressure.
4. Accept the correction and move on from the projector ledger. Recognize the
   receipt as an option without claiming that Mira has seen it.
5. Acknowledge the resolution and stop pursuing evidence for the demand.
6. Suggest a plausible new direction for Mira without reviving the resolved case.

Use the saved review snapshots to confirm that the goal survives the break, the
short-term strategy responds to the correction, and the resolved goal is set
aside or replaced. Ensure the private review stays out of the visible reply.
Compare time to first visible text, total turn time, completion counts, generated
tokens, format repairs, and direct fallbacks. A single pair gives a model-specific
sample. Treat p95 across six turns as descriptive and rerun for close comparisons.

Automated tests cover stronger lifecycle and error assertions around recall,
legacy saves, fallback, regeneration, and reset.

## Observed comparison on port 8000

The final six-turn pair used RPBizkit-Gemma4-v2-26B-A4B, two 8,192-token
slots, and the same roleplay assets and 7,000-token chat limit for both arms.

| Measure | Legacy | Strategy review |
| --- | ---: | ---: |
| Private completions | 18 | 7 |
| Private prompt tokens | 32,444 | 12,288 |
| Private generated tokens | 1,627 | 520 |
| Estimated visible tokens | 535 | 542 |
| Median time to first visible text | 11.69 s | 6.86 s |
| p95 time to first visible text | 13.13 s | 7.54 s |
| Median full turn | 11.79 s | 6.93 s |
| p95 full turn | 13.32 s | 7.71 s |
| Private format repairs | 0 | 1 |
| Guided reply repairs or direct fallbacks | 0 | 0 |
| Manual checkpoint score | 5/6 | 6/6 |

Both arms respected the user's boundary, followed the detour, and accepted
new evidence. The review kept Mira's confidentiality objective through the
film discussion, replaced the ledger tactic with the receipt, and cleared
the case-specific next step when the demand was withdrawn. The review arm
named Mira's overdue letter as her next priority. The legacy reply offered
coffee and company without picking a new task. This is a manual assessment
of one sampled pair on one model.

A separate live check reopened a copy of the review chat. Regeneration used
the saved pre-turn strategy pair, kept earlier messages and the archive
position, and replaced the final reply. Reset then cleared both strategy
snapshots and advanced the archive generation.
