# 0012 - Private Thinking Uses a Dedicated llama.cpp Slot

Thinking and visible chat use separate slots. This costs a second slot, and startup fails
clearly when slot support or two free slots are unavailable.

Candidate generation, comparison, and condensation use the same private slot. Each stage
carries forward accepted upstream answers. A length cutoff can add a continuation request
within that stage's cumulative attempt budget. The foreground plan shares one format repair,
which retries the failed stage with a fresh allowance and retains accepted upstream answers.

Each request can trim optional history to meet its prompt and output budgets. Requests can
reuse cached prefixes where their rendered prompts still match. Changes to the retained history
and the stage-local repair prompt can limit that reuse. See [ADR 0016](0016-private-thinking-preserves-a-quality-reserve.md)
for the budgeting policy.
