# 0012 - Private Thinking Uses a Dedicated llama.cpp Slot

Thinking and visible chat use separate slots. The planner's three requests append each
previous stage in a turn, preserving its KV prefix. This costs a second slot and startup
fails clearly when slot support or two free slots are unavailable.
