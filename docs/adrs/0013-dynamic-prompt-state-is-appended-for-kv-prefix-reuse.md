# 0013 - Dynamic Prompt State Is Appended For KV Prefix Reuse

Chat keeps system/profile/retrieved memory first, then reduced conversation and latest
user input, with private guidance directly after that user input. Thinking puts strategy
summary and ledger after conversation context. Earlier guidance is deliberately excluded
from visible history. This llama.cpp KV-prefix ordering is distinct from ADR 0003's
token-estimate cache; retrieved memory remains in its established system placement.
