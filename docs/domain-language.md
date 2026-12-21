# Domain language

Use these terms in project documentation, issue discussions, tests, and code
that expresses the same rules. See the [token-budgeting guide](token-budgeting.md)
for formulas, thresholds, and workflow diagrams.

## Interactive chat

| Term | Meaning |
| --- | --- |
| **Interactive chat** | The workflow in which a user exchanges messages with a character and can open, switch, or reset saved chats. |
| **Chat session** | A running CLI interaction. One session can switch between saved chats. |
| **Saved chat** | A conversation that can be reopened by chat ID. It stores retained messages, the rolling summary, and private strategy memory when present. Chat IDs are scoped by character. |
| **Message** | One entry with a role and text. A user message and an assistant message each count as one when applying a message retention setting. |
| **Turn** | An exchange initiated by a user message and completed by an assistant reply. A turn can be rejected during preparation. |
| **Reply** | The assistant's visible answer to a user message, potentially assembled from several completion segments. A **partial reply** is incomplete text that chat can preserve when it was already displayed and a continuation cannot fit. |
| **Reply regeneration** | Generating a replacement for the latest assistant reply with the `/` command. |
| **Retained messages** | The verbatim conversation messages still held after any context reduction. **Recent messages** are the newest messages protected by `--context-keep-recent-messages`. Before reduction, the conversation can hold more messages than this setting. |
| **Rolling summary** | The running account of older messages that have been summarized. An update uses the prior rolling summary and all messages eligible for context reduction. |
| **Context reduction** | Replacing older messages with an updated rolling summary while preserving the configured recent messages. Chat checks that the proposed result leaves output room before applying it. |
| **Required conversation context** | The system prompt, character profile, rolling summary, and configured recent messages, considered together for context fit. |

## Prompts and character facts

| Term | Meaning |
| --- | --- |
| **System prompt** | The instructions that set model behavior for a workflow. In chat, the system message combines these instructions with the character profile and any selected character facts. |
| **Character profile** | The roleplay asset that describes the character. Its `Name:` field supplies the character name used to scope saved chats. |
| **Character facts** | Optional long-term facts loaded from the memories file and indexed for retrieval. Chat looks up relevant facts using the latest user message and adds selected facts to the system message when memory is enabled. |
| **Character fact budget** | An estimated token budget for packing retrieved facts (`--memory-max-tokens`). Chat counts the heading and raw facts separately, excluding newlines and bullet prefixes. The formatted block can exceed the estimate. Chat checks the full rendered prompt separately before generation. |
| **Base prompt** | In chat budgeting, the prompt assembled from the system message, rolling summary, and current conversation messages, including the newly submitted message when preparing a turn. Chat measures it before adding any private guidance. |
| **Chat template** | The model-specific formatting the server applies to request messages before tokenization. |
| **Rendered prompt** | The actual input formed by applying the model server's active chat template to a request. Its token count includes message formatting. |

## Generation and token budgeting

| Term | Meaning |
| --- | --- |
| **Slot** | A llama.cpp server resource with its own context state. Interactive chat uses a dedicated second slot for private thinking when enabled. |
| **Context window** | The server's per-slot capacity, in tokens, shared by the rendered prompt and generated output. |
| **Context limit** | The token ceiling the workflow applies to a request. Chat uses the smaller of the resolved `--context-max-tokens` and the server's per-slot context window. |
| **Reduction threshold** | The prompt token count above which chat attempts context reduction when older messages are eligible. It is the context limit multiplied by `--context-reduction-threshold-ratio`, rounded down with a minimum of one token. Reaching the context limit also triggers the reduction check. |
| **Generation settings** | The model generation options loaded from `generation_params.json` for the selected workflow. The workflow can adjust the requested output when computing a request's output grant. |
| **Output reserve** | Tokens intentionally withheld from output room. Story mode configures this with `--story-reserved-tokens`. |
| **Output room** | The token capacity left after subtracting the rendered prompt's token count and any output reserve from the context limit. |
| **Output grant** | The maximum tokens granted to a single completion request, bounded by the requested amount and output room. A workflow can require a minimum grant before proceeding. |
| **Admission** | The prompt-fit decision that checks whether a completion can receive its minimum required output grant. A **startup preflight** checks required conversation context before chat accepts input. |
| **Completion** | A model request for generated text and its result. A workflow can assemble one reply, one story, or one private planning result from multiple completions. |
| **Streaming** | Receiving completion text incrementally. A guided reply can be buffered for format validation before it is displayed. |
| **Finish reason** | The server's reported reason for ending a completion. A **length cutoff** is `finish_reason="length"`. A **normal stop** is a stop accepted by the workflow, such as `stop`, `eos`, or `eos_token` for story continuation eligibility. |
| **Stop sequence** | A configured text marker that ends output and is filtered from the returned text. |
| **Segment** | Text generated by one request as part of a reply, story, or private planning attempt. |
| **Continuation** | A follow-up completion that includes the text generated so far and extends the same reply, story, or private planning attempt. Each workflow defines when it can continue. |

## Private thinking

| Term | Meaning |
| --- | --- |
| **Private thinking** | Chat's optional reply planning on a dedicated slot. The planner generates candidate strategies, compares them, and condenses the selected strategy into private guidance. |
| **Private guidance** | A short instruction from the planner added to the visible reply prompt. |
| **Guided reply** | A reply generated with private guidance and checked against the required `Action`/`Response` format. A **direct reply** is generated without private guidance. |
| **Strategy memory** | The private planner's compact record of earlier strategies. It consists of a **strategy ledger** of retained strategy entries and a **strategy summary** of older entries. |
| **Strategy-memory reduction** | Updating the strategy summary and retaining recent strategy entries within the planner's memory ceiling. It can run as background maintenance while the user is at the input prompt. |
| **Background maintenance** | Strategy-memory reduction started while chat waits for input. Its result is applied only if the corresponding state snapshot still matches. |
| **Planning stage** | One bounded private task. Stages include candidate generation, comparison, strategy condensation, and strategy-memory reduction. |
| **Stage attempt** | One try at completing a planning stage, including its initial request and any continuations. The **attempt cap** is its cumulative output allowance. The **request target** applies to one request within the attempt. |
| **Prompt ceiling** | The maximum rendered prompt size allowed by a private planning policy. The **strategy-memory ceiling** limits the rendered size of strategy memory separately. |
| **Format repair** | A bounded retry for completed output that failed format validation. Private planning and guided replies have their own repair rules. |
| **Direct fallback** | Generating a direct reply when private planning or a guided reply cannot be completed under its rules. |

## Story mode

| Term | Meaning |
| --- | --- |
| **Story mode** | A one-shot CLI workflow that produces one standalone story from the story system prompt, setting, and facts. One invocation can make multiple completion requests. |
| **Setting** | The story's supplied world, premise, and background. |
| **Story facts** | The supplied constraints that the story must respect, including facts that constrain the setting. Story mode includes the full setting and facts in the initial prompt. |
| **Story budget** | The initial output grant for the story. Continuations also account for the tokens already written and the output room in the new request. |
| **Story usage target** | The configured minimum share of the story budget used to decide whether an eligible early stop should trigger a continuation and whether to warn about underuse. |
