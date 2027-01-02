# Domain language

Use these terms in project documentation, issue discussions, tests, and code
that expresses the same rules. See the [token-budgeting guide](token-budgeting.md)
for formulas, thresholds, and workflow diagrams.

## Interactive chat

| Term | Meaning |
| --- | --- |
| **Interactive chat** | The workflow in which a user exchanges messages with a character and can open, switch, or reset saved chats. |
| **Chat session** | A running CLI interaction. One session can switch between saved chats. |
| **Saved chat** | A conversation that can be reopened by chat ID. It stores retained messages, the rolling summary, and private strategies when present. Chat IDs are scoped by character. |
| **Message** | One entry with a role and text. A user message and an assistant message each count as one when applying a message retention setting. |
| **Turn** | An exchange initiated by a user message and completed by an assistant reply. A turn can be rejected during preparation. |
| **Reply** | The assistant's visible answer to a user message, potentially assembled from several completion segments. A **partial reply** is incomplete text that chat can preserve after displaying it if a continuation cannot fit or reaches the continuation limit. |
| **Reply regeneration** | Generating a replacement for the latest assistant reply with the `/` command. |
| **Retained messages** | The verbatim conversation messages still held after any context reduction. **Recent messages** are the newest messages protected by `--context-keep-recent-messages`. Before reduction, the conversation can hold more messages than this setting. |
| **Rolling summary** | The running account of older messages that have been summarized. An update uses the prior rolling summary and all messages eligible for context reduction. |
| **Context reduction** | Replacing older messages with an updated rolling summary while preserving the configured recent messages. Chat checks that the proposed result leaves output room before applying it. |
| **Required conversation context** | The system prompt, character profile, rolling summary, and configured recent messages, considered together for context fit. |

## Prompts

| Term | Meaning |
| --- | --- |
| **System prompt** | The instructions that set model behavior for a workflow. In chat, the system message combines these instructions with the character profile. |
| **Character profile** | The roleplay asset that describes the character. Its `Name:` field supplies the character name used to scope saved chats. |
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
| **Generation settings** | The model generation options loaded from `generation_params.json` for interactive chat. Chat can adjust the requested output when computing a request's output grant. |
| **Output room** | The token capacity left after subtracting the rendered prompt's token count from the context limit. |
| **Output grant** | The maximum tokens granted to a single completion request, bounded by the requested amount and output room. A workflow can require a minimum grant before proceeding. |
| **Admission** | The prompt-fit decision that checks whether a completion can receive its minimum required output grant. A **startup preflight** checks required conversation context before chat accepts input. |
| **Completion** | A model request for generated text and its result. Chat can assemble a reply or private planning result from multiple completions. |
| **Streaming** | Receiving completion text incrementally. A guided reply can be buffered for format validation before it is displayed. |
| **Finish reason** | The server's reported reason for ending a completion. A **length cutoff** is `finish_reason="length"`. A **normal stop** indicates that the model ended its output. |
| **Stop sequence** | A configured text marker that ends output and is filtered from the returned text. |
| **Segment** | Text generated by one request as part of a reply or private planning attempt. |
| **Continuation** | A follow-up completion that includes the text generated so far and extends the same reply or private planning attempt. |

## Private thinking

| Term | Meaning |
| --- | --- |
| **Private thinking** | Chat's optional reply planning on a dedicated slot. The planner reviews both strategy horizons to produce private guidance. The legacy planner generates and compares candidates before condensing the selected one. |
| **Long-term strategy** | The character's current objective across exchanges, grounded in its motives and the established conversation. |
| **Short-term strategy** | The next step that serves the long-term strategy and suits the current exchange. |
| **Strategy review** | A bounded private task that decides whether to keep, set, or clear each strategy and provides private guidance for the reply. |
| **Private guidance** | A short instruction from the planner added to the visible reply prompt. |
| **Guided reply** | A reply generated with private guidance and checked against the required `Action`/`Response` format. A **direct reply** is generated without private guidance. |
| **Strategy memory** | The legacy planner's compact record of earlier strategies. It consists of a **strategy ledger** of retained strategy entries and a **strategy summary** of older entries. |
| **Strategy-memory reduction** | Updating the strategy summary and retaining recent strategy entries within the planner's memory ceiling. It can run as background maintenance while the user is at the input prompt. |
| **Background maintenance** | Strategy-memory reduction started while chat waits for input. Its result is applied only if the corresponding state snapshot still matches. |
| **Planning stage** | One bounded private task. Stages include strategy review, candidate generation, comparison, strategy condensation, and strategy-memory reduction. |
| **Stage attempt** | One try at completing a planning stage, including its initial request and any continuations. The **attempt cap** is its cumulative output allowance. The **request target** applies to one request within the attempt. |
| **Prompt ceiling** | The maximum rendered prompt size allowed by a private planning policy. The **strategy-memory ceiling** limits the rendered size of strategy memory separately. |
| **Format repair** | A bounded retry for completed output that failed format validation. Private planning and guided replies have their own repair rules. |
| **Direct fallback** | Generating a direct reply when private planning or a guided reply cannot be completed under its rules. |

## Conversation recall

| Term | Meaning |
| --- | --- |
| **Turn archive** | The local searchable record of completed turns, scoped to a saved chat and its current archive generation. |
| **Recall command** | The leading command emitted by the model to request a search of the turn archive. |
| **Candidate recall** | A retrieved excerpt shown to the model for a keep decision. |
| **Kept recall** | A selected excerpt admitted to the current reply prompt under its token budget. |
| **Archive generation** | The scope advanced by `/reset` so earlier turns cannot be recalled from that saved chat. |
