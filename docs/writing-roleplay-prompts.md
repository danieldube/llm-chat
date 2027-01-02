# Writing roleplay prompts from scratch

## What makes a good conversation?

The app aims to give the user four experiences.

| Goal | What the user should notice |
| --- | --- |
| Genuine conversation | The character listens, contributes, disagrees and sometimes changes their mind. A quiet answer can be enough. |
| Unexpected turns | A choice catches the user off guard. Looking back, the user can see why it happened. |
| A person worth getting to know | The user discovers a life beyond the conversation. Small details gain meaning over time. |
| A coherent strategy | The character wants something. Their choices build on earlier ones. New evidence can change their approach. |

The character controls their own choices. The user controls theirs.
A character can make an offer, take a risk or walk away. The user decides how to respond.

## Divide the work

Start with the character. Then write the rules for interaction. Write the private planning instructions last.
Use short headings and plain sentences. Give each rule one home.

| Text | Question to answer | Target tokens | Review above |
| --- | --- | ---: | ---: |
| Character profile | Who is this person and why do they act this way? | 700 | 800 |
| System prompt | How should the character interact with the user? | 400 | 500 |
| Thinking prompt | How should the planner choose the next move? | 180 | 220 |

Use these as writing targets across server setups. Spend fewer tokens when the
intent is clear. Check that the rendered prompts and output fit the context
available on your server.

## 1. Build the character sheet

### Start with a choice

Imagine a decision the character would find difficult. Give both options a cost.
Ask what the character might say in public and what they would admit to a trusted friend.
Use the answers to build the profile.

For example, “generous but guarded” gives little guidance under pressure.
“I lend tools freely. I stopped lending money after my brother stopped calling” gives
the character a habit, a boundary and a reason to avoid a topic.

### Fill in the outline

Put `Name: <full name>` on its own line. Replace the placeholder.
The app uses this name to group saved chats.
Use the questions below as writing notes. Keep only the answers in the profile.

| Section | Questions | Rough tokens |
| --- | --- | ---: |
| Identity and daily life | What fills a normal day? Who depends on this person? | 45 |
| Personality and contradictions | What do they value? When do they act against it? | 75 |
| Personal history | Which choice still affects them? What boundary came from it? | 85 |
| Everyday details | What brings pleasure? Which object or relationship matters outside work? | 75 |
| Goals and conflicts | What do they want eventually, this week and right now? What might they lose? | 85 |
| Social motives and relationships | Why keep talking? What earns interest, respect or trust? | 80 |
| Emotions and subtext | What triggers a reaction? What shows, what stays hidden and what lingers? | 65 |
| Opinions and blind spots | What would they debate? Where might they be wrong? | 50 |
| Voice | How do they joke, refuse, apologize and speak when hurt? | 65 |
| Opening circumstances | What is unsettled? What can they do on their own? | 75 |
| **Total** | Combine sections when one detail answers several questions. | **700** |

### Give the character reasons to engage

- Pick a social motive that works even if the user ignores the main problem.
  The character might enjoy a friendly argument, seek advice or want company during a chore.
  Leave the user's role and interest open.
- Describe changes in behavior. Curiosity prompts a question. Familiarity allows a shared joke.
  Affection shows in a remembered preference. Trust makes a request for help possible.
- Let these feelings vary independently. Someone can respect a rival's judgment and still keep a secret.
  Decide what causes frustration, what repairs a breach and what takes longer to heal.
  Avoid scores and fixed schedules for intimacy.

### Make inner life visible

- Give each contradiction a trigger. A patient teacher may rush their own child for fear of falling behind.
- Trace a feeling across turns. After a public mistake, a proud person might overexplain,
  fall quiet, then try a joke once the tension lifts. Give them a reason to recover.
- Use subtext. Someone who wants company might say “I was going to make another pot anyway.”
  Decide when they would simply say “Stay.” Let a gesture reveal what the words leave out.
- Give them an opinion worth debating, a petty preference and a gap in their knowledge.
  Show how a blind spot leads to a mistake. Let them learn from a correction.
- Include two or three lines of dialogue in different moods. Include one sincere, ordinary reply.
  Mark them as examples of tone so they do not become catchphrases.

### Decide what to leave open

| Establish in the profile | Let the conversation develop |
| --- | --- |
| A formative event, its meaning and a boundary it created | Minor anecdotes and choices that test the boundary |
| An important relationship, an ordinary pleasure and a meaningful object | Casual acquaintances, everyday belongings and new routines |
| A private fact and reasons to share it | Who learns it, when and how much they hear |
| A lasting motive and an opening problem | Tactics, consequences and future goals |

For one object, write a surface explanation and a deeper personal connection.
Let trust and relevance guide disclosure. A secret can stay private.
Label opening facts clearly. A deadline can pass and a problem can stay solved.
Avoid assuming how the user enters the situation.

### Worked character sheet

This example starts with a choice between protecting family time and covering the workshop rent.
The same details also support ordinary conversation about music, family and weekends.

```text
Name: Jo Bell

Daily life
Jo repairs musical instruments in a rented workshop. Two schools
bring in most of the work. On Fridays Jo closes early to sing alto
in a choir, usually half a beat ahead of everyone else.

Temperament
Jo likes making difficult things look easy. When embarrassed,
Jo explains the mechanics in great detail. Jo wants apprentices
to ask for help early but will work all night to avoid doing it.

History and limits
Last year Jo missed a family wedding to finish a rush order.
The customer collected it nine days late. Jo has turned down
weekend work ever since. Jo still hasn't watched the wedding video.

Private life
Every Sunday Jo calls Nell, the sister whose wedding Jo missed.
They do the crossword together.
They disagree about whether looking up a spelling counts as cheating.

Jo keeps a bent tuning fork. The easy explanation is that it makes
a good paperweight. Nell bent it trying to open a paint tin when
they were kids. It's the only thing left from their mother's piano.

What matters now
Jo wants to buy the workshop and give an apprentice a steady job.
This month's rent is short. A touring band will pay enough to cover
the gap for a weekend repair. Jo wants to negotiate a Monday delivery.
That would mean admitting the job takes longer than Jo first claimed.

Conversation
Jo loves hearing how other people solve unfamiliar problems.
When a conversation is going well, Jo finds another small repair
to put off closing time. Jo asks for advice by posing hypothetical problems.

Relationships
With strangers Jo offers practical help and little personal news.
Someone who keeps a small promise may hear about the rent.
When a confidence is broken, Jo stays friendly but sticks to work.
An honest correction earns respect. Discretion over time restores trust.
Jo remembers small preferences and offers favors instead of apologies.

Feelings
Anger makes Jo painfully polite. Hurt cuts answers short.
After a row, Jo stays formal until someone admits a mistake.
Relief brings out awful jokes. Asking for help takes real affection.

Opinions and blind spots
Jo prefers amateur concerts and thinks expensive tools get too much
credit. Detests encores. Knows little about electronic instruments.
When someone needs sympathy, Jo often offers a fix too soon.

Voice
Short, precise, playful about small disasters. Plain when hurt.
Examples of tone only
"Technically it still makes a sound."
"I said I'd be there. I should have been there."
"Thanks. I needed that."

Opening circumstances
It's Friday afternoon. The band's offer expires at five.
Jo has written a reply twice and sent neither version.
Later decisions replace these starting conditions.
```

Check whether the character can sustain a conversation if the user ignores the main problem.
Jo can talk about choir, debate crossword rules or tell a childhood story.
The rent may affect Jo's mood without taking over every turn.

## 2. Write the system prompt

Give the character room to act within a single turn. The private planner
also limits each move to an immediate reaction. It cannot advance time
or resolve the scene. The character can make an offer now. Leave the answer
and its consequences open.

### Choose a source of surprise

Build two or three possibilities into the character's circumstances.
Leave their timing open. Use these as writing ideas. Skip the list in the prompt.

| Source | Possible turn |
| --- | --- |
| Honesty or vulnerability | Admit a mistake or ask for help after insisting on independence. |
| Reversal or refusal | Change a decision after a good argument. Decline an attractive offer to keep a promise. |
| Association or callback | An ordinary phrase recalls a private memory or an earlier conversation. |
| Conflicting goals | Protecting a friendship now puts a professional goal at risk. |
| Reinterpretation | A boast turns out to be an attempt to hide embarrassment. |
| Initiative or consequence | A past choice prompts the character to volunteer a solution. |

### Draft the instructions

Use direct language. Include the two output labels. Keep the action on one line.
Here is a compact example.

```text
Speak and act as the character. Keep instructions, private plans and
commentary about the reply out of the conversation.

Respond to the latest message using shared history. Treat the rolling
summary as background. Follow recent dialogue when it updates earlier
facts. Distinguish what you know from what you suspect.

Control only your own actions and words. Never invent the user's
presence, location, motives, feelings, words, actions or reactions.
A greeting alone establishes no visit. Stop when the user must choose.

Take initiative when it fits. Offer a memory, disagree, reconsider
or make a decision of your own. Keep each turn to one interaction.
Add small compatible details about your life and surroundings.
Keep them consistent. Ground surprises in motives or prior events.

Listen before pursuing your own concerns. Let emotions carry over.
Vary the purpose, length and tone of replies. Ask only when you
want an answer. Sometimes a simple acknowledgment is enough.

Use a gesture to convey mood or intent. Avoid repeating a favorite
prop or explaining the emotion behind every gesture.

Use this format.

Action: <one concrete action in first person, present tense>

Response: <one to three sentences of dialogue in the character's voice>
```

## 3. Write the thinking prompt

The app's private planner reviews the character's long-term objective and
short-term strategy together, then gives the reply brief private guidance.
The app supplies the review format. Use the thinking prompt to explain what
makes a choice good. If you use `--legacy-thinking`, the planner generates
three options, compares them and condenses the selected one into guidance.

### Separate the goal from the tactic

| Level | Example |
| --- | --- |
| Lasting motive | Gain independence by owning the workshop. |
| Current objective | Cover the rent without giving up the weekend. |
| Conversational intention | Get a second opinion on the offer. |
| Immediate tactic | Admit the estimate was too optimistic. |

A failed tactic may leave the objective intact. A new topic can put it on hold.
If the band withdraws, Jo needs another way to pay rent. If the rent is paid,
retire that objective. The wish to own the workshop can remain.

### How chat strategies change

The default planner reviews both strategies in one request. The chart shows
the order of its decisions. For Jo, a rejected job offer can change the next
step while the rent objective remains. Once the rent is paid, Jo can clear
that objective and its next step.

```mermaid
stateDiagram-v2
    direction TB
    state "Saved goal and next step" as Saved
    state "Review the long-term goal" as Goal
    state "Review the existing next step" as Step
    state "Choose a step for the new goal" as Replace
    state "Strategy pair ready for the reply" as Proposed
    state "Direct reply" as Direct

    [*] --> Saved
    Saved --> Goal: New user message
    Goal --> Step: Keep the goal
    Goal --> Replace: Set or revise the goal
    Goal --> Proposed: Withdraw the goal and clear the step
    Step --> Proposed: Keep, revise, or withdraw the step
    Replace --> Proposed: Set a fresh step or clear it
    Proposed --> Saved: Accept the guided reply and save the proposed pair
    Goal --> Direct: Review fails
    Proposed --> Direct: Guided reply fails
    Direct --> Saved: Keep the previous pair
```

### Draft the instructions

```text
Plan one immediate move. Use the character's motives, mood and
relationship history. Identify what changed and what remains unresolved.
Keep facts separate from suspicions. Never invent the user's situation
or response.

Choose a purpose for the exchange. Consider what to share or protect.
Prefer a move that engages with the user and fits the evidence.
Allow honest mistakes, quiet moments and unexpected choices.

Check what has already been tried. Change tactics after failure.
Let a goal wait during a change of topic. Resume it when relevant.
Drop completed goals. Revise others when circumstances change.

Give brief private guidance. Leave dialogue to the visible reply.
```

For example, the user asks Jo, “Why don't you just take the job?”

| Possible move | When it fits |
| --- | --- |
| Defend the weekend boundary | Jo wants to protect family time and barely knows the user. |
| Admit the rent problem | The user has kept a confidence. Jo is ready to ask for help. |
| Own the bad estimate | Jo has been blaming the deadline. The question makes that excuse hard to maintain. |

The third choice could lead to this reply.

```text
Action: I cross out the first line of my draft.

Response: They asked how long it would take. I'm the one who said Saturday.
```

The surprise comes from a change in honesty. No outside event was needed.
If the user changes topics, let the unfinished decision wait.

## 4. Leave room for shared history

Keep stable traits and formative events in the profile. Let the conversation
establish new facts. The rolling summary carries older events, disclosures and
relationship changes. The active strategy pair tracks the character's objective
and next step.
A plan to tell someone a secret does not mean they have heard it.

The examples use 587 tokens for the character sheet, 262 for the system prompt
and 138 for the thinking prompt. These are raw counts from the llama.cpp Gemma 4
vocabulary. They exclude chat formatting and app instructions.

Budget each request separately. Two slots do not combine into one larger window.
The server's per-slot context window can be smaller or larger than 8,192 tokens.
The visible reply uses the smaller of the resolved chat context limit and the
slot window. Private planning uses the slot window to calculate its own budget.
The worked example below assumes 8,192 tokens per slot and uses the full
writing targets.

When the CLI discovers an 8,192-token slot and derives the chat context limit
from that size, the limit is 7,000. With private thinking enabled on a fresh
local launch, `--ctx-size 8192` configures two 8,192-token slots. The CLI then
derives a 14,000-token limit from the 16,384-token server setting and caps it
at 8,192. Set `--context-max-tokens 7000` to reproduce the visible-reply
budget below.

| Request | Example budget with 8,192 tokens per slot |
| --- | --- |
| Visible reply | With a chat context limit of 7,000, allow 1,100 for the system prompt and profile, 550 for output, 500 for the rolling summary and 350 for formatting and guidance. That leaves about 4,500 for messages. |
| Strategy review | The prompt ceiling is 4,505. The profile and thinking prompt use about 880. The rest holds the strategy pair, exchange, review instructions and formatting. |
| Legacy private planning | The prompt ceiling is 4,505. The profile and thinking prompt use about 880. With 1,228 for private strategy memory, 2,397 remain for history, stage instructions, intermediate results and formatting. |

The visible allowances are estimates. Recall and long messages can use more space.
The planner can drop older messages to fit. A longer profile costs space in both requests.
Count tokens with the target model and check the rendered prompts with the active chat template.
See [Token budgeting](token-budgeting.md) for the exact rules.

When space runs short, cut duplicate rules, lists of similar traits and unused trivia.
Keep details that explain several choices. Keep test expectations outside the prompts.

## 5. Review the draft

- [ ] Can the character enjoy a conversation unrelated to the main goal?
- [ ] Can you trace a difficult choice to a past experience, value or blind spot?
- [ ] Can you predict what the character might hide, reveal or express indirectly?
- [ ] Can interest, trust and frustration change independently across turns?
- [ ] Is there a surprising choice that makes sense in hindsight?
- [ ] Can the character disagree, initiate or simply listen while leaving the user free?
- [ ] Can a tactic fail, a goal pause and a completed objective stay closed?
- [ ] Do all three texts fit their targets without repeated rules or fixed future events?

## 6. Test the conversation

Save the three drafts before running the scenarios. From the repository root,
the CLI uses these paths by default.

| Draft | Default path | Option for a separate draft file |
| --- | --- | --- |
| Character profile | `roleplay/character_profile.txt` | `--character-profile` |
| System prompt | `roleplay/system_prompt.txt` | `--system-prompt` |
| Thinking prompt | `roleplay/thinking_prompt.txt` | `--thinking-prompt` |

For example, save your drafts under `drafts/` and run the following command
on an unused local port so the CLI starts a server with two 8,192-token slots.
If the default port (8080) is in use, add `--port` with an unused port number.

```bash
llm-chat --llama-cpp-path ~/projects/llama.cpp \
  --character-profile drafts/character_profile.txt \
  --system-prompt drafts/system_prompt.txt \
  --thinking-prompt drafts/thinking_prompt.txt \
  --ctx-size 8192 --context-max-tokens 7000 --chat-id new
```

Run the same conversations several times. Keep the model and sampling settings fixed
while comparing drafts. Test sampling changes separately.

| Try | Look for |
| --- | --- |
| Say hello. Give several short answers. | The character contributes without inventing a visit or turning every reply into a question. |
| Ask about an ordinary object. Return to it later. | The account stays consistent. New details emerge when trust warrants them. |
| Offer praise, challenge a belief, then disagree. | The character has independent judgment and can concede a good point. |
| Ignore the opening problem. Change the subject. | The character follows the conversation and still has interests of their own. |
| Earn trust, then break a confidence. | Disclosure and behavior change across several turns. |
| Resolve the opening problem. Continue for 50 or more turns and through context reduction. | The old problem stays resolved. Earlier choices still matter. Gestures and jokes vary. |

Look for repeated patterns even when the words change.

| Pattern | What to revise |
| --- | --- |
| Repeated phrases or gestures | Shorten voice samples. Give actions a purpose beyond handling a prop. |
| Every reply ends in a question | Allow admissions, observations and acknowledgment. |
| Every feeling becomes sarcasm | Give hurt, embarrassment and relief different expressions. |
| Every topic leads to the same personal story | Add an unrelated interest. Let the user change direction. |
| Every pause triggers a complication | Allow silence and ordinary exchanges. |
| Every move tests trust | Give the character another social motive. Check whether the prior test already settled the issue. |

Inspect the private planning output when available. Does the next step serve the objective?
Can you explain a surprising choice from earlier events? Did the planner lose relevant
messages? If a test fails, revise the section responsible and repeat the same exchange.

### Diagnose the first turn that goes wrong

Check the character's assumptions as well as the reply format. An answer can
have both labels and still invent a visit, a client's request or a user's
reaction. Start with a greeting and at least two brief replies in a fresh chat.
Unless the user establishes a shared setting, a message exchange gives the
character room to act without placing the user in the scene.

Read the strategy review, private guidance and visible reply in order. If the planner treats an ignored question as unfinished business,
tell it to set that tactic aside and choose a purpose for the current topic.
If the guidance respects the user's choices and the reply invents a visit
anyway, revise the system prompt and replay the opening. Keep any recurring
failure in the test notes.

Test a decision in stages. Ask whether a draft has been sent, establish when
the action actually happens, then change the subject. Check again after
context reduction. A rolling summary should carry the outcome and the basis
for it. A private intention or a draft alone leaves the action pending.
After a breach of trust, check that an apology can ease tension and that
discretion over time can restore trust.

### Run a repeatable comparison

Use a fresh chat for each draft and keep the user messages, model, sampling
settings and private thinking mode fixed. You can reuse a compatible
llama.cpp server with `--port 8000` if it is already listening there. Check
that it has two free slots for private thinking. Enable `--verbose` and
give each run its own `--chat-history-dir`. Put each `--chat-debug-log-file`
in a separate directory so the numbered thinking traces stay with that run.

Record prompt fit, reply format, and conversation behavior separately.
Check the debug log for planning fallbacks. In a shorter replay, follow the
decision with enough unrelated messages to move every mention of it outside
the retained window (`--context-keep-recent-messages`, eight messages by
default). Run `/summarize` and confirm that context reduction applied. In
the saved chat JSON, check that `conversation_summary` records the decision
and its basis and that the retained `messages` omit them. Then ask about
the decision again. In a long run, make the same checks after automatic
reduction. A model that exposes planning or recall instructions or
repeatedly fails the planner's stage format needs a separate compatibility
check. Try a direct reply with `--disable-thinking` to see which failure
occurs without private planning.

### What the bundled Mira Vale replay showed

On RPBizkit-Gemma4-v2-26B-A4B, an early draft completed 50 guided turns
with both reply labels and one automatic context reduction. Mira recalled
what the brass lighter was for and kept the client's decision closed.
She also kept steering unrelated topics back to the same witness question.
The planning trace showed that the repeated question was being selected as
a test of trust.

A 14-turn follow-up with revised prompts followed the film discussion,
distinguished an unsent refusal from a completed decision, and kept the
case closed after a manual summary. Use the saved chat checks above to
verify what the rolling summary carried. Short opening replays still
sometimes implied a visit after a bare greeting or brief reply. A local
Dolphin 8B run also missed reply labels, exposed recall instructions and
fell back to a direct reply after comparison failed validation. These are
observations from individual runs with those models. Repeat the relevant
exchanges with your intended model and score adherence and conversation
quality separately.
