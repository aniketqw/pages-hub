# Bespoke Labs: multi-turn tool use with RL (a question-driven lesson)

Deck: `slides/rl-env-case-studies_bespoke-labs-multi-turn-tool-use.pdf` (19 slides).
**There is no research paper for this deck.** The primary source is Bespoke Labs' own blog post, "Improving Multi-Turn Tool Use with Reinforcement Learning", 15 Apr 2025 (local copy `web/bespoke_multiturn.html`), together with the **released code** `bespokelabsai/verifiers`: `verifiers/examples/bfcl_agent.py`, `verifiers/rubrics/bfcl_rubric.py`, `verifiers/envs/bfcl_env.py`, `verifiers/trainers/grpo_env_trainer.py` and `verifiers/utils/data_utils.py`, all read on 11 Dec 2026. Background sources: the **BFCL v3 multi-turn blog** (Berkeley Gorilla team), **DAPO** (arXiv 2503.14476), **Dr. GRPO** (arXiv 2503.20783) and **DeepSeekMath** (arXiv 2402.03300, Section 4.1 and Algorithm 1). A verified chapter with errata: `guide/52-multiturn-tooluse-art-e.md`. No paper section numbers exist, so quotes are from the post; equation numbers are DeepSeekMath's.
Rule: the authors' post and code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Explanations that no source states are marked "our reading".
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART·E](03-art-e-email-agent.md).

---

## 0. The flow of the deck

One question drives the deck: **what does it take to make GRPO stable inside a real multi-turn tool environment?** The case: a 7B model learns to chain simulated APIs, starting from 100 tasks and one binary reward.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar4" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar4)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">agents must chain tools</text><text x="105" y="100">prompting and tuning</text><text x="105" y="118">do not scale</text>
<text x="325" y="62" font-weight="bold">2. The environment</text><text x="325" y="82">BFCL v3, 100 tasks</text><text x="325" y="100">first user turn only</text><text x="325" y="118">grader: two checks, one bit</text>
<text x="545" y="62" font-weight="bold">3. Train</text><text x="545" y="82">GRPO, Qwen2.5-7B</text><text x="545" y="100">one binary reward,</text><text x="545" y="118">overlong mask, small KL</text>
<text x="760" y="62" font-weight="bold">4. Findings</text><text x="760" y="82">length blow-up, its fix</text><text x="760" y="100">55% to 78% held out</text><text x="760" y="118">five design rules</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: build the gym, grade honestly, keep the reward one bit, then spend the effort on stability.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3 (why RL), 4 (environment at a glance), 7 (grader), 8 (split), 9 (model and compute), 10 (GRPO settings), 11 (result), 12 (failure), 13 (ladder of fixes), 14 (two ablations), 15 (rules) | full sections with questions |
| EXAMPLE | 5 (BFCL v3 domains), 6 (one task before and after), 16 (reproduce), 17 (Indian version), 18 (discussion) | worked inside Sections 2, 3, 11 |
| REFERENCE | 1 (title), 2 (outcomes), 19 (links) | listed at the end |

### Background box: words you need first

- **RL environment**: a program that gives the model a task, runs its actions, and computes a reward. Here the "actions" are API tool calls.
- **Rollout** (or trajectory): one full attempt by the model at one task, including every tool call and result.
- **Backend state**: the data objects behind the simulated APIs: bookings, balances, files, messages. A **state check** compares the final backend state with the state an expert expects.
- **Response check**: a check that the model's calls include the minimal correct calls an expert wrote down.
- **GRPO**: the training method. For each task the model samples a **group** of $G$ rollouts; a rollout's **advantage** is its reward compared with the group: $\hat A_i=(r_i-\bar r)/\sigma_R$ (DeepSeekMath Eq. 3-4 and Sec. 4.1.2, outcome supervision).
- **KL / reference model**: a copy of the model before training. A small penalty keeps the model near this anchor. **Reward shaping**: adding small parts to the reward beyond correctness.
- **Reward hacking**: the model earns reward without doing the job.
- **Overlong**: a rollout that fills the whole completion budget without finishing. **Masking**: removing its tokens from the training loss.
- **Held-out**: tasks kept out of training, used only to measure skill.
- **Ablation**: a run with one setting changed, to see what that setting does.

---

## 1. Why RL for agents, and why in April 2025? (slide 3)

### Q1.1 What are the three routes to an agent, and what limits each?

| Route | How it works | The limit the slide states |
|---|---|---|
| Prompting | write rules in the system prompt | "Edge cases multiply, and each needs a new hand-written rule" |
| Fine-tuning (SFT) | copy demonstrations from people or a teacher model | demonstrations cost money; the teacher caps quality |
| Reinforcement learning | the model learns from its own attempts, scored by a reward | needs an environment and a workable reward |

The post makes the same argument and anchors it in Rich Sutton's essay *The Bitter Lesson*: "breakthrough progress eventually arrives by an opposing approach based on scaling computation". Rules help in the short run and plateaus in the long run; RL scales with compute rather than with human labels. This is the same story as lesson 02 (generators beat hand-written data) and lesson 03 (synthetic questions beat hand-written ones): replace scarce human judgement with machine-checkable systems.

### Q1.2 Why was multi-turn tool use the open gap in April 2025?

Two observations from the post:

- OpenAI had shown RL improving a research agent, but "they did not disclose a lot of details about their training recipe".
- Open experiments "are often single-turn, lacking back-and-forth interaction with an environment".

Multi-turn training is harder for a structural reason (our reading, not the post's words): one rollout now contains many model outputs with tool results in between, so the reward must credit a long sequence of decisions, and there are many new ways for training to drift (the blow-up in Section 7 is one of them).

---

## 2. The environment: BFCL v3 tasks as an RL gym (slides 4-6)

### Q2.1 What data is BFCL v3 multi-turn base, and what do the tasks look like?

BFCL is Berkeley's public function-calling leaderboard. Its v3 release added multi-turn categories: each entry is a conversation of several **turns** (user requests), and an agent answers by calling **simulated Python APIs** — real Python class instances, not a model playing the tools. The post: the tasks "require an agent to orchestrate multiple tools to complete multi-step tasks" in this simulated world, "such as booking air travel using credit cards and placing orders in a trading system".

We counted the released data (`berkeley-function-call-leaderboard/data/BFCL_v3_multi_turn_base.json`, 200 entries, answers in the `possible_answer` directory):

| Quantity (our count) | Value |
|---|---|
| Tasks | 200 |
| Turns per task | mean 3.73, range 1 to 7 (51 tasks with 4 turns) |
| Ground-truth calls, first turn | mean 1.91 (92 tasks need one call) |
| Ground-truth calls, all turns | mean 5.8, at most 10 |
| Tasks using exactly one API family | 65 of 200 |
| API-family mentions | file system 50, vehicle 50, trading 50, travel 50, messages 40, social posts 39, tickets 31, math 25 |

So slide 5's "eight simulated domains" is right for the benchmark, and the eight **do** all appear, but travel, trading, vehicle and file tasks dominate the mix. Slide 4 calls the whole set "100 training tasks"; that is after the split of Section 4.

Each entry ships three fields the harness needs: an `initial_config` (the starting backend state, for example the files in a workspace), a list of user messages (one or more per turn), and a **ground-truth path**: the calls a human expert decided are the minimal correct way to complete each turn. The BFCL blog says "expert human labellers review all ground truth". The initial config is given to the backend, never to the model: the model must explore read-only calls to discover the world.

### Q2.2 How does one rollout run?

The loop, from `bfcl_env.py` and the BFCL blog:

1. The conversation starts with a system prompt (the BFCL one, shipped in `system_prompts.py`) that defines the tools and the output format. The model must wrap its thinking in `<reasoning>` tags, tool calls in `<tool>` tags as a JSON list, and end the task with `<TASK_FINISHED>` (or give up with `<TASK_ERROR>`).
2. The model writes one assistant message. The environment parses the `<tool>` block and runs the calls in order against the Python objects. Each call either succeeds (the result is recorded and the call is added to `successful_func_calls`) or returns an error; a failed call stops later calls in that message.
3. The result is appended as a `tool_result` message and the loop repeats, up to Bespoke's `MAX_STEPS_PER_TURN = 10` assistant steps per turn (the agent script sets 10; BFCL's own harness force-ends a turn after 20 steps and "force-terminated entries will be marked wrong").
4. Sampling stops at the strings `</tool>`, `<TASK_FINISHED>` or `<TASK_ERROR>` (the environment's `sampling_args`), so one assistant message is usually one reasoning-plus-tool block.

During training Bespoke uses **only the first user request** of each task. Two code facts show why this is cheap and why it is still the full multi-turn machinery: the environment keeps the remaining user turns in a `user_question_bank`, and `CURRICULUM_LEARNING = True` makes one copy of each task per turn count, so a 4-turn task turns into four training items of growing depth. Filtering to `MAX_NUM_TURNS = 1` keeps only the first of these. The machinery for all turns is present; the run trained on one turn (slide 4: "The first user request only").

<svg viewBox="0 0 860 210" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12">
<defs><marker id="ar4b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="30" y="30" width="240" height="44" rx="8"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="330" y="30" width="240" height="44" rx="8"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="630" y="30" width="200" height="44" rx="8"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="330" y="120" width="240" height="44" rx="8"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar4b)"><path d="M270,52 L328,52"/><path d="M570,52 L628,52"/><path d="M730,74 L730,142 L572,142"/><path d="M330,142 L120,142 L120,76"/></g>
<g text-anchor="middle" fill="#222">
<text x="150" y="48" font-weight="bold">model (Qwen2.5-7B)</text><text x="150" y="64">&lt;reasoning&gt; plan &lt;/reasoning&gt;</text><text x="150" y="80" font-size="11">&lt;tool&gt; [ {name, args} ] &lt;/tool&gt;</text>
<text x="450" y="48" font-weight="bold">environment (Python objects)</text><text x="450" y="64">run calls in order; some fail</text><text x="450" y="80" font-size="11">up to 10 steps per turn</text>
<text x="730" y="48" font-weight="bold">backend state</text><text x="730" y="64">bookings, balances, files,</text><text x="730" y="80">messages</text>
<text x="450" y="138" font-weight="bold">tool_result message</text><text x="450" y="154" font-size="11">fed back into the chat</text>
</g>
<text x="150" y="120" fill="#8a5c00" text-anchor="middle" font-size="11">repeat until &lt;TASK_FINISHED&gt;</text>
<text x="60" y="170" font-size="11" fill="#666">Tokens the model generated (assistant messages) carry the loss;</text>
<text x="60" y="186" font-size="11" fill="#666">prompt and tool_result tokens are masked out of loss and KL alike.</text>
</svg>

### Q2.3 Try it: the one task the post shows (slide 6)

Task: "book a business-class flight from Los Angeles to New York on the morning of April 15th 2024" with a pre-linked credit card. From the post:

| | Before training (step 52) | After training (step 1202) |
|---|---|---|
| Calls | one `book_flight` | `get_nearest_airport_by_city`(LA), `get_nearest_airport_by_city`(NY), `get_flight_cost`, then `book_flight` |
| Arguments | NYC airport, cost 0 | LAX to JFK, cost 2400 |
| Reward | 0 | 1 |

Two things to notice. The wrong call still **succeeded** inside the simulator (the booking API accepted cost 0), so usefulness is not measured by execution success alone. And the right path **passes earlier outputs into later calls**: the airport lookups produce LAX and JFK, the cost call produces 2400, and the booking call consumes all three. The post lists exactly this: "Understand how to use the individual tools correctly", "Plan a correct sequence of tool calls", and "Synthesize previous tool call responses to invoke the next tool call", all learned "without seeing a single demonstration".

---

## 3. The grader: two checks, one bit (slides 4 and 7)

### Q3.1 What is the state check?

BFCL's blog describes it running "at the end of every turn"; Bespoke's released rubric runs it once per rollout: the backend objects at the end of the attempt are compared with an expert-built shadow copy of what the objects should look like. The code calls `compare_instances` on each involved API class and compares every **non-private attribute** (attribute names that do not start with `_`). The BFCL blog: this "captures the correctness of model executions that modify the internal state". Writes and deletes change objects, so a wrong or extra write usually shows up here.

### Q3.2 What is the response check?

The check "compare the model's execution path against the minimal viable execution result paths". In the code: for **each turn**, parse the ground-truth calls into (name, arguments) pairs and test that every one appears among the calls the **environment actually executed** that turn (`successful_func_calls`), ignoring order but counting duplicates. Two properties matter:

- Extra calls are allowed; only the minimal set must be present. The BFCL blog spells out the intent: the agent is free to "detour on its own … while achieving the task".
- Only **successful** calls count. A call that errors never enters the set, so an agent cannot claim a lookup failed to run.

### Q3.3 Why two checks? Either one alone can be fooled.

- **State only**: a read-only task changes no state (BFCL's example: get a zip code, then the weather). The state check cannot tell whether the model looked the zip code up or guessed it. BFCL's own example of the vice: calling `get_weather_by_zipcode(94710)` directly, hoping 94710 is Berkeley, would "be hallucination". The response check exists to catch exactly this.
- **Response only**: a model that books with wrong arguments but makes all the right look-ups would pass the path check while wrecking the backend. The state check catches it.

The two checks are AND-ed. In the code the arithmetic is: state part $0.5\times(\text{classes matching})/(\text{total classes})$ plus response part $0.5\times(\text{turns matching})/(\text{total turns})$, then a blunt rule — if the sum is not exactly $1.0$, it is reset to $0$. The post keeps the same spirit with one number: "a reward of 1 when it passes BFCL's evaluation check … and 0 otherwise". So the training reward is $r\in\{0,1\}$:

$$r(\tau)=\mathbf 1[\,s_T=s^\star\,]\cdot\mathbf 1[\,M\subseteq C\,],$$

with $s_T$ the final backend state, $s^\star$ the expected state, $C$ the executed calls of the whole rollout, and $M$ the minimal correct calls. (BFCL marks an entry correct only if both checks pass in **all turns**; the released rubric computes a match ratio per turn but the all-or-nothing rule gives the same training bit.)

> *Interactive widget `bb-grader` is in the HTML version.*

---

## 4. The split, and how much training one run is (slides 8-9)

### Q4.1 How exactly is the 50-50 split made? (slide 8)

The released `data_utils.py` does it in three small steps: collect the sorted unique task ids (200 of them), call `train_test_split(unique_ids, test_size=0.5, random_state=42)`, and filter the dataset by the two id lists, with an assertion that train and test never share an id. The slide's claim "The model never trains on a test task" is literally checked by the code.

Two consequences worth writing down. The split is **by task**, so nothing about a test task leaks into training (unlike ART·E, which had to split by whole inbox because questions share people). And because the evaluation set comes from the same 200-entry pool, the test task distribution equals the training one; the test measures skill on **unseen tasks of the same families**.

### Q4.2 How big is one run in rollouts? (computed)

Stated in the post: 1,600 steps (100 epochs), per-device batch 1, gradient accumulation 4, $\mu=2$. From the released script: `NUM_GENERATIONS = 8`, `NUM_EPOCHS = 100`, `SAVE_STEPS = 100`, `EVAL_STEPS = 50`, `MAX_COMPLETION_LENGTH = 2048`.

| Quantity | Value |
|---|---|
| Steps per epoch $=1600/100$ | 16 |
| Rollouts per epoch $=100\text{ tasks}\times8$ | 800 |
| Total rollouts across training | 80,000 |
| Rollouts per step $=800/16$ | 50 |
| Evaluations (every 50 steps) | 32 |
| Reference refreshes (every 100 steps) | 16 |

The "batch" numbers do not reconcile across sources, and this matters when copying the script (see the Checks table): 800 rollouts over 16 steps needs 50 rollouts per step; the post's per-device batch 1, accumulation 4 and 3 training GPUs make 12; the public file's `PER_DEVICE_BATCH_SIZE = 8` makes 96. None of the three matches, so which exact configuration produced the 55% to 78% run cannot be verified from the repository. Every task is still seen about 100 times (the "100 epochs" both sources agree on), so roughly $10^5$ trajectories were generated for 100 tasks.

### Q4.3 What hardware and model? (slide 9)

Qwen2.5-7B-Instruct; 4 H200 GPUs, "3 for training, 1 for vLLM inference" — the group's rollouts are generated by a separate vLLM process while training runs. Learning rate $10^{-6}$ constant with 20 warm-up steps; gradient clip max norm 0.2. These match the released config (`config_utils.py` defaults, overridden by the script).

---

## 5. The GRPO recipe, setting by setting (slide 10)

Notation: task $q$, rollout $\tau_i$ with model-generated segments $(a_1,o_1,a_2,\dots)$, reward $r_i\in\{0,1\}$, group $G$, reference policy $\pi_{\text{ref}}$.

With an outcome reward, GRPO (DeepSeekMath Sec. 4.1.2) sets every model-generated token of rollout $i$ to the same advantage:

$$\hat A_i=\frac{r_i-\bar r}{\operatorname{std}(r)+10^{-4}},\qquad \bar r=\frac1G\sum_{j=1}^G r_j .$$

(The $10^{-4}$ is in the released trainer: `advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)`; `std` is the sample standard deviation over the $G$ rewards, divided by $G-1$.) Only tokens the model generated carry a loss; prompt and tool-result tokens are masked (`completion_mask`), so the trainable objective is the PPO-style clipped surrogate of DeepSeekMath Eq. 3 restricted to model tokens, plus a per-token KL against the reference.

> *Interactive widget `grpo-adv` is in the HTML version.*

### Q5.1 Why $G=8$?

DeepSeekMath sampled 64 outputs per question (Sec. 4.2) with a reward model; Bespoke sampled 8. The post gives no reason, and the practical one is cost (our reading): each rollout runs up to 10 real tool calls against the environment, so eight is already eight full attempts per task. With $G=8$ and a binary reward, a group carries a learning signal whenever the rewards are not all equal, and at the starting accuracy of 55% that is almost always (Section 6).

### Q5.2 Why $\mu=2$?

$\mu$ counts the gradient steps taken per sampled batch (DeepSeekMath Algorithm 1, the "GRPO iteration" loop). Step one is on-policy (importance ratio $\rho=1$); step two reuses the same rollouts under the updated policy, so $\rho\neq1$ and the clip at $\varepsilon$ is what keeps that second step bounded. The post: "we take one on-policy step and one off-policy step for each batch". The motivation is cost (our reading from the post's framing): multi-turn rollouts are expensive, so two updates per batch halves the sampling cost per update. The price is off-policy bias, paid in clipping.

### Q5.3 Why KL with $\beta=0.001$, and a reference refresh every $M=100$ steps?

The KL term in Eq. 3 is a per-token anchor to the reference policy, estimated with the unbiased estimator of DeepSeekMath Eq. 4 (Section 8 works one example). The post calls the two numbers out together: "KL beta = 0.001, M = 100 (from DeepSeekMath paper): we update reference model update every 100 steps with a KL weight of 0.001". In DeepSeekMath's Algorithm 1, $M$ is exactly the number of steps per iteration before line 3 resets the reference: `π_ref ← π`. Bespoke's trainer inherits the TRL mechanism: `sync_ref_model = True`, `ref_model_mixup_alpha = 1.0` (the refresh replaces the anchor with the current policy wholesale, it does not blend), and `ref_model_sync_steps = 100`. Compare DeepSeekMath's own value $\beta=0.04$ and their "single update following each exploration stage" ($\mu=1$). Both borrowed recipes were changed at Bespoke, and Section 8 shows the $\beta$ change was not cosmetic.

### Q5.4 Why filter overlong rollouts before training on them?

"Overlong Filtering (from DAPO paper): we mask out the loss for rollouts that exceed maximum completion length." The trainer implements this by **stop strings**: a rollout whose final 10 non-padding tokens contain none of `</tool>`, `<TASK_FINISHED>`, `<TASK_ERROR>` did not finish — it hit the 2,048-token cap mid-utterance — so its whole completion mask is rewritten to 0. The masked rollout is **not removed from its group**: rewards and group statistics are computed for all 8 rollouts; the mask only zeroes that rollout's tokens in the loss (the loss divides by the sum of the mask, so masked tokens carry zero weight). Why this is right rather than punishing is Section 8. Note the connection (our reading): DAPO masks rollouts truncated at a length limit; Bespoke's stop-string test catches the same rollouts (the sampler stops on one of the three strings, so anything that reaches the 2,048-token cap first leaves none of them in the last 10 tokens) and a little more — any degenerate ending without a finisher is masked too.

### Q5.5 What does the training loss actually look like?

Per model-generated token $t$ of rollout $i$ (TRL-style; the released `grpo_env_trainer.py` computes exactly this):

- ratio $\rho_{i,t}=\exp(\log\pi_\theta(o_{i,t})-\log\pi_{\text{old}}(o_{i,t}))$, where $\pi_{\text{old}}$ was the policy that generated the batch (for the on-policy pass $\rho=1$);
- surrogate $\min(\rho_{i,t}\hat A_i,\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_i)$ with the TRL default $\varepsilon=0.2$;
- penalty $\beta\,d_{\text{KL},i,t}$ with $d_{\text{KL}}$ from Eq. 4 (Section 8);
- loss = the masked mean of surrogate $+\ \beta\,d_{\text{KL}}$ over model tokens.

There is no value model anywhere: GRPO replaces PPO's learned baseline with the group mean (DeepSeekMath Fig. 4).

> *Interactive widget `bb-kl` is in the HTML version.*

---

## 6. Does it work? 55% to 78%, and how much to trust it (slides 10-11)

### Q6.1 What changed in the model's behavior?

The post names three learned skills in the training rollout (Section 2.3): "Understand how to use the individual tools correctly", "Plan a correct sequence of tool calls in advance", and "Synthesize previous tool call responses to invoke the next tool call with the correct input". None of these came from a demonstration; the reward bit was the only teacher.

### Q6.2 What are the numbers, and what do they prove? (slide 11)

Held-out accuracy: 55% before RL, 78% after. That is +23 points, a relative gain of $0.23/0.55=41.8\%$, and errors down by $(0.45-0.22)/0.45=51.1\%$: the model went from failing 45 of 100 test tasks to failing 22.

How much should you trust a 23-point jump on 100 tasks? (Our statistics; the post publishes no error bars.)

- Each accuracy has a 95% interval of about $\pm10$ and $\pm8$ points: $[45.2,64.8]$ and $[69.9,86.1]$. They barely overlap, and the unpaired 95% interval of the **gain** is $10.3$ to $35.7$ points (unpaired $z\approx3.55$).
- Better: a **paired** view (McNemar). The net gain is 23 tasks; the post does not say how many tasks flipped the wrong way ($c$). $z=(b-c)/\sqrt{b+c}$ with $b=c+23$: at $c=0$, $z=4.80$; at $c=5$, $z=4.00$; at $c=15$, $z=3.16$. Can $c$ even grow large? At most 45 tasks were previously right, so $c\le22$ and $z\ge23/\sqrt{67}=2.81$. Every legal configuration stays above 1.96: the gain is not noise.
- Limits the post itself shows or does not address (our comments): one seed per run, no confidence intervals, no table of per-domain scores, and 100 test tasks is small. The ablation curves (Sections 8-10) are single runs too.

> *Interactive widget `bb-sig` is in the HTML version.*

### Q6.3 Why is one binary reward enough here?

GRPO only learns from **spread inside a group**. With success probability $p$ and $G=8$, a group is uninformative with probability $p^8+(1-p)^8$. At the baseline $p=0.55$ that is $0.0084+0.0017$, so **about 99.0% of groups carry a signal**: nearly every task produces a mix of a few right and a few wrong rollouts, so the binary bit already gives gradient on every step. The post's own result confirms the regime: a dense reward was not needed to get learning started, and the attempt to add one made training worse (Section 9). Had the baseline been $p\approx0.05$, only about 34% of groups would carry a signal, and a shaping term might have been worth the risk.

> *Interactive widget `zero-signal` is in the HTML version.*

---

## 7. The main failure: length blow-up and a judge that backfired (slides 12-13)

### Q7.1 What did the failure look like?

Slide 12 gives the sequence: outputs grow longer at each step, then turn into "random characters and repeated tokens", then accuracy collapses for training and test. The post calls it "completion length blowup", with the agent "outputting longer and longer gibberish responses with random characters", and shows a vehicle-control rollout degenerating into a storm of `<|end|>{` fragments and duplicated JSON. "This blowup in response length also leads to a complete collapse in training and eval accuracy." The mechanism is not stated in the post; one classic bias that pushes in this direction:

- Dr. GRPO (arXiv 2503.20783, Sec. 3.1) shows the standard GRPO loss has a **length bias**: dividing by $|o_i|$ means a wrong answer of 400 tokens is penalized less per token than a wrong answer of 100, so "the policy to prefer lengthier responses among incorrect ones"; and for positives, "greater gradient updates for shorter responses". Their fix (drop $|o_i|$ and the $\operatorname{std}$ divisor) removes the bias in expectation.

### Q7.2 The first attempt: Dr. GRPO normalization — still blew up

The post: "re-scaling the reward and replacing sequence-level normalization with a constant, following the Dr.GRPO paper, still resulted in completion length blowup." So the length bias was real but removing it did **not** fix this environment's blow-up: the instability has causes beyond the normalizer. (Our reading: long tool-result sequences make every response longer, and the off-policy second pass is another drift source; Section 8.4 continues.)

### Q7.3 The second attempt: a $-1$ gibberish penalty — blow-up came **earlier**

Setup: `gpt-4o-mini` as a judge reads each assistant trajectory and answers `is_gibberish` (the class is in `bfcl_rubric.py`, currently committed commented-out, with a `Judge` model and `temperature 0.0`). When it detects gibberish, the rollout's score becomes $-1$. The judge "was able to detect such gibberish responses with very high accuracy", yet "length completion blowup occurred even earlier with the gibberish penalty added". The authors' own hypothesis: "negative rewards encourage exploration which in turn further encourages gibberish".

The arithmetic of why a penalty can *help* the wrong rollouts is worth doing once. The advantage of rollout $i$ is $(r_i-\bar r)/\operatorname{std}$. A $-1$ outlier **raises the spread** (so every other advantage shrinks) and **lowers the mean** (so every other rollout slides up relative to it). Take 7 coherent wrong rollouts plus 1 gibberish rollout in $G=8$:

| Treatment of the 8th rollout | advantages of the 7 coherent ones | the 8th | tokens trained on |
|---|---|---|---|
| no filter (reward 0) | all $0$ (no signal, honest) | $0$ | all |
| penalty $-1$ | $+0.35$ each — **pushed up** | $-2.47$ | all, including gibberish |
| mask (released recipe) | all $0$ (still honest) | $0$, no verdict | $0$ (masked) |
| drop from group | all $0$ | not present | $0$ |

The same holds when some coherent rollouts are right: with one correct of 7, the penalty variant gives the 6 wrong coherent rollouts advantage **0** instead of $-0.35$, i.e. it removes their push-down. "Less gibberish" turns into "wrong, but fluent" — and fluent-wrong tokens are trained on. This is a small instance of the general fact DAPO states for truncated samples: "a sound reasoning process can be penalized solely due to its excessive length", and punishing what you cannot diagnose injects noise.

> *Interactive widget `bb-overlong` is in the HTML version.*

---

## 8. The stabilisers that worked: overlong filtering and a small KL (slides 13, 15)

### Q8.1 The ladder of attempts, in order (slide 13 table with what each row proves)

| Attempt | Outcome (post) | What it proves |
|---|---|---|
| Dr. GRPO normalisation | still blew up | the normaliser is not the whole story |
| gibberish penalty $-1$ via judge | blew up sooner | an accurate detector does not make a good reward |
| overlong filtering + **no KL** | collapsed near step 300 | some anchor is needed |
| overlong filtering + $\beta=0.04$ | collapsed | a strong anchor can also hurt |
| overlong filtering + $\beta=0.001$ | **stable, final recipe** | the sweet spot is small but non-zero |
| (all runs) | kept $\mu=2$ | the stabilisers interact; the recipe is a whole |

Two rows deserve their own questions. The same ladder as a timeline (outcomes from the post; only the no-KL collapse comes with a step number — "around 300" — and the final run's 1,600 steps set the scale):

<svg viewBox="0 0 860 170" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12">
<defs><marker id="ar4c" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<line x1="60" y1="120" x2="800" y2="120" stroke="#868e96" marker-end="url(#ar4c)"/>
<line x1="60" y1="113" x2="60" y2="127" stroke="#555"/>
<line x1="199" y1="113" x2="199" y2="127" stroke="#e03131"/>
<line x1="800" y1="113" x2="800" y2="127" stroke="#555"/>
<rect x="60" y="118" width="139" height="4" fill="#e03131"/>
<rect x="60" y="76" width="740" height="4" fill="#2b8a3e"/>
<g text-anchor="middle" fill="#222">
<text x="229" y="140" font-size="11" fill="#c92a2a">no KL: collapse at "around 300 steps"</text>
<text x="730" y="140" font-size="11">1,600</text><text x="60" y="140" font-size="11">0</text>
<text x="180" y="64" font-size="11" fill="#2b8a3e">overlong filter + beta 0.001: stable across all 1,600 steps</text>
<text x="600" y="64" font-size="11" fill="#2b8a3e"></text>
</g>
<g text-anchor="middle" fill="#222">
<text x="420" y="100" font-size="11">also tried (steps not published): Dr. GRPO rescale, gibberish -1 (sooner), beta 0.04</text>
</g>
</svg>

### Q8.2 Why does removing the KL kill training so fast, and why is it tempting? (row 3)

Tempting, because the post says it directly: dropping KL "significantly simplifies the loss calculation and speeds up training" and frees the memory of the reference model (DAPO removed the KL on exactly this reasoning: for long reasoning training "the model distribution can diverge significantly from the initial model"). The post's result: "completion length blowup, and accuracy collapse occurred very quickly, at around 300 steps", with a nod to a HuggingFace team discussion thread that saw the same. Why fast (our reading): with no anchor, every token's loss is the advantage terms alone; a token sequence that correlates with high advantage but is degenerate (repeats, filler) reproduces freely, and the blow-up reinforces itself — this is the same self-reinforcing mechanism the Dr. GRPO paper describes for length growth, just without anything holding it back.

### Q8.3 Why did $\beta=0.04$ collapse while $0.001$ did not? (rows 4-5)

The post: "After experimenting with both high KL weight (0.04) and no KL weight (0) and seeing collapse on both settings, we decide to pick a small KL weight of 0.001 (inspired by this comment from the discussion thread above)". **The post gives no mechanism for why 0.04 failed.** The estimator is not enough to explain it either, and honesty demands saying so. In the released meaned loss the KL adds $\beta\times\text{mean}(k_3)$ per token, which is small at both settings next to advantages of order 1; for tokens the policy has **promoted** ($\pi_{\text{ref}}/\pi\lt1$) the per-token KL pull is even capped at $\beta$, so at 0.001 that pull is practically invisible. What does scale with $\beta$ is the pull on **suppressed** tokens ($\beta\,(1-r)$ with $r\gt1$), which is unbounded and grows 40-fold from 0.001 to 0.04 — a change in *which* tokens get restored, not just how strongly. Why that hurts is not published; our reading is that a strong restore-pull drags the policy back toward sequences the task wants to move away from (rare tokens, filler), and the off-policy second pass amplifies the interference. The published fact stands on its own: the collapse boundary sits between $4\times10^{-3}$ and $4\times10^{-2}$.

### Q8.4 What does the KL term do to a single token?

DeepSeekMath Eq. 4:

$$d_{\text{KL}}\big[\pi_\theta\Vert\pi_{\text{ref}}\big]_{t}=r-\log r-1,\qquad r=\frac{\pi_{\text{ref}}(o_t\mid \cdot)}{\pi_\theta(o_t\mid\cdot)},$$

which is the $k_3$ estimator DeepSeekMath describes — positive by construction and 0 at $r=1$. Written with the log-policy, the per-token KL contributes $\beta\,(1-r)$ to the push on $\log\pi_\theta$: it opposes divergence in both directions, mildly for promoted tokens (pull $\le\beta$) and strongly for suppressed tokens. The widget above lets you check the magnitudes: at the final $\beta$, a 10x-promoted token feels a pull of $0.001\times0.9$; the same token at $\beta=0.04$ feels $0.036$.

---

## 9. Less is more: one reward beats three (slide 14, left; discussion question 1)

### Q9.1 What was the initial reward?

Three parts (post): (1) **tool execution** — "a reward proportional to the number of times the agent performs a function call that is successfully executed"; (2) **format** — a fixed reward for `<reasoning>` tags plus a valid `<tool>` call or a finisher token; (3) **correctness** — the BFCL bit of Section 3.

The released code preserves the excavation record. Commit `32e1fa6d88` (18 Mar 2025) has all three active: an execution part worth up to $0.2$, computed as a **success ratio** $0.2\times(\text{successful}/\text{attempted})$ over each trajectory, and a format part worth up to $0.2$, added to the correctness score only when correctness is perfect, as a share $0.2\times(\text{valid messages}/\text{assistant messages})$. Commit `0c61836e6e` (31 Mar 2025) comments both out (and the surviving snapshots of the judge code stay commented). The final script even names its run `-no-format-score`. The post publishes **no weights** for either; any numeric version here is an illustration.

### Q9.2 Why can extra positive parts make training worse?

Because the advantage is a comparison, and comparisons can be flipped. Add any shaping part $g$ with small weight and the advantage becomes, up to scaling:

$$\hat A_i\ \propto\ (c_i-\bar c)+\lambda\,(g_i-\bar g).$$

With the pure binary reward, $\operatorname{sign}(\hat A_i)=\operatorname{sign}(c_i-\bar c)$: every push points toward correctness, as long as someone in the group solved it. With a shaping part whose value varies inside the group, the second term can outweigh the first, and GRPO then reinforces a rollout that **did not solve the task**. Worked illustration (illustrative weights, in the style of the guide's Chapter 52 example; counts ours): a group of 8 with three correct clean rollouts, one correct-but-slightly-misformatted, two that make one wrong booking, one that spams ten valid calls, one risky — rewards $(1.5\times3,\,1.45,\,0.3\times2,\,1.2,\,0.4)$, mean 1.02. The spam rollout, which never solved anything, gets advantage **$+0.31$**, while the honest-but-wrong rollouts get $-1.25$. GRPO makes "make harmless calls" more likely. Under the binary reward the same group gives $+0.93$ to correct and $-0.93$ to everything else: the spammer pays for being wrong.

> *Interactive widget `bb-reward` is in the HTML version.*

### Q9.3 What did the ablation find, and what should you take away? (slide 14; discussion question 1)

Post: "We found that this complex reward design leads to worse training stability, presumably due to reward hacking by the agent"; in their graph, correctness-only (pink) was "the most straightforward reward design … has the best stability and performance". Note the hedge: "presumably" — the authors give the mechanism as a hypothesis, not a measurement (no probe of whether the run actually produced spammers). Three takeaways, each checkable:

- With $G=8$ at 55% accuracy, almost every group has real spread (about 99%), so the binary reward already delivers gradient; shaping added variance without information.
- A **ratio-based** execution part (as the 18 Mar code had) is less toxic than the count-based illustration: in the widget's "code" mode a correct rollout scores $\ge1.0$ and any wrong one at most $0.2$, so ordering is safe. The residual harms are subtler: it rewards "only make calls that run", and it magnifies small format gaps into rank changes among correct rollouts.
- When **would** shaping help? When $p\approx0$, spread is rare (about 34% of groups at $p=0.05$, $G=8$), and a dense signal buys gradient where none exists. Both this lesson and ART·E (lesson 03) started far above that zone.

---

## 10. Refresh the reference model (slide 14, right; rules 4)

### Q10.1 What exactly was compared?

The released recipe refreshes the reference model with the current policy every 100 steps (TRL `sync_ref_model`, mixing alpha 1.0, and `ref_model_sync_steps` set to the same 100 as the save interval). The ablation ran the same recipe without refresh. Post: "updating the reference model every 100 steps can boost performance compared to using the same reference model throughout". Curves show the effect; no numbers are published.

### Q10.2 Why should the anchor move?

The post's intuition: "since the KL term will pull the current policy model towards the reference model, a stronger policy model requires a stronger reference model as a regulator". The KL term's whole job is to stop drift; a fixed anchor fights the very progress the run is achieving, so the policy settles wherever the anchor's pull equals the reward's push. This is DeepSeekMath's iterative idea (Algorithm 1 line 3: `π_ref ← π` every $M$ steps) applied to the reference model rather than the reward model.

A toy makes the cap visible (our illustration, not in any source). Suppose each phase of training takes the policy to the optimum of a KL-regularised 0/1 problem with base success $p_0$: after $k$ phases at toy strength $\beta$,

$$p_k=\frac{p_0\,e^{k/\beta}}{p_0\,e^{k/\beta}+1-p_0},\qquad \beta_{\text{eff}}=\beta/k .$$

With $p_0=0.55$ and a toy $\beta=2$: the refreshed ladder walks $0.55\to0.668\to0.769\to0.846\to0.900\to0.937$, while a reference fixed at phase 1 caps the policy near $p_1=0.668$ — the second refresh already beats it. Two honest caveats: real training does not reach each phase's optimum, and the real $\beta=0.001$ is a per-token parameter on another scale; the toy shows the **direction** only.

> *Interactive widget `bb-ref` is in the HTML version.*

### Q10.3 How does this interact with the rest of the recipe?

Refreshing the anchor also changes what the KL term can do: right after a refresh the policy and its anchor coincide, so the KL term is nearly inert for a while and then grows in strength as they diverge. So "refresh + $\beta=0.001$" is really a time-varying regularisation schedule, and the found regime (small $\beta$, frequent refresh) is one point in that space. (Our reading; the post treats the two settings as independent ablations.)

---

## 11. Rules, reproduction and your own version (slides 15-18)

### Q11.1 The five rules, with their evidence in this case

| Rule (slide 15) | Evidence in this case study |
|---|---|
| 1. Start with one binary correctness reward | three parts were less stable; correctness-only was best (Section 9) |
| 2. Keep a small KL term; do not zero it | removing KL collapsed near step 300 (Section 8.2) |
| 3. Mask over-long rollouts; do not punish them | the $-1$ judge made blow-up sooner (Section 7.3) |
| 4. Refresh the reference model as the policy improves | refresh beat fixed (Section 10) |
| 5. Hold out test tasks; watch output length | the split is asserted disjoint in code; the collapse showed up in length first |

### Q11.2 How do you reproduce it? (slide 16)

From the post's block: `accelerate launch --config-file configs/zero3.yaml --num-processes 3 verifiers/examples/bfcl_agent.py` in `bespokelabsai/verifiers`. The slide adds: "Read the script before you run it. Some settings sit inside a test block." — and that is real: the public file contains `TEST_RUN` / `TEST_HYPOTHESIS` switches, sets `PER_DEVICE_BATCH_SIZE = 8` where the post says 1, and keeps unused experiment knobs (`USE_DR_GRPO`, an advantage-clipping hypothesis switch). 4 H200s ran the original; smaller GPUs need a smaller model.

### Q11.3 The four discussion questions of slide 18, in short

1. **Why was the three-part reward less stable?** Extra positive terms can flip a comparison inside a group and reward wrong-but-active rollouts (Section 9.2); at 99% informative groups the binary reward needed no help.
2. **Why did a $-1$ gibberish penalty come sooner?** A penalty lowers the group mean and raises its spread: wrong-but-coherent rollouts gain or lose their push-down, and the gibberish tokens themselves are trained on (table in Section 7.3).
3. **100 epochs on 100 tasks: what can the model learn, and what can it miss?** Every task is seen in all 100 epochs (8 rollouts each time — about 800 of the run's 80,000 rollouts per task), so idiosyncrasies of the 100 tasks are learned to near-memorisation — which is exactly why the held-out 100 matter; what it can miss: the other user turns of each task (machinery present, not trained), thinly represented task mixes, and any behavior the binary bit cannot distinguish (efficiency, wasted calls).
4. **How would you extend this environment to every user turn?** Turn off the first-turn filter, score with BFCL's per-turn rule ("correct only if both checks pass in all turns"), and reward at the end of each turn or at task end; the questions bank and curriculum machinery already in `env.py`/`data_utils.py` support it. New risk (ours): credit assignment across turns and longer rollouts re-opens the length problem of Section 7.

### Q11.4 Build an Indian version (slide 17)

The slide's sketch — train tickets and UPI refunds; tools `search_trains`, `book_ticket`, `cancel_ticket`, `get_refund_status`; requests in Hinglish and English; grader = final booking state plus required lookup calls; synthetic data only — checks out against every design principle in this lesson: simulated backend (Section 2), two-check grader (Section 3), held-out task split (Section 4), one-bit reward (Section 9). Two additions from Sections 7-8 worth planning for: watch completion length from step one, and define overlong masking before the first run.

---

## Reading list (slide 19)

- Bespoke Labs, "Improving Multi-Turn Tool Use with Reinforcement Learning", 15 Apr 2025 — `web/bespoke_multiturn.html`, live at bespokelabs.ai/blog/improving-multi-turn-tool-use-with-reinforcement-learning.
- Training code: `github.com/bespokelabsai/verifiers` (`verifiers/examples/bfcl_agent.py` and friends).
- BFCL v3 multi-turn benchmark and blog: `gorilla.cs.berkeley.edu/blogs/13_bfcl_v3_multi_turn.html`; data under `verifiers/berkeley-function-call-leaderboard/`.
- DAPO (overlong filtering): arXiv 2503.14476, Sec. 2.3 and Sec. 3.4.
- Dr. GRPO (length and difficulty biases): arXiv 2503.20783, Sec. 3.1-3.2.
- DeepSeekMath (GRPO objective, K3 estimator, $\mu$ and $M$): arXiv 2402.03300, Sec. 4.1-4.2 and Algorithm 1; guide chapters 30-31.
- TWIML podcast 731 with Mahesh Sathiamoorthy (May 2025): listed on the slide; not consulted for this lesson (*could not verify* here).
- Verified chapter: `guide/52-multiturn-tooluse-art-e.md` (Bespoke + ART·E, errata table).

---

## Revision bullets

- Question: what makes GRPO stable in a multi-turn tool environment? The answers are one binary reward, overlong masking, a small KL, and a refreshed reference.
- Environment: BFCL v3 multi-turn base, 200 tasks, 8 API families, mean 3.73 turns and 5.8 ground-truth calls per task (our count); Bespoke trains on the **first user request only** (up to 10 steps per turn; BFCL force-ends at 20).
- Grader: 1 if the backend state matches AND the minimal correct calls all ran; extra calls allowed, extra writes usually fail the state check; executed-code arithmetic is $0.5+0.5$, zeroed unless both are perfect.
- Split: sorted ids, sklearn 50-50 with seed 42, disjoint asserted; 16 steps per epoch, 800 rollouts per epoch, 80,000 rollouts, 50 rollouts per step; batch figures do not reconcile between post (per-device 1) and public file (8) — *could not verify* which ran.
- Recipe: Qwen2.5-7B-Instruct, 4 H200 (3 train, 1 vLLM), $1.6\times10^3$ steps = 100 epochs, LR $10^{-6}$ constant with 20 warm-up, clip 0.2; $G=8$, $\mu=2$, $\beta=0.001$, reference refresh every 100 steps (mixup 1.0), overlong filter by stop strings, max completion 2,048.
- Advantages $(r-\bar r)/(\operatorname{std}+10^{-4})$, sample std; only model-generated tokens carry loss; K3 KL estimator $r-\log r-1$.
- Result: 55% → 78% on 100 held-out tasks (+41.8% relative, errors down 51.1%); unpaired $z\approx3.55$, paired McNemar $z\ge2.81$ in every legal split of the 23-task net gain.
- Informative groups at $G=8$: about 99.0% at $p=0.55$, 86.3% at $p=0.78$, about 34% at $p=0.05$ (our computation).
- Failure: length blow-up → gibberish → collapse (training and test accuracy). Dr. GRPO normalisation did not fix it; a $-1$ judge penalty made it sooner; overlong filtering + no KL collapsed near step 300; $\beta=0.04$ collapsed; $\beta=0.001$ stable.
- Overlong: mask the loss (rollout still in group stats) rather than punish or drop; masking leaves a no-signal group honest, a penalty can push wrong-but-fluent rollouts **up** ($+0.35$ each in the 7-wrong toy).
- Reward: the 18 Mar commit had an execution ratio (max 0.2) plus a format share (max 0.2, only if correct); both are off in the final code (`-no-format-score` run); post publishes no weights — any weights here are illustrations.
- Reference refresh: every 100 steps, full replace; intuition "a stronger policy model requires a stronger reference model as a regulator"; toy ladder $0.55\to0.937$ in five refreshes vs cap $0.668$ fixed.
- Rules: one binary reward; small non-zero KL; mask overlong; refresh the reference; hold out test tasks and watch length.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Sources say | Status |
|---|---|---|---|
| Task set size | 100 training tasks | 200 in BFCL v3 base, 50-50 split by id, seed 42, disjoint asserted (post + `data_utils.py`) | confirmed |
| Eight domains | grid of 8 with example tools | benchmark has 8 API classes; all 8 appear; travel/trading/vehicle/file dominate (our count of the released data) | confirmed |
| "Up to 10 tool calls" | slide 4 | `MAX_STEPS_PER_TURN = 10` per turn is Bespoke's; BFCL's own limit is 20 then force-wrong | confirmed (10 is Bespoke's knob) |
| Before/after example | step 52 vs after | post: step 52 vs step 1202; NYC cost 0 vs 4 calls, 2400 | confirmed |
| Grader | two checks, one bit | BFCL blog (both checks, all turns, force-wrong) + `bfcl_rubric.py` (0.5+0.5 zeroed unless both perfect; successful calls only; per turn) | confirmed, code adds per-turn detail |
| Model, GPUs, steps, LR, clip | Qwen2.5-7B, 4 H200 (3+1), 1,600 steps = 100 epochs, LR $10^{-6}$ with 20 warm-up, clip 0.2 | post and released config agree | confirmed |
| $G=8$, $\mu=2$, $\beta=0.001$, refresh 100, overlong, 2,048-token cap | slide 10 | $G$ and 2,048 are from `bfcl_agent.py` (post does not state them); refresh is `sync_ref_model`, mixup 1.0; overlong is a stop-string mask in `grpo_env_trainer.py` | confirmed (G, cap code-only, clearly labelled) |
| Result | 55% → 78% | post "improved … by 23%"; our significance check $z\approx3.55$ unpaired, $\ge2.81$ paired worst case | confirmed; significance ours |
| "Training stayed stable" | slide 11 | post: the final recipe "maintaining training stability" | confirmed |
| Dr. GRPO row | still blew up | post, same | confirmed |
| Gibberish penalty $-1$, judge | "Blew up sooner" | post: gpt-4o-mini judge, "very high accuracy", blowup earlier; judge code committed then commented out in public snapshots | confirmed (experiment post-reported; code kept commented) |
| "Mask over-long rollouts" | slide 15 rule 3 | trainer masks by stop strings; rollout still in group stats, tokens carry no loss | confirmed; "still counted in group statistics" ours (code read) |
| no-KL row | "Collapsed near step 300" | post: "very quickly, at around 300 steps" | confirmed |
| $\beta=0.04$ row | collapsed | post: collapse on both high-KL and no-KL | confirmed; **no mechanism published** for either KL result |
| Reward ablations | three parts less stable; fixed reference worse | post (green/red/pink graphs, no numbers); repo history: exec+format active 18 Mar, both off 31 Mar, run name `-no-format-score` | confirmed qualitatively; weights unpublished |
| "The team thinks the extra reward parts invited reward hacking" | slide 14 | post says "presumably due to reward hacking" — the authors' stated hypothesis | confirmed; mechanism unproven |
| Per-step batch arithmetic | — | post 12 vs 800/16 = 50 rollouts per step vs public file 96 | *could not verify* (which configuration ran) |
| "Some settings sit inside a test block" | slide 16 | `TEST_RUN`/`TEST_HYPOTHESIS` switches and unused knobs in the public script | confirmed |
| Indian version, discussion questions | slides 17-18 | exercise; answered here from the lesson's sections | n/a (our reading) |
| TWIML podcast 731 | slide 19 | not consulted | *could not verify* |
| "informative group" percentages | not on slide | our computation from $p^8+(1-p)^8$ | our calculation, not in any source |

Every number above was recomputed in Python (advantages, informative-group probabilities, confidence intervals, McNemar bounds, rollout and step counts, KL magnitudes, toy ladders), and the widget mathematics is checked by `wtest/dwtest_bespoke.js` (all pass: 6 widgets, 184 simulated control events).
