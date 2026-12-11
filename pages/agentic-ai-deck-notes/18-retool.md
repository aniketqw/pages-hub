# ReTool: reinforcement learning for strategic tool use in LLMs (a question-driven lesson)

Deck: `slides/retool_retool-slides.pdf` (19 slides). Main sources: the **ReTool paper** (Feng, Huang, Qu, Zhang, Qin, Zhong, Jiang, Chi, Zhong, ByteDance Seed, arXiv 2504.11536, version 2 of 17 Apr 2025 — the local file `papers/extra_ReTool_2504.11536.pdf`), the **official repository** `ReTool-RL/ReTool` and project page `retool-rl.github.io` with the released datasets on Hugging Face (both checked 11 Dec 2026), and the guide chapter `guide/40-agentic-rl.md`, whose ReTool numbers were already verified against the arXiv v2 figures (its errata table E1, E2, E5, E8). Background maths: guide chapters 30 to 32 (RLVR, GRPO, DeepSeek-R1); the PPO objective is from Schulman et al. 2017 (arXiv 1707.06347).

Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Values read off a figure are marked *figure read*.

The boxes with sliders and buttons are interactive (open the HTML version). Previous lessons: [02 Reasoning Gym](02-reasoning-gym.md), [03 ART·E](03-art-e-email-agent.md).

---

## 0. The flow of the deck

One idea drives the deck: **if part of the computation is done by real code inside the rollout, reinforcement learning (RL) can learn both the maths and the timing of the tool calls.** The deck first shows why text-only reasoning fails, then builds the machinery (a hybrid rollout, a cold start, PPO with a correctness-only reward, masking), and finally measures what emerged.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar18" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#c92a2a" fill="#ffe9e9"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar18)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">text chains slip digits</text><text x="105" y="100">on computation-shaped</text><text x="105" y="118">tasks (Fig. 6 case)</text>
<text x="325" y="62" font-weight="bold">2. Cold start</text><text x="325" y="82">rewrite verified traces</text><text x="325" y="100">into code + real output</text><text x="325" y="118">SFT teaches the protocol</text>
<text x="545" y="62" font-weight="bold">3. RL machinery</text><text x="545" y="82">PPO over hybrid rollout,</text><text x="545" y="100">reward plus/minus 1, mask,</text><text x="545" y="118">KV reuse, async sandbox</text>
<text x="760" y="62" font-weight="bold">4. Evidence</text><text x="760" y="82">AIME 67.0 in 400 steps</text><text x="760" y="100">ablations, six metrics,</text><text x="760" y="118">aha of self-correction</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: name the failure, put the tool inside the rollout, learn when to call it, measure what emerged.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (the problem), 3-4 (hybrid rollout), 5 (cold start), 6-7 (PPO objective), 8 (reward), 9 (mask, KV cache, async sandbox), 10-11 (main results and ablations), 12 (efficiency), 13-14 (six CI metrics), 15 (aha moment), 16 (code purpose) | full sections with questions |
| EXAMPLE | 17 (case study: 629 versus 699) | "try it" block inside Section 8 |
| COMPARE | 18 (course arc: GRPO, R1, ReTool) | one table, plus one slide correction |
| REFERENCE | 1 (title), 19 (papers) | listed at the end |

### Background box: words you need first

- **Policy**: the language model that RL trains. **Rollout** (or trajectory): one full answer the policy writes for one question.
- **Reinforcement learning (RL)**: sample rollouts, give each a **reward** (a score), and change the model so high-reward rollouts become more likely.
- **PPO** (Proximal Policy Optimization): an RL update with a *ratio* between the new and old policy per token, clipped so one update cannot move too far. It uses a learned **value function** (the "critic") as the baseline.
- **GRPO**: the DeepSeekMath/R1 variant. Each prompt gets a group of rollouts; an **advantage** is its reward minus the group mean, divided by the group standard deviation. No critic.
- **SFT** (supervised fine-tuning): train the model to imitate finished example answers. **Cold start**: a small SFT stage before RL so the model can at least follow the format.
- **Code interpreter (CI)**: a sandbox that runs the model's Python and returns what the code printed (or the crash). **Sandbox**: an isolated environment, so code can be run safely and repeatedly.
- **Token**: one piece of text. **KV cache**: the stored attention keys and values of tokens already processed; if it is kept, new tokens do not force recomputing the old ones (**prefill** = computing it).
- **Loss mask**: a 0 or 1 per token. Masked tokens (0) are left out of the RL loss.
- **Reward hacking**: the model collecting reward by a shortcut that is not the goal.
- **AIME**: a MATH Olympiad benchmark, 30 problems per year in the standard assembly (15 each from AIME I and II; the paper does not state the count). **pass@1**: the share solved on one attempt.
- **Ablation**: re-run the experiment with one part removed, to see what that part buys.

---

## 1. Why text-only reasoning hits a wall (slide 2)

### Q1.1 What exactly fails, and what does the paper name as the remedy?

The paper's opening names the gap: reasoning models trained with RL "excel in textual reasoning" but "struggle in scenarios requiring structured problem-solving" (Abstract). Section 1 lists the tasks: "geometric reasoning, precise computation, or complex equation solving". The slide adds "checking 1,000 candidate values one by one"; that is editorial phrasing, but it matches the paper's own worked example, where enumeration over $N\in[1,1000]$ is done by code (Fig. 4). What the CI buys, per Sec. 1: "a formal and executable interface for enumeration, verification, and precise computation", which reduces "the ambiguity and compounding error often seen in textual reasoning". The slide's split into *argument-shaped* versus *computation-shaped* problems is our summary of exactly that sentence.

### Q1.2 Why is the failure mathematical, not vibes?

Model of the failure (our reading): a chain of $T$ hand-computed sub-steps, each reliable with probability $s$, succeeds end to end with probability $s^T$.

| $s$ | $T=5$ | $T=10$ | $T=50$ |
|---|---:|---:|---:|
| 0.99 | 0.951 | 0.904 | 0.605 |
| 0.95 | 0.774 | 0.599 | 0.077 |
| 0.90 | 0.590 | 0.349 | 0.005 |

One slipped digit corrupts everything after it, and the longer the chain, the worse. A code interpreter cuts the computation part of the chain to essentially $s\approx 1$ for the machine part (integer arithmetic in Python is exact), leaving the model with only the strategic steps. Toy check (our illustration): a policy with $s=0.95$ and $T=10$ sub-steps succeeds 59.9% of the time; offload the arithmetic to code and the same policy is left with the error probability of its own reasoning only.

### Q1.3 Why RL at all — why not just fine-tune on tool-using examples?

Sec. 1 argues prompting and SFT are "limited to imitating the specifically-curated data distribution", and so end up "failing to generalize beyond seen patterns" without the ability to "adaptively decide when and how to invoke external tools". RL instead lets the model explore trajectories and keep the ones that end in a correct answer, so the *strategy* (when to call, how to react to a crash) is learned from outcomes. A concurrent line, ToRL (arXiv 2503.23383, cited in Sec. 4.2), had applied RL with a code interpreter at Qwen2.5-Math 1.5B and 7B scale, but the paper describes the performance as "remained suboptimal"; ReTool scales that idea up to 32B. The slide's claim "nothing tells the model when to use this — that timing is exactly what RL has to teach it" matches the paper's intent: the rollout prompt (Fig. 7) says the model *may* write code, and the reward never mentions code at all (Sec. 2.3.1, see Section 5 below).

---

## 2. A rollout that can run code (slides 3-4)

### Q2.1 What does one ReTool rollout contain?

Figure 2 (b) contrasts the two pipelines: in ordinary text RL, Fig. 2 (a), the policy LLM "generates only text-based reasoning"; slide 3 says this one rollout is scored once. In ReTool, Fig. 2 (b), the rollout is built turn by turn with "the collaboration of a policy LLM with an external code sandbox" (Sec. 2.3.1). The paper writes the trajectory as

$$\tau = [\,t_1 \oplus c_1 \oplus f_1 \oplus \cdots \oplus o\,]$$

with, per the paper's notation: $t_i$ = a chunk of natural-language reasoning, $c_i$ = a code block between `<code></code>` tags, $f_i$ = the sandbox's real feedback inside `<interpreter></interpreter>` tags, $o$ = the final answer inside `\boxed{}`. Three kinds of content share one token sequence: the model's own words, its code, and content that came *from outside*.

<svg viewBox="0 0 880 250" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar18b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<text x="20" y="24" font-weight="bold" font-size="14">One hybrid rollout [ q | t1 | c1 | f1 | t2 | c2 | f2 | o ]   (our drawing of paper Fig. 2b)</text>
<g stroke="#868e96" fill="#e9ecef"><rect x="20" y="40" width="60" height="42"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="80" y="40" width="130" height="42"/></g>
<g stroke="#2b8a3e" fill="#d3f9d8"><rect x="210" y="40" width="100" height="42"/></g>
<g stroke="#c92a2a" fill="#ffe3e3"><rect x="310" y="40" width="110" height="42"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="420" y="40" width="120" height="42"/></g>
<g stroke="#2b8a3e" fill="#d3f9d8"><rect x="540" y="40" width="100" height="42"/></g>
<g stroke="#c92a2a" fill="#ffe3e3"><rect x="640" y="40" width="110" height="42"/></g>
<g stroke="#e8890c" fill="#fff3bf"><rect x="750" y="40" width="110" height="42"/></g>
<g text-anchor="middle" fill="#222" font-size="12">
<text x="50" y="65">q</text><text x="145" y="65">t1 reason</text><text x="260" y="65">c1 code</text><text x="365" y="65">f1 sandbox</text><text x="480" y="65">t2 reason</text><text x="590" y="65">c2 code</text><text x="695" y="65">f2 sandbox</text><text x="805" y="65">o answer</text>
</g>
<g text-anchor="middle" fill="#555" font-size="12">
<text x="50" y="100">mask 0</text><text x="145" y="100">1 1 1</text><text x="260" y="100">1 1</text><text x="365" y="100" fill="#c92a2a">0 0 0</text><text x="480" y="100">1 1 1</text><text x="590" y="100">1 1</text><text x="695" y="100" fill="#c92a2a">0 0 0</text><text x="805" y="100">1 1</text>
</g>
<text x="20" y="130" font-weight="bold">loss mask m: model-written tokens 1; sandbox tokens 0 (in context, but not in the loss)</text>
<line x1="260" y1="130" x2="260" y2="164" stroke="#555" marker-end="url(#ar18b)"/>
<text x="270" y="152" fill="#555">emit &lt;/code&gt;: pause decoding, send the code</text>
<text x="270" y="170" fill="#555">to an async sandbox pool (Sec. 2.3.2)</text>
<line x1="370" y1="185" x2="368" y2="148" stroke="#c92a2a" marker-end="url(#ar18b)"/>
<text x="380" y="196" fill="#c92a2a">feedback inside interpreter tags, KV of q..c1 kept (Sec. 2.3.2)</text>
<rect x="20" y="208" width="840" height="30" fill="#fff9db" stroke="#e8890c"/>
<text x="440" y="228" text-anchor="middle" fill="#555">reward R = +1 if the boxed answer is equivalent to ground truth, else -1 (Eq. 2). Nothing rewards code for merely running.</text>
</svg>

### Q2.2 What exactly is the model told at rollout time?

The full template is Figure 7. It starts: "Solve the following problem step by step. You now have the ability to selectively write executable Python code to enhance your reasoning process." It specifies the wrapper rules: each snippet is "wrapped with `<code></code>`", should be complete scripts "including necessary imports", and "The last part of your response should be: `<answer>\boxed{'The final answer goes here.'}</answer>`". Slide 4's quote is a shortened but faithful piece of this prompt. Nothing in the prompt tells the model *when* to call the tool — that is left to RL.

### Q2.3 What happens mechanically when the model writes `</code>`?

Per Sec. 2.3.1, at a code termination trigger "`</code>` is detected, the generation pause and the generated code $c_1$ is parsed" and sent to the sandbox. The sandbox's output $f_1$ — "successful results or error messages" — "is filled within `<interpreter></interpreter>` tags and fed back to the model", which continues "until either providing a final answer $o$ or producing a new code snippet". So decoding literally stops and restarts around a real execution; the sequence is assembled by concatenation ($\oplus$).

### Q2.4 Why does the sandbox return errors too?

Because errors are information the model must learn to use. Sec. 2.3.1: "our approach returns both successful code execution results and interpreter error messages to the model", so the model "can iteratively explore, refine, and optimize its reasoning and tool usage strategies". This is exactly the loop behind the self-correction behaviour of Section 8 (slide 15).

### Q2.5 How does this change the RL problem itself?

Two things, both visible in slide 3's comparison. First, the rollout is now *interactive*: the advantage that a final answer earns must flow back through every decision of the trajectory, including the moment the model chose to hand control to the sandbox. Second, part of the sequence is not model output at all, which creates the masking problem of Section 6. Build and inspect such a rollout here:

> *Interactive widget `rt-rollout` is in the HTML version.*

---

## 3. Cold start: teaching the protocol before RL (slide 5)

### Q3.1 Why does RL need a cold start at all?

RL explores "by trying variations of what a model already does" (slide's framing; the paper says a data pipeline "explicitly demonstrates when and how to invoke the code interpreter", and SFT "provides a robust initialization for the reinforcement learning phase", Sec. 2.1). A base model that never emits `<code>` blocks can never be reinforced for doing so: RL cannot improve behaviour the policy never samples. So the point of the cold start is *mechanics* — the tags, the box format, reacting to an interpreter block — not strategy. The abstract words it as "synthetic cold-start data generation to produce code-augmented long-form reasoning traces", with the RL stage enabling "autonomous discovery of optimal tool invocation patterns without human priors".

### Q3.2 Where do the source traces come from, and how are they vetted?

Sec. 2.2: data is gathered "from diverse sources, including open-source datasets such as OpenThoughts", then a "dual-verification approach combining human expert curation and Deepseek-R1 evaluation" filters invalid data. The result is the text-only reasoning dataset $\mathcal{D}_{\text{init}}$.

### Q3.3 How is a text trace turned into a code-integrated trace?

Automatically, with a structured rewriting prompt (Figure 8). The rewrite must: "replace the manual calculation steps with code snippets and the corresponding interpreter's execution results", keep "the logical flow of the reasoning process intact, including any failed exploration attempts", keep each snippet "complete scripts, including necessary imports", require that "Outputs in the code snippets must explicitly call the print function", and — the strictest rule — "Execution results should match the model's output exactly, with no extra or missing tokens". If the trace lacks it, an `<answer>` block is appended. Note what is *not* rewritten: the reasoning around the computation, including its mistakes. The data keeps traces that failed before succeeding, because reacting to failure is behaviour RL will later want to reward.

### Q3.4 What are the two verification stages?

Sec. 2.2, "two-stage verification protocol": first **format verification** ("which improves readability and ensures consistent syntax"), so that the later RL harness can detect the invocation triggers reliably; second **answer verification**, "data samples whose final outputs do not align with the correct solutions" are eliminated. The survivors form $\mathcal{D}_{\text{CI}}$, on which the base model is SFT-trained.

### Q3.5 How big is this data? (the paper is silent)

The paper never states the dataset sizes. What is released: the cold-start set **ReTool-SFT** has **2,000 rows** on Hugging Face (`JoeYing/ReTool-SFT`, confirmed through the datasets-server API; the file is even named `train_2000.parquet`), and the RL prompt set is **DAPO-Math-17k** (`BytedTsinghua-SIA/DAPO-Math-17k`, 17k problems; its released parquet expands to about 1.79 million rows). Whether the internal cold-start set equals the released 2,000 rows is *not stated* — the released set is what we can verify.

### Q3.6 What training was done, and what did it buy?

SFT runs for two epochs (Sec. 2.3.2); the backbone is Qwen2.5-32B-Instruct. The trained model can follow the `<code>`/`<interpreter>` protocol and use the interpreter at inference (Table 1 footnote ♢: "The inference process of the Cold-start model also incorporates code interpreter"). What it bought, measured: AIME2024 accuracy 26.7 → 40.9 (Table 1, ablation row). What it did not buy: 67.0, which needed RL with the tool. Strategy — *when* and *how* to call — is the RL stage's job.

---

## 4. The RL objective: PPO over a hybrid trajectory (slides 6-7)

### Q4.1 What does Eq. 1 say, symbol by symbol?

$$J_{\text{PPO}}(\theta)=\mathbb{E}_{(q,a)\sim\mathcal{D},\;o_{\le t}\sim\pi_{\theta_{\text{old}}}(\cdot\mid q)}\Big[\min\big(r_t(\theta)\hat A_t,\;\text{clip}(r_t(\theta),1-\varepsilon,1+\varepsilon)\hat A_t\big)\Big]$$

with the importance ratio

$$r_t(\theta)=\frac{\pi_{\theta}(o_t\mid q,o_{\lt t};\text{CI})}{\pi_{\theta_{\text{old}}}(o_t\mid q,o_{\lt t};\text{CI})}.$$

The paper's own definitions (Sec. 2.3.1): $\pi_\theta$ is the policy model, $\pi_{\theta_{\text{old}}}$ the reference (the policy that produced the rollout), $o_t$ token $t$ of the rollout, $q$ question and $a$ ground-truth answer drawn from the training set $\mathcal{D}$, $\hat A_t$ the estimated advantage at token $t$, and $\varepsilon$ the clip range. The notation "; CI" means something concrete: "represents the rollouts with interleaved code execution and feedback from code interpreter" — the interpreter's output is already inside $o_{\lt t}$ when the model predicts $o_t$. So the model is evaluated exactly on the situation it was in mid-rollout: after real feedback, which it did not write.

### Q4.2 Why PPO, and not the GRPO of DeepSeekMath and DeepSeek-R1?

The difference is in the training text (Sec. 2.3.2): "We adopt PPO as our RL method." Slide 6's "NOT GRPO" box is therefore correct. GRPO would estimate $\hat A$ from a *group* of sibling rollouts per prompt; PPO gets it from a learned value function (critic) plus GAE-style estimation. Why might a critic matter here (our reading, consistent with the guide chapter 40, "why critics come back"): a hybrid trajectory is long, and its length varies with the number of sandbox calls, which stresses group comparisons; a critic gives a per-state baseline for any one trajectory on its own. The paper does not state the critic's architecture or $\varepsilon$ (guide errata E5: "Could not verify" — the released repo has no RL config either).

### Q4.3 What does the clip do, and what is new in ReTool's version?

Slide 7's answer is faithful: the clipping is "exactly the one from ordinary PPO". Keep $\text{clip}(r_t,1-\varepsilon,1+\varepsilon)\hat A_t$ inside the $\min$, and the gradient for that token flattens once the new policy's probability for the token moved more than a factor $1+\varepsilon$ above (or $1-\varepsilon$ below) the old policy's. What is new is only what counts as the trajectory: $o_t$ may be a reasoning token, a code token, or come *after* interpreter feedback, and credit flows across all of it. Note the difference from R1-style GRPO: R1 modified GRPO to a per-*sequence* ratio with clip $\varepsilon = 10$ (guide 32; R1 Eq. 1); ReTool is per-*token* PPO. The existing PPO widget demonstrates the clipped term (read its note: the advantages shown there come from a *group*, which is the GRPO reading — in ReTool the same $\hat A_t$ comes from the critic):

> *Interactive widget `grpo-adv` is in the HTML version.*

### Q4.4 How would a positive advantage actually train a tool call?

The advantage is the *size* of the push; the mask (Section 6) decides which tokens it lands on. What size results? Illustration with standardisation as DeepSeekMath defines it (per group; in ReTool the critic produces the numbers instead, but the push structure is the same). One question, six rollouts, two correct: rewards $(1,0,0,1,0,0)$. Mean $\mu=\frac16(2)=\frac13$. Deviations: two at $+\frac23$, four at $-\frac13$. Population variance $=\frac16\big(2\cdot\frac49+4\cdot\frac19\big)=\frac16\cdot\frac{12}{9}=\frac{2}{9}$, so $\sigma=0.471$ and the advantages are

$$A_{\text{correct}}=\tfrac{2/3}{0.471}=+1.41,\qquad A_{\text{wrong}}=-0.71.$$

ReTool's own $\pm1$ scale reads the same group as $(1,-1,-1,1,-1,-1)$, whose mean is $-\frac13$ (more wrong than right) and whose spread is $\sqrt{1-\frac19}=\sqrt{\frac89}=0.943$; then $A_{\text{correct}}=\frac{1+1/3}{0.943}=+1.41$ — identical, as it must be: standardising an affinely transformed reward gives the same advantages, because deviations and scale transform together (recomputed in the test file; with the $n-1$ sample convention the scale alone changes to $\pm1.29/-0.65$). So every *policy* token of a correct rollout — including its decision to write code at exactly that spot — is pushed up with weight about $1.4$, and every wrong rollout's policy tokens are pushed down; the sandbox's own tokens never move.

### Q4.5 What were the hyper-parameters?

Sec. 2.3.2, verbatim values: framework **VeRL**; PPO; AdamW optimiser, initial learning rate $1\text{e-}6$; expected maximum sequence length **16,384** tokens; mini-batch size **512**; **KL coefficient 0.0**; Qwen2.5-32B-Instruct backbone; cold-start data for two epochs. RL prompt data: DAPO-Math-17k (the repo, not the paper). With KL 0.0 there is no anchor to a reference model keeping the policy close — the clip is the only brake (our reading; the paper does not explain the choice).

---

## 5. Reward design: correctness only, nothing else (slide 8)

### Q5.1 What is the reward function, exactly?

Eq. 2:

$$R(a,\hat a)=\begin{cases}+1,&\texttt{is\_equivalent}(a,\hat a)\\-1,&\text{otherwise,}\end{cases}$$

where $a$ is the ground-truth answer and $\hat a$ the predicted answer, which the model must present "in a specified format (e.g., within `\boxed{}`), enabling reliable rule-based verification" (Sec. 2.3.1). $\texttt{is\_equivalent}$ is a rule-based checker — the slide's "a rule-based checker, not a learned model" is the natural reading of "rule-based accuracy reward" and matches the design (no reward network anywhere in the paper). No intermediate step is scored. One consequence, worth stating: the reward is *negative* for wrong final answers, which is bolder than ART-E's design (lesson 03) but keeps every group informative in the same way.

### Q5.2 Why is there no reward for "code executed successfully"?

Because "success of the code" is not the goal. The paper says the simplified reward aims "to alleviate reward hacking and promote more diverse problem-solving behaviors", decided "based on mere outcome feedback without considering code executability reward" (Sec. 2.3.1). The slide translates: a bonus for running code "is something a model can collect by writing any code that runs". What does the incentive flip look like, quantitatively? Toy (our illustration; the widget computes it):

> *Interactive widget `rt-reward` is in the HTML version.*

With an executability bonus of only $b=0.2$ per successful run, the toy "hacker" policy (five trivial, always-runnable calls, 20% correct) outscores the honest solver ($-0.6+5\cdot0.2=0.40$ vs $0.2+0.7\cdot0.2=0.34$): the crossover sits at $b=(0.2+0.6)/4.3=0.186$, so a shaping term far below one point already flips the ranking toward code that runs, whether or not it helps. The same logic, mirrored, is ToRL's finding (guide 40, W3): a $-0.5$ penalty per non-executable code made the cautious policy (55% correct, 5% code errors) optimal over the bold one (60% correct, 30% errors): expected reward $0.075$ vs $0.05$ with the penalty, against $0.1$ vs $0.2$ without. Any shaping term that is not the goal changes the optimal behaviour in its own direction.

### Q5.3 What does "strategic" mean, then?

With a correctness-only reward, code is used exactly when it raises the probability of a correct final answer: its invocation frequency, timing, and style all have to *earn their keep* through the outcome. This is what the paper means by "learn when and how to invoke tools based on outcome feedback" (Abstract) — and it is why Section 8's behavioural curves are evidence of strategy rather than of prompt-following: nothing in training ever mentions code ratios or timing.

---

## 6. Engineering: mask, KV cache, asynchronous sandbox (slide 9)

### Q6.1 Why must the interpreter's tokens be masked out of the loss?

Sec. 2.3.2, "Interpreter Feedback Mask": the paper says it will "mask out the `<interpreter></interpreter>` feedback output from the loss computation", because masking "blocks external tokens from interfering with loss calculations, ensuring training stability" while "preserving the model's inherently generated coherent reasoning sequences from disruption".

The guide's derivation (chapter 40, Step 2) shows this is not a heuristic but the *exact* gradient: the trajectory probability factorises into policy factors (they depend on $\theta$) and environment factors (the sandbox, which does not), so $\nabla_\theta \log p_\theta(\tau)$ only contains the policy part, $\sum_\ell m_\ell \nabla_\theta\log\pi_\theta(x_\ell\mid x_{\lt\ell})$. Including the interpreter's log-probs would multiply an advantage by a term aimed at *predicting the sandbox* — a biased SFT-like term. How big is that mistake? Worked numbers (guide M1, recomputed): 7 policy tokens with mean log-prob $-0.35$ and 3 interpreter tokens, which are surprising to the model (mean $-2.23$):

| quantity | masked (ReTool) | unmasked |
|---|---:|---:|
| mean log $\pi$ per position | $-0.35$ | $-0.914$ |
| loss $=-\hat A\cdot$mean (with $\hat A=+1.41$) | $+0.494$ | $+1.289$ |
| share of the loss from the 3 sandbox tokens | 0 | **73.2%** |

Three foreign tokens out of ten would supply nearly three quarters of the loss. Adjust the numbers and watch it:

> *Interactive widget `rt-mask` is in the HTML version.*

### Q6.2 What does KV-cache reuse actually cache, and when?

Sec. 2.3.2, "KV-Cache Reuse": when the code termination trigger (`</code>`) fires, the method will "cache all the KV-cache before code execution" and only "calculate and append the KV-cache from the interpreter feedback (`<interpreter></interpreter>`)". So at every pause point the prefix's keys and values are kept, and the resume only prefills the new feedback tokens. The accounting (our computation):

| bookkeeping | prefill tokens |
|---|---:|
| prompt prefilled once, $P=300$ | 300 |
| resume after call $k$ (full re-prefill $P+k(G+F)$, $G=800$, $F=200$) | $1300+2300+3300+4300+5300=16{,}500$ |
| **without reuse, total for $K=5$ calls** | **16,800** |
| **with reuse** ($300+5\times200$) | **1,300** |
| ratio | **12.9x** |

Cost without reuse climbs quadratically-ish (each resume pays the whole prefix); with reuse it is linear in the observation tokens. Set your own numbers:

> *Interactive widget `rt-kv` is in the HTML version.*

### Q6.3 What is the asynchronous sandbox for?

Sec. 2.3.2, "Sandbox Construction": to accelerate training, the authors design an asynchronous code sandbox where "the sandbox pods function as workers in a pool, independently pulling tasks based on their current capacity" — "an efficient load-balancing mechanism". Executions take wildly different times, so the worker-pool queue keeps slow code from stalling the whole training loop; the paper says it "prevents slower threads from creating bottlenecks". This is the smallest case of the async-rollout infrastructure that agentic RL survey chapters describe (guide 40, Step 8).

### Q6.4 Why do all three tricks exist only because part of the rollout is foreign?

Each one addresses a specific consequence of "not from the policy": the mask excludes *foreign tokens from the gradient*; the KV trick excludes *foreign tokens from recomputation*; the pool absorbs *foreign compute's variability*. A text-only RL run has none of these problems — which is why slide 9's heading ("two engineering details that make this trainable at scale") is a fair subtitle for the mask-KV pair, with the sandbox pool as the third.

---

## 7. Results: protocol, main table, ablations, efficiency (slides 10-12)

### Q7.1 What exactly was measured, and how?

Sec. 3.1: the authors "repeat the evaluation set AIME2024&2025 32 times and report the overall average accuracy" as their estimate of "pass@1"; inference runs at "temperature 1.0 and top-p 0.7". Baselines are not re-run: "we report the avg@k by coping from corresponding literature source" — so baseline numbers may follow other protocols (this is the honest caveat the slide leaves out). Each AIME year is 30 problems (15 from AIME I and II, the standard assembly; the paper does not state the count, so this is our reading of the convention). With 30 problems and $p=0.67$, one run has a standard error of $\sqrt{0.67\cdot0.33/30}=8.6$ points; averaging 32 repeats brings that to $8.6/\sqrt{32}=1.5$ points, roughly a 95% band of $\pm3.0$ points — the repeated sampling tames the temperature noise, but the finite 30-question set itself is not resampled, and no seed variance of training is reported.

### Q7.2 The main table (Table 1, pass@1)

| Model | AIME2024 | AIME2025 |
|---|---:|---:|
| Qwen2.5-Math-72B-Instruct | 30.0 | – |
| Qwen2.5-Math-72B-Instruct-TIR | 40.0 | – |
| Sky-T1 | 43.3 | – |
| OpenAI o1-preview | 44.6 | 37.9 |
| DeepSeek-R1-Zero-Qwen-32B | 47.0 | – |
| QwQ-32B-Preview | 50.0 | 33.5 |
| s1-32B | 56.7 | – |
| **ReTool (Qwen2.5-32B-Instruct)** | **67.0** | **49.3** |
| **ReTool (DeepSeek-R1-Distill-Qwen-32B)** | **72.5** | **54.3** |

Slide 10's claims all re-check: 67.0 and 49.3; o1-preview 44.6/37.9; the 72B tool-integrated (TIR) Qwen2.5-Math model at 40.0; and the stronger backbone at 72.5/54.3 (both trained models are released: `JoeYing/ReTool-Qwen-32B` and `JoeYing/ReTool-DeepSeek-R1-Distill-Qwen-32B`). The margins in the text: versus s1-32B on AIME2024, $67.0-56.7=+10.3$; versus o1-preview on AIME2025, $49.3-37.9=+11.4$; and the v2 abstract adds that 72.5 "surpass[es] OpenAI's o1-preview by 27.9" points ($72.5-44.6$). The same backbone without training scored 26.7, so the trained margin over o1-preview on AIME2024 for the plain Qwen-Instruct config is $67.0-44.6=22.4$.

### Q7.3 The ablations — what does each row prove? (slide 11)

Table 1, ablation rows on Qwen2.5-32B-Instruct, with the paper's two footnotes kept (they carry the interpretation):

| configuration | AIME2024 | AIME2025 | Δ vs base (24) | what it proves |
|---|---:|---:|---:|---|
| base model, no training | 26.7 | – | – | the starting point |
| cold-start SFT only, no RL ♢ | 40.9 | 34.5 | +14.2 | the protocol + interpreter at inference already buys a lot |
| text-based RL, no interpreter ♠ | 40.0 | 36.7 | +13.3 | plain-text PPO lands at SFT level |
| ReTool: RL with CI | 67.0 | 49.3 | +40.3 | the 27-point jump needs *both* inputs at once |

Footnotes: ♠ "The Text-based RL method includes a text-based cold-start SFT initialization to ensure a fair comparison"; ♢ "The inference process of the Cold-start model also incorporates code interpreter". So the comparison is fair in the sense that both RL runs start from an SFT and the SFT run uses the tool at inference. Arithmetic: $40.9-26.7=14.2$, $40.0-26.7=13.3$, $67.0-26.7=40.3$; the RL-with-tool gain over the SFT-only model is $67.0-40.9=26.1$ (24) and $49.3-34.5=14.8$ (25); over text RL it is $67.0-40.0=27.0$. Slide 11's reading holds on AIME2024: SFT (40.9) and text RL (40.0) sit within a point; on AIME2025 the order actually flips (34.5 vs 36.7, 2.2 points), so the "almost nothing" story is year-specific but the punchline stands: only the combination with the interpreter jumps by 27 points. Where does the jump come from (our reading, backed by Fig. 3 below): many rollouts now end correct because the machine part of the computation is reliable, so the correctness reward separates rollouts far more often and the gradient is much denser.

### Q7.4 Training efficiency (slide 12)

The paper: ReTool "achieves 67% accuracy with 400 training steps, outperforming text-based RL baseline (40% accuracy, 1080 steps)" (Abstract; Fig. 1). Recompute: $400/1080=37.0\%$ of the steps — slide 12's "about 37%" — and the baseline took $1080/400=2.7$ times longer to reach a lower score. In Fig. 1 the ReTool curve plateaus near step 400 while the text baseline is still climbing at 1080 (figure read). Why should tools help the *optimisation*, not only the ceiling? More rollouts end in a distinguishable success/failure pattern, so fewer updates are wasted on groups where the outcome carries no contrast — the same signal-density argument as above. Also worth noting: the evaluation is the *same* benchmark set; 400 steps is ReTool's own training budget.

---

## 8. What emerged: the six metrics, the aha moment, the new code roles (slides 13-16)

### Q8.1 How were the six metrics produced, and are they tuned?

Sec. 3.3: the authors computed the metrics "by analyzing model-generated outputs on the AIME2024 and AIME2025 datasets" collected "based on each saved checkpoint during RL training". Slide 13's gloss "nothing here was specified by hand" is right in this sense: no metric (except the six chosen summaries themselves) enters the training; the single reward is Eq. 2. All values below are from Figures 3 and 5; where only the figure shows a number it is marked *figure read*.

### Q8.2 The six panels, one by one (slide 14)

| panel | trend | numbers | reading |
|---|---|---|---|
| (a) response length | fall, then rise | ends "40% shorter... (i.e., from 10k to 6k)" | code first replaces laborious arithmetic; later fancier code strategies grow it back |
| (b) code ratio | up | "nearly 98%"; *figure read*: ~18% at step 40, 98-99% from step ~120 | from rarely using code to using it almost always |
| (c) code lines | up throughout | "nearly fivefold higher"; *figure read*: ~6 to ~46-55 lines | code takes on more of the problem, not just one line of arithmetic |
| (d) total correct code counts | up | "from 1k to 5k" (5x) | more code that actually runs *and* ends in a right answer |
| (e) code pass rate | flat high vs declining | ~100% for correct responses; declining for incorrect ones | buggy code is a leading indicator of a wrong final answer |
| (f) invocation timing | advances (earlier) | defined as "dividing the start position of code by the total length of the response"; *figure read*: axis 0.52-0.62, drifting down | the model reaches for the tool sooner instead of checking at the end |

Two honest notes: the "nearly fivefold" of panel (c) depends on where the step-40 start is read (guide errata E8); and none of these curves is a training signal — they are measurements of what the Eq. 2 optimisation alone produced.

### Q8.3 The "aha moment": code self-correction (slide 15)

Figure 4 shows a greedy-coin AIME-style problem where the first code block calls an undefined function `greedy()`; the sandbox returns a real `NameError` traceback; the model answers "Oops, the functions need to be defined in the same scope. Let's correct that," and rewrites working code, ending with `\boxed{610}`. The paper's claim: this emergent ability to self-correct "non-executable code" appears "despite the absence of explicit training data for code self-correction" (Sec. 3.3), because the correctness reward is only reachable if the model keeps going after a crash. The paper links it to "metacognitive capabilities". Run the actual computations and the crash-recovery here (the widget executes the example for real, in JavaScript):

> *Interactive widget `rt-sandbox` is in the HTML version.*

The brute-force check confirms the case study's numbers exactly: greedy succeeds on **610** of the 1,000 values (so 390 fail, first failures 30 to 34, then 40 to 44...; the checked dict `{42: (9, 6), 25: (1, 1), 10: (1, 1), 1: (1, 1), 1000: (40, 40)}` matches Fig. 4's printed output).

### Q8.4 What is the code *for*, before and after RL? (slide 16)

Sec. 3.3's "Code Purpose Analysis" classifies each snippet's purpose with **Doubao-1.5-pro** (the authors' in-house model, footnote 2 — an unverifiable internal classifier, so shares are as reported) and the shares were read from Fig. 5's pie charts (guide errata E2):

| purpose | before RL | after RL | Δ |
|---|---:|---:|---:|
| calculation | 79.1 | 51.4 | −27.7 |
| verification | 10.7 | 8.63 | −2.1 |
| optimization | — | 7.58 | new in the top ranks |
| geometric calculation | — | 4.65 | new |
| solution search | — | 3.82 | new |
| probability calculation | 4.45 | 2.31 | −2.1 |
| data processing / computation | 3.12 / 1.34 | – | dropped out of top ranks |

Calculation loses 27.7 points (a 35% relative drop) while optimisation, geometric calculation and solution search appear: the code's role diversifies, which the paper reads as "metacognitive development of adaptive tool selection" (Sec. 3.3). The listed shares sum to 98.7 (before) and 78.4 (after): the pie charts have a long tail of small categories not listed (figure read).

### Q8.5 Try it: the slide-17 case study, verified (EXAMPLE)

The question (Fig. 6): take the greatest four-digit $N$ such that changing *any one* digit to 1 leaves a multiple of 7; report $Q+R$ where $Q,R$ are quotient and remainder of $N\div 1000$. Brute force (recomputed above, and by the widget): exactly **two** four-digit numbers satisfy the property, 5624 and 5694; the greatest is $N=5694$, giving $Q=5$, $R=694$, $Q+R=699$ — the CI transcript's answer. The text-only transcript hand-derives modular constraints, re-derives them twice in the middle, and lands on $N=5624$, hence 629 — *a number that itself satisfies the divisibility property*, but is not the greatest, so the final answer is wrong. One nuance against the slide's rhetoric: the slide says "a single slipped step upstream corrupts everything after it"; in the actual transcript the visible failure is a *search* miss (enumeration never completed) mixed with visibly restarted derivations, not one isolated slip (slide framing, unverified as described; the outcome 629-vs-699 is confirmed). The CI path instead enumerates from $a=9$ downward with code, and its answer is machine-checked by the same interpreter that produced it.

---

## 9. Tying back to the course's RL arc (slide 18, COMPARE)

| paper | what a "trajectory" is | optimiser | reward | result |
|---|---|---|---|---|
| DeepSeekMath | one answer, one prompt | GRPO (group-relative advantage), KL to ref | rule rewards + RM on GSM8K | GRPO introduced |
| DeepSeek-R1 | a long text-only reasoning chain | modified GRPO (per-sequence ratio, clip $\varepsilon=10$) | rule-based outcome only (RLVR) | emergent reflection, AIME 15.6 → 77.9 (R1-Zero) |
| ReTool | reasoning + code + **real sandbox feedback**, one sequence | PPO with critic, per-token clip, KL 0.0 | $\pm1$ outcome only | AIME24 67.0 at 400 steps vs text RL 40.0 at 1080 |

**One slide correction:** slide 18 says "DeepSeek-R1 reused GRPO unchanged". R1 did not: it changed GRPO's ratio to a sequence-level ratio and the clip to $\varepsilon=10$ (R1 Sec. 3.2.1, Eq. 1; guide errata). The *throughline* survives the correction: sample trajectories, score only the outcome, push up the winners — applied to a progressively richer notion of trajectory. What ReTool adds is the first *environment* inside the rollout: the model reaches out, the world replies in its own tokens, and the update learns from both of its decisions (to call, and what to write next). That is the smallest version of what the survey chapters call agentic RL (guide 40).

---

## Limits worth carrying forward

The paper has no limitations section; the following is assembled from what it reports and does not (our reading, from the sources above):

| limit | detail |
|---|---|
| one tool, one domain | only a code interpreter, only competition maths with checkable answers (AIME-style) |
| small benchmark | 30 problems per year; 32 repeats temper sampling noise ($\pm3$ points at 95%) but not set noise; no seed variance of training reported |
| baselines copied | baseline pass@1 values are "coping from corresponding literature source" — protocols may differ |
| internal pieces unpublished | PPO clip $\varepsilon$, critic/GAE details, RL hyper-parameters beyond Sec. 2.3.2, and whether the released 2,000-row ReTool-SFT equals the training set (guide E5; repo has no RL config) |
| reward still single-faceted | correctness-only suits verifiable maths; tasks without a boxed answer need other graders (lessons 03, 02) |

---

## Reading list (slides 1 and 19, plus verified sources)

- Paper: Feng et al., *ReTool: Reinforcement Learning for Strategic Tool Use in LLMs*, arXiv 2504.11536 (v2 has the figures used here); project page `retool-rl.github.io`.
- Code and data: `github.com/ReTool-RL/ReTool` (checkpoints `JoeYing/ReTool-Qwen-32B`, `JoeYing/ReTool-DeepSeek-R1-Distill-Qwen-32B`; datasets `JoeYing/ReTool-SFT` 2,000 rows, `BytedTsinghua-SIA/DAPO-Math-17k`; evaluation uses the STILL3 inference framework with `vllm==0.7.3`).
- PPO: Schulman et al. 2017, arXiv 1707.06347 — the clipped objective of Eq. 1.
- DeepSeek-R1 and DeepSeekMath (GRPO and RLVR background): arXiv 2501.12948 and 2402.03300 (guide 30-32).
- ToRL, the concurrent smaller-scale attempt: arXiv 2503.23383 (cited in Sec. 4.2).
- MarkTechPost's write-up (slide 19) is secondary journalism; the paper and repo above decide.
- Guide chapter `guide/40-agentic-rl.md` (Wolfe survey, Kimi-Researcher) for the surrounding agentic-RL machinery: masking, async rollouts, critic.

---

## Revision bullets

- Text-only chains fail on computation-shaped tasks: error compounding $s^T$; a CI makes the machine part exact and adds enumeration/search (Sec. 1, Fig. 4).
- One rollout = $[\,t_1\oplus c_1\oplus f_1\oplus\cdots\oplus o\,]$: model text, model code between `<code></code>`, sandbox output inside `<interpreter></interpreter>`, boxed answer; decoding pauses at `</code>` and errors are returned too (Sec. 2.3.1, Fig. 2, Fig. 7).
- Cold start: $\mathcal{D}_{\text{init}}$ (OpenThoughts etc., human + R1 dual verification) → rewrite calculation steps into code + *real* outputs, keep failed attempts → format + answer verification → $\mathcal{D}_{\text{CI}}$ → SFT 2 epochs. Released set: 2,000 rows; RL prompts: DAPO-Math-17k (repo).
- RL: PPO (not GRPO) over the hybrid trajectory; Eq. 1 is the standard clipped ratio; "; CI" = feedback already in $o_{\lt t}$; advantage from a critic (details unpublished, E5). VeRL, AdamW 1e-6, max length 16,384, mini-batch 512, KL 0.0.
- Reward: $+1$ iff `is_equivalent(a, a-hat)` holds for the answer taken `\boxed{}`, else $-1$; no executability shaping "to alleviate reward hacking"; a toy bonus of 0.2 makes a code-spamming policy win (widget); ToRL's $-0.5$ penalty flips the other way.
- Engineering: interpreter tokens masked out of the loss (73.2% of an unmasked toy loss would be foreign); KV-cache reused at every `</code>` (16,800 → 1,300 prefill tokens at 5 calls, 12.9x); pods pull sandbox tasks by capacity.
- Main results: ReTool-32B (Qwen2.5-32B-Instruct) 67.0/49.3 on AIME2024/25; R1-Distill backbone 72.5/54.3; o1-preview 44.6/37.9; margins +10.3 (s1-32B, 24), +11.4 (o1-preview, 25), +27.9 (abstract, 24 vs o1-preview).
- Ablations: base 26.7 → SFT 40.9 → text RL 40.0 (36.7 on 25) → ReTool 67.0: only RL+CI jumps (+26.1 over SFT on 24). Efficiency: 400 steps = 37% of the text RL budget (1080).
- Protocol: 32 repeats, temperature 1.0, top-p 0.7, avg as pass@1; baselines copied from the literature; 30 problems per year (our reading), repeated-sample SE ±1.5 points ($\pm3$ at 95%).
- Emerged behaviour (Fig. 3): length 10k→6k (−40%), code ratio ~18%→~98%, code lines ~5x, correct code counts 1k→5k, pass rate ~100% on correct responses vs declining on wrong, timing earlier.
- Aha: NameError → "Oops, the functions need to be defined in the same scope" → corrected code → 610 (verified by brute force; 390 failures, 42 gives (9,6)).
- Code purpose (Fig. 5, classifier Doubao-1.5-pro): calculation 79.1% → 51.4%; optimisation 7.58%, geometric calculation 4.65%, solution search 3.82% appear.
- Case study: the 4-digit problem has solutions {5624, 5694}; largest gives 699; the text transcript's 5624 → 629 is a valid-but-not-greatest miss. Slide's "single slipped digit" is editorial.
- Slide correction: R1 did *not* reuse GRPO unchanged (sequence-level ratio, clip $\varepsilon=10$).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / repo says | Status |
|---|---|---|---|
| "Checking 1,000 candidate values"; argument- vs computation-shaped | slide 2 | Sec. 1 lists "geometric reasoning, precise computation, or complex equation solving"; enumeration over 1,000 values is the Fig. 4 example | paper examples confirmed; the enumeration phrase is slide framing, consistent with Fig. 4 |
| Token anatomy, `</code>` pause, errors returned | slides 3-4 | Sec. 2.3.1, Fig. 2, Fig. 7 | confirmed |
| Cold-start pipeline, dual verification, keep failed attempts, two check stages | slide 5 | Sec. 2.2 + Fig. 8 | confirmed |
| Dataset sizes | not stated | released ReTool-SFT = 2,000 rows, RL = DAPO-Math-17k (17k problems; ~1.79M expanded rows) | confirmed online (repo/HF API); paper silent |
| "Scored once by a reward model" (text RL, slide 3) | reward model | paper Fig. 2 shows only "Reward"; both branches use rule-based outcome rewards | slide wording (unverified); rule-based confirmed |
| PPO, not GRPO | slide 6 | "We adopt PPO" (Sec. 2.3.2); critic and $\varepsilon$ not published | confirmed; critic details could not verify |
| Reward $\pm1$, boxed, no executability term | slide 8 | Eq. 2 + Sec. 2.3.1 | confirmed |
| Interpreter mask, KV reuse, async pool | slide 9 | Sec. 2.3.2 | confirmed |
| Hyper-parameters | not on slides | VeRL, AdamW 1e-6, 16384, batch 512, KL 0.0, 2 epochs SFT | confirmed (paper) |
| Headline 67.0/49.3, o1-preview 44.6/37.9, TIR-72B 40.0, R1-Distill 72.5/54.3 | slide 10 | Table 1 | confirmed |
| Ablations 26.7/40.9/40.0/67.0 and Δ rows | slide 11 | Table 1 (+ footnotes ♠ ♢) | confirmed; AIME25 order flips (34.5 vs 36.7) |
| "about 37% of the steps" | slide 12 | $400/1080=37.0\%$, Fig. 1 | confirmed |
| Code ratio "under 20% → nearly 98%" | slide 14 | text "nearly 98%"; Fig. 3b ~18% at step 40 | confirmed (guide E1) |
| Code purpose 79.1% → 51.4% | slide 16 | Fig. 5 pie charts (guide E2) | confirmed online |
| Aha transcript, NameError, 610 | slide 15 | Fig. 4; recomputed: 390 failures, dict matches | confirmed |
| Case study 629 vs 699 | slide 17 | Fig. 6; brute force: {5624, 5694}, max 5694 | numbers confirmed; "single slipped digit" is slide framing |
| "R1 reused GRPO unchanged" | slide 18 | R1 per-sequence ratio, clip $\varepsilon=10$ | corrected |
| "Nothing here was specified by hand" | slide 13 | metrics computed from checkpoint outputs; the six *summaries* were chosen by the authors | confirmed with nuance |
| Doubao-1.5-pro classifier | not on slides | paper footnote 2 (internal tool) | could not verify independently |

Every number above was recomputed (deltas, ratios, advantages, loss shares, KV counts, both case studies by brute force, standard errors, coin DP in JavaScript inside the widget).
