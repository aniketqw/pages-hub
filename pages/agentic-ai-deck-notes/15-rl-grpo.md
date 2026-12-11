# Reinforcement learning for LLMs: RLHF, RLVR and GRPO (a question-driven lesson)

Deck: `slides/rl-grpo_rl-grpo-slides.pdf` (34 slides).
Main sources: the **DeepSeekMath paper** — Z. Shao, P. Wang et al., *DeepSeekMath*, arXiv 2402.03300, Sec. 4.1 and Fig. 4 introduce GRPO (Eqs. 1-4 below) — and the **DeepSeek-R1 paper** (arXiv 2501.12948), which trained GRPO on verifiable rewards at scale (Sec. 2.2, 3.2.1). The worked example follows S. Raschka, *Build a Reasoning Model (From Scratch)* Chapter 6 (`web/18_ch06_main.ipynb`, verified cell by cell); the stabilising tricks (monitoring, clipped ratios, KL, format reward) are Chapter 6-7 material. Other methods on the slides come from their own primary papers: PPO — Schulman et al. 2017 (arXiv 1707.06347); InstructGPT/RLHF — Ouyang et al. 2022 (arXiv 2203.02155); DAPO — Yu et al. 2025 (arXiv 2503.14476); Dr. GRPO — Liu et al. 2025 (arXiv 2503.20783); GSPO — Zheng et al. 2025 (arXiv 2507.18071).
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Anything we derive ourselves is marked *our reading*.
The boxes with sliders and buttons are interactive (open the HTML version).
Full derivations and proofs: `guide/30-rl-rlhf-rlvr-grpo.md`. This deck reuses two widgets from earlier lessons (`grpo-adv`, `zero-signal`) and adds six of its own.

---

## 0. The flow of the deck

One question drives the whole deck: **the model already writes texts; how do we push up the probability of the texts we want, using only a score?** The deck answers it in five moves: place RL in the pipeline, choose the reward source, choose the optimiser, build the update from one worked example, then stabilise it.

<svg viewBox="0 0 860 210" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12">
<defs><marker id="ar15" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="8" y="36" width="152" height="110" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="174" y="36" width="152" height="110" rx="10"/></g>
<g stroke="#c92a2a" fill="#ffe9e3"><rect x="340" y="36" width="152" height="110" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="506" y="36" width="196" height="110" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="716" y="36" width="136" height="110" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar15)"><path d="M160,91 L172,91"/><path d="M326,91 L338,91"/><path d="M492,91 L504,91"/><path d="M702,91 L714,91"/></g>
<g text-anchor="middle" fill="#222">
<text x="84" y="56" font-weight="bold">1. Why RL</text><text x="84" y="74">training-time scaling</text><text x="84" y="90">sequence-level objective</text><text x="84" y="106">post-training stage</text><text x="84" y="122">slides 2-4</text>
<text x="250" y="56" font-weight="bold">2. Where the score</text><text x="250" y="74">comes from</text><text x="250" y="90">RLHF: learned reward model</text><text x="250" y="106">RLVR: a checker</text><text x="250" y="122">slides 5-6</text>
<text x="416" y="56" font-weight="bold">3. The optimiser</text><text x="416" y="74">policy gradient</text><text x="416" y="90">PPO: a value LLM</text><text x="416" y="106">GRPO: no value LLM</text><text x="416" y="122">slide 7</text>
<text x="604" y="56" font-weight="bold">4. One update</text><text x="604" y="74">from 4 rollouts:</text><text x="604" y="90">reward -&gt; advantage -&gt;</text><text x="604" y="106">logprob -&gt; loss</text><text x="604" y="122">slides 8-19</text>
<text x="784" y="56" font-weight="bold">5. Stabilise</text><text x="784" y="74">metrics, clip, KL,</text><text x="784" y="90">format reward,</text><text x="784" y="106">variants</text><text x="784" y="122">slides 20-33</text>
</g>
<text x="430" y="180" text-anchor="middle" fill="#666">Idea chain: a score over a whole response, a relative comparison inside a group, a plain log-derivative update, and the guards that stop it drifting or exploding.</text>
<text x="430" y="198" text-anchor="middle" fill="#666">End point: why every serious GRPO variant either tightens step 4 or argues about step 5.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (two scalings), 3 (where RL sits), 4 (objective shift), 5 (RLHF), 6 (RLVR), 7 (why GRPO), 12 (advantage), 14 (sum vs mean logprob), 16 (the loss), 17 (REINFORCE reading), 21-22 (monitoring), 24 (clipped ratio), 27 (KL term), 29 (KL collapses runs), 31 (format reward) | full sections with questions |
| EXAMPLE | 8 (chef analogy), 9 (data), 10-11 (worked rewards), 13 (verified advantages), 15 (log-softmax), 18-19 (loss and loop), 23 (entropy formula), 25 (verified clip), 28 (verified KL) | "try it" blocks and recomputed tables inside the KEY sections |
| COMPARE | 20 (divider), 26 (token vs sequence ratios), 30 (skip KL), 32 (format-pitfall fixes), 33 (variant list) | tables |
| REFERENCE | 1 (title), 34 (reading list) | listed at the end |

### Background box: words you need first

- **Reinforcement learning (RL)**: the model tries answers, gets a score (a **reward**), and changes its weights so high-scoring answers become more likely.
- **Policy**: the model, seen as a rule that picks the next token. Writing a full answer is a run of that rule, called a **rollout** (or **completion**).
- **Reward**: a number for a whole response. **Verifier**: the program that computes it. **Reward model**: a learned network that *predicts* what humans would prefer.
- **RLHF** (RL from human feedback): collect human preference pairs, distil them into a reward model, then run RL against that model. **RLVR** (RL with verifiable rewards): replace the reward model with a deterministic checker, e.g. "the boxed answer equals 83".
- **Advantage**: how much better a rollout is than a baseline guess; the multiplier that decides push up or push down.
- **Logit** and **softmax**: the model's raw token scores and the map that turns them into probabilities. **Log-probability**: the logarithm of the chosen token's probability; the sum of those over a response is $\log\pi(y\mid x)$.
- **Policy gradient**: the formula that turns rewards into weight changes (Sec. 3). **REINFORCE**: the oldest such algorithm.
- **PPO**: a policy-gradient method that clips its step size. **Critic / value model**: another network that predicts the expected score from a partial answer.
- **GRPO** (Group Relative Policy Optimization): like PPO, but the baseline is the mean reward of a *group* of rollouts for the same prompt.
- **KL divergence**: a non-negative number that is 0 exactly when two probability distributions agree; used to keep the policy near a **reference policy**.
- **Entropy** $H$: how spread out a distribution is; high means many tokens plausible, low means near-deterministic.
- **Sample standard deviation**: the square-root of the average squared distance from the mean, dividing by $G-1$ (the population form divides by $G$). `torch.std()` uses $G-1$.
- **EOS, temperature, top-p**: decoding controls from the previous lesson; sampling is the engine of exploration here (lesson 12).
- **Reward hacking**: gaming a scored objective in a way that wrecks the real goal.

---

## 1. Two ways to spend compute, and where RL sits (slides 2-4)

### Q1.1 What exactly is being compared on slide 2?
Two places to buy capability. **Inference-time scaling** spends compute *per answer*: sample many answers and pick (voting, pass@k), self-refine, chain steps. Lesson 12's temperature and nucleus sampling set the quality of one draw. **Training-time scaling** spends compute *during training*, so every future answer benefits. The notebook (Sec. 6.1) states both and says they "can (/should) also be combined". This deck is about the training half.

### Q1.2 Where in the pipeline does RL attach? (slide 3)
After a model already produces text: "RL for LLMs is applied as a post-training stage on top of a pre-trained model or following instruction fine-tuning" (notebook Sec. 6.1). The slide splits the purpose in two: **RLVR** trains on answer correctness for tasks like maths or code; **RLHF** trains on human preferences between response styles. Slide 3 also allows a third, simpler setup: apply reasoning-RL *directly to the base model* — weaker overall, but cleaner for observing what RL alone contributes. The notebook: "Training reasoning directly on the base model produces a weaker but still capable model". DeepSeek-R1 did exactly this for R1-Zero: "we apply the RL technique on the DeepSeek-V3 base to train DeepSeek-R1-Zero" (R1 paper, Sec. 2.3).

### Q1.3 What changes between pre-training / SFT and RL? (slide 4)
The unit of supervision. Pre-training and SFT score *one token at a time* against a written target. RL scores a *whole response*: "RL refines model behavior by optimizing sequence-level objectives such as answer correctness or preferences" (notebook Sec. 6.1). Everything else in this deck is bookkeeping that turns such a sequence-level score into per-token weight changes. Formally, a response $y$ of length $T$ has probability

$$\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{\lt t}),\qquad \log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{\lt t}),$$

so the model's probability of a full answer is a product of per-token probabilities. Reward arrives only at the end; the trick (next sections) is to distribute that single reward across the tokens that produced it.

---

## 2. The two reward sources (slides 5-6)

### Q2.1 What is RLHF, and what problem did it solve? (slide 5)
Slide 5 attributes RLHF to the InstructGPT work (2022), "the key step that turned GPT-3 into the original ChatGPT". What the InstructGPT paper itself did: align its language models with human preferences using "a three-stage pipeline". Stage 1, SFT on human demonstrations; stage 2, train a **reward model** on human comparisons; stage 3, run PPO against the reward model with a KL penalty toward the SFT model. The label of "turning GPT-3 into ChatGPT" is a common attribution we could not check in the paper itself (ChatGPT came later and its methods were never fully published) — treat it as context, not a citation.

Why a reward model at all? Because a human can *judge* two answers much faster than they can *write* the perfect one. Humans are shown $K$ responses per prompt and rank them; InstructGPT labelers ranked "anywhere between $K = 4$ and $K = 9$ responses". From each ranking, all $\binom{K}{2}$ pairs enter training. The reward model $r_\phi(x,y)$ is the SFT model with a scalar head, trained with the Bradley-Terry loss:

$$P(y_w\succ y_l\mid x)=\sigma\big(r_\phi(x,y_w)-r_\phi(x,y_l)\big),\qquad \mathcal L_{\mathrm{RM}}=-\,\log\sigma(r_w-r_l).$$

*Computed:* preferences $r_w=1.5$, $r_l=0.3$ give $P=0.7685$, loss $0.2633$, gradient $-0.2315$ on $r_w$; inverting the pair $(0.3,1.5)$ gives $P=0.2315$, loss $1.4633$, gradient $-0.7685$ — the model is punished more the more confidently it is wrong. Adding the same constant to both rewards changes nothing because only differences matter: the reward is identified up to a shift, which is why RL on top of a reward model always uses baselines or normalisation.

### Q2.2 What does RLVR change? (slide 6)
It deletes the reward model. RLHF's reward is "itself a large, expensive-to-train LLM" (slide 6; notebook Sec. 6.1.2). RLVR replaces it with "automatically verifiable, deterministic rewards" ($R\in\{0,1\}$ in the notebook). DeepSeek-R1 "popularized this approach" and its paper says plainly: "we abstain from applying neural reward models—whether outcome-based or process-based—to reasoning tasks", because neural rewards "are susceptible to reward hacking" (R1 paper Sec. 2.2). For maths the checker compares a boxed answer to the gold answer; for code, a compiler and test suite. Cost of the bargain: the reward is **binary and narrow** — it checks what a program can check, and says nothing partial (see Q4.5 and Q11).

---

## 3. Why GRPO and not PPO (slide 7)

### Q3.1 What is the one formula under everything?
Slide 7 says RL updates the policy with a **policy gradient**. The identity behind every variant (the log-derivative trick; slide 17 uses it explicitly):

$$\nabla_\theta\,\mathbb{E}_{y\sim\pi_\theta}\big[A(y)\big]=\mathbb{E}_{y\sim\pi_\theta}\big[A(y)\,\nabla_\theta\log\pi_\theta(y)\big].$$

Read it as "sample an answer, then move $\log\pi$ of that exact answer uphill in proportion to its advantage". It comes from $\nabla p=p\nabla\log p$: the gradient of an expectation you cannot differentiate (sampling is not differentiable) becomes an expectation you can Monte-Carlo-estimate with rollouts you had to generate anyway. DeepSeekMath builds its whole comparison on one template (Eq. 5): every method is a data source, a reward function, and a "gradient coefficient" multiplying $\nabla_\theta\log\pi_\theta$.

### Q3.2 Why is PPO's critic a problem for LLMs?
PPO (Schulman et al. 2017) needs a **value model** $V(s_t)$ — "typically another model of comparable size as the policy model", bringing "a substantial memory and computational burden" (DeepSeekMath Sec. 4.1.1). Why not just train one, as PPO does for board games? Because the LLM reward is terminal and sparse — the value model must "predict the expected cumulative reward from the current position onward", which the DeepSeek-R1 paper calls "inherently difficult, especially when only the final outcome reward is available" (R1 supplementary) — and *worse* for long reasoning chains, "as the output length increases, the model is more likely to engage in behaviors such as reflection and revision". A bad critic produces bad advantages. Slide 7 draws the cost as one fewer trained LLM.

<svg viewBox="0 0 860 250" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif" font-size="13">
<defs><marker id="ar15b" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="0" y="0" width="860" height="250" fill="#fff"/>
<text x="150" y="26" text-anchor="middle" font-weight="bold">PPO (RLHF recipe): 4 LLM-scale nets</text>
<rect x="30" y="44" width="120" height="46" rx="7" fill="#ffe3e3" stroke="#c92a2a"/><text x="90" y="72" text-anchor="middle">policy (train)</text>
<rect x="170" y="44" width="120" height="46" rx="7" fill="#ffe3e3" stroke="#c92a2a"/><text x="230" y="72" text-anchor="middle">value/critic (train)</text>
<rect x="30" y="106" width="120" height="46" rx="7" fill="#f1f3f5" stroke="#868e96"/><text x="90" y="134" text-anchor="middle">reference (frozen)</text>
<rect x="170" y="106" width="120" height="46" rx="7" fill="#f1f3f5" stroke="#868e96"/><text x="230" y="134" text-anchor="middle">reward model (frozen)</text>
<text x="150" y="180" text-anchor="middle" font-size="12">per-token KL folded into the token reward (DeepSeekMath Eq. 2)</text>
<text x="150" y="198" text-anchor="middle" font-size="12">advantage from GAE on the critic, per token</text>
<line x1="310" y1="16" x2="310" y2="234" stroke="#ccc"/>
<text x="575" y="26" text-anchor="middle" font-weight="bold">GRPO (DeepSeekMath Eq. 3): policy + rule</text>
<rect x="400" y="44" width="120" height="46" rx="7" fill="#ffe3e3" stroke="#c92a2a"/><text x="460" y="72" text-anchor="middle">policy (train)</text>
<rect x="540" y="44" width="120" height="46" rx="7" fill="#f1f3f5" stroke="#868e96"/><text x="600" y="72" text-anchor="middle">reference (frozen)</text>
<rect x="400" y="106" width="260" height="46" rx="7" fill="#e6f7ea" stroke="#2b8a3e"/><text x="530" y="134" text-anchor="middle">verifier or reward model (a program, not a net)</text>
<text x="530" y="180" text-anchor="middle" font-size="12">A_i,t = (r_i - mean(r)) / std(r): same advantage for every token of rollout i</text>
<text x="530" y="198" text-anchor="middle" font-size="12">KL moved into the loss with the k3 estimator (Eq. 4)</text>
<rect x="20" y="212" width="820" height="30" rx="7" fill="#fffbe6" stroke="#e8890c"/>
<text x="430" y="232" text-anchor="middle" font-size="12.5">The group mean is a Monte Carlo estimate of V(q) = E[R | q] paid for with rollouts you needed anyway (our reading).</text>
</svg>

### Q3.3 What does GRPO do instead, mathematically?
It swaps the learned baseline for the **group mean**. DeepSeekMath, Sec. 4.1.1: GRPO "foregoes the critic model, instead estimating the baseline from group scores". A baseline does not bias a policy gradient if it does not depend on the sampled action; the group mean is *almost* that — it contains the sample's own reward, which shifts the gradient by the factor $\frac{G-1}{G}$ but never its direction (computed below in Q4.4; the leave-one-out version is exactly unbiased). The R1 paper adds the honest comparison (Fig. 4): PPO can match GRPO once $\lambda_{\mathrm{GAE}}$ is retuned to 1.0, but at the default 0.95 it "performs considerably worse", so GRPO also saves the tuning.

---

## 4. One update, from four rollouts (slides 8-13)

### Q4.1 What does the model actually generate? (slides 8-9)
Slide 8's chef analogy: a chef (policy) cooks several variations of a dish (rollouts) from one recipe (prompt), tastes each (rewards), and adjusts toward what beat **the average of the batch** (advantages) — not toward some external ideal. This is the whole idea of GRPO in one picture (notebook Sec. 6.2.1).

Slide 9's data design: a 12,000-problem MATH training subset that "explicitly excludes the MATH-500 examples" used for evaluation (`math_full_minus_math500.json`; notebook Sec. 6.4, `load_math_train` prints `Dataset size: 12000`), and only `problem` and `answer` are read. Dropping `solution` is deliberate: "here we want to let the model explore solutions freely (instead of learning a specific solution and style)" — training on `solution` would be SFT again.

### Q4.2 What can the same model already do? (context for why RL can work)
The notebook samples the base model on the toy prompt "Half the value of $3x-9$ is $x+37$. What is the value of $x$?" (answer 83). With seed 0 the answer is terse and wrong: `\boxed{58}`; with seed 5 the model writes a full worked solution ending in `\boxed{83}`. **Both are in the model's sampling distribution already** — RL's job is not to create new abilities but to shift probability mass toward the behaviour that earns the reward.

### Q4.3 How does a verifier score rollouts, and why does a correct unboxed answer get 0? (slides 10-11)
The four hand-written rollouts for the toy prompt, scored by `reward_rlvr`:

```python
def reward_rlvr(answer_text, ground_truth):
    extracted = extract_final_candidate(answer_text, fallback=None)  # require \boxed{}
    if not extracted:
        return 0.0
    return float(grade_answer(extracted, ground_truth))
```

| rollout text | boxed? | correct? | reward |
|---|---|---|---|
| `\boxed{83}` | yes | yes | 1.0 |
| `…The correct answer is \boxed{83}` | yes | yes | 1.0 |
| `…The final answer is 83` | **no** | yes | **0.0** |
| `…We get \boxed{38}` | yes | no | 0.0 |

The third row is the teaching point: `fallback=None` means "no `\boxed{}`, no credit, even if the number is right". The reward function carries an **implicit format reward**. Slide 11's side note is verified twice: the R1 authors scored intermediate steps with process reward models and concluded it was better to train on final-answer correctness alone (notebook Sec. 6.6); the R1 paper (Sec. 2.2) says it avoided neural outcome *and* process reward models for reasoning tasks due to reward hacking. Nuance for exams: DeepSeekMath separately *did* use a process reward model and reported it as better than outcome supervision (GRPO+PS vs GRPO+OS, paper Sec. 4.1.3 and 5.2.1) — the two papers disagree, at different scales with different reward models.

### Q4.4 How do rewards become advantages? (slide 12)
The "GR" of GRPO. One formula (notebook Sec. 6.7):

$$A_i=\frac{r_i-\mu_r}{\sigma_r+\epsilon},$$

where $\mu_r$ is the mean reward of the group (the rollouts for this prompt), $\sigma_r$ their standard deviation, and $\epsilon$ a small constant that keeps the division defined when $\sigma_r=0$ (notebook: $\epsilon=10^{-4}$). Two intuitions, both on the slide:

- **Grading on a curve.** A raw 1.0 alone does not say whether a rollout was impressive; subtracting the group mean asks "did this rollout beat its siblings on the very same problem?" Dividing by the group's spread puts every prompt's signal on a common scale.
- **A built-in stopping signal.** If all $G$ rollouts get the same reward, then $r_i-\mu_r=0$ for every $i$, every advantage is 0, "this means the model is not updated" (notebook Sec. 6.7). All-correct = prompt solved = good; all-wrong = the model learns nothing exactly where it needs to most.

> *Interactive widget `zero-signal` is in the HTML version.*

The group mean as baseline — is it legitimate? *Our derivation, verified numerically:* with $G$ samples, rewards $r_i$ and score functions $s_i=\nabla_\theta\log\pi_\theta(y_i)$,

$$r_i-\bar r=\frac{G-1}{G}\big(r_i-b_i^{\mathrm{LOO}}\big),\qquad b_i^{\mathrm{LOO}}=\frac{1}{G-1}\sum_{j\ne i}r_j,$$

so the mean baseline (which contains the sample itself) gives exactly $\frac{G-1}{G}$ times the **leave-one-out** advantage, which is unbiased because no sample competes against its own reward. Same direction, smaller scale — the learning rate absorbs it.

> *Interactive widget `rgrpo-bookkeep` is in the HTML version.*

### Q4.5 Recompute slide 13 exactly.
Rewards $(1,1,0,0)$: $\mu_r=0.5$; sample variance $=\big(2\cdot0.25+2\cdot0.25\big)/3=0.3\overline{3}$, so $\sigma_r=0.5774$ (the slide's `÷ (N-1)` note means the sample std, matching `torch.std`); advantages

$$A=\Big(\tfrac{1-0.5}{0.5774+10^{-4}},\dots\Big)=\pm 0.8659\quad \text{(confirmed by direct computation)}.$$

More shapes (all computed with the notebook's sample std and $\epsilon=10^{-4}$):

| group $G$ | rewards | advantages | lesson |
|---|---|---|---|
| 4 | $(1,1,0,0)$ | $\pm0.8659$ | the slide's batch |
| 4 | $(1,1,0,0)$, population std | $\pm0.9998$ | the divisor only rescales |
| 4 | $(1,0,0,0)$ | $(1.4997,-0.4999\times3)$ | a rare win gets a big push |
| 4 | $(1,1,1,0)$ | $(0.4999\times3,-1.4997)$ | the rare failure gets the big push |
| 6 | $(1,0,0,0,0,0)$ | $(2.0407,-0.4081\times5)$ | rarer still |
| 8 | $(1,0,\dots,0)$ | $(2.4742,-0.3535\times7)$ | the model learns most from the surprising outcome |
| any | all 0 or all 1 | all 0 | the stopping signal |

Note the pattern: advantages sum to exactly 0 in every row. Slide 13's warning about Dr. GRPO is real: Liu et al. (Dr. GRPO, 2025) argue dividing by $\sigma_r$ "over-weights low-variance groups" (their name for the effect: a question-level difficulty bias) and remove the division (see Q12.2).

> *Interactive widget `grpo-adv` is in the HTML version.*

> *Interactive widget `rgrpo-batch` is in the HTML version.*

---

## 5. Scoring rollouts with log-probabilities (slides 14-15)

### Q5.1 Where does a per-token log-probability come from? (slides 14-15)
Slide 15 is the plumbing: at each generation step the model outputs one logit per vocabulary token, and `torch.log_softmax(logits)` gives log-probabilities directly ("equivalent to, but more numerically stable than, `torch.log(torch.softmax(logits))`" — computing inside the exponent avoids a separate maximum/normalise round trip in the log domain). The sequence value is then "just the sum of these values, one per generated token". Two implementation details from the notebook, since slide 15 is short:

```python
logprobs = torch.log_softmax(logits, dim=-1)
selected = logprobs[:-1].gather(1, token_ids[1:].unsqueeze(-1)).squeeze(-1)
return torch.sum(selected[prompt_len - 1:])
```

Position $t$'s logits predict token $t+1$, hence `[:-1]` against `[1:]`; slicing from `prompt_len - 1` keeps only response tokens. And the draft function was run twice on one answer: the averaged quantity from Chapter 5 printed $-0.0613$; multiplying by the number of answer tokens gave $-16.2390$, while the direct sum gave $-16.2998$ — "the minor differences can be attributed to floating point rounding behavior" (notebook Sec. 6.8).

### Q5.2 Why does GRPO *sum* where scoring *averages*? (slide 14)
The averaged form on slide 14,

$$\frac{1}{T}\sum_{t=1}^{T}\log p_W\big(y_t\mid y_{\lt t},x\big),$$

is the standard way to **score** answers of different lengths (notebook Sec. 6.8: averaging "provides length-normalization"). GRPO cannot use it: each rollout carries **one** reward and **one** advantage for the entire sequence, and the notebook's justification is "averaging log-probabilities would implicitly rescale the learning signal by sequence length and distort policy updates, especially for longer rollouts". In gradient terms (*our derivation*): the loss below multiplies $\sum_t\nabla\log\pi(y_t)$ by $A_i$, so every token of rollout $i$ receives the same push $-A_i/N$; averaging per response would divide each rollout's total push by its own length, quietly reweighting long answers relative to short ones.

One honest subtlety worth knowing for exams. The notebook also remarks that summed log-probabilities "favor concise and correct outputs" — that statement is about the **value** of $\log\pi(y)$ (a longer sum is more negative, as a score). What the averaged vs summed choice changes in **training** is the per-token weighting above. Do not conflate the two readings.

---

## 6. The GRPO policy gradient loss (slides 16-18)

### Q6.1 What exactly are we minimising? (slide 16)
Slide 16's formula, verbatim from the notebook (Sec. 6.9):

$$\mathcal L_{\mathrm{PG}}=-\frac{1}{N}\sum_{i=1}^{N}A_i\sum_{t=1}^{T_i}\log p_W\Big(y_t^{(i)}\mid y_{\lt t}^{(i)},x^{(i)}\Big).$$

The inner sum is slide 14's sequence log-probability; the outer average runs over the batch's $N$ rollouts. Two implementation notes, both on the slide and verified in code: the advantages are **detached** (`advantages.detach()` — fixed learning signals, so gradients flow only "through the logprobs"), and the loss carries a **negative sign** because PyTorch optimisers minimise while "here we want to maximize the logprob-weighted advantages".

### Q6.2 Why is the update "advantage × log-probability"? Where does that product come from? (slide 17)
Not arbitrary — it is slide 3's identity, the "score function" or REINFORCE trick (Williams 1992):

$$\nabla_W\,\mathbb{E}_{y\sim p_W}\big[A(y)\big]=\mathbb{E}_{y\sim p_W}\big[A(y)\,\nabla_W\log p_W(y)\big],$$

whose right-hand side GRPO estimates with the $N$ rollouts. Because the reward is terminal, every token of a rollout shares its advantage exactly (guide chapter 30). The slide's "dial" reading: $\log p_W(y_i)$ is a dial gradient descent can turn per rollout; $A_i>0$ turns it up ("that exact response becomes more likely next time"), $A_i \lt 0$ turns it down, and $|A_i|$ sets how hard. Concretely for this batch: `\boxed{83}` (current sequence logprob $-7.9243$) is pushed toward less-negative logprob; the wrong `\boxed{38}` (currently $-23.3677$) toward more-negative. "This is literally the 'reinforcement' in reinforcement learning — strengthen what worked, weaken what didn't" — with no target sequence to imitate.

### Q6.3 Recompute the full loss (slide 18).
With $A=\pm0.8659$ and sequence logprobs $(-7.9243,-20.1546,-16.6130,-23.3677)$:

$$\mathcal L_{\mathrm{PG}}=-\frac{1}{4}\Big[0.8659(-7.9243)+0.8659(-20.1546)-0.8659(-16.6130)-0.8659(-23.3677)\Big]=-\frac{10.3055}{4}=-2.5764,$$

matching the notebook's printed `tensor(-2.5764)` and the slide's "confirmed by direct computation". Stage 6 then backpropagates this loss — an ordinary PyTorch step.

**Reading the loss value correctly** (*our derivation*, needed for the log in Q7.2): because advantages sum to 0, adding any constant $c$ to every logprob leaves $\sum_i A_i(\ell_i+c)=\sum_i A_i\ell_i+c\,\sum_iA_i$ unchanged. A *positive* loss value does not mean the run is getting worse; it means the good samples currently have worse logprobs than the bad ones. Watch reward, length and (from slide 21-22) advantage std and entropy — not the loss.

### Q6.4 Is the notebook's loss "real GRPO"?
It is GRPO with three simplifications (*our reading*, verified line by line against DeepSeekMath): $\beta=0$ (no KL; Chapter 7 of the book adds it — slide 27); **one gradient step per batch**, so old policy = policy at update time, the PPO ratio is exactly 1, and the clipping of slide 24 is inactive (DeepSeekMath's own appendix notes the min/clip can be removed in the single-update case); and **sequence-summed** logprobs with a plain mean over rollouts instead of DeepSeekMath Eq. 3's per-response $\frac{1}{|o_i|}$ average, which changes the length weighting (Q9.4). What survives — the group-relative advantage — is the defining part.

---

## 7. The training loop, and what a run actually looked like (slide 19)

### Q7.1 Which parts of slide 19 are GRPO-specific?
Only the loss computation; "everything except for stage 4... is part of the standard training loop" (notebook Sec. 6.11): `optimizer.zero_grad()`, `loss.backward()`, `optimizer.step()`, plus two safety devices — `clip_grad_norm_(..., 1.0)` bounds the *size of the parameter update* (a different mechanism from slide 24's policy-ratio clipping, which bounds *how far the policy distribution moves*), and AdamW with lr $10^{-5}$. The demo run: one prompt per step (no batching, on purpose, for readability), `num_rollouts=4`, `max_new_tokens=512`, temperature 0.8, top-p 0.9.

### Q7.2 What did the first steps of the log look like, and why is step 4's loss positive?

| step | loss | reward_avg | avg length |
|---|---|---|---|
| 1 | $-0.0000$ | 0.000 | 88.0 |
| 2 | $-0.0000$ | 0.000 | 7.5 |
| 3 | $-0.0000$ | 0.000 | 6.5 |
| 4 | 0.0909 | 0.250 | 6.5 |
| 5 | 1.1001 | 0.500 | 300.5 |

Steps 1-3: every rollout wrong, zero advantage, zero update (the wasting problem of slide 12). Step 4: one correct of four; the positive loss just means the correct rollout's summed logprob sat below the wrong ones' mean (Q6.3). Step 5: two correct and the average length jumps to 300.5 — consistent with longer worked solutions being the ones that earn reward, though the log alone does not prove it. A later, longer run (8 rollouts, 50 steps) evaluated on MATH-500 (notebook Sec. 6.12; **not on any slide**): base model 15.2% and 78.9 average tokens becomes 47.4% and 586.1 — nearly matching the book's supervised reasoning variant (48.2%, 1369.8 tokens) with under half the tokens. Fifty GRPO steps on a 0.6B model, no solutions shown, no reward model. The notebook's own caveats: training longer "may not improve the model and could even make it worse, as GRPO can be relatively unstable" — which is exactly the rest of the deck.

---

## 8. Monitoring: is the run healthy? (slides 21-23)

### Q8.1 What does the advantage standard deviation tell you? (slide 21)
The group mean advantage is *always* exactly 0 by construction (Q4.5), so tracking it is only a sanity check that the normalisation code is right. The **advantage std is the signal** (slide 21's table, from the book's Chapter 7): "std ≈ 1" is a well-scaled signal; "std « 1" is a vanishing signal, which "often happens once rewards collapse to all-same values"; "std » 1" is spiky, destabilising updates. The slide's best-practice footnote matters: read it *alongside* the average reward — a reward average near 1.0 with a vanishing signal is **good news** (the prompts are being solved; stopping signal), the same near 0 is bad news (the model never solves anything).

The simulator below compresses that story into one picture (*our simulation*, 5-answer bandit, deterministic per seed): the group ties that waste early steps, the stopping signal that takes over late, and the fact that std-normalised GRPO usually learns faster early than the mean-only variant at the same learning rate.

> *Interactive widget `rgrpo-gsim` is in the HTML version.*


### Q8.2 What does entropy measure, and what zones are healthy? (slide 22)
Entropy answers "how uncertain is the model when producing the next token?" Slide 22's rule of thumb with the 7-token vocabulary example: $H\approx 0$-$0.5$ — one token dominates, near-deterministic; $H\approx 1$-$2$ — mass shared among a few tokens, "typical during stable training"; $H\gg 2$ (approaching $\log 7$) — "highly uncertain, close to random". The maximum over 7 tokens is exactly $\log 7=1.9459$ nats (recomputed: a uniform distribution over $n$ tokens has entropy $\log n$). Why an examiner cares: very **low** entropy can signal collapse (the model repeating near-identical outputs); very **high** entropy means the model is close to random, and gradients on near-random samples are noise.

> *Interactive widget `rgrpo-entropy` is in the HTML version.*

### Q8.3 How is it computed? (slide 23)
$$H=-\sum_v p_v\log p_v,$$
probabilities and log-probabilities multiplied elementwise, summed, sign-flipped. In the GRPO pipeline the per-token values are averaged "over every answer token in a rollout to get one entropy value per rollout, tracked over training just like the reward average".

---

## 9. Stabiliser 1: the clipped policy ratio (slides 24-26)

### Q9.1 What problem is the ratio solving? (slide 24)
So far, one gradient step per batch (Q6.4). Real GRPO takes **several** updates against rollouts sampled by an older policy $\pi_{\theta_{\mathrm{old}}}$, so it needs to correct for that mismatch. PPO's mechanism, borrowed "directly from PPO (Schulman et al., 2017)" as the slide says: the **importance ratio** and its clip

$$\rho_{t}=\frac{\pi_\theta(o_t\mid q,o_{\lt t})}{\pi_{\theta_{\mathrm{old}}}(o_t\mid q,o_{\lt t})},\qquad \text{term}_t=\min\big[\rho_t A_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\,A_t\big].$$

Slide 24's intuition is the right one: "A group has only a handful of rollouts — often just 4-8. By pure chance, one of them can end up looking dramatically more likely under the updated policy... Clipping acts like a seatbelt": the good rollout keeps pulling, but no single lucky sample may pull too hard in one step.

### Q9.2 Recompute slide 25, and why is DeepSeek-R1's $\epsilon=10$ called "very weak"?
Slide 25: a log-prob increase of 3 nats gives $\rho=e^{3}=20.0855$, which with $\epsilon=10$ clamps to $1+\epsilon=11.0$ ("a case where the updated model became dramatically more confident in that rollout than the reference version was"). $\epsilon=10$ is DeepSeek-R1's own setting: "we set ... the GRPO clip ratio $\varepsilon$ to 10" (R1 paper Sec. 3.2.1; the acknowledgments credit a "large PPO clipping strategy"). With PPO's default $\epsilon=0.2$ the same jump would already be clamped at 1.2 — about 50x tighter on the $\rho$ axis — and the slide's "other RL pipelines commonly use a much tighter $\epsilon = 0.1$" matches the book's Chapter 7 note ("a much smaller value like 0.1").

> *Interactive widget `rgrpo-clip` is in the HTML version.*

### Q9.3 When exactly does a clipped update lose its gradient?
Four cases (all $\epsilon=0.2$, computed; this is the min() logic of slide 24):

| $A$ | $\log\rho$ | $\rho$ | term $=\min(\rho A,\mathrm{clip}(\rho)A)$ | gradient |
|---|---|---|---|---|
| $+1.5$ | $+0.1$ | 1.1052 | $+1.6578$ unclipped | flows |
| $+1.5$ | $+0.4$ | 1.4918 | $+1.8000$ (clamped branch) | **zero** — pushed up far enough |
| $-0.5$ | $-0.4$ | 0.6703 | $-0.4000$ (clamped branch) | **zero** — pushed down far enough |
| $-0.5$ | $+0.4$ | 1.4918 | $-0.7459$ unclipped | flows — a bad sample that became *more* likely is still pushed down |

The asymmetry is the design: clipping only removes the incentive to move *further in the direction already taken*; $f(\rho)=\min(\rho A,\mathrm{clip}(\rho)A)\le\rho A$ always, so PPO's objective is a *pessimistic* lower bound on the plain importance-sampled score (guide chapter 30, proof P5).

### Q9.4 Token-level or sequence-level ratios? (slide 26)
GRPO variants disagree, and slide 26's table is verified against the four papers:

| paper | level | form |
|---|---|---|
| DeepSeekMath GRPO (2024) | token | $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})/\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,\lt t})$ (its Eq. 3) |
| DeepSeek-R1 GRPO (2025) | sequence | $\rho_i=\pi_\theta(o_i\mid q)/\pi_{\theta_{\mathrm{old}}}(o_i\mid q)$ (its Eq. 1) |
| DAPO (2025) | token | as DeepSeekMath |
| GSPO (2025) | sequence, length-normalised | $s_i(\theta)=\big(\pi_\theta(y_i\mid x)/\pi_{\mathrm{old}}(y_i\mid x)\big)^{1/|y_i|}$ |

Why the difference matters (*our reading*): a sequence ratio is a product of token ratios, so it swings **exponentially with length** — the slide table's formulas are the same product, just grouped differently. GSPO's $1/|y_i|$ power is a geometric mean that restores the per-token scale (a 10-token answer whose tokens each rise 5% has $\rho=1.05$ per token but $\rho=1.65$ as a sequence — recomputed). DeepSeekMath also divides each response's advantage by $|o_i|$ when averaging (its Eq. 3), which Dr. GRPO argues creates a length bias: a long *wrong* answer is penalised less per token, so length drifts up (Q12.2).

---

## 10. Stabiliser 2: the KL term, and why it can backfire (slides 27-30)

### Q10.1 What is the KL term for? (slide 27)
The Kullback-Leibler divergence measures "how far the current policy has drifted from a fixed reference policy" (the model at the start of training). Slide 27's metaphor is precise: "**an anchor, not a leash**". Without it, a policy can drift into "degenerate strategies that score well on a narrow verifier while wrecking its general fluency" — **reward hacking**. Note the distinction the slide insists on: clipping bounds the size of *one update*; the KL term penalises *long-term drift across many steps*; "the two address complementary risks".

DeepSeek-R1 does not keep the reference fixed forever: "Every 400 steps, we replace the reference model with the latest policy model" (R1 paper Sec. 3.2.1) — "the scope that the training policy can explore" has to stay matched to where the policy now is. PPO-RLHF does this differently (KL inside the per-token reward, DeepSeekMath Eq. 2), but GRPO moves it into the loss to "avoid complicating the calculation of $\hat A_{i,t}$" (DeepSeekMath Sec. 4.1.1).

### Q10.2 How is the KL term computed, and what is slide 28's number?
Slide 28: `kl_loss = kl_coeff × mean(logprob_new − logprob_ref)`, "computed on the exact same generated tokens under both models", giving $-0.0075$ and a total loss $-2.5764+(-0.0075)=-2.5839$. The **arithmetic** is right; the KL value $-0.0075$ we could not verify against the book's Chapter 7 notebooks or exercise solutions — mark it *slide-only (unverified)*. Two properties worth knowing:

- The naive estimator can be **negative**, which no true KL can be (*computed*: $\pi_\theta=0.30$ vs $\pi_{\mathrm{ref}}=0.45$ on one token gives $\log(0.30/0.45)=-0.4055$).
- DeepSeekMath therefore quotes the **k3 estimator** (its Eq. 4, credit Schulman 2020) with $u=\pi_{\mathrm{ref}}/\pi_\theta$:
$$\mathbb D_{\mathrm{KL}}=u-\log u-1\ \ge 0,$$
  which is unbiased and provably non-negative — the same pair: $\log(0.30/0.45)=-0.4055$ vs $k3=+0.0945$; and $\log(0.45/0.30)=+0.4055$ vs $k3=+0.0721$ (recomputed). DeepSeek-R1 applies k3 at the *whole-response* level, $u=\pi_{\mathrm{ref}}(o_i\mid q)/\pi_\theta(o_i\mid q)$ (its Eq. 2).

> *Interactive widget `rgrpo-kl` is in the HTML version.*

### Q10.3 How did the KL term collapse a real run? (slide 29)
The book's Chapter 7 experiment: adding a naive KL term made the run "fall apart shortly after 50 steps" into "non-sensical text and random tokens". Slide 29's two compounding causes:

1. **It scales with sequence length.** The KL is computed on *summed* log-probabilities, so "longer responses automatically produce a larger-magnitude KL term — incentivizing ever-longer outputs". (Same family as DeepSeekMath's note on PPO: its per-token KL "may implicitly penalize the length of the response", R1 paper Sec. 4.)
2. **It can become the only gradient.** Once rewards collapse to all-zero, advantages are all zero, $\mathcal L_{\mathrm{PG}}$ vanishes (the stopping signal of Q4.4) — "leaving the KL term as the sole remaining signal, which then pushes the model toward near-uniform, effectively random output".

Both are reachable in the widget above: watch the totals grow with $T$, then press "collapse" to leave the KL alone with the batch.

### Q10.4 What is the common fix? (slide 30)
Patches exist — "length-normalizing the KL and policy-ratio terms, lowering `kl_coeff`, reweighting the KL term via importance sampling, or adding a small format reward" — but the slide's headline is that several independent lines of work **drop the KL for maths RL**: Dr. GRPO (which sets $\beta=0$ in its paper), Olmo 3, and DeepSeek V3.2 ("KL tuning with domain-specific KL strengths; zero for math", per the book's repository listing of the V3.2 techniques). Dropping KL also "removes the need to keep an extra copy of the reference model in memory". Caveat on sourcing: Olmo 3 and DeepSeek V3.2 we could verify only through the book's own repository listing, not their papers directly.

---

## 11. Stabiliser 3: the format reward and its pitfall (slides 31-32)

### Q11.1 What is the explicit format reward? (slide 31)
The implicit version already exists in the verifier (Q4.3: no `\boxed{}`, no credit). The explicit version scores a *structure*: DeepSeek-R1's rule-based reward has two parts summed with the same weight — accuracy rewards and "format rewards", the latter requiring the reasoning in `icken` tags (R1 paper Sec. 2.2, its Eq. 4); Qwen3's reasoning template uses the same tags (as the slide and the book say; we verified the R1 template directly). The slide calls it **reward shaping**: partial credit for showing work in the right place, "while the correctness reward keeps doing the heavy lifting". Its real job in GRPO is subtler and worth an exam answer: with a binary verifier, near-solved prompts often produce all-same rewards and die (Q4.4); a format bonus creates reward *spread* where there was none, exactly the failure mode that DAPO later targets by filtering such groups (Q12.1).

### Q11.2 How did it backfire? (slide 32)
The book's experiment: reward improved initially, "performance degraded after about 100 steps — correlated with the model producing shorter responses": the model was earning reward "just from following the `icken` format, and stopped focusing enough on actually being correct". Slide 32's fixes: lower the weight (1.0 → 0.1), or make it conditional, `format_reward *= rlvr_reward`, so form only pays when the answer is right. Lesson carried into the slide's own wording: partial credit can trade off against the main objective, so it must be small or gated.

---

## 12. The GRPO family tree, and one comparison table (slide 33; slide 7 revisited)

### Q12.1 Who changed what, and in which paper?
Slide 33's list, with (verified) sources — the book's own advanced-scripts listing ties each trick to its paper:

| variant / paper | change | why |
|---|---|---|
| DAPO (Yu et al. 2025) | Clip-Higher; **dynamic sampling** ("over-sample and filter out prompts with the accuracy equal to 1 and 0"); token-level loss; no KL | zero-signal groups waste most batches (Q4.4); the $1/|o|$ divisor drifts length |
| Dr. GRPO (Liu et al. 2025) | no std division of advantages, no $1/|o|$ divisor, $\beta=0$ | both normalisations bias the objective; "question-level difficulty bias" |
| GSPO (Zheng et al. 2025) | sequence-level importance ratio with the $1/|y_i|$ power | token-level ratios explode in variance for long responses |
| CISPO (MiniMax) | clip the *importance weights*, not the token updates | keeps signal that PPO-style clipping discards (book repo listing; primary not opened) |
| Yao et al. | truncated importance sampling for off-policy correction | reuse older rollouts safely (book repo listing; primary not opened) |
| DeepSeek V3.2 | domain-specific KL strengths (zero for math); off-policy sequence masking | KL helps preference-style data, hurts verifiable maths (book repo listing) |
| DeepSeek-R1 | $\varepsilon=10$; reference refreshed every 400 steps; rule rewards only | large-scale GRPO practice (R1 paper Sec. 3.2.1) |

### Q12.2 One comparison table to carry into the exam
PPO and GRPO are *optimisers*; RLHF and RLVR are *reward sources*. Any optimiser pairs with any source, but the bookends are:

| | RLHF (InstructGPT) | RLVR (R1-style) | PPO | GRPO |
|---|---|---|---|---|
| what it is | pipeline: SFT, reward model, RL | reward design: checkable rule | policy-gradient optimiser (actor-critic) | critic-free policy-gradient optimiser |
| reward signal | learned $r_\phi$ from preference pairs | deterministic verifier | any | any; typically verifier |
| extra networks | reward model + reference + (PPO) critic | none for the reward | value net (+ reference, + RM if RLHF) | reference only (none if $\beta=0$) |
| baseline | from the optimiser | from the optimiser | learned $V(s)$ via GAE, per token | group mean (and std), per response |
| credit assignment | depends | depends | per token | same $A_i$ for every token |
| failure mode | reward hacking the learned $r_\phi$ | checker loopholes; sparse zero-signal | critic error; cost | zero-signal groups; std/length bias; instability |

Hyperparameters worth memorising (all verified in the sources):

| | notebook demo | DeepSeekMath RL (Sec. 4.2) | DeepSeek-R1 (Sec. 3.2.1) |
|---|---|---|---|
| model | Qwen3-0.6B base | DeepSeekMath-7B-Instruct | DeepSeek-V3-Base |
| rollouts $G$ | 2 default; 8 for the results run | 64 | 16 |
| lr | $10^{-5}$ | $10^{-6}$ | $3\times10^{-6}$ |
| KL coefficient $\beta$ | none ($\beta=0$) | 0.04 | 0.001 |
| clip $\epsilon$ | (no ratio; single update) | (single update per exploration stage) | 10 |
| ref. model | none | kept | replaced every 400 steps |
| max response | 512 tokens | 1024 | 32,768 (65,536 after step 8.2k) |

And DeepSeekMath's headline result (Table 5, published): GRPO took GSM8K 82.9% → 88.2% and MATH 46.8% → 51.7% over its Instruct model — the first open 50%+ on MATH without tools.

---

## Reading list (slide 34)

- Raschka, *Build a Reasoning Model (From Scratch)*, Ch. 6 (RL/RLHF/RLVR intro + the worked GRPO example) and Ch. 7 (monitoring, clipped ratios, KL, format rewards) — the deck's backbone.
- Shao et al., *DeepSeekMath* (arXiv 2402.03300) — introduces GRPO; Sec. 4.1 and Fig. 4 are the primary text for Eq. 3/4 above.
- DeepSeek-AI, *DeepSeek-R1* (arXiv 2501.12948) — GRPO on verifiable rewards at scale.
- Schulman et al., *Proximal Policy Optimization Algorithms* (arXiv 1707.06347) — the clipped-ratio objective.
- Yu et al., *DAPO* (arXiv 2503.14476) and Liu et al., *Dr. GRPO* (arXiv 2503.20783) — stability-focused variants.
- Zheng et al., *GSPO* (arXiv 2507.18071) and the MiniMax CISPO report — sequence-level importance sampling.
- Raschka, *The State of Reinforcement Learning for LLM Reasoning* — a detailed PPO vs GRPO comparison.
- Full derivations, proofs and the simulation in Q4.4: `guide/30-rl-rlhf-rlvr-grpo.md`.

---

## Revision bullets

- RL buys capability during **training**; inference-time scaling buys it per answer. RL is **post-training**; RLVR (verifiable rewards) and RLHF (preference rewards) are its two reward sources; R1-Zero applied reasoning-RL straight onto the base model.
- LLM RL is one identity: $\nabla\,\mathbb E[A(y)]=\mathbb E[A(y)\nabla\log\pi(y)]$ — sample, then push the exact sampled response up/down by its advantage. Terminal binary reward ⇒ every token of a rollout shares $A_i$.
- PPO's value net is "comparable size [to] the policy model" and hard to train on sparse terminal rewards; GRPO replaces it with the group mean $\mu_r$; $r_i-\bar r=\frac{G-1}{G}(r_i-\mathrm{LOO}_i)$, so the naive baseline is unbiased up to a harmless scale factor.
- Notebook batch (verified): rewards $(1,1,0,0)$, $\mu=0.5$, sample std $0.5774$, $A=\pm0.8659$ (population: $\pm0.9998$); sequence logprobs $(-7.9243,-20.1546,-16.6130,-23.3677)$; $\mathcal L_{\mathrm{PG}}=-2.5764$; per-token weight $\pm0.2165$.
- Advantages sum to 0 ⇒ the loss value is not a progress metric; all-same rewards ⇒ zero gradient (all-correct: stopping signal; all-wrong: wasted prompt; $P_{\text{zero}}=p^G+(1-p)^G$).
- The verifier's `fallback=None` is an implicit format reward: `\boxed{}` or nothing. R1's explicit format reward (the `icken` tags) is weighted equally with accuracy but backfired by ~100 steps; fix: weight 0.1 or gate on correctness.
- Score vs train: scoring averages per-token logprobs (length-normalised); GRPO needs the **sum**, or the update is rescaled by length. Sequence logprobs also make long wrong answers expensive, "favor concise and correct outputs" (as values).
- Monitoring: mean advantage always 0; advantage std $\approx 1$ healthy, $\ll 1$ vanishing, $\gg 1$ spiky; entropy $H=-\sum p_v\log p_v$ with the 7-token max $\log 7=1.9459$; read both alongside reward.
- Clip: $\min(\rho A,\mathrm{clip}(\rho,1\pm\epsilon)A)$ with $\rho=e^{\Delta\log\pi}$; zero gradient past the boundary in the direction already pushed; R1 trained with $\epsilon=10$ ($e^{3}\to20.09$ clamps at $11.0$), PPO default 0.2. Token-level (DeepSeekMath, DAPO) vs sequence-level (R1) vs length-normalised (GSPO).
- KL: anchor, not leash; k3 estimator $u-\log u-1\ge0$ (DeepSeekMath Eq. 4); naive $\log\pi_\theta/\pi_{\mathrm{ref}}$ can be negative; summed-logprob KL grows with length and can become the only gradient when advantages die ⇒ the Chapter 7 collapse shortly after step 50 ⇒ now commonly dropped for maths (Dr. GRPO, Olmo 3, V3.2; R1: $\beta=0.001$, reference refreshed every 400 steps).
- Published anchors: DeepSeekMath RL GSM8K 82.9→88.2, MATH 46.8→51.7 (Table 5); R1-Zero AIME24 15.6→77.9 (Fig. 1a); the book's 50 GRPO steps on Qwen3-0.6B: MATH-500 15.2%→47.4%, 586 vs 1370 tokens (notebook, not on slides).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code / source says | Status |
|---|---|---|---|
| Slide 2, two scalings "combined in practice" | stated | notebook Sec. 6.1: "can (/should) also be combined" | confirmed |
| Slide 3, R1-Zero RL on base model | stated | R1 Sec. 2.3: "we apply the RL technique on the DeepSeek-V3 base" | confirmed |
| Slide 4, sequence-level objectives | stated | notebook Sec. 6.1; guide chapter 30 (MDP view) | confirmed |
| Slide 5, "2022 InstructGPT... the key step that turned GPT-3 into ChatGPT" | stated | InstructGPT paper describes the method (Sec. 3); the ChatGPT lineage is a common attribution not verifiable in that paper | confirmed method; attribution unverified |
| Slide 5/6, RLVR replaces the reward model | stated | R1 Sec. 2.2: "we abstain from applying neural reward models—whether outcome-based or process-based" | confirmed |
| Slide 7, GRPO memory advantage | "one fewer large model" | DeepSeekMath Sec. 4.1.1: critic is "another model of comparable size"; our SVG | confirmed |
| Slide 9, 12k MATH minus MATH-500; only problem/answer | stated | notebook Sec. 6.4 prints `Dataset size: 12000`; `math_full_minus_math500` repo | confirmed |
| Slide 11, rollout rewards 1.0/1.0/0.0/0.0 | table | notebook Sec. 6.6 output matches exactly (`fallback=None`) | confirmed |
| Slide 11, PRM tried and failed | stated | notebook Sec. 6.6 note; R1 Sec. 2.2 (reward hacking); contrast: DeepSeekMath Sec. 4.1.3 used PRM successfully | confirmed, with the DeepSeekMath nuance added |
| Slide 12, advantage formula with $\epsilon$ | $(r_i-\mu)/(\sigma+\epsilon)$ | notebook Sec. 6.8 code: `(rewards - rewards.mean()) / (rewards.std() + 1e-4)`; $\epsilon=10^{-4}$ | confirmed |
| Slide 13, $\pm0.8659$ from sample std 0.5774 | "confirmed by direct computation" | recomputed: 0.865875; population std gives 0.9998 (not mentioned beyond the Dr. GRPO note) | confirmed |
| Slide 13, Dr. GRPO objection to std division | stated | Dr. GRPO paper (E5 in the guide): "question-level difficulty bias"; removes std division and $1/\lvert o\rvert$ | confirmed |
| Slide 14-15, log_softmax stability; sum not mean | stated | notebook Sec. 6.8: `avg_logprob` $-0.0613$; $\times$ tokens $-16.2390$; direct sum $-16.2998$ (rounding) | confirmed |
| Slide 16, detach + negative sign | stated | notebook Sec. 6.9 comments match | confirmed |
| Slide 17, REINFORCE identity and the two pushes | stated | identity derivable (Williams 1992; guide P6-P8); logprob anchors $-7.9243$ / $-23.3677$ from notebook Sec. 6.8 | confirmed |
| Slide 18, loss $-2.5764$ | "confirmed by direct computation" | recomputed $-2.57637$; notebook prints `tensor(-2.5764)` | confirmed |
| Slide 19, only the loss is GRPO-specific | stated | notebook Sec. 6.11 code; grad-norm clip 1.0 | confirmed |
| Slide 21-22 monitoring zones (std ≈1; entropy 0-0.5 / 1-2 / ≫2) | stated | book Chapter 7 material; $\log 7=1.9459$ recomputed here | confirmed arithmetic; zone thresholds book-sourced |
| Slide 24, $\epsilon=10$ (R1) vs "about" 0.1 elsewhere | stated | R1 Sec. 3.2.1: "the GRPO clip ratio $\varepsilon$ to 10"; PPO default 0.2; book Ch. 7: "a much smaller value like 0.1" | confirmed |
| Slide 25, ratio 20.09 → 11.0 | example | recomputed $e^{3}=20.0855$; Chapter 7 notebook prints `Ratio 20.0855 -> Clipped 11.0000` | confirmed |
| Slide 26, ratio-level table | DeepSeekMath token; R1 sequence; DAPO token; GSPO $1/\lvert y\rvert$ | DeepSeekMath Eq. 3 and R1 Eq. 1 read directly; DAPO and GSPO forms verified in guide errata E4 | confirmed |
| Slide 28, KL term $-0.0075$, total $-2.5839$ | "verified" | arithmetic ok; the KL value appears in neither ch06 nor ch07 notebook outputs (ch07 default `kl_coeff=0.02`); $-2.5764$ part re-verified | *slide-only (unverified)* for $-0.0075$ |
| Slide 29, collapse shortly after step 50; two causes | stated | book ch. 7 notebook: "the training run falls apart shortly after 50 steps"; both causes quoted there | confirmed |
| Slide 30, drop-KL lines of work | Dr. GRPO, Olmo 3, DeepSeek V3.2 | Dr. GRPO paper ($\beta=0$) verified directly; Olmo 3 and V3.2 ("domain-specific KL strengths; zero for math") only via the book's repository listing | partly verified |
| Slide 31, icken tags + +1/-0 format reward | stated | R1 template Table 1 and Sec. 2.2 verified; Qwen3 tag usage as the book says | R1 confirmed; Qwen3 detail book-sourced |
| Slide 32, degrade after ~100 steps; fixes | stated | book ch. 7 notebook Sec. 7.6.2 matches (E8 in the guide) | confirmed |
| Slide 33, variant list | as listed | DAPO and Dr. GRPO papers verified; GSPO verified; CISPO and Yao et al. cited in the book's repo listing only (primary not opened) | mostly confirmed; two via-repo only |
| Slide 34, reading list | listing | matches the primary papers used throughout this lesson | confirmed |

Every number above was recomputed in Python (advantages for 9 group shapes, the batch loss and its shift-invariance, clip cases, k3 pairs, entropy values, zero-signal tables, bandit simulation with 300 steps, Bradley-Terry rows, GAE values) and is cross-checked in the node test `wtest/dwtest_rlgrpo.js`.
