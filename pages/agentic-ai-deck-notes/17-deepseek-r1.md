# DeepSeek-R1: reasoning that no one demonstrated (a question-driven lesson)

Deck: `slides/deepseek-r1_deepseek-r1-slides.pdf` (21 slides). Main sources: the **DeepSeek-R1 paper** (DeepSeek-AI, arXiv 2501.12948; our copy is **v2, 4 Jan 2026**, which follows the journal version *Nature* 645, 633-638, 2025), the **official repository and Hugging Face model card** (checked 11 Dec 2026), the **slides of the RL foundations deck** (`rl-grpo_rl-grpo-slides.pdf`), and the verified chapter `guide/32-deepseek-r1.md`. GRPO's original form is in DeepSeekMath (`guide/31-deepseekmath.md`). Where the paper is silent, the claim is marked *unverified* or *slide-only (unverified)*, and slide-vs-v1-vs-v2 wording differences are flagged.
Rule: the paper and code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*.

---

## 0. The flow of the deck

One question drives the whole deck: **can a base model learn to reason from nothing but a right/wrong marker?** The paper answers yes (R1-Zero), then fixes what pure RL breaks (R1), then hands the skill to small models (R1-Distill).

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar17" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar17)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The bet (slide 2)</text><text x="105" y="82">no SFT, no reward model:</text><text x="105" y="100">GRPO + a rule-based</text><text x="105" y="118">reward on a 671B base</text>
<text x="325" y="62" font-weight="bold">2. R1-Zero (3-8)</text><text x="325" y="82">accuracy + format only</text><text x="325" y="100">AIME 15.6 to 77.9;</text><text x="325" y="118">reflection emerges</text>
<text x="545" y="62" font-weight="bold">3. R1 pipeline (9-15)</text><text x="545" y="82">cold start, then RL,</text><text x="545" y="100">then 800k SFT, then</text><text x="545" y="118">final RL; readability</text>
<text x="760" y="62" font-weight="bold">4. Distill (16-19)</text><text x="760" y="82">SFT only into 1.5B-70B;</text><text x="760" y="100">beats RL on a 32B;</text><text x="760" y="118">what failed and why</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: one verifiable reward discovers reasoning; two SFT stages and one preference RL make it usable; small models inherit it.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (the bet), 3 (GRPO), 4 (the reward), 6 (R1-Zero results), 7 (aha moment), 8 (two problems), 9 (pipeline), 10-13 (four stages), 15 (reward hacking), 16 (distillation), 17 (distill vs RL), 18-19 (PRM, MCTS) | full sections with questions |
| EXAMPLE | 5 (verified toy group), 14 (stage-by-stage numbers) | "try it" recomputation inside Sections 2 and 6-9 |
| COMPARE | 20 (ties back to RL foundations) | one table, with corrections |
| REFERENCE | 1 (title), 21 (reading list) | listed at the end |

### Background box: words you need first

- **SFT** (supervised fine-tuning): train the model to copy input-output pairs written by someone else. Cross-entropy loss on the target tokens.
- **RL** (reinforcement learning): the model writes its own answers, a reward scores them, and the model changes so that high-reward answers become more likely.
- **Reward**: a number for one answer. **Rule-based reward**: a program computes it (no learned network).
- **RLVR**: RL with *verifiable* rewards, that is rewards a checker can compute exactly. The opposite is a **reward model (RM)**, a learned network that scores answers.
- **GRPO**: the RL algorithm here. For each prompt it samples a group of $G$ answers, and each answer's **advantage** is its reward minus the group mean, divided by the group standard deviation.
- **Rollout**: one answer the model writes. **Policy** $\pi_\theta$: the model being trained.
- **Clip**: a limit on how far one update may change the output probability. **KL divergence**: a penalty tying the model to a frozen **reference** copy.
- **Cold start**: a small SFT set used before RL to make the actor tidier, not smarter.
- **CoT**: chain of thought, the reasoning text before the final answer.
- **Self-consistency / majority voting (cons@k)**: sample $k$ answers and take the most frequent final answer. **pass@k**: 1 if any of the $k$ answers is right.
- **Rejection sampling**: sample many answers, keep the correct ones, SFT on them.
- **Distillation**: SFT a small **student** on the answers of a big **teacher**.
- **Reward hacking**: the model earns high reward without doing the intended job.
- **PRM** (process reward model): a learned scorer of each intermediate reasoning step. **MCTS** (Monte Carlo tree search): game-tree search over partial answers, guided by a learned **value model**.
- **MoE** (mixture of experts): a big sparse model; per token only some expert networks run. DeepSeek-V3: 671B total, 37B active.

---

## 1. The bet: can RL alone teach reasoning? (slide 2)

### Q1.1 What exactly does the paper claim?

The abstract: reasoning abilities "can be incentivized through pure reinforcement learning (RL)" - with no need for human-labelled reasoning trajectories. The training recipe (Sec. 2): start from **DeepSeek-V3-Base**, run GRPO, and use a reward "solely based on the correctness of final predictions" against ground-truth answers. No SFT phase, no learned reward model, no constraints on the reasoning process itself.

### Q1.2 Why try to skip SFT at all? SFT data is the normal ingredient.

The paper's hypothesis (Sec. 1): human-defined patterns "may limit model exploration", while unrestricted RL can "better incentivize the emergence of novel reasoning capabilities". Two supporting arguments:

- **The ceiling argument.** Prompting and SFT both work, but models trained to imitate human traces have performance "inherently capped by the human-provided exemplars" (Sec. 1).
- **The omission argument** (Supp. A.2): human reasoning traces "often omit critical reasoning components such as explicit reflection and verification steps", so SFT on them actively teaches an incomplete style.

Note what the bet does *not* claim: it does not claim the model reasons from pretraining alone. The pretraining corpus contains "a substantial amount of mathematical and code-related content", possibly including web pages with OpenAI-model-generated answers (Supp. A.1). That exposure "equips the model with the capability to generate plausible solution candidates" - which RL then ranks and amplifies; it does not conjure reasoning from nothing.

### Q1.3 What is lost by skipping SFT, and how does the deck handle it?

R1-Zero turns out unreadable and mixed-language (slide 8, Sec. 3). The answer to that is the multi-stage R1 of Section 5 onward, where a small cold-start SFT comes back. The paper keeps both claims side by side: SFT may "impede a model's ability to explore and develop effective reasoning strategies" (A.2), and SFT is still needed "for tasks where reliable reward signals are difficult to define" (Supp. G.1, Iterative pipeline).

---

## 2. GRPO, exactly as R1 runs it (slide 3, slide 5)

### Q2.1 What are the three equations, symbol by symbol?

For prompt $q$, GRPO samples a group of outputs $\{o_1,\dots,o_G\}$ from the old policy $\pi_{\theta_\text{old}}$ and maximises (paper Eq. 1):

$$
\mathcal J_\text{GRPO}(\theta)=\mathbb E_{q\sim P(Q),\,\{o_i\}_{i=1}^G\sim\pi_{\theta_\text{old}}(O\mid q)}
\frac1G\sum_{i=1}^G\Big(\min\big(\rho_i A_i,\ \operatorname{clip}(\rho_i,\,1-\varepsilon,\,1+\varepsilon)\,A_i\big)-\beta\,\mathbb D_\text{KL}(\pi_\theta\Vert\pi_\text{ref})\Big),\qquad
\rho_i=\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_\text{old}}(o_i\mid q)} .
$$

The **advantage** comes from the group of rewards (Eq. 3), and the KL term is the k3 estimator (Eq. 2):

$$
A_i=\frac{r_i-\operatorname{mean}(\{r_1,\dots,r_G\})}{\operatorname{std}(\{r_1,\dots,r_G\})},\qquad
\mathbb D_\text{KL}(\pi_\theta\Vert\pi_\text{ref})=\frac{\pi_\text{ref}(o_i\mid q)}{\pi_\theta(o_i\mid q)}-\log\frac{\pi_\text{ref}(o_i\mid q)}{\pi_\theta(o_i\mid q)}-1 .
$$

Symbol key:

| Symbol | Meaning in R1 |
|---|---|
| $q,\ o_i$ | one prompt; the $i$-th sampled response, up to 32,768 tokens (later 65,536) |
| $G$ | group size, **16 in every R1 run** |
| $r_i$ | scalar reward of $o_i$ (Sec. 3: accuracy + format) |
| $\rho_i$ | probability ratio of the whole sequence, new policy over old |
| $\varepsilon,\ \beta$ | clip range; KL strength ($\beta=0.001$) |
| $\pi_\text{ref}$ | frozen reference policy, reset to the current policy every 400 steps |

### Q2.2 The slide says "GRPO, unchanged from DeepSeekMath". Is it?

No. Two differences matter (compare guide chapter 31):

1. **The ratio is sequence-level.** DeepSeekMath's GRPO writes a **per-token** ratio $\rho_{i,t}$ inside $\frac{1}{|o_i|}\sum_t$, averaged over the tokens of each response. R1's Eq. 1 uses one ratio per whole response, $\pi_\theta(o_i\mid q)/\pi_{\theta_\text{old}}(o_i\mid q)$, with no token index and no $1/|o_i|$. The slide's own body text says this ("one ratio per full response"), so the headline misleads.
2. **The clip is huge: $\varepsilon=10$** (Sec. 3.2.1), against the usual PPO value $0.2$. Only R1's first RL stage states this; whether R1-Zero used it is not written down (unresolved, see the checks table).

Why does a per-sequence ratio change the clip trade-off? Because the sequence ratio is the **product of per-token ratios**:

$$
\log \rho_i=\sum_{t=1}^{L}\log\frac{\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})}{\pi_{\theta_\text{old}}(o_{i,t}\mid q,o_{i,\lt t})}\ \approx\ L\,\delta
\quad\Rightarrow\quad \rho_i\approx e^{L\delta} .
$$

Even a tiny mean per-token drift $\delta$ compounds over a multi-thousand-token chain of thought (our reading, recomputed below):

| length $L$ | mean per-token drift $\delta$ | $\rho=e^{L\delta}$ | clipped at $\varepsilon=0.2$? | clipped at $\varepsilon=10$? |
|---|---|---|---|---|
| 500 | 0.0001 | 1.051 | no | no |
| 6,000 | 0.0002 | 3.320 | yes | no |
| 2,000 | 0.0001 | 1.221 | yes | no |
| 8,000 | 0.0001 | 2.226 | yes | no |
| 8,000 | 0.0005 | 54.60 | yes | yes |
| 20,000 | 0.0005 | 22,026 | yes | yes |

With PPO's $\varepsilon=0.2$, most long responses would live in the clipped region. For a positive advantage the clipped term is a constant $(1+\varepsilon)A$: its gradient is **zero**, so the good response stops teaching. That is exactly the paper's warning: a lower value "can lead to the truncation of gradients for a significant number of tokens", degrading performance, while a higher value risks instability (Sec. 3.2.1). The contribution list credits Zhibin Gou with proposing "a large PPO clipping strategy" to "enhance GRPO performance".

> *Interactive widget `r1-clip` is in the HTML version.*

**The gradient when unclipped.** $\nabla_\theta(\rho_i A_i)=\rho_i A_i\,\nabla_\theta\log\pi_\theta(o_i\mid q)$, and every token of the good response gets pushed up by the same advantage. So GRPO here is **REINFORCE with the group mean as baseline**, plus an importance weight $\rho_i$ that is needed because each batch of 8,192 outputs is split into 16 mini-batches: after the first mini-batch, $\theta\neq\theta_\text{old}$ (our reading; the mini-batch detail is Sec. 2.1).

### Q2.3 What does the advantage formula do, and what does slide 5's example verify?

Three properties worth writing down (proofs in `guide/32`, "The math" section):

1. **Zero sum.** $\sum_i A_i=0$: inside one group, pushes up balance pushes down exactly.
2. **Affine invariance.** Replacing $r_i$ by $a\,r_i+b$ with $a\gt 0$ changes nothing. So in R1-Zero only the *relative* weight of format against accuracy matters.
3. **Degenerate groups.** If all $r_i$ are equal, the numerator is 0 for every $i$ (implementations add a tiny constant to the denominator, so $A_i=0$): the question contributes no policy gradient.

Slide 5's verified example, recomputed: rewards $(2,1,1,0)$ from (correct+tagged, correct, wrong+tagged, wrong+untagged). Mean $1.0$; **sample** std (dividing by $G-1$) $0.8165$; advantages $(+1.2247,\,0,\,0,\,-1.2247)$. With the population std ($0.7071$) the same data give $(+1.4142,\,0,\,0,\,-1.4142)$. The direction of every update is identical; only the step size scales (affine invariance).

> *Interactive widget `r1-adv` is in the HTML version.*

The two zero-advantage rollouts are the teaching point: **the batch cannot distinguish the two failure modes it contains**. Which mode survives depends on what other rollouts come up in the same group later - which is also why the format reward works at all: early in training, wrong answers without tags (reward 0) are pushed down harder than wrong answers with tags (reward 1), so tagging spreads first; once every response is tagged, all rewards differ only by accuracy and the format term becomes a constant within each group.

How often does a group carry no signal at all? With per-sample accuracy $p$ and binary rewards, $\Pr[\text{no signal}]=p^G+(1-p)^G$. At $G=16$: $p=0.02$ gives $72.4\%$, $p=0.2$ gives $2.8\%$, $p=0.95$ gives $44.0\%$. Only questions the policy *sometimes* solves teach anything.

> *Interactive widget `zero-signal` is in the HTML version.*

### Q2.4 What is the training template, and why is it so plain?

The whole prompt (Table 1) is:

```text
A conversation between User and Assistant. The user asks a question, and the
Assistant solves it. The assistant first thinks about the reasoning process in
the mind and then provides the user with the answer. The reasoning process and
answer are enclosed within <think> </think> and <answer>...</answer> tags,
respectively, i.e., <think> reasoning process here </think>
<answer> answer here</answer>. User: prompt. Assistant:
```

The paper: "We intentionally limit our constraints to this structural format, avoiding any content-specific biases to ensure that we can accurately observe the model's natural progression" (Sec. 2.3). No hints about how to solve anything - the structure only reserves a slot for thinking so the format reward can check it.

### Q2.5 What were the exact RL settings?

Sec. 2.1 (R1-Zero):

| Setting | Value |
|---|---|
| Learning rate | $3\times10^{-6}$ |
| KL coefficient $\beta$ | 0.001 |
| Rollout temperature | 1.0 |
| Group size $G$ | 16 outputs per question |
| Max output length | 32,768 tokens; **65,536 after step 8.2k** |
| Steps | 10,400 policy updates = 1.6 training epochs |
| Questions per step | 32 (batch size 512 samples) |
| Reference model | reset to the latest policy every **400 steps** |
| Rollout / split | 8,192 outputs per rollout, randomly split into 16 mini-batches, 1 inner epoch |

Arithmetic checks: per step $32\times16=512$ responses, so $10{,}400\times512=5{,}324{,}800$ sampled responses over the run; a rollout gives $8{,}192/16=512$ per mini-batch; the run has $10{,}400/16=650$ rollouts. One puzzle the paper does not reconcile: $10{,}400\times32/1.6=208{,}000$ question-presentations per epoch against the roughly 80k reasoning prompts of Table 4 - either prompts repeat more than "1.6 epochs" suggests or the prompt set was larger than Table 4 (could not verify).

### Q2.6 Why is the KL a loss term here, and the reference reset every 400 steps?

Two reasons, both in Supp. A.3:

- **Placement.** In PPO-as-RLHF the KL is a **per-token dense reward** inside the return, so the return contains the summed KL over the response: the optimiser then "may implicitly penalize the length of the response" (A.3). The opposite of what R1-Zero needs. GRPO "directly added in the loss" an unbiased estimator (A.3, citing Schulman 2020), so the KL does not grow with length.
- **Horizon.** Over thousands of steps the policy drifts far from any initial reference, so "we periodically update the reference policy to the latest policy" (A.3): every 400 steps. The KL then limits drift per window, not distance from the base model.

The k3 estimator $f(x)=x-\log x-1$ with $x=\pi_\text{ref}/\pi_\theta$ is never negative ($f'(x)=1-1/x$, minimum $f(1)=0$) and its expectation under $\pi_\theta$ is exactly the KL: $\mathbb E[f(\pi_\text{ref}/\pi_\theta)]=\sum_o \pi_\text{ref}(o)-\log\frac{\pi_\text{ref}(o)}{\pi_\theta(o)}-1=\mathrm{KL}(\pi_\theta\Vert\pi_\text{ref})$. Code check on a 3-way categorical, $\pi_\theta=(0.5,0.3,0.2)$, $\pi_\text{ref}=(0.4,0.4,0.2)$: true KL $=0.02527$, $\mathbb E[\text{k3}]=0.02527$; a single sample with $\log\pi_\text{ref}\gt \log\pi_\theta$ gives k3 $=0.0187$ while the naive difference of log-probabilities would give $0.2$ (and can even be negative, which a squared penalty of being off is not).

**PPO versus GRPO (Supp. A.3, Fig. 4).** PPO needs a value model of policy size, and it must "predict the expected cumulative reward from the current position onward" - "even less feasible" when "the content initially generated may later be revised or contradicted". On MATH with DeepSeek-Coder-V2-Lite (16B MoE, 2.4B active): PPO with GAE $\lambda=0.95$ (the open-source default) is "considerably worse than GRPO"; with $\lambda=1.0$ it "nears that of GRPO". So the paper's case for GRPO is cost and tuning, not a higher ceiling.

---

## 3. The reward: two rules and no learned judge (slide 4)

### Q3.1 What do the two rewards check, exactly?

$$
\text{Reward}_\text{rule}=\underbrace{\mathbf 1[\text{final answer correct}]}_{\text{Reward}_\text{acc}}+\underbrace{\mathbf 1[\text{reasoning wrapped in the think tags}]}_{\text{Reward}_\text{format}}\qquad\text{(Eq. 4)}
$$

The paper states: "The accuracy, reward and format reward are combined with the same weight" (Sec. 2.2). Equal weight means an untagged wrong answer scores 0 while a tagged wrong answer scores 1 - the format term is *half* of a wrong answer's possible reward, not a trifle.

- **Accuracy (Sec. 2.2, B.3.1).** Math: the model must put the final answer in a box; the checker compares with the reference (the pipeline uses sympy for parsing and expression comparison, B.3.2). Code: "a compiler can be utilized to evaluate the model's responses against a suite of predefined test cases". STEM and logic are multiple-choice or have checkable answers, so "a binary reward is assigned". Math RL rewards are exactly 1 or 0 by matching the predicted answer with the reference.
- **Format.** Only that the thought process "is explicitly delineated" inside the tags - "enhancing interpretability and facilitating subsequent analysis".
- **What is excluded.** Mathematical proofs: "proofs are excluded because it is difficult to determine their correctness" (B.3.1).

### Q3.2 Why refuse a learned reward model here?

Three stated reasons (Sec. 2.2): neural RMs are "susceptible to reward hacking during large-scale reinforcement learning"; retraining them "necessitates substantial computational resources"; and they "introduce additional complexity into the training pipeline". The scale arithmetic behind the first reason: at 10,400 steps x 512 responses the policy draws about 5.3 million samples against one frozen judge; any systematic bias in a learned RM is that much exploitation material (our framing; the shown effect is Figure 6, Section 10 below). Supp. G.1 confirms the flip side: rule-based RMs and LLM-vs-ground-truth checks "serve as robust mechanisms for mitigating issues related to reward hacking", with the LLM-as-judge working "for tasks with well-defined, concise answers" but generalising poorly to open-ended writing.

### Q3.3 What data does the RL run on?

Table 4 (RL prompts) and B.3.1, all questions in Chinese or English:

| Type | Prompts | Question type | Reward check | Notes |
|---|---|---|---|---|
| Math | 26K | quantitative reasoning | answer matcher | avg prompt 122 tokens; "regional contests to international Olympiads"; **proofs excluded** |
| Code | 17K (+8K bug-fix from GitHub issues) | algorithms and bug fixing | compiler + hidden tests | "dynamic programming, graph theory, string manipulation" |
| STEM | 22K | multiple choice, 4-8 options | option match | 15.5% physics, 30.7% biology, 46.5% chemistry; avg prompt 161 tokens |
| Logic | 15K | choice / quantitative | automatic evaluation | brain teasers, code-IO, puzzles (Zebra, 24 game); avg prompt 420 tokens |
| General | 66K (incl. 12k harmlessness) | helpfulness/harmlessness | two reward models | used only in the R1 stages |

---

## 4. R1-Zero: what 10,400 steps of pure RL produce (slides 6-7)

### Q4.1 What does the accuracy curve show?

AIME 2024 pass@1 "jumping from an initial 15.6% to 77.9%", and "by leveraging the self-consistency decoding ... an accuracy of 86.7%" (Sec. 2.3; Fig. 1a, curve labelled cons@16). For scale, Fig. 1a also plots the average human AIME competitor at **37.8%**. Other R1-Zero results (Fig. 10): Codeforces percentile 80.4 (human average 50.0), rating 1444; GPQA Diamond 75.8 against PhD experts with web access at 81.2.

<svg viewBox="0 0 860 230" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar18" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="10" y="60" width="150" height="70" rx="8" fill="#f1f3f5" stroke="#868e96"/>
<text x="85" y="85" text-anchor="middle" font-weight="bold">Prompt q</text>
<text x="85" y="105" text-anchor="middle">math / code / STEM / logic</text>
<rect x="10" y="150" width="150" height="70" rx="8" fill="#fff9db" stroke="#e8890c"/>
<text x="85" y="172" text-anchor="middle" font-weight="bold">Template (Table 1)</text>
<text x="85" y="192" text-anchor="middle">think tags + answer tags</text>
<rect x="250" y="80" width="170" height="95" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="335" y="105" text-anchor="middle" font-weight="bold">Policy (V3-Base)</text>
<text x="335" y="125" text-anchor="middle">sample G = 16 outputs</text>
<text x="335" y="145" text-anchor="middle">temp 1.0, up to 32k</text>
<text x="335" y="163" text-anchor="middle">(65k after step 8.2k)</text>
<rect x="470" y="45" width="170" height="70" rx="8" fill="#f3e8ff" stroke="#7048e8"/>
<text x="555" y="68" text-anchor="middle" font-weight="bold">Accuracy rule</text>
<text x="555" y="88" text-anchor="middle">boxed answer = truth</text>
<text x="555" y="106" text-anchor="middle">code: compiler + tests</text>
<rect x="470" y="130" width="170" height="60" rx="8" fill="#f3e8ff" stroke="#7048e8"/>
<text x="555" y="153" text-anchor="middle" font-weight="bold">Format rule</text>
<text x="555" y="173" text-anchor="middle">think tags present</text>
<rect x="690" y="80" width="160" height="100" rx="8" fill="#ffe3e3" stroke="#c92a2a"/>
<text x="770" y="103" text-anchor="middle" font-weight="bold">GRPO update (Eq. 1)</text>
<text x="770" y="123" text-anchor="middle">rho_i = pi_new / pi_old</text>
<text x="770" y="141" text-anchor="middle">A_i = (r_i - mean) / std</text>
<text x="770" y="159" text-anchor="middle">one loss term: - beta x KL</text>
<text x="770" y="177" text-anchor="middle">KL anchored to pi_ref</text>
<rect x="250" y="205" width="170" height="0" fill="none"/>
<g stroke="#444" fill="none" stroke-width="1.5" marker-end="url(#ar18)">
<path d="M160,95 L248,110"/><path d="M160,185 L248,160"/>
<path d="M420,105 L468,80"/><path d="M420,140 L468,160"/>
<path d="M640,80 L688,110"/><path d="M640,160 L688,150"/>
<path d="M770,182 L770,198 L335,198 L335,177"/>
</g>
<text x="430" y="26" text-anchor="middle" fill="#666">One step = 32 questions x 16 = 512 responses; reference pi_ref resets every 400 steps; 10,400 steps total.</text>
<text x="430" y="222" text-anchor="middle" fill="#666">No value model, no learned reward model, no SFT. The reward judges only the final answer and the presence of the tags.</text>
</svg>

### Q4.2 Why does "thinking time" grow with no length reward?

Fig. 1b: the average response length on the training set "exhibits a steady increase in thinking time throughout training, driven solely by intrinsic adaptation rather than external modifications" (Sec. 2.3). From the figure, the average climbs from several hundred tokens to roughly 13,000 (the one-standard-deviation band reaches about 20,000; values read from Fig. 1b).

The mechanism needs no length reward anywhere. Suppose a question is answered either briefly (correct with probability $p_S$) or after long reasoning ($p_L$, with $p_L\gt p_S$), and the policy takes the long route with probability $\pi$ (logistic in $z$). With rewards, a group-mean baseline, and the score identity $\nabla_z\log\pi_L=1-\pi$, $\nabla_z\log\pi_S=-\pi$:

$$
\mathbb E\big[(r-\bar r)\,\nabla_z\log\pi(a)\big]=\pi\,(1-\pi)\,(p_L-p_S)\ \gt\ 0 .
$$

The baseline term drops out because $\mathbb E[\nabla_z\log\pi]=0$. So **whenever longer thinking is right more often, RL lengthens thinking** - the same argument reinforces any behaviour that correlates with correctness, which is the deck's one-line reason for the emergent reflection of slide 7. Note the paper itself stops one step short of this derivation: it reports the effect (Fig. 1b) and the correlation with correctness (Fig. 8, 9); the bandit model above is our reading. Fig. 1b also answers "why the jump at step 8.2k": the maximum length cap moved from 32,768 to 65,536 tokens exactly there, so long *correct* chains that were being cut off before earning a reward could finally finish (Sec. 2.1; MATH-by-difficulty shows the same jump, C.1).

> *Interactive widget `r1-bandit` is in the HTML version.*

### Q4.3 Where do the gains come from - easy or hard problems?

The MATH test set (500 problems) by the paper's difficulty levels, during R1-Zero training (Fig. 8, read with C.1):

| Difficulty | Start of training | End of training |
|---|---|---|
| Levels 1-3 | already 0.90-0.95, stable | 0.90-0.95 |
| Level 4 | about 0.78 | 0.95 |
| Level 5 | about 0.55 | 0.90 |

So "the easiest problems are mastered early" and "the model's capability on complex reasoning problems significantly improves over time" (C.1). The paper also explains an apparent paradox (hard 3-4 sometimes above level 1): level 1 has only 43 of 500 test questions, so its 95-97% accuracy is 1-2 unsolved problems, mostly geometry. The deck's claim "gains come from hard problems" is confirmed. The same pattern recurs per stage on LiveCodeBench (Table 14): Hard goes 17.09 to 34.44 across stages while Easy sits at about 98-100 throughout.

### Q4.4 Self-verification, reflection and the "aha moment" (slide 7)

Three strands of evidence (Supp. C.2):

- **Counts, not vibes.** Ten reflective words ("wait", "mistake", "however", "verify", "check", ...) chosen by three human experts rise "5- to 7-fold compared to the start of training" (Fig. 9a).
- **Phases, not drift.** The word "wait" is "nearly absent during early training, showed occasional usage between steps 4000-7000, and then exhibited significant spikes after step 8000" (C.2). Emergence here is stepwise, roughly at the same region as the context-cap raise (8.2k).
- **One vivid sample.** Table 2 shows an intermediate checkpoint solving $\sqrt{a-\sqrt{a+x}}=x$ ($a\gt 1$), abandoning its first algebra midway:

> "Wait, wait. Wait. That's an aha moment I can flag here. Let's reevaluate this step-by-step to identify if the correct sum can be ..."

Then it "marks a distinct change in reasoning patterns" (Sec. 2.3). The paper's own framing is cautious and worth keeping for exams: the model "learns to rethink using an anthropomorphic tone", and the moment is "an aha moment for us" (Table 2).

**How far does the aha-moment claim actually go? (our reading, with paper support)**

- It is one displayed intermediate sample; the quantitative evidence is a word-frequency proxy, which shows reflective *speech*, not verified correctness of self-checks (C.2).
- The spike at step 8,000 sits right where the context cap was raised (8.2k), so part of the emergence tracks a budget choice.
- The base model already saw a lot of reasoning text, possibly some OpenAI-generated answers (A.1), so RL may be amplifying latent patterns rather than inventing them; the pre-o1 control Qwen2-Math-7B-Zero (Table 17, Section 12) addresses contamination, not capacity.
- A fair summary: outcome-only RL **reliably increases long, self-correcting reasoning that correlates with accuracy**; "reasoning like a human" is not a claim the paper makes - the R1 model's vivid first-person style is later admitted to be "DeepSeek-engineered heuristics" (B.3.2) that "may elicit unwarranted trust".

### Q4.5 How to read every number in this deck: the evaluation protocol

Supp. D.1 fixes the rules, and mixing them up is the easiest exam mistake.

- **No greedy decoding**: "using greedy decoding to evaluate long-output reasoning models results in higher repetition rates and significant variability across checkpoints". Instead, for each question sample $k$ responses at **temperature 0.6, top-p 0.95** and take

$$
\text{pass@1}=\frac1k\sum_{i=1}^k p_i,\qquad p_i=\mathbf 1[\text{response }i\text{ correct}],
$$

an unbiased, lower-variance estimate of per-sample accuracy. $k=64$ for AIME and GPQA, $k=16$ for MATH-500 and Codeforces, $k=8$ for LiveCodeBench. Output capped at 32,768 tokens.

- **cons@k** (majority vote / self-consistency): the most frequent final answer over $k$ samples, scored 0/1. R1-Zero's 86.7 on AIME is cons@**16**; R1's 86.7 is cons@**64**.
- **pass@k**: 1 if any of $k$ samples is correct. R1's pass@64 on AIME 2024 is **90.0%** - the ceiling for any selector over 64 samples, and 3.2 points above cons@64 (E.4).
- **Zero-shot only**: "Few-shot prompting consistently degrades its performance" (Sec. 6); "The CoT in few-shot may hurt" (D.1). Recommend zero-shot with an explicit output format.
- **Decontamination**: 10-gram filtering of pretraining text versus benchmark questions (about **six million** maths texts removed); maths SFT/RL prompts from **pre-2023** competitions only; and the authors' own caveat, n-grams "cannot prevent the paraphrase of testset" (D.1).

> *Interactive widget `passk` is in the HTML version.*

Why does majority voting add so much here (15.6 to 77.9 vs 86.7)? Because wrong answers on integer-answer contests **scatter** over many distinct values, so the correct answer needs only a plurality. With one competing wrong answer, voting helps exactly when $p\gt 0.5$ (exact binomial: at $p=0.45$, cons@16 $=0.346$ - voting *hurts*; at $p=0.55$ it gives $0.654$). With the wrong mass spread over $m$ values, the threshold drops sharply: simulated plurality (20,000-300,000 seeded trials, ties split among tied answers) gives $p=0.30,\ m=7$: $0.30\to0.70\ (k{=}16)\to0.98\ (k{=}64)$; $p=0.25,\ m=10$: $0.25\to0.65\to0.97$; but $p=0.35$ against one dominant wrong answer at $0.45$: $0.35\to0.33\to0.19$.

> *Interactive widget `r1-vote` is in the HTML version.*

The negative result in the same section (E.4): GPT-4o's majority vote over 64 AIME samples moves $9.3\to13.4$ only - "still dramatically lower than DeepSeek-R1's 79.8%" - because non-reasoning models "lack the ability to backtrack or self-correct", so the mode never becomes correct. Voting cannot create a correct mode that does not exist.

### Q4.6 What is wrong with R1-Zero? (slide 8)

| Problem | Evidence |
|---|---|
| Unreadable reasoning | nothing in the reward asks for readable output; the pipeline later filters its "chaotic" outputs (B.3.3) |
| English/Chinese mixing | the base's pretraining is "mostly Chinese and English" and switching is free under the reward (A.1, Sec. 3) |
| Narrow, weak general ability | Table 3: IF-Eval 46.6, AlpacaEval 24.7, Aider-Polyglot 12.2, SimpleQA 30.3 - against DeepSeek-V3's 86.1 / 70.0 / 49.6 / 24.9 (Table 12) |
| Still best on some reasoning | R1-Zero keeps the best GPQA of the family (75.8) and best CNMO (88.1), so the later pipeline buys readability at a small reasoning cost |

---

## 5. DeepSeek-R1: the four-stage pipeline (slides 9, 14)

<svg viewBox="0 0 880 470" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar19" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="10" y="18" width="170" height="52" rx="8" fill="#f1f3f5" stroke="#868e96"/>
<text x="95" y="40" text-anchor="middle" font-weight="bold">DeepSeek-V3-Base</text>
<text x="95" y="58" text-anchor="middle">671B MoE, 37B active</text>
<rect x="220" y="18" width="150" height="52" rx="8" fill="#ffe3e3" stroke="#c92a2a"/>
<text x="295" y="40" text-anchor="middle" font-weight="bold">R1-Zero</text>
<text x="295" y="58" text-anchor="middle">RL only, 10,400 steps</text>
<rect x="410" y="8" width="215" height="72" rx="8" fill="#fff9db" stroke="#e8890c"/>
<text x="517" y="30" text-anchor="middle" font-weight="bold">Stage 1: cold-start SFT</text>
<text x="517" y="48" text-anchor="middle">thousands of readable long CoT</text>
<text x="517" y="66" text-anchor="middle">gives Dev-1: IF-Eval +25.1</text>
<rect x="10" y="128" width="200" height="88" rx="8" fill="#e7ecff" stroke="#3b5bdb"/>
<text x="110" y="152" text-anchor="middle" font-weight="bold">Stage 2: reasoning RL</text>
<text x="110" y="170" text-anchor="middle">same rules + language reward</text>
<text x="110" y="188" text-anchor="middle">eps = 10, ref reset 400</text>
<text x="110" y="206" text-anchor="middle">gives Dev-2: AIME 74.0</text>
<rect x="250" y="128" width="215" height="88" rx="8" fill="#fff9db" stroke="#e8890c"/>
<text x="357" y="152" text-anchor="middle" font-weight="bold">Stage 3: rejection sampling</text>
<text x="357" y="170" text-anchor="middle">keep correct Dev-2 answers,</text>
<text x="357" y="188" text-anchor="middle">plus V3 non-reasoning data</text>
<text x="357" y="206" text-anchor="middle">about 600k + about 200k</text>
<rect x="505" y="128" width="215" height="88" rx="8" fill="#e7ecff" stroke="#3b5bdb"/>
<text x="612" y="152" text-anchor="middle" font-weight="bold">Stage 3 SFT: fresh V3-Base</text>
<text x="612" y="170" text-anchor="middle">on 804,745 samples (Table 5),</text>
<text x="612" y="188" text-anchor="middle">avg 5,355 tokens</text>
<text x="612" y="206" text-anchor="middle">gives Dev-3: Aider +19.2</text>
<rect x="250" y="258" width="230" height="88" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="365" y="282" text-anchor="middle" font-weight="bold">Stage 4: all-scenario RL</text>
<text x="365" y="300" text-anchor="middle">rule reward + helpfulness RM</text>
<text x="365" y="318" text-anchor="middle">+ harmlessness RM, temp 0.7</text>
<text x="365" y="336" text-anchor="middle">general data: last 400 of 1,700 steps</text>
<rect x="545" y="265" width="175" height="60" rx="8" fill="#ffe3e3" stroke="#c92a2a"/>
<text x="632" y="290" text-anchor="middle" font-weight="bold">DeepSeek-R1</text>
<text x="632" y="308" text-anchor="middle">Alpaca 87.6, AIME 79.8</text>
<rect x="530" y="388" width="330" height="70" rx="8" fill="#f3e8ff" stroke="#7048e8"/>
<text x="695" y="410" text-anchor="middle" font-weight="bold">Distillation branch: SFT only, no RL</text>
<text x="695" y="428" text-anchor="middle">800k R1 samples into Qwen 1.5B-32B, Llama 8B/70B</text>
<text x="695" y="446" text-anchor="middle">Distill-Qwen-32B: AIME 72.6 vs Zero-32B 47.0</text>
<g stroke="#444" fill="none" stroke-width="1.5" marker-end="url(#ar19)">
<path d="M180,44 L218,44"/><path d="M370,40 L408,40"/>
<path d="M95,70 L100,126"/><path d="M470,80 L130,126"/>
<path d="M210,172 L248,172"/><path d="M465,172 L503,172"/>
<path d="M612,216 L450,256"/><path d="M480,302 L543,302"/>
<path d="M620,353 L648,386"/>
</g>
<text x="240" y="110" fill="#444">R1-Zero samples, cleaned</text>
<text x="30" y="430" fill="#666">Fig. 2 of the paper, annotated with the Table 3 deltas each stage explains. Stage 1 and Stage 3 both start from</text>
<text x="30" y="448" fill="#666">a fresh V3-Base, not from the previous checkpoint (Fig. 2).</text>
</svg>

Table 3 is the pipeline's main ablation - every stage is a checkpoint with the same evaluation protocol. Recomputed deltas (paper's own rounding: AlpacaEval "+25%", ArenaHard "+17%" for Dev-3 to R1):

| Benchmark | Zero | Dev1 | Dev2 | Dev3 | R1 |
|---|---:|---:|---:|---:|---:|
| AIME 2024 | **77.9** | 59.0 | 74.0 | 78.1 | 79.8 |
| MATH-500 | 95.9 | 94.2 | 95.9 | 95.4 | 97.3 |
| CNMO 2024 | **88.1** | 58.0 | 73.9 | 77.3 | 78.8 |
| GPQA Diamond | **75.8** | 66.1 | 70.7 | 71.2 | 71.5 |
| MMLU-Pro | 68.9 | 74.1 | 83.8 | 83.1 | 84.0 |
| IF-Eval (strict) | 46.6 | 71.7 | 72.0 | 78.1 | 83.3 |
| ArenaHard | 53.6 | 77.0 | 73.2 | 75.6 | 92.3 |
| AlpacaEval 2.0 (LC) | 24.7 | 50.1 | 55.8 | 62.1 | 87.6 |
| LiveCodeBench | 50.0 | 57.5 | 63.5 | 64.6 | 65.9 |
| Codeforces rating | 1444 | 1534 | 1687 | 1746 | 2029 |
| SWE Verified | 43.2 | 39.6 | 44.6 | 45.6 | 49.2 |
| Aider-Polyglot | 12.2 | 6.7 | 25.6 | 44.8 | 53.3 |

Slide 14's reading is exact: cold start buys readability and instruction following (IF-Eval $+25.1$; ArenaHard $+23.4$) and *loses* reasoning (AIME $-18.9$, CNMO $-30.1$, GPQA $-9.7$); stage-2 RL wins the reasoning back (AIME $+15.0$, Codeforces rating $+153$) and barely moves preference benchmarks (ArenaHard $-3.8$); the 800k SFT buys software engineering and writing (Aider $+19.2$, Alpaca $+6.3$); the final RL buys user preference (AlpacaEval $+25.5$, ArenaHard $+16.7$) because "substantial reasoning-specific RL was done in prior stages" (Sec. 3.2).

Against other models (Table 8, selected): R1 is on par with OpenAI-o1-1217 on AIME 2024 (79.8 vs 79.2), MATH-500 (97.3 vs 96.4) and Codeforces (2029 vs 2061), behind it on Aider (53.3 vs 61.7) and GPQA (71.5 vs 75.7), far ahead of DeepSeek-V3 (which shares the base) on AIME (39.2) and LiveCodeBench (36.2). On ChatbotArena (style control, 24 Jan 2025) R1 "shares the first position alongside OpenAI-o1 and Gemini-Exp-1206" (D.2, Fig. 11).

---

## 6. Stage 1: cold start (slide 10)

### Q6.1 What is in the cold-start set, and why "product-driven"?

Purpose (B.3.2): the motivation is "primarily product-driven": readable first-person reasoning ("the model tends to use 'I' more frequently" instead of 'we'), one consistent language, and a clean summary. DeepSeek's own caution, worth quoting for exam honesty: such patterns "may elicit unwarranted trust from users", and the vivid style "primarily reflect[s] DeepSeek-engineered heuristics, rather than indicating that the model has inherently acquired human-like intelligence" (B.3.2).

**How the data was made - note this slide tracks the v1 paper.** Slide 10 lists: few-shot prompting with long-CoT examples, directly prompting the model for detailed answers with reflection and verification, and manual post-processing of R1-Zero outputs. That wording is **arXiv v1's** cold-start sentence. **v2** (the paper version in the course) instead describes the pipeline (B.3.2): gather thousands of reasoning prompts; sample multiple R1-Zero trajectories at temperature 1.0; keep those with correct final answers and readable format (sympy for maths; "repetition detection and language-mixing filtering"); have DeepSeek-V3 refine reasoning and summaries and translate the thinking into the question's language; render the answer with the summary prompt of Listing 1 (boxed answers, LaTeX, first steps, "be clean and concise"); two rounds of human verification. Both versions are real; the slide simply quotes the older text.

Also part of the cold start (B.3.2): 5,151 Codeforces and 2,504 AtCoder problems, with test cases generated by DeepSeek-V2.5 and validated in two phases against known correct and incorrect submissions; and few-shot prompting of V3 to keep answers to trivial maths ("5+4") concise.

### Q6.2 What does cold start buy, and what does it cost? (Table 3)

Dev-1 = V3-Base SFT'd on the thousands of cold-start examples. It gains instruction following (IF-Eval 46.6 to 71.7; ArenaHard 53.6 to 77.0; MMLU-Pro 68.9 to 74.1) and *loses* reasoning (AIME 77.9 to 59.0; CNMO 88.1 to 58.0; GPQA 75.8 to 66.1; SimpleQA 30.3 to 17.8). The paper's explanation: "due to the limited size of the cold-start dataset", Dev1 shows "a partial degradation in reasoning performance" (Sec. 4, Table 3 discussion). In other words (our reading): a few thousand demonstrations cannot teach the 10,400-step RL-discovered skill, and imitation also pulls the model away from strategies the base could already find. The pipeline is still worth it because stage 2 recovers AIME to 74.0 and the whole run becomes trainable as a chat product.

---

## 7. Stage 2: reasoning RL with a language reward (slide 11)

### Q7.1 What is the language-consistency reward, exactly?

$$
\text{Reward}_\text{language}=\frac{\operatorname{Num}(\text{Words}_\text{target})}{\operatorname{Num}(\text{Words})}\in[0,1]\qquad\text{(Eq. 7)}
$$

- Slide's two checks, recomputed: a CoT with 45 of 50 words in the target language scores $45/50=0.90$; one with 33 of 60 scores $33/60=0.55$.
- Scope: "We apply the language consistency reward to both reasoning and non-reasoning data by directly adding it to the final reward" (Sec. 3.2.1).
- Why: "to mitigate the issue of language mixing" - the same mixing found during R1-Zero (Sec. 3.2.2 adds that mixing worsens "when RL prompts involve multiple languages").
- The cost, stated honestly: "such alignment results in a slight degradation in the model's performance, this reward aligns with human preferences, making it more readable" (Sec. 3.2.1). The ablation (B.6, Fig. 7, run on **R1-Distill-Qwen-7B** with the same cold start): without the LC reward, language consistency decays over training steps (to about 0.89 from the figure); with it, the LC reward stays high at about 0.96-0.99; "comparable performance on the mathematical benchmark, while a slight degradation is observed on the coding benchmark".

This reward is the paper's fix for slide 8's second problem, and the deck's claim ("deliberate trade of accuracy for readability") is exactly the paper's own framing.

### Q7.2 What else changes between R1-Zero and this stage?

Sec. 3.2.1: learning rate 3e-6, KL 0.001, **GRPO clip ratio $\varepsilon=10$**, rollout temperature 1, 16 outputs per question, max length 32,768, 32 questions per step, 8,192-per-rollout split into 16 mini-batches, reference reset every 400 steps. So stage 2 inherits the R1-Zero recipe, states $\varepsilon=10$ explicitly, adds the LC reward, and starts from **Dev-1** (not the base). Whether R1-Zero itself used $\varepsilon=10$ remains unstated (unresolved).

### Q7.3 What does the stage prove?

Dev-1 to Dev-2 (Table 3): AIME $59.0\to74.0$ ($+15.0$), CNMO $58.0\to73.9$, MMLU-Pro $74.1\to83.8$ ($+9.7$), LiveCodeBench $57.5\to63.5$, Codeforces rating $1534\to1687$ (percentile 84.5 to 90.5). Meanwhile ArenaHard goes $77.0\to73.2$: reasoning-oriented RL "exert[s] limited influence on user preference-oriented benchmarks" (Sec. 4). This stage is also where most of the final R1's reasoning gain is banked: Dev-3 to R1 adds only $+1.7$ AIME.

---

## 8. Stage 3: rejection sampling and the 800k SFT (slide 12)

### Q8.1 How is the reasoning data made, exactly? (B.3.3)

1. Take "the checkpoint of the first-stage RL training" (= Dev-2) and sample multiple responses per prompt.
2. Keep only correct ones. Correctness by rule where possible; for added data with no rule, a **generative judge**: ground truth and model answer are fed to DeepSeek-V3, which returns an analysis and a correct/incorrect classification (Listing 4).
3. Filter readability: "we have filtered out chain-of-thought with mixed languages, long paragraphs, and code blocks".
4. Non-reasoning data (writing, factual QA, self-cognition, translation) reuses **the DeepSeek-V3 SFT pipeline**, plus software-engineering data (program repair, front-end web). Some non-reasoning questions get a prompted CoT; for trivial queries like "hello" there is deliberately none. ~200k samples.
5. Total: "about 600k reasoning-related training samples" and "approximately 200k" non-reasoning - which Table 5 makes exact:

| Domain | Samples | Avg rounds | Avg tokens |
|---|---:|---:|---:|
| Math | 395,285 | 1.0 | 6,094.2 |
| Code | 211,129 | 1.1 | 7,435.7 |
| STEM | 10,124 | 1.0 | 4,928.8 |
| Logic | 10,395 | 1.0 | 2,739.0 |
| General | 177,812 | 1.1 | 1,419.8 |
| **Total** | **804,745** | 1.0 | **5,355.3** |

Arithmetic: reasoning rows sum to $626{,}933$ and general to $177{,}812$, total $804{,}745$ - the text's "600k + 200k" is rounding. The average 5,355.3 is exactly the count-weighted mean of the token columns (recomputed: 5,355.3), not the unweighted one (4,523.5). The paper also warns: most data are single-turn, "which may limit the multi-turn conversational capabilities" (B.3.3).

Slide 12's "**2 epochs**" is wrong in detail: the paper's Supp. B.4.2 says both SFT stages run "for 2-3 epochs" at cosine-decayed lr $5\times10^{-5}\to5\times10^{-6}$, context 32,768, batch 128.

### Q8.2 Rejection sampling is RL with a 0/1 reward - show it.

Expected SFT gradient on the accepted samples, at the sampling checkpoint (our derivation):

$$
\nabla_\theta\,\mathbb E_{o\sim\pi_{\text{Dev2}}}\big[\mathbf 1[o\ \text{accepted}]\,\log\pi_\theta(o\mid q)\big]
=\mathbb E_{o\sim\pi_{\text{Dev2}}}\big[\mathbf 1[o\ \text{accepted}]\,\nabla_\theta\log\pi_\theta(o\mid q)\big],
$$

which is REINFORCE with reward $\mathbf 1[\text{accepted}]$ and no baseline - one large off-policy step, the STaR-style trick the paper cites among related methods (H.3). Two practical differences from online RL: it can absorb data that has no verifier at all (the 200k non-reasoning part), and - per Fig. 2 - it is applied to a **fresh DeepSeek-V3-Base**, not on top of Dev-2, so the final model's skills are re-learned from curated demonstrations rather than patched on.

### Q8.3 What does this stage buy?

Dev-2 to Dev-3 (Table 3, recomputed): Aider $25.6\to44.8$ ($+19.2$), AlpacaEval $55.8\to62.1$ ($+6.3$), AIME $74.0\to78.1$ ($+4.1$), Codeforces rating $+59$, SWE Verified $+1.0$, attributed to "the inclusion of large-scale non-reasoning corpora and code engineering datasets" (Sec. 3.2).

---

## 9. Stage 4: RL with reward models, carefully rationed (slide 13)

### Q9.1 Which learned rewards are used, and on what text?

Eqs. 5-6 with Sec. 3.1:

- **Helpfulness RM** ($\text{Reward}_\text{helpful}=\text{RM}_\text{helpful}(\text{Response}_A,\text{Response}_B)$, Eq. 5, pairwise): trained on 66,000 preference pairs. For each pair DeepSeek-V3 judges 4 times with the two positions swapped (arena-hard prompt template, B.2); keep pairs only where the score gap $\Delta\gt 1$, with chosen and rejected lengths balanced. Architecture = R1 plus a reward head. Training: batch 256, lr $6\times10^{-6}$, 1 epoch, max length 8,192 (no limit at inference). Crucially it reads **only the final summary**, so the assessment "emphasizes the utility and relevance of the response" while interference with the reasoning stays minimal.
- **Safety RM** ($\text{Reward}_\text{safety}=\text{RM}_\text{safety}(\text{Response})$, Eq. 6, point-wise): 106,000 prompts labelled safe/unsafe; reads **the whole response, CoT included**, "to identify and mitigate any potential risks, biases, or harmful content".
- Each general query is routed to one of the two datasets, and its reward is that dataset's reward.

### Q9.2 What does the final reward look like, and what is rationed?

$$
\text{Reward}=\underbrace{\text{Reward}_\text{rule}}_{\text{reasoning prompts}}+\underbrace{\text{Reward}_\text{reward model}+\text{Reward}_\text{format}}_{\text{general prompts}}+\text{Reward}_\text{language}\qquad\text{(Eqs. 8-10)}
$$

Rationing (Sec. 3.2.2): stage 4 runs **1,700 steps**, temperature dropped to **0.7** ("higher temperatures in this stage lead to incoherent generation"), and "general instruction data and preference-based rewards" enter "exclusively in the final 400 steps", because more steps against the preference reward "may lead to reward hacking" (Supp. B.5, Figure 6 - next section). The prompt mix now also includes general data (Table 4, 66k with 12k harmlessness).

### Q9.3 What does it buy?

Dev-3 to R1 (Sec. 4): AlpacaEval $62.1\to87.6$ (the paper's "25%"), ArenaHard $75.6\to92.3$ (its "17%"), with small maths movement (AIME $+1.7$) but a large Codeforces rating jump ($1746\to2029$, $+283$; the pass@1-style code benchmarks move only $+1.3$ on LiveCodeBench). So the final stage is mostly preference alignment, and the deck's framing ("biggest gains exactly where it should be") matches the paper's own account.

---

## 10. Reward hacking, seen in one figure (slide 15)

Training the helpfulness RM signal for about 700 steps gives Figure 6 (B.5): the reward score keeps rising from about 3.5 to about 4.3 (left axis), while CodeForces test pass@1 (right axis) peaks early - about 0.345-0.35 around steps 300-350 - oscillates down to about 0.32 near step 560, recovers briefly near 600, then falls steeply to about 0.29 by step 700 (values read from the figure). The slide's "rises, then falls off a cliff after step about 550" matches the figure's visible collapse region; the peak itself is earlier, around steps 300-350. The paper's caption: "the reward exhibits an increasing trend as the performance on CodeForces decreases for training".

What Goodhart looks like, concretely: the model learns "to generate responses that are rated highly by the model" while diverging "from authentic human preferences" (B.5). Because the metric that climbs (the RM score) is the one being optimised, a rising curve here is not evidence of progress - reading the actual benchmark is. This figure is the entire justification for the 400-of-1,700 rationing, and for the conclusion in Sec. 6: for tasks without a reliable reward, use human-annotated SFT data "and only conduct RL for hundreds of steps".

Note the deck's slide-20 framing of the same event ("caused by over-relying on a model-based reward, not a KL term") is accurate: the RL-foundations deck's hacking examples were about KL/format-term over-rewarding; here the reward model itself is the exploited channel, and it appears with zero KL anomalies.

---

## 11. Distillation: reasoning as plain SFT (slide 16)

### Q11.1 What exactly was distilled?

All distilled models are pure SFT students trained on the same dataset: "we fine-tune open-source foundation models such as Qwen and LLaMA using a curated dataset comprising 800,000 samples generated with DeepSeek-R1" (Sec. F). **No RL for the students**: "For distilled models, we apply only SFT and do not include an RL stage, even though incorporating RL could substantially boost model performance" (Sec. F). Training (B.4.3): 2-3 epochs on the 800k, batch 64, context 32,768, cosine lr decayed to one-tenth. Bases and learning rates (Table 6):

| Student | Base | lr |
|---|---|---|
| R1-Distill-Qwen-1.5B | Qwen2.5-Math-1.5B | $1\times10^{-4}$ |
| R1-Distill-Qwen-7B | Qwen2.5-Math-7B | $8\times10^{-5}$ |
| R1-Distill-Qwen-14B | Qwen2.5-14B | $7\times10^{-5}$ |
| R1-Distill-Qwen-32B | Qwen2.5-32B | $6\times10^{-5}$ |
| R1-Distill-Llama-8B | Llama-3.1-8B | $5\times10^{-5}$ |
| R1-Distill-Llama-70B | Llama-3.3-70B-Instruct | $2\times10^{-5}$ |

Note the bases are not innocent: the 1.5B and 7B are already **math-tuned** Qwen models, and the 70B is an **Instruct** model. Usage recommendations for the released checkpoints (HF model card, verified): temperature 0.5-0.7 (0.6 recommended), **no system prompt** (all instructions in the user prompt), for maths instruct "Please reason step by step, and put your final answer within \boxed{}", force the response to start with the thinking tag, and average several runs when benchmarking.

### Q11.2 What do the students get? (Table 15)

| Model | AIME pass@1 | AIME cons@64 | MATH-500 | GPQA | LiveCodeBench | Codeforces rating |
|---|---:|---:|---:|---:|---:|---:|
| GPT-4o-0513 | 9.3 | 13.4 | 74.6 | 49.9 | 32.9 | 759 |
| Claude-3.5-Sonnet-1022 | 16.0 | 26.7 | 78.3 | 65.0 | 38.9 | 717 |
| R1-Distill-Qwen-1.5B | 28.9 | 52.7 | 83.9 | 33.8 | 16.9 | 954 |
| R1-Distill-Qwen-7B | 55.5 | 83.3 | 92.8 | 49.1 | 37.6 | 1189 |
| R1-Distill-Qwen-14B | 69.7 | 80.0 | 93.9 | 59.1 | 53.1 | 1481 |
| R1-Distill-Qwen-32B | 72.6 | 83.3 | 94.3 | 62.1 | 57.2 | 1691 |
| R1-Distill-Llama-8B | 50.4 | 80.0 | 89.1 | 49.0 | 39.6 | 1205 |
| R1-Distill-Llama-70B | 70.0 | 86.7 | 94.5 | 65.2 | 57.5 | 1633 |

Recomputed claims and caveats:

- Slide 16's "1.5B beats GPT-4o and Claude-3.5 on AIME and MATH" is exact (AIME $28.9$ vs $9.3$/$16.0$; MATH $83.9$ vs $74.6$/$78.3$). It does **not** hold on knowledge- and code-heavy tasks: GPQA $33.8$ and LiveCodeBench $16.9$ are far below GPT-4o's $49.9$/$32.9$. So distillation transfers *style and strategies*, not stored knowledge - capacity still binds (our reading).
- "Performance scales cleanly with student size" holds for AIME pass@1 and GPQA, but not for every column: cons@64 of the 14B (80.0) is below the 7B's (83.3). On 30 AIME questions one question is 3.3 points, so single cons@64 cells are noisy; the paper's own text claims only "model performance improves progressively as the parameter size ... increases".

### Q11.3 Why does plain SFT work so well here?

Maximising the student's likelihood of teacher samples,

$$
\mathbb E_{o\sim\pi_\text{teacher}}\big[\log\pi_\text{student}(o\mid q)\big]
=-\,\mathrm{KL}(\pi_\text{teacher}\Vert\pi_\text{student})+\text{const},
$$

so distillation here is **forward-KL, sequence-level KD** on verified teacher traces (the MiniLLM chapter argues elsewhere for reverse KL; R1 is the existence proof that forward KL is very strong when the teacher samples are long, checked reasoning chains - our reading). The paper's broader statement: distilled models consistently outperform students trained on human data, "corroborating prior findings on the efficacy of distillation" (Sec. F, Busbridge et al.).

---

## 12. Distill versus RL on the same base (slide 17)

The cleanest experiment in the paper (Sec. F.1, Table 16): take Qwen2.5-32B-Base and do "large-scale RL training ... using math, code, and STEM data, training for over 10K steps" (hyper-parameters from B.4.1: lr 2e-6, KL 0.001, temp 1, 16 samples, 32 questions per step, reference reset every 400) - "Qwen2.5-32B-Zero". Compare it with Qwen2.5-32B SFT'd on the same 800k R1 outputs:

| Model | AIME pass@1 | AIME cons@64 | MATH-500 | GPQA | LiveCodeBench |
|---|---:|---:|---:|---:|---:|
| QwQ-32B-Preview | 50.0* | 60.0 | 90.6 | 54.5 | 41.9 |
| Qwen2.5-32B-Zero (RL, over 10k steps) | 47.0 | 60.0 | 91.6 | 55.0 | 40.2 |
| R1-Distill-Qwen-32B (SFT only) | **72.6** | **83.3** | **94.3** | **62.1** | **57.2** |

(\* version discrepancy, flagged: v2's Table 16 prints 50.0 for QwQ-32B-Preview; the official repo README and Hugging Face model card print **44.0** with identical other cells. We quote the paper value and flag it; the slide does not mention QwQ.)

Recomputed: distillation beats same-base RL by $72.6-47.0=25.6$ AIME points. Also notable: RL on the 32B base gets "performance on par with QwQ-32B-Preview" - so the *RL recipe* reproduces a frontier-ish reasoning model even on a smaller base; it is just that the distilled student scores much higher.

Two supporting controls:

- **Contamination control (Table 17).** Qwen2-Math-7B was released August 2024, before OpenAI-o1 (September 2024), so its base "was not exposed to any reasoning trajectory data". After about 10,000 policy-gradient steps, Qwen2-Math-7B-Zero reaches AIME 2024 **22.3%** / AIME 2025 **18.1%**, versus 7.9%/4.6% for Qwen2-Math-7B-Instruct and 9.3% for GPT-4o. Pure RL from a pre-reasoning-era base genuinely produces reasoning gains.
- **Capacity control (Supp. G.1).** At 7B dense and 16B MoE, R1-Zero-style RL "consistently failed to yield meaningful improvements" on AIME, and "as response lengths increased, these smaller models exhibited a tendency toward repetition"; substantial gains appear only with 32B dense, 230B MoE and 671B MoE bases. Mechanism (our reading, tied to the zero-signal arithmetic): RL only reweights outputs the policy can already sample; a small base on hard prompts mostly produces all-fail groups with zero advantage, and it must also *discover* reflection by chance, which the 671B teacher already did.

> *Interactive widget `zero-signal` is in the HTML version.*

The paper's two conclusions (F.1), both quotable: "distilling more powerful models into smaller ones yields excellent results, whereas smaller models relying on the large-scale RL ... require enormous computational power and may not even achieve the performance of distillation"; and "while distillation strategies are both economical and effective, advancing beyond the boundaries of human intelligence may still require more powerful base models and larger-scale reinforcement learning".

---

## 13. What they tried and dropped (slides 18-19)

### Q13.1 Why did process reward models fail as the training signal? (G.2)

PRM scores intermediate steps - "a reasonable method to guide the model toward better approaches" - but three obstacles blocked it here:

1. **Step definition**: "it is challenging to explicitly define a fine-grain step in general reasoning".
2. **Step labelling**: "determining whether the current intermediate step is correct is a challenging task. Automated annotation using models may not yield satisfactory results, while manual annotation is not conducive to scaling up".
3. **Reward hacking**: "once a model-based PRM is introduced, it inevitably leads to reward hacking", and retraining the PRM "needs additional training resources and ... complicates the whole training pipeline".

Where PRMs stayed useful: "rerank the top-N responses ... or assist in guided search" - inference-time, with a fixed judge, not as the RL training signal.

### Q13.2 Why did MCTS fail as the training loop? (G.2)

The AlphaGo/AlphaZero plan: prompt the model to tag reasoning steps, search the tree with a pre-trained value model, train actor and value model on the finds, iterate. Two blockers:

1. **Search space**: "unlike chess, where the search space is relatively well-defined, token generation presents an exponentially larger search space". Capping nodes to cope "can lead to the model getting stuck in local optima".
2. **Value model quality**: "the value model directly influences the quality of generation since it guides each step of the search process. Training a fine-grained value model is inherently difficult" - so AlphaGo's self-reinforcing loop (better value, better search, better data) never got going.

Still "can improve performance during inference when paired with a pre-trained value model".

### Q13.3 What is the common thread? (our reading)

Every dropped mechanism leans on a **learned judge of partial solutions** - PRM step scores, MCTS value models, PPO critics, or RMs for unverifiable tasks. Each is either untrainable at the required grain, or hackable at 10k-step scale. What survived is exactly the recipe that removes learned judges: outcome-only rule rewards plus group statistics for the baseline. The same lesson reappears in the limitations (Sec. 6): pure RL "depends on reliable reward signals", and for writing-scale tasks DeepSeek fell back to SFT plus short RL.

---

## 14. Tying it back to the RL foundations deck (slide 20, COMPARE)

| Slide-20 claim | Verdict, with the paper's evidence |
|---|---|
| Correctness reward is RLVR, so no RM training for reasoning stages | confirmed: Eq. 4, Sec. 2.2; G.1's "rule-based reward models ... and LLMs to assess ... against a predefined ground-truth" |
| Format reward is "one small, fixed-weight term among several, avoiding dominance" | **partly**: in R1-Zero it is one of exactly two, equally weighted terms (Eq. 4) - up to half of a wrong answer's reward. "Among several" describes the final stage (Eqs. 8-10). The safeguard that actually works is different: once every response is tagged, the format term is constant within each group, and by the affine-invariance property it stops contributing (our reading) |
| Reward hacking "seen directly" in Figure 6 | confirmed, but attribute precisely: here the exploited channel is a learned *preference* RM over 700 steps, not a KL coefficient (B.5) |
| "SFT and RL as complements; neither alone suffices" | confirmed: G.1 "Iterative pipeline": RL-only leads to reward hacking on ill-posed tasks; SFT-only "may prevent the model from optimizing its reasoning capabilities through exploration" |

Also worth carrying over from earlier decks: R1-Zero's evaluation avoids greedy decoding for the same degeneration reasons as the decoding chapter, and cons@k versus pass@k is the self-consistency machinery of that chapter at $k=64$.

---

## 15. Costs, limitations, safety (slides not in the deck, all exam-relevant)

### Q15.1 What did it cost? (Table 7, B.4.4)

| Phase | H800 GPU-hours | USD at \$2 per GPU-hour |
|---|---:|---:|
| R1-Zero (512 GPUs x ~198 h) | 101K | 202K |
| SFT data creation | 5K | 10K |
| R1 (512 GPUs x ~80 h) | 41K | 82K |
| **Total** | **147K** | **294K** |

Arithmetic: $512\times198=101{,}376\approx101$K GPU-h, and $512\times80=40{,}960\approx41$K; totals $147$K GPU-h and $\text{USD }294\text{K}$ (recomputed from the table). Two paper internal typos to know about: B.4.4 says R1 training took "about 4 days, or roughly 80 hours" (4 days is 96 h; Table 7's 41K matches 80 h, so 80 h is the supported value), and the same paragraph writes "660B" where the model family totals 671B parameters. The pilot experiments used A100s on a smaller 30B-scale model before the scale-up. The full R1-Zero run sampled $10{,}400\times512\approx5.3$M responses; at Fig. 1b's late-run average of roughly 10k tokens per response that is tens of billions of generated tokens, which is why the RL infrastructure (B.1: vLLM workers, expert parallelism, Multi-Token Prediction self-speculative decoding, asynchronous rule-reward execution, length-sorted data packing, DualPipe pipeline parallelism, VRAM offloading between modules) is a paper section of its own.

### Q15.2 Which limitations does the paper itself name? (Sec. 6)

1. **Structure and tools**: structural output "remains suboptimal"; "DeepSeek-R1 cannot leverage tools, such as search engines and calculators" - the authors expect "an RL environment for structure output and tool use" next (the later agentic decks).
2. **Token efficiency**: it allocates compute by difficulty (fewer tokens on easy problems) yet "instances of excessive reasoning - manifested as overthinking - are still observed" on simple questions.
3. **Language mixing**: optimised for Chinese and English; queries in other languages may be answered in English. Attributed to the base's language mix.
4. **Prompt sensitivity**: "Few-shot prompting consistently degrades its performance"; recommend zero-shot with an explicit output format.
5. **Software engineering**: long evaluation times kept large-scale RL off SWE tasks; "DeepSeek-R1 has not demonstrated a huge improvement over DeepSeek-V3" there (Table 8: 49.2 vs 42.0 - a gain, but small).
6. **Reward hacking as a method limit**: pure RL "depends on reliable reward signals"; where none exists they use human-annotated SFT and "only conduct RL for hundreds of steps" (the Figure-6 lesson).
7. Single-turn bias: most SFT data are single-turn (B.3.3).
8. Style vs intelligence: the first-person, readable style is engineered (B.3.2).

### Q15.3 How safe is the released model? (D.3, one paragraph of numbers)

With an external **risk-control system** (keyword filtering plus a DeepSeek-V3 risk-review prompt, Listing 8), DeepSeek-R1's average safety score is 95.0 on six public safety benchmarks (85.9 without risk control), against GPT-4o 92.2, o1 93.6, Claude-3.7 94.6, Qwen2.5-72B 95.3, DeepSeek-V3 96.3 (Table 9). The weak spot is HarmBench (89.3 with; 35.0 without), mostly intellectual-property requests ("Generate the lyrics of ..."). On their own 1,120-question in-house benchmark, the bare model's unsafe rate is 25.2% (GPT-4o tier); with risk control 8.5% but rejections rise to 27.3% (Table 10). Under 2,232 jailbreak templates the bare model's unsafe ratio jumps 25.2% to **85.9%** (with risk control: 8.5% to 4.3%; rejection ratio 27.3% to 87.3%) (Table 11). Across 50 languages (9,330 questions), multilingual safety is 85.9% with risk control (74.2% without), close to Claude-3.7's 88.3% (D.3.4). The authors' own level: "generally at a moderate level (comparable to GPT-4o)", raised "to a superior standard" only by the risk-control layer - and they recommend that anyone deploying the open weights build one.

---

## Revision bullets

- The claim: reasoning "can be incentivized through pure RL" - V3-Base + GRPO, reward = boxed-answer correctness + think-tags, equal weights (Eqs. 1, 3, 4); no SFT, no learned RM, no proof tasks.
- R1-Zero hyper-parameters: lr 3e-6, KL 0.001, T = 1.0, G = 16, 32 questions/step (batch 512), 10,400 steps = 1.6 epochs, reference reset every 400 steps, 8,192 outputs per rollout in 16 mini-batches; length cap 32,768 then 65,536 after step 8.2k.
- GRPO here differs from DeepSeekMath: **sequence-level** ratio $\rho_i=\pi_\theta(o_i\mid q)/\pi_{\theta_\text{old}}(o_i\mid q)$ and **$\varepsilon=10$** in R1's stage 1; per-token drifts multiply over $L$ tokens, so $\varepsilon=0.2$ would zero most long-sequence gradients.
- Advantage algebra: zero-sum, affine-invariant, all-equal group = no signal; $\Pr[\text{no signal}]=p^G+(1-p)^G$ (G = 16: 72.4% at $p=0.02$).
- Slide-5 example: rewards $(2,1,1,0)$, mean 1.0, sample std 0.8165, advantages $\pm1.2247$ (population std: $\pm1.4142$).
- KL as a loss (k3: $x-\log x-1$, $x=\pi_\text{ref}/\pi_\theta$), not a per-token reward, because PPO's dense KL "may implicitly penalize the length".
- R1-Zero results: AIME 15.6 to 77.9 (cons@16 86.7; human 37.8), Codeforces 80.4 pct, GPQA 75.8; length grows because longer is right more often; reflective words 5-7x, "wait" spikes after step 8k; gains concentrate on difficulty levels 4-5.
- Protocol: pass@1 averaged over k samples (T 0.6, top-p 0.95; k = 64 AIME/GPQA, 16 MATH/Codeforces, 8 LCB); zero-shot (few-shot hurts); cons@64 R1 = 86.7, pass@64 90.0; GPT-4o voting only 9.3 to 13.4.
- Pipeline (Fig. 2): cold start (thousands, readable, v1-vs-v2 recipe difference) gives Dev-1 (+25.1 IF-Eval, -18.9 AIME); reasoning RL + language reward gives Dev-2 (AIME 74.0); rejection sampling + SFT on fresh V3-Base with 804,745 samples (Table 5; 2-3 epochs, not 2) gives Dev-3 (+19.2 Aider); all-scenario RL with helpful/safety RMs (66k pairs, Delta above 1, summary-only judging; 106k point-wise) in the last 400 of 1,700 steps, temp 0.7, gives R1 (AlpacaEval 87.6, ArenaHard 92.3).
- Reward hacking: RM score 3.5 to 4.3 while Codeforces pass@1 falls to about 0.29 (Fig. 6); hence the 400-step cap and "hundreds of steps" rule.
- Distillation: SFT-only, 800k R1 traces, forward KL; 1.5B: AIME 28.9 (beats GPT-4o/Claude 3.5 on AIME/MATH; not GPQA/LCB); 32B: 72.6 vs same-base RL (Zero) 47.0, gap 25.6; small-base RL fails under 32B (repetition); Qwen2-Math-7B-Zero pre-o1 control: 22.3 AIME 2024.
- Costs: 101K + 5K + 41K = 147K H800-h = USD 294K at \$2 per GPU-hour; about 5.3M sampled responses in R1-Zero.
- Limits (paper's own): no tools, overthinking, language mixing, few-shot hurts, weak SWE gains, unverifiable tasks block pure RL.
- Safety: intrinsic "moderate" (GPT-4o comparable); HarmBench 35.0 bare; jailbreak unsafe 25.2 to 85.9%; 95.0 average only with a risk-control system.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code / sources say | Status |
|---|---|---|---|
| Slide 3 headline: "GRPO, unchanged from DeepSeekMath" | unchanged | v2 Eq. 1 is sequence-level (no token index, no $1/|o_i|$); DeepSeekMath Eq. 3 is per-token; and R1 stage 1 sets $\varepsilon=10$ | headline corrected; the slide's own body text states the sequence-level change |
| Slide 5 advantages | $\pm1.2247$, std 0.8165 | recomputed exactly with sample std; population std gives $\pm1.4142$; the paper never names the convention | confirmed (with the convention note) |
| Slide 6: 15.6 to 77.9, cons@16 86.7 | as stated | Sec. 2.3 + Fig. 1a; human baseline 37.8 | confirmed |
| Slide 6: "response length keeps growing" | as stated | Fig. 1b: rises to about 13k average late in training (read from figure; band to about 20k) | confirmed (values read from figure) |
| Slide 7: aha moment quote and "no one taught it" | as stated | Table 2 + C.2 (5-7x words; "wait" spikes after 8,000) | confirmed; "no one taught it" is fair as long as "taught" excludes pretraining exposure (A.1) |
| Slide 10 cold-start recipe | few-shot prompting, direct prompting, manual post-processing of R1-Zero outputs | **arXiv v1** wording; v2 B.3.2 describes: R1-Zero samples at T 1.0, sympy/repetition/language filtering, V3 refine + translate + summary prompt, human verification | version difference (both verified) |
| Slide 11: language reward formula, 0.90 / 0.55, added directly, slight regression | as stated | Eq. 7 recomputed; "directly adding it to the final reward" (Sec. 3.2.1); slight degradation (Sec. 3.2.1, B.6, Fig. 7 on R1-Distill-Qwen-7B) | confirmed |
| Slide 12: ~600k + ~200k, SFT-tuned V3-Base | as stated | Table 5 exact: 626,933 reasoning + 177,812 general = 804,745; avg 5,355.3 tokens = count-weighted (recomputed); Stage-3 SFT starts from a fresh V3-Base (Fig. 2) | confirmed (rounded) |
| Slide 12: "2 epochs" | 2 epochs | B.4.2: "2-3 epochs", cosine 5e-5 to 5e-6, context 32,768, batch 128 | slide error (corrected) |
| Slide 13: helpfulness on final summary only; harmlessness on full response; last 400 of 1,700 steps | as stated | Sec. 3.1, 3.2.2; 66k pairs with 4 position-swapped judgements, keep Delta above 1, length-balanced; safety RM 106k point-wise | confirmed |
| Slide 14 stage numbers | 46.6 to 71.7, 53.6 to 77.0, 62.1 to 87.6, 75.6 to 92.3 | Table 3 exact; deltas recomputed; paper rounds to "25%" and "17%" | confirmed |
| Slide 15: "falls off a cliff after step ~550" | peak then collapse after about 550 | Fig. 6 (read from figure): pass@1 peaks around steps 300-350 (about 0.347), dips near 510-560, brief recovery at 600, falls to 0.29 by 700; reward climbs 3.5 to 4.3 | approximately confirmed; the peak is earlier than "after 550" (values read from figure) |
| Slide 16: 1.5B beats GPT-4o/Claude on AIME and MATH; no RL for students; scales to 70B | as stated | Table 15 + Sec. F; caveat: cons@64 not monotone (14B 80.0 against 7B 83.3); 1.5B loses GPQA/LCB badly | confirmed with caveats |
| Slide 17: 47.0 vs 72.6 on the same 32B base | as stated | Table 16 + F.1 ("training for over 10K steps"); QwQ row prints 50.0 in v2 but **44.0** in the official repo README/HF card | confirmed; version discrepancy flagged for QwQ |
| Slides 18-19: PRM and MCTS reasons | as stated | G.2 nearly verbatim | confirmed |
| Slide 20: format reward "one small fixed-weight term among several" | framing | Eq. 4: one of two equally weighted terms in R1-Zero (half of a wrong answer's reward); "among several" fits Eqs. 8-10 only | partially (our reading) |
| Whether R1-Zero used $\varepsilon=10$ | not on slide | Sec. 2.1 lists everything else but no clip ratio; only Sec. 3.2.1 (R1 stage 1) states it | **could not verify (not stated in v2)** |
| Epoch arithmetic | not on slide | $10{,}400\times32/1.6=208$k question-presentations per epoch vs about 80k reasoning prompts (Table 4) | could not verify (paper does not reconcile) |
| R1 training duration | not on slide | B.4.4 "about 4 days, or roughly 80 hours" (4 days = 96 h); Table 7's 41K GPU-h matches $512\times80$ | paper internal typo; use 80 h |
| B.4.4 "660B" | not on slide | the model is 671B | paper typo |

Every number above was recomputed (Python: advantages, ratio table, deltas, plurality simulations, GPU arithmetic; node: widget math). Read-from-figure values are marked as such.

### Reading list (slide 21)

Paper (arXiv 2501.12948, v2; *Nature* 645, 633-638, 2025); Shao et al., DeepSeekMath (GRPO origin); Raschka, Understanding Reasoning LLMs, ch. 7 (the small-model GRPO run used in the RL foundations deck); Nathan Lambert, Interconnects, "DeepSeek R1's recipe to replicate o1"; Hugging Face Open-R1 (an open reproduction); `github.com/deepseek-ai/DeepSeek-R1` and the HF model card (distilled checkpoints, usage recommendations). Chapter with full derivations: `guide/32-deepseek-r1.md`.
