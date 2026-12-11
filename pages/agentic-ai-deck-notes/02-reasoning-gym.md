# Reasoning Gym: endless, checkable tasks for reinforcement learning (a question-driven lesson)

Deck: `slides/rl-env-case-studies_reasoning-gym.pdf` (31 slides). Main sources: the **Reasoning Gym paper** (Stojanovski et al., NeurIPS 2025 Datasets and Benchmarks, arXiv 2505.24760 v2) and the **official repository** `open-thought/reasoning-gym` (code and GALLERY.md, checked 7 Dec 2026). Background papers are named where used (GRPO: DeepSeekMath; guide chapters 30-32).
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*.
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lesson: [01-bert-gpt-and-von](01-bert-gpt-and-von.md). Full derivations: `guide/50-reasoning-gym.md`.

---

## 0. The flow of the deck

One problem drives the whole deck: **reinforcement learning on reasoning needs a huge supply of tasks that a computer can grade.** Reasoning Gym supplies them by *generating* tasks with code and *grading* answers with code.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar2" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar2)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">fixed datasets: costly,</text><text x="105" y="100">noisy, memorised,</text><text x="105" y="118">saturated</text>
<text x="325" y="62" font-weight="bold">2. The library</text><text x="325" y="82">generator + verifier</text><text x="325" y="100">difficulty dial</text><text x="325" y="118">curricula and mixes</text>
<text x="545" y="62" font-weight="bold">3. Measure</text><text x="545" y="82">zero-shot benchmark</text><text x="545" y="100">easy vs hard cliff</text><text x="545" y="118">reasoning vs general</text>
<text x="760" y="62" font-weight="bold">4. Train and extend</text><text x="760" y="82">GRPO on a 3B model</text><text x="760" y="100">transfer, limits</text><text x="760" y="118">write your own task</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: supply of tasks, then control of difficulty, then proof it helps, then how to build more.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3 (fixed-data problems), 4-5 (generate and check), 6 (as an RL environment), 11-12 (code and grader), 13-14 (difficulty, curriculum), 15 (mixing), 17-18 (benchmark), 20-23 (training, transfer), 24 (limits), 27-28 (exercise, write a task) | full sections with questions |
| EXAMPLE | 8-10 (three tasks), 29 (Indic ideas) | "try it" blocks and one table |
| REFERENCE | 1, 2 (outcomes), 7 (task counts), 16 and 19 and 26 (dividers), 25 (repo), 30 (discussion), 31 (links) | answered or listed at the end |

### Background box: words you need first

- **Reinforcement learning (RL)**: a model tries answers, receives a **reward** (a score), and changes itself so high-reward answers become more likely.
- **RLVR** (RL with *verifiable* rewards): the reward comes from a program that checks the answer, not from a person or a learned judge.
- **GRPO**: the RL method used here. For each prompt the model writes a group of $G$ answers; each answer's **advantage** is its reward compared with the group: $\hat A_i=(R_i-\bar R)/\sigma_R$. Answers better than the group average are pushed up. (See guide chapter 30-31.)
- **Rollout**: one answer the model writes for one task.
- **Zero-shot**: asking a model to do a task with no examples and no extra training.
- **Held-out**: not used in training, only for testing.
- **Transfer**: training on some tasks improves other tasks.

---

## 1. Why do we need generated tasks? (slides 3-5)

### Q1.1 What is RLVR, and why does it need so many tasks?
The paper opens (Sec. 1) with the point: "the success of RLVR hinges critically on the availability of high-quality training data." RL learns by trying, so it needs many different prompts with reliable rewards. The paper names the bottleneck: data comes from "expensive human-curated question-answer pairs" or from "internet-scraped content that is neither sustainable nor reliable".

### Q1.2 What is wrong with a fixed dataset? (slide 3)

| Problem | Meaning | Paper support |
|---|---|---|
| Cost | People must write every question and answer | Sec. 1: "expensive human-curated" data |
| Quality | Scraped web data has errors | Sec. 1 and Sec. 6: internet-scraped benchmarks "are often erroneous" |
| Memorisation | The model learns the answers, not the method | Sec. 1: generated data "eliminates memorization concerns" |
| Saturation | A benchmark that models solve no longer shows progress | Sec. 2: benchmarks "fixed in size, quickly memorized, or too noisy" |

### Q1.3 What is the proposed fix? (slides 4-5)
Do not store tasks. **Generate** them with code, and **check** every answer with code. The paper states three design principles (Sec. 2):

- **(P1) Algorithmic verifiability.** "Every task admits automatic verification and requires no human judgment."
- **(P2) Large solution spaces.** "Tasks are designed with expansive solution spaces, rewarding generalizable strategies above overfitting and mitigating reward hacking."
- **(P3) Parametric difficulty control.** "Configurable parameters systematically control problem characteristics, enabling dynamic curricula."
Scale: "over 100" generators (paper); 105 in the current repo (slide 7, see the checks at the end).

The same pieces form one closed learning loop. The gold answer goes only to the verifier; the model sees the question.

<svg viewBox="0 0 860 285" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13" role="img" aria-label="Reasoning Gym generates a question and gold answer. The model answers the question. A verifier compares the answer with gold and sends a reward to GRPO, which updates the model.">
<defs><marker id="rg-loop-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="25" y="30" width="150" height="65" rx="8"/><rect x="245" y="30" width="160" height="65" rx="8"/><rect x="475" y="30" width="160" height="65" rx="8"/><rect x="685" y="30" width="150" height="65" rx="8"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="475" y="170" width="160" height="65" rx="8"/><rect x="245" y="170" width="160" height="65" rx="8"/><rect x="25" y="170" width="150" height="65" rx="8"/></g>
<g text-anchor="middle" fill="#222"><text x="100" y="57" font-weight="bold">Config + seed</text><text x="100" y="77">difficulty; repeatability</text><text x="325" y="57" font-weight="bold">Generator</text><text x="325" y="77">writes question + gold</text><text x="555" y="53" font-weight="bold">Task</text><text x="555" y="73">question to model</text><text x="555" y="89">gold kept for verifier</text><text x="760" y="57" font-weight="bold">Policy model</text><text x="760" y="77">writes one rollout</text><text x="555" y="197" font-weight="bold">Verifier</text><text x="555" y="217">answer + gold → score</text><text x="325" y="197" font-weight="bold">Reward</text><text x="325" y="217">0 to 1, by code</text><text x="100" y="197" font-weight="bold">GRPO update</text><text x="100" y="217">compare the group</text></g>
<g stroke="#555" fill="none" marker-end="url(#rg-loop-arrow)"><path d="M175,62 L243,62"/><path d="M405,62 L473,62"/><path d="M635,62 L683,62"/><path d="M760,95 L760,202 L637,202"/><path d="M555,95 L555,168"/><path d="M475,202 L407,202"/><path d="M245,202 L177,202"/><path d="M100,170 L100,135 L760,135 L760,97"/></g>
<text x="760" y="123" text-anchor="middle" fill="#666">answer</text><text x="430" y="127" text-anchor="middle" fill="#666">next group of tasks</text>
</svg>

### Q1.4 What is a generator, a config and a seed? (slides 6 and 11)

- A **generator** is a program that makes one task: a question and its correct answer.
- A **config** holds the settings (for example the largest number of animals).
- A **seed** is a number that fixes the random choices. Item number $i$ is built from `Random(seed + i)`, so the same seed and index always give the same task. A new seed gives new tasks.

```python
import reasoning_gym as rg
data = rg.create_dataset("leg_counting", size=10, seed=42)
x = data[0]
print(x["question"], x["answer"])
score = data.score_answer(answer=reply, entry=x)
```

Seen as an RL environment (slide 6):

| Part of an RL environment | In Reasoning Gym |
|---|---|
| Task set | generator + config + seed |
| Harness (tools, turns) | none: one prompt, one answer |
| State | none |
| Grader | `score_answer(answer, entry)`, a number from 0 to 1 |
| Reset | a new seed gives a new task |

This is the simplest environment: one turn, no tools. Later decks (SWE-Gym, ART-E) add turns and tools.

### Q1.5 Try it: three tasks (slides 8-10)
All three answers were checked by computer.

| Task (group) | Question, short | Answer | Check |
|---|---|---|---|
| `leg_counting` (arithmetic) | 3 sea slugs, 12 deer, 2 giraffes, 11 elephants: total legs? | 100 | $0\cdot3+4\cdot12+4\cdot2+4\cdot11=100$ |
| `knights_knaves` (logic) | Zoey: "Riley is a fool." Riley: "Zoey is a sage or Riley is a sage." | Zoey fool, Riley sage | all four cases tried; only this one is consistent |
| `maze` (games) | `>` wall, `e` passage, from `3` to `z` | 6 steps | breadth-first search gives 6 |

### Q1.6 How "infinite" is the data really? (an honest check)
The paper says generation "eliminates memorization concerns by ensuring that no two generated instances are identical" (Sec. 1). That depends on $M$, the number of different tasks one setting can make, compared with $N$, the number drawn for training.
Expected number of distinct tasks: $M\big(1-(1-1/M)^N\big)$. Chance of at least one repeat: about $1-\exp\!\big(-N(N-1)/2M\big)$.
Example: `prime_factorization` with numbers up to 1000 has only $M=999$. With $N=20{,}000$ draws (the size in the paper's training config), nearly all tasks repeat and the test item has almost surely been seen. A large generator such as `spiral_matrix` ($M\approx10^9$) hardly repeats. So choose settings where $M\gg N$.

> *Interactive widget `rg-space` is in the HTML version.*

**Takeaway:** a generator turns "write more data" into "write one program". Three rules make it work: code checks answers, the solution space is big, difficulty can be set.

---

## 2. The grader: what does a reply score? (slide 12)

### Q2.1 How does the library grade an answer?
The default rule (`score_answer` in the repo): if the reply equals the gold answer the score is 1; else if the gold answer appears inside the reply the score is $\dfrac{\text{length of answer}}{\text{length of reply}}$; else 0.

| Reply (gold 100) | Calculation | Score |
|---|---|---:|
| `"100"` | exact | 1.0 |
| `" 100"` | 3/4 | 0.75 |
| `"100 legs"` | 3/8 | 0.375 |
| `"The answer is 100"` | 3/17 | 0.176 (slide rounds to 0.18) |
| `"101"` | not inside | 0.0 |

> *Interactive widget `rg-grader` is in the HTML version.*

### Q2.2 Is partial credit not unfair? Can a model cheat it? (discussion question 1)
Yes, it can be gamed. A reply "99 100 101" scores $3/11=0.27$ and "100 100" scores $3/7=0.43$, both above a wrong answer's 0. This is why you **extract the final answer first** (for example from `<answer>` tags) and then score it, and why the training reward keeps exact correctness at 1.0 and any format credit small.
Other graders are not strings. Knights and knaves accepts either order of names. Countdown and puzzle24 parse and evaluate the submitted expression, so any valid expression that reaches the target counts. Games like Rush Hour or Rubik's cube replay the move list and accept any valid solution. That is what principle P2 ("large solution spaces") means: many right answers, so the model must learn a method.

---

## 3. Difficulty, curricula and mixes (slides 13-15)

### Q3.1 What is the difficulty dial? (slide 13)
Each generator has settings that change how hard a task is, while the code stays the same. Example (`leg_counting`): easy = `max_animals=2, max_instances=3` ("3 dogs, 1 wasp"); hard = `max_animals=20, max_instances=50` (17 kinds of animal and big counts).

### Q3.2 What is a curriculum, and what rule does the paper use? (slide 14)
A **curriculum** is a ladder of settings from easy to hard: learn simple cases first. In the library, `create_curriculum` builds the ladder and `increment_attr_level` moves one attribute up one level. 102 of the 105 tasks ship one.
Paper Sec. 5: "starting with the easiest level and progressively increasing the difficulty when performance exceeds 70% over 20 training steps", compared with "fixed difficulty, sampling uniformly from all difficulty levels". Code detail (repo trainer): it can also *demote* a task when its success rate falls under a failure threshold (0.10 in the example config); the paper text describes only promotion.

### Q3.3 Why does difficulty matter for GRPO? (the maths behind slide 27)
GRPO compares answers inside a group. If all $G$ answers get the same reward, every advantage is zero and that prompt teaches nothing. With success probability $p$ per answer and $G=8$:
$$P_{\text{zero}}(p)=p^G+(1-p)^G$$

| $p$ | 0.05 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| $P_{\text{zero}}$ | 0.663 | 0.430 | 0.058 | 0.008 | 0.058 | 0.430 |

Tasks too hard ($p$ near 0) or too easy ($p$ near 1) give no learning signal. The best zone is about 20% to 60% pass rate, where $P_{\text{zero}}\le 0.17$. This is the reason difficulty control is a requirement, not a nicety.

> *Interactive widget `zero-signal` is in the HTML version.*

### Q3.4 Does the curriculum help? (paper Table 5)
Spell Backwards (accuracy by word length), with and without curriculum, Qwen2.5-3B:

| Length | Baseline | Fixed difficulty (uniform) | Curriculum |
|---:|---:|---:|---:|
| 4 | 12.00 | 30.00 | 70.67 |
| 6 | 3.33 | 10.67 | 30.00 |
| 8 | 0.00 | 1.13 | 3.37 |
| 10 | 0.00 | 0.01 | 0.01 |

The same pattern holds for Mini Sudoku and Count Primes. Reading it carefully:

- The curriculum is never worse. At length 10 both are 0.01, so the paper's "all environments and difficulty levels" is true only as "not worse".
- Count Primes never moved past level 1, yet the curriculum still beat uniform sampling. So the gain comes from **concentrating on a level the model can learn**, not from climbing.
- Paper typo: the text says "+26.27%" for Count Primes; Table 5 gives $30.67-4.00=26.67$.
- The authors' caveat: the benefit "may be more limited in environments where progression paths are ambiguous or difficult to formalize".

### Q3.5 What is a task mix? (slide 15)
A **composite** dataset combines several tasks with weights. Each item records its source so the right grader scores it. Detail from the code: each item chooses its source **independently** with probability proportional to its weight; the slide's "4 and 2" is just one draw of size 6 (expected $6\cdot2/3=4$ and 2).

> *Interactive widget `rg-mix` is in the HTML version.*

---

## 4. How good are current models? (slides 17-18)

### Q4.1 What is the benchmark test?
The authors run frontier models **zero-shot** (no training on these tasks) on generated tasks at fixed "easy" and "hard" settings (Sec. 3, Figs. 2-3, Tables in App. A.4-A.5). The score is the average over all tasks.

### Q4.2 What are the results?
Hard settings, zero-shot, average over all tasks (Fig. 3a):

| Model | Type | Score |
|---|---|---:|
| o3-mini | reasoning | 63.5% |
| DeepSeek-R1 | reasoning | 59.5% |
| Grok 3 Mini | reasoning | 55.1% |
| Llama 4 Maverick | general | 41.5% |
| Claude 3.5 Sonnet | general | 40.3% |
| Gemma 3 27B | general | 20.3% |

The paper (Sec. 3.1): "This 22% gap between the best reasoning and non-reasoning model" ($63.5-41.5$) suggests that RLVR "unlocks a step change in capabilities". Reasoning models are those trained with RL to think step by step.
Caution (not on the slide): QwQ-32B is also a reasoning model but scores close to the general models (about 40.5, read from a figure). So "reasoning-trained" alone does not guarantee a high score.

### Q4.3 What is the "difficulty cliff"?
Drop in score, in points, going from easy to hard settings (Fig. 3b):

| Category | o3-mini | DeepSeek-R1 |
|---|---:|---:|
| Code | -71.9 | -61.8 |
| Graphs | -33.8 | -29.6 |
| Geometry | -33.1 | -11.8 |
| Algorithms | -25.6 | -27.9 |

Meaning: doing well on small cases does not mean the model has a general method. The paper's headline "algorithmic 28%, code 62%, graphs 30%" uses the DeepSeek-R1 column. Weak models show smaller drops only because they were already near zero on the easy settings (a floor effect, not robustness).

---

## 5. Does training on these tasks help? (slides 20-23)

### Q5.1 What exactly was trained? (slide 20)
**Model:** Qwen2.5-3B-Instruct. **Method:** GRPO (the verl trainer). **Reward:** $R=1.0\cdot v+0.2\cdot f$, where $v$ is the verifier score and $f=1$ if the answer is in the required `<think>`/`<answer>` format. So $R\in[0,1.2]$.

| Case | $v$ | $f$ | $R$ |
|---|---|---|---|
| correct, good format | 1 | 1 | 1.2 |
| wrong, good format | 0 | 1 | 0.2 |
| correct, bad tags | 1 | 0 | 1.0 |

Settings from the paper's appendix: 8 answers per prompt, 32 prompts per step, learning rate $10^{-6}$, 500 steps, KL coefficient 0.001. Cost: about **1,500 A6000 GPU hours** for all experiments; three runs each, evaluated on 50 problems. The result tables report **accuracy only** (not the format reward).
Not settled: whether every run used the extra "length" reward listed in the appendix (few repo configs include it).
"Acc@3": the paper's table captions use this label without defining it in the text. Our reading: accuracy on 50 problems averaged over the three runs. Treat the exact meaning as unconfirmed.

### Q5.2 Does training on one category help the same category? (slide 21)
The paper (Sec. 4.1) trains on a mix of tasks in a category and tests on a **held-out task from the same category** (the slide says "category"):

| Category | Before | After | Change |
|---|---:|---:|---:|
| Algebra | 5.0 | 16.7 | +11.7 |
| Algorithmic | 52.3 | 59.7 | +7.4 |
| Arithmetic | 89.7 | 96.0 | +6.3 |
| Cognition | 40.3 | 42.3 | +2.0 |
| Games | 0.0 | 3.3 | +3.3 |

Mean gain 6.1 points. Arithmetic starts near the ceiling; the paper uses it as a control ("improvements reflect genuine learning rather than artifacts"). Part of the early reward rise is also the model learning the answer format (Fig. 4 caption). The Games gain of 3.3 is about 5 right answers out of 150 attempts, so it is weak evidence.

### Q5.3 Does training on one category help a different one? (slide 22)
Paper Table 2 (sparse: not every pair was run):

| Trained on | Tested on | Before | After | Change |
|---|---|---:|---:|---:|
| Algorithmic | Algebra | 23.83 | 52.89 | +29.1 |
| Algorithmic | Geometry | 0.83 | 23.17 | +22.3 |
| Games | Algebra | 23.83 | 45.61 | +21.8 |
| Algebra | Arithmetic | 29.56 | 46.14 | +16.6 |
| Logic | Cognition | 11.62 | 24.94 | +13.3 |
| Algebra | ARC | 6.49 | 4.18 | -2.3 |

**Why might skills transfer?** The paper reports the effect and does not prove a cause. Plausible reasons (our reading, not the authors' claim): algebra and algorithmic tasks share step-by-step symbolic procedures; and part of the gain may be format learning (geometry starts at 0.83, so learning to write a clean answer alone can move it). **Why not ARC?** ARC needs visual pattern induction written as text grids, which these procedures do not cover (discussion question 2: a plausible explanation, not proven).
Note: baselines differ between Table 1 and Table 2 (for example algebra 5.0 and 23.83), so different held-out tasks or settings were used; the paper does not spell this out.

### Q5.4 Does it help on real benchmarks? (slide 23)
Qwen2.5-3B trained on the "RG-Math" mix (algebra, arithmetic, geometry):

| Benchmark | Before | After | Change |
|---|---:|---:|---:|
| MATH | 48.5 | 58.2 | +9.7 |
| Big-Bench Hard | 8.7 | 16.3 | +7.7 |
| GSM8K | 76.2 | 76.7 | +0.5 |

All three match the paper. **Why did GSM8K barely move?** The base model is already strong there (our reading: near its ceiling; the change is within the benchmark's own error bars). **Caution on BBH:** a baseline of 8.7% is very low for a 3B model, so part of the +7.7 may simply be better answer formatting (our hypothesis, not the authors' claim).

---

## 6. What are the limits? (slide 24, discussion questions 3-4)

| Limit | Meaning | Paper support |
|---|---|---|
| Templates | The model may learn solution templates, not robust strategies | Sec. 3.2: competence breaks as size grows |
| Spatial tasks | Text-encoded visual puzzles stay hard; games training plateaued early | Sec. 1 and 4 |
| Saturation | Basic arithmetic is nearly solved; hard algorithms are not | Sec. 3 |
| Realism | One turn, text only, no tools | Sec. 7 (limitations) |

Is learning a template bad (question 3)? It is fine when the task family really repeats. It is bad when the template fails on new sizes, and the cliff in Section 4.3 suggests it often does.

---

## 7. Build your own task (slides 25-29)

### Q7.1 Find the learning zone (exercise, slide 27)
Steps: pick one task; make 50 easy and 50 hard tasks; ask a small model for each answer inside answer tags; extract and score the answers; compare pass rates; keep settings with a **20% to 60%** pass rate. Why that range? From Q3.3, $P_{\text{zero}}\le 0.17$ there. Error bar: from 50 tasks the pass rate has error about $\sqrt{p(1-p)/50}\approx 0.07$ at $p=0.5$.

### Q7.2 What does the GST-invoice generator do? (slide 28)
It (1) seeds a random generator with `seed + idx`; (2) draws price (50-900), quantity (1-5) and GST rate (5 or 18); (3) computes $\text{total}=\text{price}\times\text{qty}\times(1+\text{rate}/100)$ rounded to 2 places; (4) returns question, answer string and metadata; `register_dataset` publishes it by name.
Worked check: price 500, quantity 3, rate 18% gives $500\cdot3\cdot1.18=1770.00$, answer string `"1770.00"`. With the default grader the reply `"1770"` would score 0, so a numeric custom `score_answer` is kinder.

### Q7.3 Which Indic tasks fit? (slide 29)
Lakh and crore sums ("2.5 lakh + 80 hazaar"), kinship puzzles (mausi, chacha, bua), shortest train connections on a generated timetable, Devanagari-Roman conversion with one fixed scheme. All have a checkable answer and a size knob, which is the test for a good RLVR task (question 4).

### Reading list (slides 25 and 31)
Paper (arXiv 2505.24760); GitHub repo and `GALLERY.md`; repo folders `examples/trl`, `examples/unsloth`, `examples/verifiers`, `training/` (the paper's verl runs), `eval/`; `pip install reasoning-gym`.

---

## Revision bullets

- RLVR needs many tasks with reliable rewards; a generator plus a verifier gives both. Three principles: verifiable (P1), large solution spaces (P2), tunable difficulty (P3).
- Task = generator + config + seed; item $i$ uses `Random(seed+i)`. No harness, no state: one prompt, one answer.
- "Infinite" needs $M\gg N^2$ for no repeats; small generators repeat heavily.
- Default grader: exact = 1; substring gives $|a|/|y|$; else 0. Extract the answer first.
- Curriculum: promote above 70% over 20 steps; Table 5: curriculum never worse (tie at length 10).
- $P_{\text{zero}}=p^G+(1-p)^G$; aim for 20-60% pass rate.
- Zero-shot, hard settings: o3-mini 63.5, R1 59.5, Grok 3 Mini 55.1, Maverick 41.5, Claude 3.5 40.3, Gemma 3 27B 20.3; gap 22 points.
- Cliff, easy to hard: code -71.9 / -61.8, graphs -33.8 / -29.6, geometry -33.1 / -11.8, algorithms -25.6 / -27.9.
- Training: Qwen2.5-3B-Instruct, GRPO, $R=1.0v+0.2f$, about 1,500 A6000 hours, three runs, 50 test problems.
- In-category gains small and noisy (mean +6.1); transfer: algorithmic to algebra +29.1, to geometry +22.3; ARC -2.3.
- External: MATH 48.5 to 58.2, BBH 8.7 to 16.3, GSM8K 76.2 to 76.7.
- Limits: templates, spatial tasks, saturation, one turn and no tools.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / repo says | Status |
|---|---|---|---|
| Task count | 105 in 12 groups; 102 with a curriculum | paper: "over 100" and Table 6 lists 102; repo GALLERY.md lists 105 | slide matches the current repo |
| Composite mix | result 4 and 2 | each item drawn independently by weight | slide shows one draw |
| Curriculum | adaptive beats fixed | Table 5 agrees, with one tie (length 10) | confirmed, small caveat |
| Count Primes gain | (not on slide) | text 26.27, Table 5 gives 26.67 | paper typo; use 26.67 |
| Partial credit | 1, 0.75, 0.375, 0.18 | repo code: 1, 3/4, 3/8, 3/17 = 0.176 | confirmed |
| Slide 17, 18, 21, 22, 23 numbers | as listed | match Fig. 3 and Tables 1-3 | confirmed |
| Slide 21 "category" | train and test in same category | test is a held-out task of the same category | clarified |
| Curriculum demotion | not on slide | repo can demote; paper describes promotion only | confirmed in code |
| QwQ-32B (about 40.5) | not on slide | only in a figure | could not verify in text |
| Length reward; "Acc@3" definition | not on slide | not settled in the paper text | could not verify |
| NeurIPS 2025 spotlight | spotlight | arXiv comment says spotlight; NeurIPS page lists a poster | spotlight claim partly confirmed |

Every toy number was recomputed (maze by search, riddle by checking all cases, scores and probabilities in Python).
