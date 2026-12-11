# GEPA: reflective prompt evolution can outperform RL (a question-driven lesson)

Deck: `slides/self-improving-agents_gepa-slides.pdf` (18 slides). Main source: the **GEPA paper** (Agrawal et al., ICLR 2026 oral, arXiv 2507.19457 v2, 96 pages; page, section, figure and table numbers below are from v2). Also used: the official repository `github.com/gepa-ai/gepa`, the DSPy documentation of `dspy.GEPA`, and the verified chapter `guide/60-gepa.md` (math and errata, checked 7 Dec 2026). GRPO background: DeepSeekMath (guide chapters 30-31).
Rule: the paper decides what is true. The slides decide only the order of study. Slide-only claims are marked *slide-only (unverified)*. Explanations that are our own and not in a source are marked "our reading".
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART-E](03-art-e-email-agent.md).

---

## 0. The flow of the deck

One question drives the deck: **if every rollout of an AI system is already text, why squeeze it into one number and then change weights?** GEPA keeps the weights frozen, lets a language model *read* the traces, and rewrites the prompts.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar6" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar6)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The gap</text><text x="105" y="82">compound AI system</text><text x="105" y="100">RL and prompt search</text><text x="105" y="118">learn from one score</text>
<text x="325" y="62" font-weight="bold">2. The idea</text><text x="325" y="82">read the trace, rewrite</text><text x="325" y="100">one prompt (reflection)</text><text x="325" y="118">weights stay frozen</text>
<text x="545" y="62" font-weight="bold">3. The machinery</text><text x="545" y="82">loop, 3-task test</text><text x="545" y="100">Pareto selection, merge</text><text x="545" y="118">budget: mostly validation</text>
<text x="760" y="62" font-weight="bold">4. Proof and limits</text><text x="760" y="82">6 tasks, 2 models</text><text x="760" y="100">vs GRPO, MIPROv2</text><text x="760" y="118">ablations, critique</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: scalar is too thin, so use language, so keep diverse candidates, so check what it costs.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3-5 (problem, gap, thesis), 6-8 (three ingredients, loop, reflective mutation), 9 (Pareto), 10 (merge), 11-13 (setup, results, three numbers), 15 (limits) | full sections with questions |
| EXAMPLE | 9 (toy A, B, C table), 14 (HotpotQA second-hop prompt) | "try it" blocks inside Sections 2 and 3 |
| COMPARE | 2 (course arc), 12 (restates 13's claim as a table) | one table in Section 5 |
| REFERENCE | 1 (title), 16 (discussion), 17 (lab), 18 (next lecture) | answered in Sections 7 and 8, or listed |

### Background box: words you need first

- **LLM module**: one kind of LLM call inside a program, with its own prompt (for example "write the second search query").
- **Compound AI system**: a program that chains several LLM calls and tools (search, code runner) with ordinary code.
- **Prompt (instruction)**: the text that tells a module what to do. GEPA edits instructions only.
- **Rollout**: one run of the whole system on one task, plus one score from the metric. The paper counts cost in rollouts.
- **Metric** $\mu$: a function that scores an output between 0 and 1 (exact match, F1, pass rate).
- **Trace**: the text a rollout produced: reasoning, tool calls, outputs. **Evaluation trace**: the text the grader produced on the way to the score (for example a compiler error).
- **Reflection**: asking an LLM to read traces and say what went wrong.
- **GRPO**: RL method. It samples a group of answers per prompt; advantage $\hat A_i=(R_i-\bar R)/\sigma_R$. It changes weights. (Guide chapters 30-31.)
- **LoRA**: a way to train a small add-on instead of all weights.
- **MIPROv2**: a prompt optimizer that searches instructions and few-shot examples with Bayesian optimisation.
- **Few-shot demonstration**: a worked example placed inside the prompt.
- **Pareto front**: the candidates that no other candidate beats on every task. **Dominated**: beaten or tied everywhere, and better somewhere.
- **Minibatch**: the few training tasks used for one quick test.
- **Held-out test set**: tasks used only for the final score.

---

## 1. The problem and the thesis (slides 3-5)

### Q1.1 What is a "compound AI system", and what exactly is being optimised?
Paper Sec. 2 defines it formally: $\Phi=(M,C,\mathcal X,\mathcal Y)$ with modules $M_i=(\pi_i,\theta_i,\mathcal X_i,\mathcal Y_i)$. Here $\pi_i$ is the module's prompt, $\theta_i$ its weights, $C$ the control flow (ordinary code), and $\mathcal X,\mathcal Y$ the input and output schemas. For a task $(x,m)$ ($m$ = gold answer, rubric or tests) the system outputs $y=\Phi(x)$ and the metric scores it. The goal is Eq. (1):
$$\langle\Pi^*,\Theta^*\rangle_\Phi=\arg\max_{\langle\Pi,\Theta\rangle}\ \mathbb E_{(x,m)\sim\mathcal T}\big[\mu(\Phi(x;\langle\Pi,\Theta\rangle),m)\big].$$
In words: pick prompts and weights that give the best average score on the task distribution. The paper writes both $\Pi$ and $\Theta$ on purpose, so that GEPA (changes $\Pi$, $\Theta$ frozen) and GRPO (changes $\Theta$, $\Pi$ fixed) solve the *same* problem in different parameter spaces.

### Q1.2 Why is the budget part of the problem? (Eq. 2)
Eq. (2) adds the constraint "number of rollouts $\le B$". A rollout may call tools, a big model, or a slow grader, so it is costly. The paper names the question: "How do we extract maximal learning signal from every expensive rollout". The unit is the rollout, not tokens or dollars (our reading of how the paper counts). Intro (Sec. 1): GRPO work "typically require[s] tens of thousands of rollouts", and some applications cannot touch weights at all (closed models).

### Q1.3 Why can a prompt be optimised without gradients?
- A prompt is a string. There is no derivative of the score with respect to a string, so gradient descent does not apply directly.
- But Eq. (1) needs only one thing from the system: the ability to **run it and score it**. Then any loop that *proposes* a new prompt and *keeps it if the score improves* is a valid optimiser. That is evolutionary search: mutate, evaluate, select.
- GEPA replaces random mutation with a **language-model edit** that is guided by evidence (the traces). The paper (Sec. 3): "GEPA evolves only the set of prompts", while the weights stay fixed.
- Because only run-and-score is needed, it works on closed models. Table 2 runs it on GPT-4.1 mini, where GRPO is impossible.
- Earlier text-based optimisers exist (Sec. 6): TextGrad "backpropagates textual feedback", MIPROv2 uses Bayesian search, Trace uses execution traces. GEPA adds per-module reflection with environment feedback plus Pareto selection.

### Q1.4 What does a scalar reward throw away? (slide 4)
Intro (Sec. 1): a rollout can be serialised into "nothing but the instructions of each LLM module", the reasoning chains and the tool calls, and the inner workings of the reward function such as compiler errors, "before they are collapsed into scalar rewards". GRPO keeps one number per rollout. The slide says "0.0 or 1.0"; in the paper the metric is any value in $[0,1]$, but for pass/fail tasks the point stands (see the checks table).
Two consequences you can compute:

- A binary reward carries at most $H(p)\le1$ bit per rollout (our reading). At $p=1/8$ it is $0.544$ bits.
- If all rewards in a group are equal, every advantage is 0 and the group teaches nothing.

> *Interactive widget `gepa-feedback` is in the HTML version.*

Try it: set $G=8$, $k=1$. One correct rollout gets advantage $+2.475$, each wrong one $-0.354$ (sample standard deviation). Now set $k=0$: the advantages vanish, yet the text still names each mistake.

### Q1.5 How often is a GRPO group wasted? Why does that matter here?
In the paper's GRPO runs the group size is 12 (App. E.4). With binary rewards and success rate $p$, a group is useless with probability $p^G+(1-p)^G$. For $G=12$ (computed): $p=0.42$ gives $0.0015$, $p=0.1$ gives $0.282$, $p=0.05$ gives $0.540$. On a hard task, more than half of GRPO's rollouts can carry no gradient (our illustration with a binary reward; the paper's metrics are not always binary).

> *Interactive widget `zero-signal` is in the HTML version.*

### Q1.6 What is the thesis? (slide 5)
Abstract: "the interpretable nature of language often provides a much richer learning medium" than policy gradients from sparse scalar rewards. So: let an LLM **read** the trace and **rewrite** the prompt. The paper calls the reading step **implicit credit assignment** (Sec. 3): the LLM works out which module and which decision caused the failure. GRPO must find this out statistically over many rollouts.

---

## 2. The loop and reflective mutation (slides 6-8, 14)

### Q2.1 What does one round of GEPA do?
Algorithm 1 and Fig. 3 (p. 5-6):

<svg viewBox="0 0 880 250" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar6b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#e8890c" fill="#fff4e0"><rect x="10" y="20" width="160" height="70" rx="8"/><rect x="190" y="20" width="160" height="70" rx="8"/><rect x="370" y="20" width="160" height="70" rx="8"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="550" y="20" width="150" height="70" rx="8"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="720" y="20" width="150" height="70" rx="8"/></g>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="190" y="150" width="200" height="70" rx="8"/></g>
<g stroke="#c92a2a" fill="#ffe8e8"><rect x="450" y="150" width="200" height="70" rx="8"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar6b)"><path d="M170,55 L188,55"/><path d="M350,55 L368,55"/><path d="M530,55 L548,55"/><path d="M700,55 L718,55"/><path d="M795,90 L795,125 L290,125 L290,148"/><path d="M390,185 L448,185" stroke-dasharray="4 3"/></g>
<g text-anchor="middle" fill="#222">
<text x="90" y="45" font-weight="bold">1. Pick parent</text><text x="90" y="65">Pareto sampling</text><text x="90" y="80" font-size="11">prob ~ tasks led</text>
<text x="270" y="45" font-weight="bold">2. Pick module</text><text x="270" y="65">round-robin</text>
<text x="450" y="45" font-weight="bold">3. Run b = 3 tasks</text><text x="450" y="65">traces, score,</text><text x="450" y="80">feedback text</text>
<text x="625" y="45" font-weight="bold">4. Reflect</text><text x="625" y="65">LLM writes new</text><text x="625" y="80">prompt for module</text>
<text x="795" y="45" font-weight="bold">5. Re-run 3 tasks</text><text x="795" y="65">child better than</text><text x="795" y="80">parent on them?</text>
<text x="290" y="175" font-weight="bold">YES: add to pool</text><text x="290" y="195">score on ALL of D_pareto</text><text x="290" y="210" font-size="11">(most rollouts go here)</text>
<text x="550" y="175" font-weight="bold">NO: discard child</text><text x="550" y="195">parent stays in pool</text>
</g>
<text x="440" y="242" text-anchor="middle" fill="#666">Repeat until the rollout budget B is spent; return the pool member with the best mean on D_pareto.</text>
</svg>

### Q2.2 Why are there two data sets, $D_{feedback}$ and $D_{pareto}$?
Algorithm 1, line 1 splits the training data into $D_{feedback}$ (tasks used to **learn**: the reflection LM sees their traces) and $D_{pareto}$ (tasks used to **select**: only scores are used). In the experiments the paper's training split is $D_{feedback}$ and the validation split is $D_{pareto}$ (App. E.4); for HotpotQA that is 150 and 300 tasks. The paper also says optimizers may track validation scores, but "direct access to the content of validation instances is restricted" (Sec. 4). So the reflection LM learns only from training tasks, and validation only judges. Final reporting uses a third, untouched **test** set.
Why is $D_{pareto}$ larger than $D_{feedback}$? Our reading: the Pareto rule needs a score per candidate per task, and a bigger set gives more distinct "niches". The cost is in Q5.

### Q2.3 What does the reflection step receive and produce?
Sec. 3: the reflection LM is shown "(current prompt, language program trajectory, score, feedback)" and must attribute success or failure to prompt elements and propose a revised instruction. The meta-prompt is in App. C. Its key instructions (short quotes): identify the input format and infer the task; "Identify all niche and domain specific factual information" and put it in the new instruction, facts that "may not be available to the assistant in the future"; reuse any generalisable strategy the assistant used.
Why this matters (our reading): the last two sentences push the output toward a **rule book** instead of examples. Fig. 2 shows the result.

### Q2.4 What is the feedback function $\mu_f$, and why add it? (slide 8)
Plain RL uses $\mu\to[0,1]$. GEPA extends it to $\mu_f$, which "returns a numeric score and text feedback including details about the evaluation" (Sec. 3): compiler errors, failed rubrics, which documents are still missing. The paper separates the **execution trace** (what modules wrote) from the **evaluation trace** (what the grader produced before the score). It can be module-specific, for example feedback after each hop. App. E.1 lists what each task gives:

| Task | Feedback text |
|---|---|
| HotpotQA, HoVer | documents still to be retrieved, per hop |
| IFBench | which constraints were met and which failed |
| PUPA | split of the score into answer quality and PII leakage |
| AIME, LiveBench-Math | no task-specific text is described in App. E.1 (we found only the score); the AIME-vs-GRPO result fits this (our reading) |

DSPy docs (https://dspy.ai/current/api/optimizers/GEPA/overview/): the metric may return a score plus a `feedback` string; if it returns only a number, the default text is "This trajectory got a score of {score}." This is exactly the "score-only" version in slide 17's lab.

### Q2.5 Why change one module at a time, round-robin?
Algorithm 1 line 8 and Sec. 3: the module to update is chosen "based on a policy (round-robin)". Each edit then has one clear target, and the evidence for it (that module's inputs, outputs, reasoning) is easy to show in the reflection prompt. Why round-robin and not "the module that failed"? The paper does not test alternatives (could not verify any ablation); we read it as the simplest fair policy.

### Q2.6 Why test the child on only 3 tasks, and keep it only if it is strictly better?
Full validation costs $n_p$ (111 to 300) rollouts. The minibatch test costs $2b=6$. So only promising children get the expensive pass. All GEPA runs use $b=3$ (App. E.4). The test is noisy, and the widget shows how much (computed exactly with two binomials; guide Sec. 6).

> *Interactive widget `gepa-accept` is in the HTML version.*

Try it. $p=0.4$, $b=3$: a child of the same quality is accepted with probability $0.340$; a child with $q=0.6$ only $0.544$; a worse child ($q=0.3$) still $0.243$. With 25% of proposals truly better, only $0.348$ of accepted children are real improvements. At $b=10$ the numbers are $0.410$, $0.755$ and $0.380$. So this test does not decide quality. It decides whether to *spend* on measuring quality. It is also biased: the reflection LM wrote the child after seeing failures on that same minibatch (our reading).

### Q2.7 What does a learned prompt look like? (slide 14, Fig. 2, Fig. 5)
Seed second-hop prompt (Fig. 2, GPT-4.1 mini): "Given the fields question, summary_1, produce the fields query." The evolved prompt adds: what the two inputs are; that the first-hop query was the original question; "First-hop documents often cover one entity or aspect"; the missing documents are connected or higher-level concepts; and "Avoid merely paraphrasing the original question". It even adds a worked case (parish population versus the wider region, "Madeira archipelago population in 2011"). The slide's four bullets match this figure.
Fig. 5 (PUPA, GPT-4.1 mini, a subtree of Fig. 25d): candidate 0 is a one-line privacy instruction; by candidate 11 the prompt has rules for abstracting personal data, a split Reasoning/Request output, and a "zero leakage" protocol. Node scores in the figure rise from 82.26 (candidate 0) to 97.6 (candidate 11). Lessons accumulate down the tree, because each child inherits its parent's text.

---

## 3. Pareto selection (slide 9)

### Q3.1 Why not always mutate the best candidate?
Sec. 3.1: that "often traps the optimizer in a local optimum": once one strategy dominates "it becomes difficult to surpass" and the budget is spent without learning new strategies. Fig. 6a shows it: after one new strategy (the first child) the search keeps trying to refine that child, fails, and runs out of budget. The slide's toy makes the same point: A is best on task 1, B on task 2, C on task 3. Means are $0.60$, $0.60$, $0.633$. Greedy keeps only C, and the lessons that made A and B good are lost.

### Q3.2 What exactly is the Pareto procedure? (Algorithm 2)
Let $S[k][i]$ be candidate $k$'s score on validation task $i$.

1. Best score per task: $s^*[i]=\max_k S[k][i]$, and $P^*[i]=\{k: S[k][i]=s^*[i]\}$ (ties all count).
2. Union: $C=\bigcup_i P^*[i]$, the candidates that are best somewhere.
3. Remove dominated candidates from $C$ (beaten or equalled on every task and strictly beaten on one).
4. Frequency $f[k]$ = number of tasks $i$ whose pruned set still contains $k$.
5. Sample the parent with probability
$$\Pr[\text{parent}=k]=\frac{f[k]}{\sum_{k'}f[k']}.$$

The paper: "Candidates that achieve the best score on at least one task are retained, while strictly dominated ones are pruned."
Worked example (guide, recomputed; five candidates, six tasks; best scores are marked):

<svg viewBox="0 0 860 250" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar6c" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g text-anchor="middle" fill="#222">
<text x="30" y="24" text-anchor="start" font-weight="bold">candidate</text><text x="150" y="24">t1</text><text x="200" y="24">t2</text><text x="250" y="24">t3</text><text x="300" y="24">t4</text><text x="350" y="24">t5</text><text x="400" y="24">t6</text><text x="455" y="24">mean</text>
<text x="30" y="52" text-anchor="start">P0</text><text x="150" y="52">0.6</text><text x="200" y="52">0.0</text><text x="250" y="52">0.3</text><text x="300" y="52" font-weight="bold">1.0</text><text x="350" y="52">0.2</text><text x="400" y="52" font-weight="bold">0.5</text><text x="455" y="52">0.433</text>
<text x="30" y="82" text-anchor="start">P1</text><text x="150" y="82" font-weight="bold">0.8</text><text x="200" y="82">0.4</text><text x="250" y="82">0.3</text><text x="300" y="82" font-weight="bold">1.0</text><text x="350" y="82">0.2</text><text x="400" y="82" font-weight="bold">0.5</text><text x="455" y="82">0.533</text>
<text x="30" y="112" text-anchor="start">P2</text><text x="150" y="112">0.5</text><text x="200" y="112" font-weight="bold">0.9</text><text x="250" y="112" font-weight="bold">0.6</text><text x="300" y="112" font-weight="bold">1.0</text><text x="350" y="112">0.1</text><text x="400" y="112">0.4</text><text x="455" y="112">0.583</text>
<text x="30" y="142" text-anchor="start">P3</text><text x="150" y="142">0.7</text><text x="200" y="142">0.4</text><text x="250" y="142">0.5</text><text x="300" y="142" font-weight="bold">1.0</text><text x="350" y="142" font-weight="bold">0.7</text><text x="400" y="142">0.3</text><text x="455" y="142" font-weight="bold">0.600</text>
<text x="30" y="172" text-anchor="start">P4</text><text x="150" y="172">0.7</text><text x="200" y="172">0.3</text><text x="250" y="172">0.2</text><text x="300" y="172" font-weight="bold">1.0</text><text x="350" y="172">0.2</text><text x="400" y="172" font-weight="bold">0.5</text><text x="455" y="172">0.483</text>
</g>
<g fill="none" stroke="#555" marker-end="url(#ar6c)"><path d="M500,95 L540,95"/></g>
<g fill="#fff4e0" stroke="#e8890c"><rect x="545" y="10" width="305" height="52" rx="8"/></g>
<g fill="#ffe8e8" stroke="#c92a2a"><rect x="545" y="72" width="305" height="52" rx="8"/></g>
<g fill="#e6f7ea" stroke="#2b8a3e"><rect x="545" y="134" width="305" height="52" rx="8"/></g>
<g fill="#e7ecff" stroke="#3b5bdb"><rect x="30" y="195" width="820" height="45" rx="8"/></g>
<g fill="#222">
<text x="555" y="32">A. every candidate is best somewhere</text><text x="555" y="50" font-size="12">(t4 is a five-way tie; P0, P4 enter through ties)</text>
<text x="555" y="94">B. P1 beats P0 and P4 everywhere it matters</text><text x="555" y="112" font-size="12">drop P0 and P4 (dominated)</text>
<text x="555" y="156">C. f(P1)=3, f(P2)=3, f(P3)=2</text><text x="555" y="174" font-size="12">probabilities 3/8, 3/8, 2/8</text>
<text x="40" y="214">Greedy: always P3 (best mean 0.600). Pareto: P3 gets 25%, P2 gets 37.5%.</text><text x="40" y="232">P2 is the only candidate good at t2 and t3, so greedy would never learn from it.</text>
</g>
</svg>

The widget below is the one from the study guide. Edit the scores and watch the front change.

> *Interactive widget `pareto-select` is in the HTML version.*

### Q3.3 Why prune dominated candidates? Is the union step not enough?
A dominated candidate's wins are all ties that its dominator also holds, so it has no lesson of its own. Without pruning it would keep getting sampled. In the example, without pruning P0 and P4 take $2\times0.167=0.333$ of the probability; with pruning they get 0. A small fact (our derivation): a candidate that is the **unique** best on some task can never be dominated, because a dominator would need to tie it at the top. So pruning only removes candidates that entered through ties. With 0/1 metrics ties are everywhere, so pruning does real work there.
Note on the paper vs the code: the paper never defines "dominated" formally. The released code prunes by *front coverage* (a candidate is removed if every task front it is in still has another survivor); the two agree on the facts above (guide errata E5).

### Q3.4 When does Pareto selection differ from greedy?
Our reading, from the algorithm: if one candidate leads on every task, the pruned front has one member and Pareto equals greedy. If $n_{pareto}=1$ the front is the set of top scorers, so again greedy. It differs when **different candidates win different tasks**. That is the situation in which complementary lessons exist. The next widget compares four rules on a 0/1 matrix. Its default is the guide's exercise: A = (1,0,1,0,0), B = (1,1,0,0,0), C = (1,1,0,0,1), D = (0,0,1,1,0).

> *Interactive widget `gepa-front` is in the HTML version.*

Try it. Default: greedy picks C every time (mean $0.6$). Pareto gives A $0.286$, C $0.429$, D $0.286$ and B $0$ (B is solved by C everywhere, plus C wins t5). In the earlier 5-candidate example the greedy pick P3 gets only $0.25$ under Pareto, so the chance that it is not picked in five rounds is $0.75^5=0.237$.

### Q3.5 What does the ablation prove? (Table 3, slide 9's "54.89 vs 61.28")
Why run it: to separate the effect of *selection* from the effect of *reflection*, by keeping the harness fixed and swapping only the parent-selection rule. Qwen3 8B, four tasks:

| Strategy | HotpotQA | IFBench | HoVer | PUPA | Aggregate | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 42.33 | 36.90 | 35.33 | 80.82 | 48.84 | |
| SelectBestCandidate (TextGrad-like) | 58.33 | 30.44 | 45.33 | 85.45 | 54.89 | +6.05 |
| BeamSearch N=4 (APO-like) | 57.33 | 36.39 | 41.00 | 81.08 | 53.95 | +5.11 |
| GEPA (Pareto) | 62.33 | 38.61 | 52.33 | 91.85 | 61.28 | +12.44 |

Recomputed: Pareto beats greedy by $61.28-54.89=6.39$ and beam by $7.33$ aggregate points, and by up to $8.17$ (IFBench) and $11.33$ (HoVer). The text says greedy "led to a local-optima after one iteration" (Fig. 6). Greedy even falls *below* the baseline on IFBench ($30.44$ vs $36.90$). **Reading:** selection alone roughly doubles the gain. **Limit:** one run per cell, no error bars, and the slide's two numbers are the four-task aggregate of this table, not the six-task Table 1.

---

## 4. System-aware merge (slide 10)

### Q4.1 What is merge, and why would you want it?
Mutation edits one module of one parent. If two lineages each learned something different in different modules, no single mutation can combine them. App. D.1 / Algorithm 4 does: take two candidates $i,j$ with a **common ancestor** $a$ and build a child module by module:

- only $j$ changed the module: take $j$'s version; only $i$ changed it: take $i$'s;
- both changed it: take the version from the higher-scoring candidate (ties broken at random);
- neither changed it: keep it.

Merge is tried only if: $i,j$ are not ancestors of each other; $S[a]\le\min(S[i],S[j])$; and at least one module changed on one side only (`Desirable`). The paper: "these strict lineage conditions mean merge occurs sparsely." At most **5** merges per run (App. E.4).

> *Interactive widget `gepa-merge` is in the HTML version.*

Try it. Default: $i$ changed query_1, $j$ changed query_2, scores $0.50/0.58/0.55$: the child is (query_1 from $i$, summary from $a$, query_2 from $j$). Now click all three modules to "changed in both": the rule is satisfied for each module, but `Desirable` fails, so no merge happens (the algorithm needs a one-sided change).

### Q4.2 Did merge help? Why the mixed result?
Tables 1-2: GEPA+Merge versus GEPA. GPT-4.1 mini: $66.36$ vs $65.22$ (+1.14). Qwen3 8B: $52.40$ vs $54.85$ ($-2.45$), with IFBench collapsing from $38.61$ to $28.23$. Obs. 5: it helped Qwen3 8B on only one of four tasks; the authors blame the split of budget between mutation and merge and the *timing* of merge, with "the same hyperparameters for GPT-4.1 Mini and Qwen3 8B". Intuition from the paper: merge pays when "independent lineages" exist that each perform well.
Our reading (not tested in the paper): merge assumes module edits are separable; in IFBench stage 2 rewrites stage 1's answer, so two prompts that each work in their own lineage may clash when combined. The paper leaves "adaptive techniques" to future work. That is why the headline method in Table 1 is plain GEPA.

---

## 5. Budget accounting and GEPA versus GRPO (slides 11-13)

### Q5.1 How many rollouts does GRPO use?
App. E.4: each step has 4 training instances with group size 12, total batch 48; 500 steps; "fixed 24,000 rollouts". Check: $500\times4\times12=24{,}000$. Settings: LoRA rank 16, $\alpha=64$, learning rate $10^{-5}$, validation every 20 steps for early stopping, hyperparameters explored manually. GRPO runs on 1 H100/A100 with separate GPUs for inference.

### Q5.2 How is the GEPA budget spent?
Our accounting (guide Sec. 4; assumes each iteration runs parent and child on the $b$ minibatch tasks, as Algorithm 1 lines 12-15 describe; with caching the real count can be lower):
$$B_{\text{used}}=\underbrace{n_p}_{\text{seed on }D_{pareto}}+\underbrace{2bR}_{\text{learning rollouts}}+\underbrace{n_pK}_{\text{validating accepted children}},\qquad K=aR.$$
Per iteration the expected cost is $2b+a\,n_p$, so
$$R\approx\frac{B-n_p}{2b+a\,n_p},\qquad \text{validation share}=\frac{n_p(1+aR)}{B}.$$
$R$ is also the number of reflection calls, and the paper reports them (Table 4, App. N). Example, HotpotQA on Qwen3 8B: $B=6871$ (Table 1), $n_p=300$, $R=64$ (Table 4). Train rollouts $=2\cdot3\cdot64=384$; the rest, $6487$ or $94.4\%$, is validation. That is about $21.6$ full validation passes, so about 20 accepted children. The paper agrees in kind: "The majority of GEPA's rollout budget is spent on validation", and counting train rollouts only, GEPA needs "only 79 to 737" to reach its best (Obs. 1). Our estimate for the other tasks (same assumptions): IFBench 102 train rollouts ($97.2\%$ validation), HoVer 300 ($95.7\%$), PUPA 228 ($90.6\%$).

> *Interactive widget `gepa-budget` is in the HTML version.*

Try it. The "Exercise" preset ($B=3000$, $n_p=100$, $a=0.25$) gives $R=93.5$ iterations, $561$ train rollouts and $81.3\%$ validation. Halve $n_p$ to 50: $R=159.5$, $957$ train rollouts, $68.1\%$ validation. The paper suggests this lever itself: evaluate on "a smaller validation set or ... dynamically selected validation subsets" (future work). The price is noisier selection.

### Q5.3 Where does "35x fewer rollouts" come from? (slide 13)
Not from total budgets. Table 1 gives GEPA's total budgets (6871, 3593, 7051, 2426, 1839, 1839) and $24000/B$ is $3.49$, $6.68$, $3.40$, $9.89$, $13.05$, $13.05$. The 35x is $24000/678=35.4$, where 678 is the number of rollouts after which GEPA found its best IFBench prompt (Table 1 caption: 38.61% against GRPO's 35.88%). "Up to 78x" is $24000/306=78.4$, the point where GEPA matched GRPO's best *validation* score on one task (Obs. 1; matches after 243, 402, 330, 1143, 1179 and 306 rollouts). So the slide's "35x" is a best case, and the honest typical range from the totals is 3.4x to 13x.

<svg viewBox="0 0 860 230" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<text x="10" y="18" font-weight="bold">Total rollout budget, Qwen3 8B (Table 1). Bar length is proportional to rollouts.</text>
<g fill="#222"><text x="10" y="46">GRPO, every task</text><text x="10" y="76">HotpotQA</text><text x="10" y="102">IFBench</text><text x="10" y="128">HoVer</text><text x="10" y="154">PUPA</text><text x="10" y="180">AIME, LiveBench</text></g>
<g fill="#c92a2a"><rect x="130" y="32" width="600" height="18"/></g>
<g fill="#3b5bdb"><rect x="130" y="62" width="172" height="18"/><rect x="130" y="88" width="90" height="18"/><rect x="130" y="114" width="176" height="18"/><rect x="130" y="140" width="61" height="18"/><rect x="130" y="166" width="46" height="18"/></g>
<g fill="#222"><text x="738" y="46">24,000</text><text x="310" y="76">6,871 (3.5x less)</text><text x="228" y="102">3,593 (6.7x)</text><text x="314" y="128">7,051 (3.4x)</text><text x="199" y="154">2,426 (9.9x)</text><text x="184" y="180">1,839 (13.1x)</text></g>
<g fill="#2b8a3e"><rect x="130" y="196" width="17" height="14"/></g>
<text x="156" y="208" fill="#222">678: rollouts after which GEPA found its best IFBench prompt (24,000/678 = 35.4x)</text>
</svg>

### Q5.4 Is the comparison fair?
For MIPROv2: yes by design. App. E.4: MIPROv2's rollouts ranged from 2270 (PUPA) to 6926 (HoVer), and GEPA's budget was capped to match per benchmark, with the discrepancy "always within 10.15%". For GRPO: the budget is fixed at 24,000, far above GEPA's, so GEPA is the one with *less* budget. Doubts you can fairly raise: GRPO used LoRA and hand-tuned settings (footnote 1; Fig. 11 repeats a 2-hop HoVer run with full fine-tuning and shows a similar gap), a rollout for GEPA's validation is cheaper in some systems than a training rollout for GRPO (not discussed), and nobody tested GRPO at 500,000 rollouts (see Q8.2).

---

## 6. Results and what each ablation proves (slides 11-13)

### Q6.1 What was tested? (slide 11, App. E)
Six tasks, two models. Splits (train / validation / test): HotpotQA 150/300/300; IFBench 150/300/294 (test is IFBench's 58 new constraint types); HoVer 150/300/300; PUPA 111/111/221; AIME-2025: AIME 2022-24 (90 problems) split in two, test = 30 problems $\times$ 5 repeats; LiveBench-Math: 368 questions split equally in three. Systems: HotpotQA and HoVer use multi-hop pipelines (HoVer: up to 3 hops, 2 query writers + 2 summarisers); IFBench is 2-stage (answer, then rewrite to obey constraints); PUPA has 2 modules around a call to an untrusted model; AIME and LiveBench use a single chain-of-thought module. Models: Qwen3 8B (temperature 0.6) and GPT-4.1 mini (temperature 1.0). Baselines: GRPO, MIPROv2 (auto=heavy: 18 instruction candidates and 18 few-shot sets), Trace (OptoPrime), TextGrad. GEPA uses $b=3$.

### Q6.2 What do the Qwen3 8B numbers show? (Table 1, slide 12)

| | HotpotQA | IFBench | HoVer | PUPA | AIME-25 | LiveBench | Aggregate |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 42.33 | 36.90 | 35.33 | 80.82 | 27.33 | 48.70 | 45.23 |
| GRPO (24,000) | 43.33 | 35.88 | 38.67 | 86.66 | **38.00** | 51.26 | 48.91 printed, 48.97 recomputed |
| MIPROv2 | 55.33 | 36.22 | 47.33 | 81.55 | 20.00 | 46.60 | 47.84 |
| GEPA | **62.33** | **38.61** | **52.33** | **91.85** | 32.00 | **51.95** | 54.85 (+9.62) |
| GEPA+Merge | 64.33 | 28.23 | 51.67 | 86.26 | 32.00 | 51.95 | 52.40 |

GEPA minus GRPO per task (recomputed): $+19.00$, $+2.73$, $+13.66$, $+5.19$, $-6.00$, $+0.69$. These are the "19.0%, 2.73%, 13.66%, 5.19% and 0.7%" of Obs. 1: GEPA wins 5 of 6 and loses AIME. The paper's "6% on average" is the aggregate gap: $54.85-48.91=5.94$.
Slide 12's own title ("Best aggregate, not every task") is correct, and also GEPA+Merge's IFBench collapse shows it is not uniform.
**Typo found:** the six GRPO scores average to $48.97$, not the printed $48.91$ (so $+3.74$, not $+3.68$); every other row recomputes. It does not change any conclusion.
**What it proves:** with 3.4x to 13x fewer rollouts in total, evolving prompts of an 8B model beats LoRA-GRPO on most of these tasks. **What it does not prove:** that it wins on maths (AIME loses), at larger GRPO budgets, or with the same compute accounting (Q5.4).

### Q6.3 How big are these differences compared with noise? (our computation, not in the paper)
Unpaired normal approximation with the test-set sizes above; a paired test would be tighter, and AIME's 150 items are only 30 distinct problems, so its true noise is larger. Differences GEPA minus GRPO divided by their standard error: HotpotQA $19.0/4.0=4.8$; HoVer $13.66/4.03=3.4$; PUPA $5.19/2.94=1.8$; IFBench $2.73/3.99=0.7$; LiveBench $0.69/6.37=0.1$; AIME $-6.0/5.5=-1.1$. So two wins (HotpotQA, HoVer) are clear, PUPA is borderline, and IFBench, LiveBench and the AIME loss are within noise. The paper's own claim is about the average and the rollout count, which this does not undermine, but "5 of 6" should be read as "2 clear, 1 likely, 2 ties".

### Q6.4 What does GPT-4.1 mini add? (Table 2)

| | Aggregate | Gain over baseline (53.03) |
|---|---:|---:|
| Trace (OptoPrime) | 56.30 | +3.27 |
| MIPROv2-No-Demos | 57.14 | +4.11 |
| MIPROv2 | 58.67 | +5.64 |
| TextGrad | 59.14 | +6.11 |
| GEPA | 65.22 | +12.19 |
| GEPA+Merge | 66.36 | +13.33 |
| GEPA-Qwen-Opt | 62.03 | +9.00 |

Why each row was run: (1) GRPO is impossible on a closed model, so the comparison there is against other prompt optimisers; GEPA's gain is $12.19/5.64=2.16$ times MIPROv2's ("more than double"). On Qwen3 8B the ratio is $9.62/2.61=3.7$. (2) **GEPA-Qwen-Opt:** prompts evolved with and for the weaker Qwen3 8B, run unchanged on GPT-4.1 mini, still give $+9.00$ and beat every optimizer that tuned directly on GPT-4.1 mini (Obs. 6). So the learned rules describe the *task*, not one model's quirks. (3) MIPROv2-No-Demos isolates instructions from demonstrations: instruction-only search is weaker than GEPA by about 8 points here, so GEPA's win is not just "demos removed".

### Q6.5 Why are the prompts shorter, and why should we care? (slide 13, Obs. 4)
MIPROv2 spends tokens on few-shot demonstrations; GEPA's prompt is instructions only. The paper: GEPA prompts are "up to 9.2x shorter" than MIPROv2's (Fig. 18), and in aggregate "around less than 33%" of their size (Fig. 17; App. I says "around 33% shorter", which contradicts its own caption). Shorter prompts cost fewer input tokens and less latency at every later call. Also Fig. 16: reflectively evolved instructions have a smaller gap between validation and test score. The authors credit better instruction-following and self-reflection in recent LLMs (their explanation, untested).

### Q6.6 What else did the paper try? (Sec. 5, "extended applications")

- **Inference-time search** (preliminary): put the tasks to solve into both sets so GEPA "overfits" them on purpose. On AMD NPU kernels with GPT-4o, mean vector utilisation: plain 4.25%, with RAG 16.33%, with RAG+MIPROv2 19.03%, one GEPA prompt 26.85%, GEPA per-task best 30.52%. On KernelBench CUDA (35 tasks) the fast$_1$ score moves from about 0 to above 20%. The authors call these early results.
- **Adversarial prompt search:** invert the reward. One evolved distractor prompt cut GPT-5 Mini's AIME-2025 pass@1 from 76% to 10%. This shows the loop is a general search for text that moves a metric, in either direction.
- **Cost:** all Table 2 experiments "under \$500"; GEPA \$86, GEPA+Merge \$67, MIPROv2 \$76, Trace and TextGrad \$172 together (App. E.3). The listed items sum to \$401; the paper does not itemise the rest.
- **Few reflections:** GEPA made only 17 to 90 reflection-LM calls per run on Qwen3 8B (Table 4, App. N): 297 across the six tasks.

---

## 7. Limits and critiques (slide 15)

### Q7.1 Which critiques are real, and what supports them?

| Critique (slide 15) | Support in the paper | Our verdict |
|---|---|---|
| GRPO used LoRA and hand-tuned settings | footnote 1; App. E.4 "manually explore several values"; Fig. 11 full fine-tuning on 2-hop HoVer shows a similar gap | true; partly answered by Fig. 11 (one task) |
| Instructions only, no few-shot examples | Sec. 4, Obs. 2 (the authors' choice, and a claimed strength) | true; it is a restriction, not a flaw |
| Most rollouts go to validation | Obs. 1, "majority"; our estimate 90-97% on four tasks | true; authors propose smaller or dynamic validation sets |
| The same $D_{pareto}$ is reused | Algorithm 1 uses a fixed $D_{pareto}$ for selection and for the final choice | true (our reading: adaptive overfitting is possible; the test set in the paper guards against it) |
| A wrong rule can still pass validation | not tested | plausible: the metric, not a human, decides |
| Merge unreliable | Obs. 5, IFBench 28.23 | true |

### Q7.2 Discussion 1: the judge gives wrong feedback. Where would you catch it?
In the loop: nowhere automatically. The minibatch test uses the same faulty judge, and so does $D_{pareto}$ (our reading). The paper keeps the scalar score $\mu$ separate from the feedback text, so a wrong sentence still has to raise the score on validation to survive. Catches: a held-out test scored by a different, trusted metric; human review of the (readable) rules; comparing feedback text against the scalar.

### Q7.3 Discussion 2: would GEPA still beat GRPO at 500,000 rollouts with full fine-tuning?
Not answered. The paper has one full fine-tuning comparison (Fig. 11, 2-hop HoVer, group 16) and every GRPO curve in Figs. 1, 12-15 stops at 24,000 rollouts. Our reading: GRPO improves with rollouts and GEPA's curve plateaus once the instruction can express no more, so a crossover is plausible, and AIME already hints at it. This is an open question, not a result.

### Q7.4 Discussion 3: a learned rule is readable, so is it correct?
No. Readable means a human can inspect it; correct means it holds on new inputs. A rule fitted to 300 validation tasks can be spurious. Fig. 2's rule "avoid paraphrasing the question" is plausible, but plausibility is not evidence. The only evidence is the test score and, better, an ablation of the rule.

### Q7.5 Is GEPA "self-improving"? (slide 2, 18)
Partly (our reading). The *system* gets better, but the optimiser (reflection LM, meta-prompt, Pareto sampler) never changes. Slide 2 places GEPA at the "text" step of a text, code, weights arc (slide-only orientation). The next lecture (Voyager) stores lessons as code.

### Q7.6 What would the lab (slide 17) teach?
Two modules on 30 questions, a metric returning score plus one sentence, a GEPA run, then the same run with score-only feedback (DSPy's default text, Q2.4), and a test on 50 fresh questions. The comparison tests the paper's claim that feedback text matters. Beware (our reading): 30 questions and one run give a noisy curve (Q6.3); repeat with several seeds before concluding. API: the repository README shows `gepa.optimize(seed_candidate, trainset, valset, task_lm, max_metric_calls, reflection_lm)` and `dspy.GEPA(metric=..., max_metric_calls=..., reflection_lm=...)`. Defaults such as minibatch size were not in the README we read (not verified).

---

## Revision bullets

- Problem: improve a multi-module LLM program under a rollout budget $B$ (Eq. 1-2). GEPA changes prompts $\Pi$ only; weights stay frozen; works on closed models.
- Thesis: text traces plus evaluator text ($\mu_f$) carry more than one number; an LLM does implicit credit assignment.
- Loop: Pareto-pick parent, round-robin module, run $b=3$ tasks, reflect and rewrite, keep if strictly better on the 3, then score on all of $D_{pareto}$; return best mean.
- Pareto: per-task best, union, drop dominated, $\Pr\propto f$. Example: $(3/8,3/8,2/8)$ versus greedy's single pick. Unique-win candidates are never pruned.
- Table 3: Pareto $61.28$ vs greedy $54.89$ vs beam $53.95$ (four tasks).
- Merge: take the module version that changed, else the higher scorer's; at most 5; helped GPT-4.1 mini ($+1.14$), hurt Qwen3 8B ($-2.45$).
- Budget: GRPO $500\times4\times12=24{,}000$; $B_{\text{used}}=n_p+2bR+n_pK$; validation takes 90-97% (our estimate).
- "35x" is $24000/678$ (best case); totals give 3.4x to 13x; "78x" is $24000/306$.
- Qwen3 8B aggregate: baseline 45.23, GRPO 48.97 (printed 48.91), MIPROv2 47.84, GEPA 54.85. GEPA loses AIME (32 vs 38).
- GPT-4.1 mini: GEPA +12.19, GEPA+Merge +13.33, MIPROv2 +5.64; Qwen-evolved prompts transfer (+9.00).
- Prompts up to 9.2x shorter than MIPROv2's; reflection calls 17 to 90 per run.
- Noise (our computation): HotpotQA and HoVer wins clear, IFBench, LiveBench and the AIME loss within noise.
- Limits: LoRA GRPO, instruction-only, validation-heavy budget, reused $D_{pareto}$, readable is not correct.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code says | Status |
|---|---|---|---|
| Venue | ICLR 2026 (oral) | arXiv v2: "Accepted at ICLR 2026 (Oral)" | confirmed |
| GRPO learns from "0.0 or 1.0" (slide 4) | binary | metric $\mu\in[0,1]$ (Sec. 2); binary only for pass/fail tasks | corrected (simplification) |
| Loop (slides 7-8) | parent, module, 3 tasks, reflect, compare, validate | Algorithm 1, Fig. 3, App. E.4 ($b=3$) | confirmed |
| Greedy 54.89 vs Pareto 61.28 | stated without context | Table 3, four tasks, Qwen3 8B, aggregate | confirmed; context added |
| Merge rules, at most 5, helped GPT-4.1 mini, hurt Qwen | as stated | Algorithm 4, App. E.4, Obs. 5; ancestor-score condition omitted on slide | confirmed; condition added |
| Setup (slide 11) | LoRA, 24,000 rollouts, heavy MIPROv2, $b=3$ | App. E.4 | confirmed |
| Table on slide 12 | as printed | Table 1; GRPO aggregate printed 48.91 but recomputes to 48.97 | confirmed; paper typo |
| "+9.6 (GRPO +3.7)" | printed values | $+9.62$ and $+3.68$ printed; $+3.74$ recomputed | confirmed (paper typo) |
| "35x fewer rollouts" | stated as a headline | $24000/678$; totals are 3.4x to 13x | confirmed; "up to" is essential |
| "9.2x shorter prompts, at most" | as stated | Obs. 4, Fig. 18 | confirmed |
| Fig. 2 second-hop prompt (slide 14) | bullets | Fig. 2 (GPT-4.1 mini); wording differs slightly | confirmed |
| Limits (slide 15) | five bullets | footnote 1, Obs. 1, Algorithm 1; "wrong rule passes" is not tested | partly slide-only (unverified) |
| Course arc (slide 2), lab (slide 17) | text, code, weights; DSPy lab | not paper claims | slide-only (unverified) |
| "AIME and LiveBench give only a score" | not on slide | App. E.1 describes no text for them | could not verify (our reading) |
| Round-robin better than alternatives | not on slide | no ablation | could not verify |
| Repository defaults (minibatch, merge count) | not on slide | not in README or DSPy overview | could not verify |
| Noise analysis, budget split estimates, Q5.2 | not on slide | our computation from Table 1, Table 4, App. E | our reading |

Every number above was recomputed in Python or node (aggregates, per-task gaps, ratios, binomial acceptance, budgets, Pareto probabilities, standard errors). The widget maths is tested in `scratchpad/wtest/dwtest_gepa.js`.
