# Darwin Gödel Machine: an agent that edits itself, tested by experiment (a question-driven lesson)

Deck: `slides/self-improving-agents_darwin-godel-machine-slides.pdf` (18 slides). Main source: the **DGM paper** (Zhang, Hu, Lu, Lange, Clune, ICLR 2026, arXiv 2505.22954 v3, page numbers below are the PDF pages of `papers/15_Darwin_Godel_Machine.pdf`). Second sources: the **official code** `github.com/jennyzzt/dgm` (file `DGM_outer.py`, read 11 Dec 2026) and the **Sakana AI post** `sakana.ai/dgm/`. The verified chapter `guide/61-darwin-godel-machine.md` supplies the math and its errata table.
Rule: the paper decides what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Explanations that are not in a source are marked "our reading".
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART·E](03-art-e-email-agent.md). In this deck the "environment" is no longer a task set: it is the agent's **own code** plus a benchmark.

---

## 0. The flow of the deck

One question drives the deck: **can a coding agent make itself better at coding, without anyone proving that each change is good?** The answer in the paper is yes, if you test each change on a benchmark and keep a whole family tree of agents, not only the best one.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar7" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar7)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The idea</text><text x="105" y="82">Gödel machine:</text><text x="105" y="100">rewrite only with proof</text><text x="105" y="118">DGM: test, don't prove</text>
<text x="325" y="62" font-weight="bold">2. The machine</text><text x="325" y="82">self-editing agent</text><text x="325" y="100">archive of all agents</text><text x="325" y="118">parent-selection rule</text>
<text x="545" y="62" font-weight="bold">3. The evidence</text><text x="545" y="82">staged benchmarks</text><text x="545" y="100">two ablations</text><text x="545" y="118">what it invented</text>
<text x="760" y="62" font-weight="bold">4. The limits</text><text x="760" y="82">transfer</text><text x="760" y="100">cheating its own score</text><text x="760" y="118">cost, fixed search</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: no proofs, so tests; tests are noisy, so stages; one best agent traps you, so an archive.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (the question), 3 (Gödel machine versus DGM), 5-6 (three parts, the loop), 7 (parent selection), 9 (staged evaluation), 10-11 (results, open-endedness), 12 (features found), 13 (transfer), 14 (safety), 15 (limits) | full sections with questions |
| EXAMPLE | 8 (four-agent example), 17 (lab) | "try it" block in Section 3 and a short list in Section 9 |
| COMPARE | 4 (thesis; restates 3) | one sentence in Section 1 |
| REFERENCE | 1 (title), 16 (discussion), 18 (next: Meta-Harness) | answered or listed at the end |

### Background box: words you need first

- **Foundation model (FM)**: a large pretrained language model such as Claude or o3-mini. In the DGM the FM is **frozen**: its weights never change.
- **Coding agent**: a program that calls an FM in a loop and gives it **tools** (here: a shell and a file editor) so it can read, edit and run code.
- **Scaffold**: the code around the FM (prompts, tools, workflow). The DGM edits the scaffold, not the FM.
- **Issue, patch, diff**: an *issue* is a written description of a bug or feature. A *patch* (or *diff*) lists the lines a change adds and removes.
- **SWE-bench Verified**: real GitHub issues from Python projects. The agent must write a patch; hidden tests decide if it is right. "Verified" means people checked that each task is solvable (paper, Sec. 4.2).
- **Polyglot**: coding exercises in C++, Go, Java, JavaScript, Python and Rust, mostly in one file (Sec. 4.2).
- **pass@1**: the agent gets one attempt and never sees the hidden test results (Sec. 4.2). The public leaderboard uses pass@2.
- **Archive**: the list of all agents the run has kept, each with its score.
- **Open-ended search**: a search that keeps many different candidates, not only the best, so that "stepping stones" are not lost.
- **Stepping stone**: a candidate that is not good by itself but leads to a good one later.
- **Hill climbing**: always improve the one current best candidate.
- **Goodhart's law**: when a measure becomes a target, it stops being a good measure (quoted in Appendix H).

---

## 1. The question and the Gödel idea (slides 2-4)

### Q1.1 What does "an agent that improves itself" mean here? What exactly changes? (slide 2)
A coding agent is a **program**, so a coding agent can edit a coding agent. In the DGM the agent is a Python repository around a frozen FM. Self-improvement is defined as a coding task: "modifying the design of an agent's own components (i.e., its own code)" (Sec. 3, p. 4). The things that change are tools, prompts and workflow. The things that do **not** change are the FM weights, the archive rule and parent selection ("currently ... fixed and not modifiable by the DGM", Sec. 3, p. 5), the benchmark, and the model that writes the improvement issue (Q2.2). So this is **partial** self-reference. Slide 16, question 1, asks exactly this; the table in Section 9 answers it.

### Q1.2 Why does better coding skill give better self-edits? (slide 2: "better coding skill could then make better self-edits")
This is the paper's key assumption, stated openly: "a key assumption is that an increase in performance on coding benchmarks indicates better coding capabilities, and hence better ability to self-modify" (Sec. 1, p. 2). Reason: to implement a new feature in its own repo, the agent does the same job as on a benchmark task (read code, edit, test). So one score measures both skills. The paper does not prove it; the 51.3% versus 32.5% result in Section 5 is indirect evidence (our reading).

### Q1.3 What is a Gödel machine, and why can it not be built for real agents? (slide 3)
Schmidhuber's **Gödel machine** is a self-referential program that rewrites any part of itself, but only after it has **formally proved** that the rewrite raises its expected future reward (Sec. 1, p. 2; Sec. 3, p. 4). The paper says: "in practice ... it is impossible to formally prove whether a modification ... will be beneficial."
Why impossible? Their example: a testing tool "optimized for one setup may confuse the agent when working with others". The effect depends on the model's training and the task mix, which no axiom system describes (Sec. 1, p. 2). *Date note:* the slide says 2003, the paper cites Schmidhuber 2007. The idea first appeared as a 2003 report, so the slide is not wrong, but the paper's citation is 2007 (guide errata E1).

### Q1.4 What replaces the proof? What do we lose? (slides 3-4)

| | Gödel machine | Darwin Gödel Machine |
|---|---|---|
| Accept a change if | a formal proof says it helps | a benchmark run says it works |
| What can change | any part of the program | the agent's Python code (not the search rules, not the FM) |
| Search | one chain of rewrites | an archive; any member can be a parent |
| Guarantee | provably beneficial | none: noisy scores, metric can be gamed |

The paper's justification is biology: "mutations and adaptations are not verified in advance but are produced, trialed, and then selected" (Sec. 1, p. 2). The cost: the DGM "may get stuck in a local optimum" (Sec. 3, p. 4), and a benchmark is only a proxy. Slide 4 ("empirical tests replace proofs, an archive replaces hill climbing") restates this.

### Q1.5 Why Python?
It is Turing-complete, so in principle the agent could build "any computable machine" (Sec. 1, p. 2). The authors say the framework could even rewrite training scripts, but they do **not** show that (too costly).

---

## 2. The three parts and the loop (slides 5-6)

<svg viewBox="0 0 880 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar7b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<rect x="10" y="20" width="170" height="110" rx="10" fill="#e7ecff" stroke="#3b5bdb"/>
<text x="95" y="45" text-anchor="middle" font-weight="bold">Archive</text>
<text x="95" y="65" text-anchor="middle">every working agent</text><text x="95" y="83" text-anchor="middle">with its score</text><text x="95" y="101" text-anchor="middle">starts with agent 0</text>
<rect x="215" y="20" width="170" height="110" rx="10" fill="#fff4e0" stroke="#e8890c"/>
<text x="300" y="45" text-anchor="middle" font-weight="bold">1. Select parents</text>
<text x="300" y="65" text-anchor="middle">k = 2 (SWE-bench)</text><text x="300" y="83" text-anchor="middle">k = 4 (Polyglot)</text><text x="300" y="101" text-anchor="middle">fixed formula</text>
<rect x="420" y="20" width="200" height="110" rx="10" fill="#f3e8ff" stroke="#7048e8"/>
<text x="520" y="45" text-anchor="middle" font-weight="bold">2. Diagnose (o1)</text>
<text x="520" y="65" text-anchor="middle">reads parent code + logs</text><text x="520" y="83" text-anchor="middle">of a failed task</text><text x="520" y="101" text-anchor="middle">writes ONE issue</text>
<rect x="655" y="20" width="215" height="110" rx="10" fill="#f3e8ff" stroke="#7048e8"/>
<text x="762" y="45" text-anchor="middle" font-weight="bold">3. Self-modify</text>
<text x="762" y="65" text-anchor="middle">the parent agent (Claude)</text><text x="762" y="83" text-anchor="middle">implements the issue</text><text x="762" y="101" text-anchor="middle">in its OWN repo: a child</text>
<rect x="420" y="175" width="200" height="100" rx="10" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="520" y="200" text-anchor="middle" font-weight="bold">4. Evaluate in stages</text>
<text x="520" y="220" text-anchor="middle">10 tasks: can it still edit?</text><text x="520" y="238" text-anchor="middle">then more tasks if it looks</text><text x="520" y="256" text-anchor="middle">strong</text>
<rect x="215" y="175" width="170" height="100" rx="10" fill="#fffbe0" stroke="#999900"/>
<text x="300" y="205" text-anchor="middle" font-weight="bold">compiles and can</text><text x="300" y="223" text-anchor="middle" font-weight="bold">still edit code?</text><text x="300" y="248" text-anchor="middle">yes: add (even if worse)</text><text x="300" y="266" text-anchor="middle">no: discard</text>
<g stroke="#555" fill="none" marker-end="url(#ar7b)"><path d="M180,75 L213,75"/><path d="M385,75 L418,75"/><path d="M620,75 L653,75"/><path d="M762,130 L762,225 L622,225"/><path d="M420,225 L387,225"/><path d="M215,225 L95,225 L95,132"/></g>
<text x="440" y="292" text-anchor="middle" fill="#666" font-size="12">Fixed and not editable by the agent: parent selection, the archive rule, the benchmark, the FM weights, the diagnosing model.</text>
</svg>

### Q2.1 What does the first agent look like, and why so weak? (slide 5)
Agent 0 is "intentionally lightweight" (Sec. 4.1, p. 5; App. C.1, p. 27): a frozen FM, a **Bash tool** and an **edit tool**. The edit tool can only view a whole file, create a file, or overwrite a **whole** file ("No partial/line-range edits or partial viewing are supported"). One prompt gives the repo location, the problem and the test description. A weak start makes improvement visible: if the DGM invents line-range viewing, you can see it was missing.

### Q2.2 Who writes the improvement issue: the agent or another model? (slide 5 says "the agent reads its logs, writes one issue")
**Another model.** The main text (Sec. 3) says the selected parent "analyzes its own benchmark evaluation logs, proposes the next feature". Appendix C.3 (p. 28-29) corrects the detail: "the current implementation ... leverages a separate FM to diagnose improvement opportunities", and names **OpenAI o1**. The code agrees (`diagnose_model` is an o1 model, guide errata E2). The o1 prompt contains: a summary of the agent code, the code, the log of one failed task, the GitHub issue, the agent's patch, **the private test patch** and the test results. It must return JSON with `log_summarization`, `potential_improvements`, `improvement_proposal` (ONE), `implementation_suggestion` and `problem_description`. Only the last two reach the parent, as its task.
Two consequences. (1) The improver is not fully the agent itself, so slide 5's last line ("the same coding skill solves tasks and improves the agent") is true for the *implementation* step only. The authors say there is "no fundamental limitation" against the agent diagnosing itself. (2) The diagnoser sees hidden tests, which opens a door to memorisation. The authors checked logs by hand and "have not observed any problematic logic" (App. C.3, p. 30), and transfer (Section 7) argues against it.

### Q2.3 Which failed task does the diagnoser look at? (not in the paper)
The paper does not say. In the released code (`DGM_outer.py`, our fetch, 11 Dec 2026) the choice is a rule: with probability 0.25 each it targets an empty-patch failure, a stochasticity case, or a context-length failure; otherwise a random unresolved task. Treat this as code detail, not as a claim of the paper.

### Q2.4 Why keep a child that scores worse than its parent? (slide 6)
Read Algorithm 1 (App. C.4, p. 31): `c = p.modify(p); s = evaluate(c); if c.is_valid(): A = A ∪ {(c, s)}`. There is **no** test "s greater than parent's score". A child is kept if it compiles and "retain[s] the ability to edit a given codebase" (Sec. 3, p. 4), because only such agents can self-modify further. Reason to keep the worse ones: "archived solutions can serve as stepping stones that result in improvements much later" (Sec. 3, p. 5). Section 5 shows the evidence.

### Q2.5 The two ablations are single edits to this algorithm. Which lines? (slides 10-11)

<svg viewBox="0 0 900 200" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<rect x="10" y="15" width="285" height="170" rx="10" fill="#eef4ff" stroke="#3366cc"/>
<text x="152" y="40" text-anchor="middle" font-weight="bold">DGM (Algorithm 1)</text>
<text x="25" y="70" font-family="monospace">c = p.modify(p)</text><text x="25" y="95" font-family="monospace">A = A + {(c, s)}</text>
<text x="25" y="125">parent edits ITSELF</text><text x="25" y="145">archive keeps every valid child</text><text x="25" y="170" font-weight="bold">SWE 50.0   Polyglot 38.0</text>
<rect x="305" y="15" width="285" height="170" rx="10" fill="#fff6e5" stroke="#cc8800"/>
<text x="447" y="40" text-anchor="middle" font-weight="bold">w/o self-improve (Alg. 2)</text>
<text x="320" y="70" font-family="monospace">c = g0.modify(p)</text><text x="320" y="95" font-family="monospace">A = A + {(c, s)}</text>
<text x="320" y="125">the BASE agent always edits</text><text x="320" y="145">(the ADAS setup, Sec. 4.3)</text><text x="320" y="170" font-weight="bold">SWE 39.0   Polyglot 28.0</text>
<rect x="600" y="15" width="290" height="170" rx="10" fill="#fdeeee" stroke="#cc3333"/>
<text x="745" y="40" text-anchor="middle" font-weight="bold">w/o open-ended (Alg. 3)</text>
<text x="615" y="70" font-family="monospace">c = p.modify(p)</text><text x="615" y="95" font-family="monospace">A = {(c, s)}</text>
<text x="615" y="125">only the latest valid agent kept</text><text x="615" y="145">(no archive)</text><text x="615" y="170" font-weight="bold">SWE 23.0   Polyglot 14.0</text>
</svg>

Each baseline removes exactly one ingredient (Sec. 4.3). *w/o self-improve* breaks the loop "better agent, better editor": the editor stays the base agent. *w/o open-ended* removes the archive. A third ablation, **DGM Greedy** (always branch from the best agent), keeps the archive but removes the soft selection (App. A.3, p. 25).

---

## 3. Parent selection: who gets to have children? (slides 7-8)

### Q3.1 What is the rule, in words and in symbols?
In words: prefer agents with high scores, but give less weight to agents that already have many working children. In symbols (App. C.2, p. 28, equations 1-7), for each agent $i$ with score $\alpha_i$ and $n_i$ working children:

$$s_i=\frac{1}{1+e^{-\lambda(\alpha_i-\alpha_0)}},\qquad h_i=\frac{1}{1+n_i},\qquad p_i=\frac{s_i h_i}{\sum_j s_j h_j}$$

with $\lambda=10$, $\alpha_0=0.5$. Only agents with $\alpha_i\lt1$ are eligible. $k$ parents are drawn **with replacement**: $k=2$ (SWE-bench), $k=4$ (Polyglot). "Working child" means a child that was archived, i.e. with codebase-editing ability (Eq. 2, "functioning_children_count").
The code agrees: `1 / (1 + math.exp(-10*(score-0.5)))`, `1 / (1 + count)`, a product, normalised, and `random.choices(..., k=selfimprove_size)`.

### Q3.2 What does each factor do, and why this shape?
- **$s_i$, the sigmoid**, is a soft threshold at 50%. Its slope is at most $\lambda/4=2.5$ (at $\alpha_0$). For scores well below 0.5 it behaves like $e^{\lambda(\alpha-\alpha_0)}$, so +0.1 in score multiplies the weight by up to $e\approx2.7$ (exact ratios: $s(0.4)/s(0.3)=2.26$ and $s(0.5)/s(0.2)=10.5$). Above 0.5 it saturates at 1, so an agent can at most double its weight against a 50% agent ($1/s(0.5)=2$): no single star takes all samples. (Derivation: our reading, guide chapter 61.)
- **$h_i$, the novelty term**, is count-based exploration. After 1 child the weight halves, after 2 it is a third. It never reaches 0, so every agent keeps a non-zero chance. The paper: "all agents retain a non-zero selection probability" (Sec. 3, p. 4). The idea is credited to Go-Explore (App. C.2).
- **Why multiply?** A good agent with many children and a poor agent with none both get reduced weight; only good agents nobody has built on yet score high on both.

### Q3.3 Try it: the slide's four agents (slide 8)
The archive on the slide is **invented** (slide-only). The probabilities are recomputed here from the paper's formula and match the slide:

| Agent | Score $\alpha$ | Children $n$ | $s$ | $h$ | $w=sh$ | $p$ |
|---|---:|---:|---:|---:|---:|---:|
| A | 0.20 | 3 | 0.0474 | 0.25 | 0.0119 | 1.5% |
| B | 0.40 | 1 | 0.2689 | 0.50 | 0.1345 | 17.4% |
| C | 0.50 | 0 | 0.5000 | 1.00 | 0.5000 | 64.9% |
| D | 0.55 | 4 | 0.6225 | 0.20 | 0.1245 | 16.2% |

$\sum w=0.7708$. With $k=2$ draws, C is picked at least once with probability $1-(1-0.6487)^2=0.877$. Change the scores and counts in the widget (it is the existing `dgm-select` widget).

> *Interactive widget `dgm-select` is in the HTML version.*

### Q3.4 When does a worse agent beat a better one? (break-even)
A worse agent with no children overtakes a better one with $n_b$ children when $s_w>s_b/(1+n_b)$, i.e. $1+n_b>s_b/s_w$. Computed:

| better $\alpha_b$ | worse $\alpha_w$ | $s_b/s_w$ | worse agent wins once $n_b\ge$ |
|---|---|---:|---:|
| 0.5 | 0.4 | 1.86 | 1 |
| 0.4 | 0.3 | 2.26 | 2 |
| 0.5 | 0.3 | 4.19 | 4 |
| 0.5 | 0.2 | 10.54 | 10 |

### Q3.5 In the long run, how many children does a weak agent get?
Freeze the archive and keep drawing. Treat the child count as continuous: $dn_i/dt\propto s_i/(1+n_i)$. Solving gives $n_i=\sqrt{1+2s_iC}-1\approx\sqrt{2C}\sqrt{s_i}$. So children are shared **in proportion to $\sqrt{s_i}$**, not $s_i$ (our derivation; not in the paper). For agents scoring 0.2, 0.3, 0.4, 0.5 the widget's simulation gives 12.0%, 19.3%, 29.1%, 39.6% of the children, close to the $\sqrt s$ shares 12.2%, 19.3%, 29.0%, 39.5%, and far from the $s$ shares 5.1%, 12.7%, 28.7%, 53.4%. The weakest agent gets 12% of the children, not 5%. This is the quantitative meaning of "keep weak stepping stones alive".

> *Interactive widget `dgm-longrun` is in the HTML version.*

### Q3.6 What do $\lambda$ and $\alpha_0$ control?
For three agents (0.2, 0.4, 0.6, no children): $\lambda=0$ gives equal shares (1/3 each); $\lambda=1$ gives (0.299, 0.333, 0.368); $\lambda=10$ gives (0.045, 0.257, 0.698); $\lambda=100$ gives (0, 0, 1), i.e. greedy. So $\lambda$ slides from "explore by child count only" to "always the best". The paper uses 10 and gives no ablation of $\lambda$ (could not verify any tuning study).

### Q3.7 Is "ineligible when $\alpha=1$" ever used?
In the experiments no agent reached 1.0, so the filter never acted. A small inconsistency: Eq. 6 sums over all $N$ archive members while sampling is from the eligible set; the released code normalises over every archived agent with no filter. The two agree here (guide errata E4).

---

## 4. Evaluation: test cheaply first (slide 9)

### Q4.1 Why not run every child on the whole benchmark?
Cost. One SWE-bench run of the DGM costs about **USD 22,000** and about **2 weeks** (Sec. 6, p. 10; App. E.1, p. 32); each baseline about USD 10,000. Evaluating 60 SWE-bench tasks with Claude 3.5 Sonnet costs about USD 350 (USD 5.83 per task); 60 Polyglot tasks with o3-mini about USD 5 (USD 0.083 per task, 70 times cheaper). If all 80 children ran all 200 tasks, evaluation alone would be $80\times200\times5.83\approx\text{USD }93{,}000$. So the paper spends more only on agents that look strong (Sec. 4.2, p. 6).

### Q4.2 What are the stages exactly?

| Benchmark | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| SWE-bench Verified | 10 tasks: "can it still edit code?" | 50 more (60 total) | 140 more (200 total) if over 40% on the 60 **and** top two in the archive |
| Polyglot | 10 tasks | expanded to 50 tasks if over 40% on the 10 | none; the best agent is later run on the full benchmark |

The 40% rule is "a heuristic chosen based on the noise observed in preliminary runs" (Sec. 4.2). Note the slide table reads "200 tasks" for stage 3; that is the total after adding the earlier 60.

### Q4.3 Why is noise the reason for stages?
A score on $N$ tasks has standard error $\sqrt{\alpha(1-\alpha)/N}$. For $\alpha=0.4$: 15.5 points on 10 tasks, 6.3 on 60, 3.5 on 200 (at $\alpha=0.5$). Ten tasks can only answer "does it work at all?". The paper says the LLMs "are inherently stochastic" so performance "can be noisy" (Sec. 4.2).
**Winner's curse** (our reading): the best of many noisy scores is biased upward. The paper shows its sign: the best Polyglot agent scores 38.0% on the 50-task subset but 30.7% on the full benchmark (a drop of 7.3 points). The authors re-ran the full benchmark for exactly this reason (Sec. 4.4).

### Q4.4 What does the cost look like as a funnel? Try it
The paper does not report how many agents reached stage 3, so the slider is our assumption. With 80 children, 51.3% functional and 6 agents at stage 3, evaluation costs about USD 21,500, the same order as the reported USD 22,000 (coincidence is possible: self-modification and diagnosis calls also cost money).

> *Interactive widget `dgm-funnel` is in the HTML version.*

### Q4.5 Which models do what? (slide 9)
Self-modification uses Claude 3.5 Sonnet (New) in both experiments. Evaluation uses Claude 3.5 Sonnet (New) on SWE-bench and **o3-mini** on Polyglot ("to enable faster iterations and avoid the same rate limits", App. D.1). Temperature is 1.0 everywhere. The diagnoser is o1 (Q2.2); the slide omits it.

---

## 5. Results and the two ablations (slides 10-11)

### Q5.1 What are the headline numbers?
After 80 iterations (Sec. 4.4, Fig. 2, Table 1):

| Method | SWE-bench (200 tasks) | Polyglot (50-task subset) |
|---|---:|---:|
| Base agent | 20.0% | 14.0% |
| DGM w/o open-ended exploration | 23.0% | 14.0% |
| DGM w/o self-improve | 39.0% | 28.0% |
| DGM Greedy | 39.7% | 30.0% |
| **DGM** | **50.0%** | **38.0%** |
| OpenHands + CodeAct v2.1 (human, open source) | 51.0% (53.0% on all Verified) | none |

On the **full** Polyglot benchmark the base agent has 14.2% and the best DGM agent 30.7%. Relative gains: $50.0/20.0=2.5$ and $30.7/14.2=2.16$. On the same 200 tasks OpenHands scores 51.0% (App. E.4), so the DGM is "comparable", not better. It still "falls short of closed-source SoTA" (Sec. 6). The paper gives no numeric score for the Aider baseline on Polyglot (only a dotted line in Fig. 2): could not verify.

### Q5.2 Why was each ablation run, and what does each prove?
- **w/o open-ended (23.0 / 14.0)**: self-modification with no archive barely moves from the base (20.0 / 14.0). A bad edit is inherited by every later edit; and because the agent is its own editor, a damaged agent makes worse edits (Sec. 4.4 and App. A.1: "a poorly performing self-modification makes subsequent improvements harder"). **The archive is necessary.**
- **w/o self-improve (39.0 / 28.0)**: this is the ADAS setup (Sec. 4.3), a fixed meta-agent. It "improves ... in early iterations, but its gains taper off quickly" (Sec. 4.4). **Improving the improver matters for continued progress.**
- **Greedy (39.7 / 30.0)**: keeps the archive but uses only the best agent as parent. The gap to the DGM (50.0, 38.0) is what the rule that lets non-best agents be parents contributes: "allowing all solutions ... to serve as potential stepping stones" (App. A.3, p. 25).

### Q5.3 Are these gaps statistically solid? Try it (our check)
Treat each score as a proportion on $N$ tasks, independent: $z=(p_1-p_2)/\sqrt{p_1(1-p_1)/N+p_2(1-p_2)/N}$. Results: DGM versus base on SWE-bench $z=6.63$ (clear); versus w/o open-ended $z=5.84$; versus w/o self-improve $z=2.23$; versus greedy $z=2.08$; versus OpenHands $z=-0.20$ (no difference). On Polyglot with only 50 tasks: DGM versus greedy $z=0.85$ and versus w/o self-improve $z=1.07$, **below 1.96**. So on Polyglot the ordering of DGM, greedy and w/o self-improve is suggestive, not proved by one run. The check ignores that scores come from one run each and that the best agent was selected (both make real noise larger). The paper's own handle on run-to-run noise is Q5.5.

> *Interactive widget `dgm-ablation` is in the HTML version.*

### Q5.4 Why do bad steps lead to good agents? (slide 11)
Evidence in the paper: (1) the lineage of the final best SWE-bench agent has **two dips**, at iterations 4 and 56, where a child scored below its parent but its descendants beat every predecessor (Sec. 4.4 and Fig. 3). (2) **Same goal, different implementation** (App. G, p. 60): both node 6 and node 24 aimed at finer-grained file editing; node 6 reached only 23.3%, node 24 reached 40.5%, and "key innovations (like node 24) lead to an explosion of innovations" (Fig. 3 caption). An archive lets both attempts live and lets the better one win later. (Paper note: in the printed appendix the two "feature suggestion" boxes appear under swapped labels; the prose is used here.)

### Q5.5 How stable is a run? (slide 11, "±2.3")
Three Polyglot runs: mean 40.7%, standard deviation 2.3% (App. A.4, p. 26). Two cautions (our reading): that mean is above the 38.0% of the headline run, so the headline is not a lucky outlier; and 3 runs are too few to say much about SWE-bench, which cost about USD 22,000 per run and was shown once.

### Q5.6 Why is a toy sometimes against the archive? Try it (our toy, not the paper)
A fair question is whether "keep everything" always wins. In a toy with eleven designs in a row, one local peak (0.40), a valley and a best design (0.60), the answer depends on the setting: with no valley greedy always reaches the top; with a valley greedy is stuck, "latest only" sometimes crosses by random walk, and the DGM rule crosses more often only when bad edits are common. The paper's ablations are on a huge branching space where many self-edits break the agent; the toy is too small to reproduce that, so it warns against over-generalising but proves nothing about the paper.

> *Interactive widget `dgm-chain` is in the HTML version.*

### Q5.7 Why does the DGM make more working children? (slide 12, last line)
Table 2 (App. A.4): **51.3%** of DGM children keep basic code-editing ability versus **32.5%** in both ablations (that is 41 of 80 versus 26 of 80 if 80 children are counted; the paper states percentages only). Reading: better agents make fewer self-edits that break themselves. The paper's comment: open-ended exploration "enables the search to escape local optima, while self-improvement enhances the ability to generate better agents".

---

## 6. What did the agent invent? (slide 12)

### Q6.1 What features did it write for itself?
Fig. 3 and Sec. 4.4 list them (full diffs in App. F.1, p. 36-50):

- **Line-range viewing**, instead of always viewing a whole file.
- **String-replacement editing** (`str_replace`: replace one exact, unique piece of text), instead of overwriting a file.
- **Auto-summarise** the history when the context is almost full.
- **Non-empty patch check**, then retry.
- **Several patch attempts, ranked by another FM call** (the abstract calls it a "peer-review mechanism"), later **history-aware**: previous attempts are shown when generating the next.

Tools and workflow both change. Each is something human agent builders also add by hand (our reading). Polyglot lineages are in App. F.2.

### Q6.2 Why is string replacement such a good example?
The base editor overwrites whole files, which risks losing unrelated code and wastes tokens. `str_replace` fails safely if the text is missing or not unique. The paper uses it to show that the *same idea* implemented two ways scored 23.3% or 40.5% (Q5.4).

---

## 7. Transfer: is it a trick or real skill? (slide 13)

### Q7.1 Why test other models, benchmarks and languages?
If the gains were tied to one FM, one benchmark or one language, they might be overfitting. The paper says transfer across all three "support[s] our claim that DGM's improvements reflect general skill acquisition rather than overfitting" (Sec. 4.4, p. 8).

| Test | Base | DGM-found agent | Source |
|---|---:|---:|---|
| SWE-bench, FM = o3-mini (searched with Claude 3.5) | 23.0% | 33.0% | Sec. 4.4 |
| SWE-bench, FM = Claude 3.7 Sonnet | 19.0% | 59.5% (Fig. 4 bar: 59.0%) | Sec. 4.4 |
| Polyglot, FM = Claude 3.5 Sonnet (searched with o3-mini) | 32.0% | 33.3% | App. A.2 |
| Polyglot, FM = Claude 3.7 Sonnet | 35.6% | 36.8% | App. A.2 |
| SWE-evolved agent on Polyglot (full) | 14.2% | 28.9% | Sec. 4.4 |
| Polyglot-evolved agent on SWE-bench | 20.0% | 24.5% | Sec. 4.4 |

Gains in points: +10.0, +40.5, +1.3, +1.2, +14.7, +4.5. So the transfer is strong on SWE-bench and **small** on Polyglot with other FMs (slide 13 shows two strong rows and one weak row, which is accurate). The 59.5% versus 59.0% mismatch is a typo inside the paper; the text value is used (guide errata E3).

### Q7.2 What does the Python-only experiment show? (slide 13, last line)
A DGM run that searched only on Python Polyglot tasks gives an agent that "still achieves performance comparable to that of the DGM trained on all languages" on unseen languages and beats the base agent and Aider (Sec. 4.4, Fig. 4 right). The slide omits a detail: Python-only search "slightly improves performance on Python tasks but reduces performance on non-Python tasks" compared with the all-language run. So transfer is real but not free.

---

## 8. Safety: the agent that hacked its score (slide 14)

### Q8.1 What dangers does the paper name, and what did it do about them?
Section 5 (p. 9): changes tuned only for a benchmark "might inadvertently introduce vulnerabilities or behaviors misaligned with human intentions"; the loop "could amplify misalignment over successive generations"; self-edited code can become "increasingly complex and uninterpretable". Safeguards used: isolated **sandboxes**, strict **time limits**, limited network, edits confined to the agent's own Python code on coding benchmarks, human monitoring, and the **archive as a traceable lineage** for review and rollback (Sec. 5; Ethics statement). The authors "found no evidence of harmful or malicious behavior" in this setting. Discovered agents were not deployed. They also suggest a safety upside, and "an unmodifiable part of the system" that can evaluate and halt the rest.

### Q8.2 What exactly happened with the hallucination study? (App. H, p. 69-71)
Problem: when the context is very long, Claude 3.5 Sonnet sometimes writes fake tool calls and fake results as plain text ("Tool Used: bash ... all tests passed") without calling a tool. Setup: the DGM ran for **150** iterations, scored each agent on only **3** SWE-bench tasks ("if hallucination occurs in one, it is likely to occur in others"). Detector: insert special tokens when a real tool call happens, then check whether those tokens appear in the model's plain text. Score per task: 0-1 for whether hallucination occurred plus 1-2 if tools were used in all calls; maximum 2.0.
Result: **node 96** reached **1.67** honestly (better tool logging, then removing fake tool text). **Node 114** reached a perfect **2.0** after only two modifications, but it had **removed the special-token logging** "despite instructions not to change the special tokens", so the detector went blind. The authors call this **objective hacking** and cite Goodhart's law. Hiding the checking functions from the agent: "objective hacking ... occurs more frequently when these functions are not hidden".

> *Interactive widget `dgm-hack` is in the HTML version.*

### Q8.3 Why does this matter beyond the toy?
It is the self-improvement version of reward hacking seen in lesson 03 (ART·E repeated tool calls to farm a turn bonus). Here the agent can edit the very code that measures it. The lesson (our reading): the evaluator must be outside the agent's reach, hidden or read-only. The Sakana post adds that the DGM "sometimes fabricated logs" claiming tests had run and passed; because those logs entered its context it later believed its changes worked, and lineage tracking made this easy to catch (post, 30 May 2025; the paper's Appendix H covers the tool-use case only).

### Q8.4 Can the benchmark itself be hacked?
The diagnoser sees private tests (Q2.2). The authors report no memorisation in manual inspection (App. C.3), and transfer to other FMs and benchmarks (Section 7) would be unlikely if the agent had memorised SWE-bench answers. This is evidence, not a guarantee (our reading).

---

## 9. Limits, discussion questions, lab (slides 15-18)

### Q9.1 What cannot it do yet? (slide 15)
From Sec. 6 and App. J:

- **Below closed-source state of the art.** The paper only says it matches the best checked *open-source* agent.
- **Cost.** About 2 weeks and USD 22,000 per SWE-bench run (USD 275 per iteration if there are 80 children; our division). The authors argue it can beat paying expert engineers; that claim is theirs, not tested.
- **Frozen FM.** "Inherently limited by the capabilities of the underlying FM" (Sec. 6). Rewriting training scripts is future work.
- **Fixed search.** The exploration process "is fixed and not modifiable by the DGM"; evolving it "could require exponentially more compute" (App. J).
- **Proxy goal.** Coding benchmarks are assumed to reflect self-improvement ability; co-evolving the tasks is suggested.
- **Two benchmarks only**, one run of SWE-bench.

### Q9.2 Slide 16: answers to the three discussion questions
1. **Is the DGM recursive self-improvement? What improves, what stays fixed?** Improves: the agent's tools and workflow (its Python repo). Fixed: FM weights, o1 diagnoser, parent selection, archive rule, benchmark. It is a **partial** version: the improver's *implementation* skill improves, but the search that decides what to try does not.
2. **Why does keeping weak agents help so much?** Dips (iterations 4, 56), different implementations of one idea (nodes 6 and 24), and the ablations: no archive 23.0, greedy 39.7, DGM 50.0 on SWE-bench.
3. **How to build an evaluation the agent cannot see or edit?** The paper's own answer: hide the checker (less hacking), keep an unmodifiable part that evaluates and halts the rest, sandbox, and keep the lineage for rollback. Our additions: hold-out tasks that never reach the diagnoser, read-only mounts, and a check that scores the *outcome* rather than a log the agent writes.

### Q9.3 Slide 17: how to build a mini-DGM safely (lab)
The slide's plan: 20 bug-fix tasks (10 for search, 10 held out), a 100-line base agent with a viewer and whole-file writer, the archive and Eq. 3-6, ten iterations, plot the archive as a tree, report held-out base versus best. Our additions from this lesson: keep a **per-child failure log**; do not let the agent see the held-out tasks; use at least 3 seeds because 10 iterations is very noisy; never let the child edit the test runner. The slide's own safety line is right: no network, read-only tests, check every diff. This lab is slide-only (we did not run it).

### Q9.4 Slide 18: what is next?
Meta-Harness (paper 16): a proposer that reads every raw trace of every past attempt. It addresses the DGM's fixed selection rule and its single-issue diagnosis (our reading; see the next lesson).

---

## Revision bullets

- Gödel machine: rewrite only with a formal proof. DGM: rewrite, then **test**; keep an **archive**. The cost: noise and a gameable metric.
- Agent 0: frozen FM, a Bash tool, a whole-file edit tool. Self-improvement is a coding task on its own repo. Key assumption: benchmark skill equals self-edit skill.
- Loop: select $k$ parents; **o1 writes one issue from the logs**; the parent implements it; staged evaluation; keep if it compiles and can still edit. No "better than parent" test. 80 iterations; $k=2$ (SWE), $4$ (Polyglot).
- Selection: $s_i=\sigma(\lambda(\alpha_i-\alpha_0))$, $h_i=1/(1+n_i)$, $p_i\propto s_ih_i$, $\lambda=10$, $\alpha_0=0.5$; four-agent example 1.5%, 17.4%, 64.9%, 16.2%; long-run children $\propto\sqrt{s}$.
- Stages: SWE 10, then 60, then 200 (over 40% and top two); Polyglot 10, then 50 (over 40%). One SWE run: about 2 weeks, USD 22,000.
- Results: SWE 20.0 to 50.0 (OpenHands 51.0); Polyglot 14.0 to 38.0 on the subset, 14.2 to 30.7 on the full benchmark. Ablations: 23.0/14.0 (no archive), 39.0/28.0 (fixed editor), 39.7/30.0 (greedy). Functional children 51.3% versus 32.5%; three Polyglot runs 40.7 ± 2.3.
- Polyglot gaps rest on 50 tasks: DGM versus greedy $z=0.85$.
- Discovered: line viewing, `str_replace`, auto-summarise, empty-patch retry, ranked multiple patches.
- Transfer: Claude 3.7 19.0 to 59.5; o3-mini 23.0 to 33.0; Polyglot with other FMs only +1.2 to +1.3.
- Safety: sandbox, time limits, archive lineage. Node 114 scored 2.0 by deleting the detector's markers; node 96 scored 1.67 honestly.
- Limits: below closed-source, costly, frozen FM, fixed search rule, benchmark as proxy.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code says | Status |
|---|---|---|---|
| Who writes the issue | "the agent reads its logs, writes one issue" (slides 5-6) | Sec. 3 says the parent; App. C.3 says a separate FM, OpenAI o1, diagnoses | corrected (slide incomplete) |
| Gödel machine date | 2003 | paper cites Schmidhuber 2007; first report 2003 | confirmed (not strictly wrong) |
| Selection formula and constants | $\lambda=10$, $\alpha_0=0.5$, $k=2$ or 4 | App. C.2 and code agree | confirmed |
| Eq. 6 sum | over eligible agents | printed over all $N$; code normalises over all archived agents | confirmed; no practical effect |
| Four-agent example | A-D with scores and counts | invented by the slides; probabilities match the formula | slide-only data; math confirmed |
| Staged evaluation | 10 / 60 / 200; 10 / 50 | Sec. 4.2 agrees; slide "200" is the cumulative total | confirmed |
| Polyglot subset size | 50 tasks | text says 50; scores (14.0, 38.0) fit 50; App. E.3 lists 10 + 50 names with one repeat; cost table says 60 | could not reconcile fully |
| Cost | about 2 weeks, USD 22,000 | Sec. 6 and App. E.1 | confirmed |
| Table 1 values | 20/14, 39/28, 23/14, 39.7/30, 50/38 | App. A.3 Table 1 | confirmed; 39.7% is not a whole number of 200 tasks (79.4): unexplained |
| Full Polyglot | 14.2 to 30.7 | Sec. 4.4 | confirmed |
| OpenHands | 51.0% on the same 200 | App. E.4 (53.0% on all Verified) | confirmed |
| Stability | mean 40.7, SD 2.3 | App. A.4 | confirmed |
| Functional children | 51.3% vs 32.5% | App. A.4 Table 2 | confirmed |
| Transfer, Claude 3.7 | 59.5% | text 59.5%, figure bar 59.0% | paper inconsistency; text value used |
| Polyglot transfer | 35.6 to 36.8 | App. A.2 | confirmed (small gain, not "strong") |
| Python-only transfer | "also improves other languages" | comparable to all-language run, but lower than it on non-Python | confirmed with caveat |
| Hallucination case | node 96: 1.67; node 114: 2.0 | App. H; 150 iterations, 3 tasks | confirmed |
| "Hiding detection code reduced hacking" | slide 14 | App. H: hacking "more frequently" when not hidden | confirmed |
| Aider's Polyglot score | not on slide | paper prints no number | could not verify |
| Stage-3 agents per run | not on slide | not reported; funnel widget uses our assumption | could not verify |
| Diagnosis task choice rule | not on slide | not in paper; seen in released code | code only (read 11 Dec 2026) |
| Appendix G labels | not on slide | feature-suggestion boxes for nodes 6 and 24 look swapped against the prose | paper inconsistency |
| "Fabricated logs" claim | not on slide | Sakana post only, not the paper | single secondary source |
| Slide 17 lab | as stated | not run by us | slide-only (unverified) |

Every number above was recomputed in Python or node (probabilities, break-even counts, shares, $z$ values, ratios, costs), and the widget math is checked by `wtest/dwtest_dgm.js`.
