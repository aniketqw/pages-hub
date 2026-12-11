# Meta-Harness: letting a coding agent optimise the code around a model (a question-driven lesson)

Deck: `slides/self-improving-agents_meta-harness-slides.pdf` (17 slides). Main source: the **Meta-Harness paper** (Lee, Nair, Zhang, Lee, Khattab, Finn; arXiv **2603.28052** v1, 30 Mar 2026; local copy `papers/16_Meta-Harness.pdf`, 26 pages). Second sources: the official repositories `stanford-iris-lab/meta-harness` (framework) and `stanford-iris-lab/meta-harness-tbench2-artifact` (the TerminalBench-2 harness), both read on 11 Dec 2026. The verified chapter is `guide/62-meta-harness.md` (math and errata).
Rule: the paper decides what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Explanations that are not in a source are marked *our reading*.
**ID correction.** The library label for this paper was "arXiv 2611.08615". That ID is a different paper (s3, multi-agent RL; checked on arxiv.org). The Meta-Harness ID is **2603.28052**, as printed on page 1 of the PDF.
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART·E](03-art-e-email-agent.md).

---

## 0. The flow of the deck

One question drives the deck: **can we automate the work of a "harness engineer", the person who edits the code around a fixed model, if the automatic optimiser may read everything that happened in earlier attempts?**

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar8" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar8)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">harness matters (6x)</text><text x="105" y="100">built by hand; old</text><text x="105" y="118">optimisers see little</text>
<text x="325" y="62" font-weight="bold">2. The method</text><text x="325" y="82">coding-agent proposer</text><text x="325" y="100">filesystem of code,</text><text x="325" y="118">scores, raw traces</text>
<text x="545" y="62" font-weight="bold">3. The evidence</text><text x="545" y="82">text classification</text><text x="545" y="100">math retrieval, TB-2</text><text x="545" y="118">traces vs summaries</text>
<text x="760" y="62" font-weight="bold">4. Read it critically</text><text x="760" y="82">what it found</text><text x="760" y="100">limits, same-task test</text><text x="760" y="118">is it self-improvement?</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: harness matters, so search over it; do not compress feedback; show it works; check the claims.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (harness, objective), 3 (older optimisers see too little), 4-5 (thesis, three parts), 6 (the loop), 7 (what the proposer reads), 8 (text classification), 9 (ablation), 10 (math retrieval), 11 (TerminalBench-2), 14 (limits) | full sections with questions |
| EXAMPLE | 12 (how the proposer debugged itself), 13 (three discovered harnesses), 16 (lab) | "try it" blocks and a table |
| COMPARE | 15 (discussion: summaries, parent rule, self-improvement) | answered in Section 8 |
| REFERENCE | 1 (title), 17 (next lesson) | listed in the checks table |

### Background box: words you need first

- **Language model (LM)**: a program that reads text and writes text. Here it is **frozen**: its weights never change.
- **Harness**: the code around the model. It decides what the model sees at each step: the prompt, retrieved examples, memory, tool results, and when to stop. (Paper, Sec. 3: "a stateful program that wraps a language model".)
- **Stateful**: it keeps information between steps, for example a memory of earlier examples.
- **Rollout / trajectory** $\tau$: the full record of one run of the harness on one task.
- **Trace**: the log of a rollout: prompts, model outputs, tool calls, state updates. Raw means unedited.
- **Reward** $r(\tau,x)$: a score for one rollout (here: accuracy or pass/fail).
- **Proposer**: the program that writes new harnesses. Here it is a **coding agent**: an LM that can run shell commands and edit files (Claude Code with Opus 4.6).
- **Search set / test set**: the search set is used to score candidates during search. The test set is kept hidden until the end.
- **Pareto frontier**: the harnesses that no other harness beats on all goals at once (for example accuracy up, context down).
- **grep, cat**: shell commands. `grep` finds lines that match a pattern. `cat` prints a file.
- **Skill**: a short text file that tells the coding agent its role and rules.
- **Text optimiser**: a method that improves a text or code artifact in a loop, using feedback (OPRO, TextGrad, GEPA, AlphaEvolve and others in Table 1).

---

## 1. What is a harness, and why does it matter? (slide 2)

### Q1.1 What exactly is a harness? Is it the prompt?
No. The prompt is one part. The paper (Sec. 3) defines it as the code that "determines what context the model sees at each step". In its experiments each harness is "a single-file Python program" that handles prompting, retrieval, memory and orchestration (Sec. 3, "Practical implementation"). The full files are "on the order of 100-1000 lines" (App. B).
Our analogy: the model is a fixed, talented employee. The harness is the office process: which papers reach the desk, which old cases are shown, what must be written down, and when to stop.

### Q1.2 What is the "6x gap" and how much should I trust it?
The first sentence of the paper says changing the harness around a fixed model "can produce a 6x performance gap on the same benchmark", citing reference [47] (a SWE-bench Mobile paper). The deck says "up to". It is a motivating claim from a different source, not a result of this paper. We did not check [47]. Treat it as *context, not evidence*.

### Q1.3 What is the formula on slide 2 and what does each symbol mean?
The paper's only displayed equation (Sec. 3):

$$H^\ast=\arg\max_H\ \mathbb E_{x\sim\mathcal X,\ \tau\sim p_M(H,x)}\big[r(\tau,x)\big]$$

- $M$: the fixed model. $\mathcal X$: the distribution of tasks. $x$: one task.
- $H$: a harness, i.e. a program. $\tau\sim p_M(H,x)$: the rollout you get when harness $H$ runs model $M$ on task $x$. It is random because the model samples.
- $r(\tau,x)$: the reward of that rollout.
- $\arg\max_H$: pick the harness with the highest expected reward.

How this differs from reinforcement learning (RL): in RL the variable is the weight vector $\theta$ and you can take gradients. Here the variable is **a program**. There is no gradient, the space is discrete and huge, and one evaluation of the objective costs a whole benchmark run. So this is black-box search, where the coding agent is a smart mutation operator (*our reading*, consistent with the paper's "code space" framing in Sec. 3).

In practice you only see the average over a finite search set of $n$ tasks. For pass/fail rewards that average has standard error

$$\operatorname{SE}\approx\sqrt{\frac{J(1-J)}{n}}$$

For $n=100$ and $J=0.45$ this is $0.050$ (5 points). For TerminalBench-2 ($n=89$, $J=0.764$) it is $0.045$. Keep this number for Section 7.

### Q1.4 When there are two goals, what is "best"? (Pareto, Sec. 3)
The paper: "When multiple objectives are relevant (e.g., accuracy and context cost), we evaluate candidates under Pareto dominance". Harness $H_a$ **dominates** $H_b$ if

$$J(H_a)\ge J(H_b),\qquad c(H_a)\le c(H_b),\qquad\text{and one of the two is strict.}$$

The frontier is every harness that nobody dominates. Algorithm 1 returns it, and only the frontier goes to the test set.

> *Interactive widget `mh-pareto` is in the HTML version.*

Table 2 check (done by code): the frontier is Zero-shot, Few-shot (8), Few-shot (32) and Meta-Harness. Few-shot (all), MCE and ACE are dominated, ACE only by Meta-Harness.

---

## 2. Why do earlier optimisers fall short? (slide 3)

### Q2.1 What did the earlier methods see, and why is that a problem?
Table 1 of the paper lists the context per optimisation step: OPRO 0.002 million tokens, GEPA 0.008, Feedback Descent 0.012, TextGrad 0.015, AlphaEvolve 0.022, TTT-Discover 0.026, **Meta-Harness 10.0**. (The slide leaves out OPRO.) The ratios, recomputed: $10/0.008=1{,}250$ times GEPA, $10/0.026=385$ times TTT-Discover, $10/0.002=5{,}000$ times OPRO. The paper says "roughly three orders of magnitude" (Sec. 1).
Why it matters (Sec. 1): harnesses "act over long horizons". One choice about what to store or when to retrieve "can affect behavior many reasoning steps later". "Compressed feedback often removes the information needed to trace downstream failures to earlier harness decisions." The paper also calls the small budgets "a pragmatic scalability choice, not evidence that longer-range dependencies are uninformative".

### Q2.2 What does "10 million tokens" mean? Is that what the proposer reads?
No. It is the *diagnostic information one evaluation can produce* ("up to 10,000,000 tokens", Sec. 1) and the paper's "best estimate" for Table 1 in the largest setting of each paper. The proposer does not read it all. It reads a median of 82 files per iteration (Section 5). The Table 1 numbers for the other methods are the authors' estimates, not measurements from those papers' own reports.

### Q2.3 If everything cannot fit in one prompt, what is the alternative?

> *Interactive widget `mh-budget` is in the HTML version.*

With 40 stored candidates at $10^7$ tokens each, the history is $4\times10^8$ tokens. A $10^6$-token window holds $1/400=0.25\%$ of it. So *some* selection is unavoidable. Older methods pick the selection rule in advance (a window, a summary, a critique template). Meta-Harness lets the agent choose after looking. The paper links this to retrieval-augmented generation and memory agents: "useful context should often be accessed adaptively rather than monolithically packed" (Sec. 1).

---

## 3. The thesis and its three parts (slides 4-5)

### Q3.1 What is the one-sentence thesis?
"Give the optimizer the raw history, not a summary" (slide 4). The paper's version (Sec. 1): the key design choice is to "expose full history through a filesystem, enabling selective diagnosis of raw prior code and execution traces rather than optimization from compressed per-candidate summaries."

### Q3.2 Why a coding agent and not just a bigger prompt to a plain LM?
Sec. 1: "the amount of experience quickly exceeds context limits, so the proposer must decide what to inspect and validate edits through direct interaction with the codebase." A coding agent can run `grep`, open files, diff two candidates and test its own edit. A plain LM with one fixed prompt cannot. Sec. 3 adds: the action space "is closely aligned with the read-write-execute workflows on which frontier coding assistants are trained". Footnote 1 says the workflow "only became practical recently", after coding-agent improvements around early 2026.

### Q3.3 What are the three parts?

| Part | In the paper |
|---|---|
| Proposer | Claude Code with Opus 4.6, plus "a minimal domain-specific skill" that says where to write harnesses, how to inspect old ones and which files it may not modify (Sec. 3) |
| Filesystem | one directory per evaluated harness: source code, scores, execution traces (prompts, tool calls, outputs, state updates) |
| Population and Pareto frontier | all evaluated harnesses are kept; the frontier is returned. "No parent-selection rule" (Sec. 3) |

### Q3.4 What is a "parent-selection rule" and why leave it out?
Many search methods pick one earlier candidate (the parent) to improve next. GEPA, OpenEvolve and TTT-Discover each have a fixed rule for this (Sec. 4.1, App. E). Meta-Harness has none: the proposer "is free to inspect any prior harness and its execution trace" (Sec. 3). The paper's reason: "by leaving diagnosis and edit decisions to the proposer rather than hard-coding search heuristics, Meta-Harness can improve automatically as coding agents become more capable."
What it gains: the final math harness is "a merge of two successful search lineages, autonomously combined by the proposer" (App. B.2). A one-parent rule cannot do that. What it may lose (*our reading*, also slide 15 question 2): no built-in pressure to explore. If the proposer fixates on one idea, nothing in the loop forces variety. The paper does not test this.

### Q3.5 What does the proposer have to hand in?
Algorithm 1: each proposed harness must pass **interface validation** before it is evaluated. App. D: "a small validation test that imports the module, instantiates the class, and calls both methods on a tiny set of examples". Failures are caught "in seconds" and cost almost nothing. Scoring runs outside the proposer ("Automate evaluation outside the proposer", App. D).

---

## 4. The loop (slide 6)

<svg viewBox="0 0 860 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<defs><marker id="mh8" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="15" y="30" width="230" height="170" rx="10" fill="#fff9db" stroke="#e8890c"/>
<text x="130" y="52" text-anchor="middle" font-weight="bold">Filesystem D</text>
<text x="130" y="76" text-anchor="middle">H_001/ harness.py</text><text x="130" y="94" text-anchor="middle">scores.json  traces/</text>
<text x="130" y="120" text-anchor="middle">H_002/ ...</text><text x="130" y="144" text-anchor="middle">H_n/ (up to 10 M tokens</text><text x="130" y="162" text-anchor="middle">of logs per evaluation)</text>
<rect x="300" y="30" width="230" height="130" rx="10" fill="#e7ecff" stroke="#3b5bdb"/>
<text x="415" y="52" text-anchor="middle" font-weight="bold">Proposer (coding agent)</text>
<text x="415" y="76" text-anchor="middle">1 read with grep / cat</text><text x="415" y="96" text-anchor="middle">2 find a failure and a cause</text><text x="415" y="116" text-anchor="middle">3 write k new harness files</text><text x="415" y="142" text-anchor="middle" fill="#555">never sees test results</text>
<rect x="585" y="30" width="125" height="60" rx="10" fill="#ffe3e3" stroke="#c92a2a"/>
<text x="647" y="55" text-anchor="middle" font-weight="bold">Validate</text><text x="647" y="75" text-anchor="middle">tiny run</text>
<rect x="585" y="120" width="260" height="80" rx="10" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="715" y="144" text-anchor="middle" font-weight="bold">Evaluate (outside the proposer)</text><text x="715" y="164" text-anchor="middle">frozen model M runs each harness</text><text x="715" y="182" text-anchor="middle">on the SEARCH set; log everything</text>
<g stroke="#444" stroke-width="1.6" fill="none" marker-end="url(#mh8)"><path d="M245,95 L298,95"/><path d="M530,60 L583,60"/><path d="M647,90 L647,118"/><path d="M585,170 C480,260 300,260 200,202"/></g>
<text x="270" y="86" text-anchor="middle" font-size="12">reads</text><text x="556" y="52" text-anchor="middle" font-size="12">k files</text><text x="400" y="262" text-anchor="middle" font-size="12">new folder added to D, then repeat N times</text>
<text x="430" y="292" text-anchor="middle" fill="#666">After N iterations: return the Pareto frontier of D; only then run the held-out test set.</text>
</svg>

### Q4.1 Walk me through one iteration with real settings.
Algorithm 1 and Sec. 4: seed the population with the baselines (zero-shot, few-shot, ACE, MCE for classification). Each iteration: the proposer reads the filesystem, writes $k$ new harnesses, each one that passes validation is evaluated and stored. After $N$ iterations return the frontier. Budgets reported:

| Domain | Iterations | Candidates | Source |
|---|---:|---:|---|
| Text classification | 20 | $20\times2=40$ | Sec. 4.1 |
| Math retrieval | 40 | 109 | Sec. 4.2 |
| TerminalBench-2 (analysis run) | 10 | not stated | App. A |
| "a typical run" | 20 | about 60 | Sec. 3 |

Check: 109 candidates from 40 iterations means about 2.7 per iteration (or 2.65 if the 3 seed harnesses are counted in the 109). So $k$ is not fixed. Also the Sec. 3 "typical run" of 60 harnesses in 20 iterations is 3 per iteration, while classification used 2. The paper does not reconcile these. A run "completes in a few hours of wall-clock time" (Sec. 5). **No money cost is reported** (our check of the whole text).

### Q4.2 Why is the search set hidden from the test set, and who protects that?
Sec. 3: "The proposer never sees test-set results; its only feedback comes from the search set." Candidates are selected "solely based on search-set performance" (Sec. 4.1). Slide 14 says "Keep the scorer outside the folders the proposer can read". That wording is **not an author quote**. The paper's own versions are the two sentences above and "Automate evaluation outside the proposer". The advice is consistent with them. It matters because the proposer is a capable agent with shell access: if it could read the scorer or test labels, it could hack the score (*our reading*, the same hazard as the reward hack in lesson 03).

### Q4.3 What does the "skill" do, and how much does it matter?
App. D: "iterating on the skill text had a larger effect on search quality than changing iteration count or population size." Advice: constrain outputs and forbidden actions, not the diagnosis procedure. Also: "after enough iterations, the accumulated traces often shape the proposer's behavior more than the skill itself" (the authors' intuition from logs, not a measured result). The paper gives no experiment on skill text.

### Q4.4 Is Meta-Harness itself a harness?
Yes, and the paper says so (Sec. 3): it "determines what information the proposer model sees during search". Hence the name. To avoid confusion, "harness" in the rest of the paper means the task harness being optimised.

---

## 5. What does the proposer actually read? (slide 7)

### Q5.1 What do the numbers mean?
From App. A.1 (Table 8), one TerminalBench-2 run of 10 iterations with Opus 4.6: median **82** files read per iteration (range 69-99). By type: harness source code 41%, execution traces 40%, score and summary files 6%, other 13%. These add up to 100. In files: $82\times0.41\approx34$ code files, $82\times0.40\approx33$ trace files, $82\times0.06\approx5$ score files.

<svg viewBox="0 0 760 170" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<text x="380" y="20" text-anchor="middle" font-weight="bold">Files read per iteration, by type (Table 8, median 82 files)</text>
<rect x="40" y="40" width="287" height="44" fill="#3b5bdb"/><text x="183" y="67" text-anchor="middle" fill="#fff">code 41%</text>
<rect x="327" y="40" width="280" height="44" fill="#2b8a3e"/><text x="467" y="67" text-anchor="middle" fill="#fff">raw traces 40%</text>
<rect x="607" y="40" width="42" height="44" fill="#e8890c"/><text x="628" y="102" text-anchor="middle">scores 6%</text>
<rect x="649" y="40" width="91" height="44" fill="#adb5bd"/><text x="694" y="67" text-anchor="middle">other 13%</text>
<text x="40" y="140" fill="#555">Scores and summaries are only 6% of what the proposer chooses to open: it goes to code and traces.</text>
</svg>

### Q5.2 Does this show that traces are needed?
No, it shows what the agent *chose to open*, not what *caused* the gains. The paper's own wording: "the proposer's access pattern is non-Markovian: it routinely inspects the majority of available history rather than conditioning only on the most recent parent". The causal test is the ablation (Section 6).

### Q5.3 "It refers to more than 20 earlier candidates per step": where is that from?
The paper says it in Sec. 1: "referencing over 20 prior candidates per step (Appendix A)". But Appendix A and Table 8 give no such number (we searched the full text). The slide copies the claim. Status: **stated in the paper, not supported by a table we could find**.

### Q5.4 What does the whole run cost?
Not reported. Table 1 says up to 10 M tokens per evaluation. The evaluation count is the main cost, which is why the optimiser comparisons use equal numbers of evaluations (Sec. 4.1: "the same budget of proposal harness evaluations").

---

## 6. Online text classification, the ablation and the baselines (slides 8-9)

### Q6.1 What is the task?
"Online text classification" (Sec. 4.1, following the ACE and MCE papers): an LM receives labelled examples one at a time, **updates its memory**, and is tested on a held-out set. The harness decides what to put in memory and what to show at each prediction. Model: GPT-OSS-120B. Three datasets chosen "for difficulty and domain diversity": LawBench (criminal charges, **215** classes), Symptom2Disease (**22** classes), USPTO-50k (precursor reactants, **180** classes).

### Q6.2 What are the baselines and why these?
Zero-shot (no examples), few-shot with $N\in\{4,8,16,32,\text{all}\}$ examples, and the two hand-designed state-of-the-art context managers: **ACE** (reflective memory curation) and **MCE** (a library of natural-language skills). The search population is also seeded with them (zero-shot, few-shot, ACE, MCE).

### Q6.3 What are the main results? (Table 2, test set)

| Harness | USPTO | S2D | Law | Avg | Context (K tokens) |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 12.0 | 63.2 | 7.0 | 27.4 | 0 |
| Few-shot (all) | 15.0 | 78.3 | 29.0 | 40.8 | 12.3 |
| MCE | 14.0 | 83.0 | 23.0 | 40.0 | 28.5 |
| ACE | 16.0 | 77.8 | 29.0 | 40.9 | 50.8 |
| **Meta-Harness** | 14.0 | 86.8 | 45.0 | **48.6** | 11.4 |

Recomputed: the average is the plain mean of the three columns, $(14.0+86.8+45.0)/3=48.6$. Gain over ACE $48.6-40.9=7.7$, over MCE $8.6$. Context ratio $50.8/11.4=4.46$, so "about 4x less" (slide and abstract) is right. Two things to notice. **USPTO is not improved** (14.0 against ACE 16.0), so the average hides a loss. And **LawBench carries the gain**: $45.0-29.0=16$ points, which alone moves the three-dataset average by $16/3=5.3$ points. Our reading: LawBench has 215 labels, and the discovered harness (Label-Primed Query) lists all labels first (App. B.1). That fits, but the paper does not run an ablation of that component.
Units: Table 2 gives 11.4 K **tokens**. Table 9 gives the same harness as 45.5 K **characters**. $45.5/11.4=3.99$, about 4 characters per token, so they agree.

### Q6.4 Is it fair to compare with other optimisers? (Table 4, Fig. 1, Fig. 4)
Sec. 4.1 says all text optimisers get "the same proposer configuration (Opus-4.6 with max reasoning)", choose by search-set score, and get the same budget of evaluations. Compared: Best-of-N (independent samples from the seed, a control for "does search matter at all"), OpenEvolve, TTT-Discover (only its PUCT reuse rule) and GEPA.

| Method (search set) | Median | Best |
|---|---:|---:|
| GEPA | 32.6 | 40.2 |
| Best-of-N | 34.0 | 44.2 |
| OpenEvolve | 39.1 | 43.3 |
| TTT-Discover | 34.1 | 45.6 |
| **Meta-Harness** | **50.0** | **56.7** |

Differences: median $50.0-34.0=16.0$ over Best-of-N; best $56.7-45.6=11.1$ over the best competitor, matching "more than 10 points". Claim: Meta-Harness matches their final accuracy "in 0.1x the evaluations".
**Inconsistency in the paper:** Sec. 1 says "after 60 proposals with only four", while Sec. 4.1 says 40 candidates and the Fig. 1 and 4 axes end at 40. Ten times fewer than 40 is 4, so the 60 looks like a slip or a different count. We could not resolve it. Also note GEPA's best (40.2) is below plain Best-of-N's best (44.2). The authors say per-candidate reflection suits short tasks, not stateful harnesses (App. E). They do not ablate that reason.

### Q6.5 What is the key ablation, and what does each row mean? (slide 9, Table 3)
Question asked: *which part of the proposer's access matters?* Three conditions, all in text classification:

| Proposer sees | Scores | Code | Summary | Raw traces | Median | Best | Beat zero-shot |
|---|---|---|---|---|---:|---:|---:|
| Scores only | yes | yes | no | no | 34.6 | 41.3 | 26 |
| Scores + LLM summary | yes | yes | yes | no | 34.9 | 38.7 | 23 |
| Full (Meta-Harness) | yes | yes | no | yes | **50.0** | **56.7** | 39 |

The paper: "even its median candidate outperforms the best candidate found under either ablation", and "summaries do not recover the missing signal, and may even hurt". Check: $50.0-41.3=8.7$ and $50.0-38.7=11.3$. The median column is the fair comparison because a maximum is inflated by chance (Section 7).
What it proves: with the same proposer and loop, removing raw traces costs about 15 points of median. What it does **not** prove: that summaries can never help. One summariser design was tried, in one domain. The summaries' content and the summariser model are not described in the main text. The count column's denominators are not given. The run total is about 40 (20 iterations $\times$ 2), so 39 of 40 is likely, but this is *our reading*.

<svg viewBox="0 0 700 220" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<text x="350" y="20" text-anchor="middle" font-weight="bold">Table 3: median and best search-set accuracy by what the proposer sees</text>
<line x1="150" y1="190" x2="660" y2="190" stroke="#333"/>
<text x="140" y="75" text-anchor="end">scores only</text><rect x="150" y="55" width="207" height="14" fill="#adb5bd"/><rect x="150" y="71" width="248" height="14" fill="#dee2e6"/><text x="404" y="83" font-size="12">best 41.3</text><text x="363" y="67" font-size="12">median 34.6</text>
<text x="140" y="125" text-anchor="end">+ summary</text><rect x="150" y="105" width="209" height="14" fill="#adb5bd"/><rect x="150" y="121" width="232" height="14" fill="#dee2e6"/><text x="388" y="133" font-size="12">best 38.7</text><text x="365" y="117" font-size="12">median 34.9</text>
<text x="140" y="175" text-anchor="end" font-weight="bold">full traces</text><rect x="150" y="155" width="300" height="14" fill="#3b5bdb"/><rect x="150" y="171" width="340" height="14" fill="#9ab4ff"/><text x="496" y="183" font-size="12">best 56.7</text><text x="456" y="167" font-size="12">median 50.0</text>
<text x="150" y="208" font-size="12" fill="#555">bar length = accuracy x 6 px (dark = median, light = best)</text>
</svg>

### Q6.6 Does the discovered harness work on other datasets? (Table 5)
Yes, modestly. On nine datasets unseen during search, Meta-Harness averages **73.1** against ACE 70.2 (recomputed means 73.14 and 70.23; gap 2.9, as the caption says) and uses 7.3 K context against ACE's 11.7 K. It is best or tied on 6 of 9 (5 strictly; SciTail is a tie with Few-shot (8), 91.3). It loses to ACE on FiNER (67.0 against 74.0) and FPB (94.0 against 96.7). The paper also notes more few-shot examples hurt in 7 of 9 tasks (32 to all: we recomputed 7). Our reading: this supports "not overfit to the three search datasets", but a 2.9-point average gain over nine tasks with one run per method is a small separation.

### Q6.7 What did it discover? (slide 13, App. B.1)
Not one harness but a family on the frontier (Table 9). Two ends:

- **Draft Verification** (cheapest): retrieve the 5 nearest labelled examples, make a draft label; then retrieve 5 "confirmers" with the same label and 5 "challengers" with different labels and decide to keep or change. Table 9: 40.1 average, 5.4 K characters.
- **Label-Primed Query** (most accurate, the one in the main table): one prompt with a *label primer* (all valid labels), a *coverage block* (best example per label) and *contrastive pairs* (similar examples with different labels), using TF-IDF retrieval. Table 9: 48.6, 45.5 K characters.

The eight Table 9 variants are mutually non-dominated (accuracy 40.1 to 48.6 as context rises), which is the smooth curve in Fig. 3. The paper says the proposer can find points along the curve "given only the current metrics and the desired trade-off".

---

## 7. Retrieval for olympiad math and TerminalBench-2 (slides 10-11)

### Q7.1 Why retrieval for math, and what exactly is searched?
Sec. 4.2: solutions "often share reusable proof patterns", yet retrieval "has not become a standard ingredient" for reasoning-heavy math. The authors say "success depends less on adding retrieval per se than on discovering the right retrieval policy". So they let the policy emerge from search.
Setup: a corpus of **535,356** solved problems from 8 sources (Table 10; the text says "$\ge500{,}000$"), deduplicated and decontaminated (exact prefix match, then Jaccard similarity 0.8) against the evaluation sets **and** the search set. Search: 40 iterations, a 250-problem search set (OlympiadBench and Omni-MATH hard), 109 candidates, selected with GPT-OSS-20B. Test: **200** IMO-level problems (100 + 60 + 17 + 23, Table 11), three samples each, four held-out models never used in search.

### Q7.2 What are the results? (Table 6, pass@1)

| Method | GPT-5.4n | GPT-5.4m | Gem-3.1FL | Gem-3F | GPT-20B | Avg |
|---|---:|---:|---:|---:|---:|---:|
| No retriever | 23.0 | 28.8 | 28.6 | 42.6 | 47.6 | 34.1 |
| Random few-shot | 23.1 | 24.5 | 31.0 | 40.4 | 41.8 | 32.2 |
| BM25 | 30.2 | 29.2 | 32.8 | 46.6 | 48.9 | 37.5 |
| Dense (k=5) | 31.1 | 28.3 | 37.1 | 47.2 | 46.7 | 38.1 |
| **Meta-Harness** | 31.7 | 30.4 | 34.9 | 46.3 | 50.6 | **38.8** |

Recomputed averages: 34.12, 32.16, 37.54, 38.08, 38.78. Gain over no retriever $38.8-34.1=4.7$ (the abstract's number), over BM25 $1.3$, over dense $0.7$. Strength: **no model got worse** (BM25 and Meta-Harness have no negative entry, while dense k=5 has two and random few-shot three). Weakness: the 0.7-point margin over dense retrieval is small. A 200-problem pass@1 has a standard error of about 3 points (binomial, *our estimate*), so the average ranking is not decisive. The honest claim is robustness without an extra embedding model.
The discovered harness (App. B.2) is a four-route BM25 program: a keyword-and-regex router sends each problem to combinatorics (20 candidates, dedupe to 8, rerank, keep 3), geometry (1 hard reference plus 2 raw BM25 neighbours), number theory (12 candidates, rerank, keep 3) or a default route with an adaptive number of examples.

### Q7.3 TerminalBench-2: what is the task and what is the same-task caveat?
Sec. 4.3: 89 "challenging" terminal tasks needing "long-horizon, fully autonomous execution". Search starts from Terminus 2 and Terminus-KIRA. **Search and final evaluation use the same 89 tasks.** The authors call it a "discovery problem": the goal is to find a configuration for a publicly contested benchmark. Their defences: public groups already iterate on this benchmark, it is small and costly, and a separate split "would materially weaken the search signal". Checks: manual inspection and "regex-based audits for task-specific string leakage".

### Q7.4 What are the results, and how big is the margin? (Table 7)
Claude Opus 4.6: Meta-Harness **76.4%**, against Terminus-KIRA 74.7% ($+1.7$), ranked #2. ForgeCode (81.8%) is higher, but the authors "were unable to reproduce their reported result from the publicly available code". Claude Haiku 4.5: Meta-Harness **37.6%** against Goose 35.5% ($+2.1$), ranked #1 among Haiku agents (Claude Code 27.5, Terminus 2 28.3, Terminus-KIRA 33.7).
Significance check (*our calculation*): with $n=89$ the standard errors are $0.045$ and $0.046$, the difference has SE $\approx0.064$ if the runs were independent, so $z=0.017/0.064\approx0.26$. A 1.7-point Opus margin is well inside the noise of one 89-task benchmark. (Runs are averaged over 5 trials, and a paired comparison would be tighter, but per-task results were not published.) So read the result as "competitive with the best open harness", not "better". The slide's column "Best hand-built" shows Terminus-KIRA and omits ForgeCode.
The artifact repository confirms the headline: 76.4% over 89 tasks with 5 attempts each (`--n-attempts 5`), by difficulty: Easy 4 tasks 100.0, Medium 55 tasks 81.1, Hard 30 tasks 64.7. Its README says "more details coming soon", and the score is self-reported. $76.4\%\times445=340$ passed trials (*our recomputation*, 89 tasks $\times$ 5).

### Q7.5 What did the winning harness add? (slide 13, App. B.3)
It keeps Terminus-KIRA (native tool calling, a 30 KB output cap, a multi-perspective completion checklist) and adds **environment bootstrapping**: before the first model call one shell command collects the working directory, a listing of `/app`, installed languages and package managers, and memory, and puts the result in the first prompt. It has a 15-second timeout and fails silently. The paper says it removes "2-4 exploratory turns" and adds "roughly 80 lines". It gains on **7 of 89** tasks, mainly those needing unusual tools (protein assembly, path tracing, chess engines). Slide numbers match.
A puzzle (from the verified chapter, and our check): gaining on 7 tasks is at most $7/89=7.9$ points, but the net Opus gain is 1.7. So some tasks must have lost, or trial averaging matters. Per-task losses are not reported.

---

## 8. How the proposer debugged itself (slide 12) and the discussion (slide 15)

### Q8.1 What happened in the log, and why was it picked?
App. A.2 (one run, 10 iterations, baseline in that run **64.4%**). This is the paper's qualitative evidence for *causal reasoning from traces*. Quotes are the proposer's own recorded text.

| Iteration | What it tried | Result |
|---|---|---|
| 1 | strip leaked terminal markers + loop breaker, plus a new cleanup-style prompt | 58.9% (paper writes -5.6; the numbers give -5.5) |
| 2 | remove the "pending completion" mechanism, plus the same new prompt | 57.8% (paper -6.7; numbers -6.6) |
| 3 | noticed both failures share the prompt change; tested the marker fix alone | 63.3% (-1.1) |
| 4-6 | more completion-logic, prompt-softening and "smart waiting" edits | all regressed (numbers not given) |
| 7 | **purely additive**: environment snapshot before the first call | best so far |
| 8, 10 | combine fixes; reuse a lesson from a separate run ("+18 pp") | not scored in the text |

The deck calls iterations 4-6 "direct fixes to completion logic". Per the paper only iteration 4 is that; iteration 5 edits the prompt again and iteration 6 adds smart waiting. Minor slide error.

> *Interactive widget `mh-confound` is in the HTML version.*

The widget shows why the trace matters: with only scores you have "three worse candidates". With the diffs, three equations in three unknowns give: the new prompt about $-4.4$, each structural fix about $-1.1$. The model is additive, which is *our simplification*. The proposer reasoned the same way in words. The rounding note: $58.9-64.4=-5.5$, but the paper prints $-5.6$ (probably from unrounded scores).

### Q8.2 Slide 15, question 1: when would a summary help more than raw traces?
*Our reading* (the paper does not test this). A summary can win when (a) the proposer's window is small compared with the logs, so reading raw traces wastes attention; (b) the summary is built **for the question** (for example "per-class error counts") rather than a generic compression; (c) the failure is a statistics-level pattern, not a single step. The paper's data point goes the other way: in text classification, summaries did not help ($34.9$ against $34.6$ median, best lower). Theory note (guide chapter P1): any summary is a function of the raw trace, so an ideal reader loses nothing by seeing the trace. The caveat is that the proposer is not ideal.

### Q8.3 Question 2: with no parent rule, what is lost compared with GEPA and the DGM?
See Q3.4. Gained: flexible reading and merging of lineages. Lost: explicit diversity (the DGM keeps an archive and samples parents by score and novelty) and any guarantee that all ideas get tried. The paper never ran a head-to-head on exploration.

### Q8.4 Question 3: is this self-improvement if the proposer never changes?
It depends on what "self" means (*our reading*). The model $M$ is frozen, and so is the proposer Opus 4.6. What improves is a **program** that both use. The paper's Sec. 2 calls it "credit assignment at the harness level" and the closing Discussion suggests the next step: "co-evolve the harness and the model weights". So this is *outer-loop improvement of the scaffold*, not weight self-improvement, and the proposer (Opus 4.6) is a different system from the served model in the classification and math runs. On the TerminalBench-2 Opus run both are Opus 4.6. The DGM, by contrast, edits its own agent code.

---

## 9. Limits and critique (slide 14)

### Q9.1 What does the paper itself say about limits?
There is **no Limitations section**. The pieces are scattered:

| Slide 14 item | Where the paper says it | Status |
|---|---|---|
| Overfitting: TB-2 searched and tested on the same 89 tasks | Sec. 4.3 ("discovery problem", leakage audits) | confirmed |
| One proposer (Claude Code, Opus 4.6) | Sec. 5: how the effect varies across proposers "remains for future work" | confirmed |
| Cost grows with traces, up to 10 M tokens per evaluation | Sec. 1 (as a feature of the setting, not as a limitation) | confirmed as a fact |
| Behaviour analysis from one run on one model | App. A says it draws on "the TerminalBench-2 run"; it does not call this a limit | our reading |
| Keep scorer outside the proposer's folders | Slide wording; paper has the two sentences in Q4.2 | slide wording |

### Q9.2 What would a careful reviewer add? (all *our reading*)

- **Selection bias.** Picking the best of $K$ equal harnesses inflates the score.

> *Interactive widget `mh-winner` is in the HTML version.*

Exact calculation: with $n=100$ and $K=40$ harnesses whose true accuracy is 45%, the expected best is 55.8%, inflation $+10.8$. In Table 3/4 the search-set best is 56.7 and the selected harness scored 48.6 on test (gap 8.1). Part of this gap is expected from selection alone, part may be a distribution shift. On TerminalBench-2 there is *no* held-out split, so this bias goes straight into the reported 76.4%.

- **Small margins.** Opus +1.7 ($z\approx0.26$), math +0.7 over dense retrieval. The strong results are text classification (+7.7 over ACE; ablation gaps of 9 to 11 points at the median) and the "no model got worse" result in math.
- **One run per condition.** The paper reports medians over candidates inside a run, not repeated independent runs of the whole search. Variation between runs is unknown.
- **Confounded comparison with ACE and MCE.** They are hand-written baselines run with the authors' own implementation of the setup (daggers in Table 2: "implementation from Ye et al.").
- **Compute is hidden.** No dollar cost, no number of proposer tokens. A fair "per dollar" comparison with hand tuning is not possible from the paper.
- **Dependence on a strong proposer.** Footnote 1 and Sec. 5 say it works now because coding agents improved. Weaker proposers are untested.
- **Overfitting is inspectable.** A genuine plus (Sec. 5): hard-coded if-chains or label maps in code can be read, unlike weight-space overfitting.
- **Search efficiency, a mechanism.** If each proposal beats the best with probability $q$, you need $\lceil\ln0.1/\ln(1-q)\rceil$ proposals for 90% confidence: 45 at $q=5\%$, 9 at $q=25\%$. Better diagnosis (raising $q$) is how traces could cut cost. The paper does not measure $q$; this is a model to think with.

> *Interactive widget `mh-hit` is in the HTML version.*

### Q9.3 What does the official code add?
The framework repo (`meta-harness`, MIT licence) states it is a "cleaned-up version of the code we used for the paper" and has "not been tested beyond verifying that it runs". Examples use Claude Code as the proposer, you swap proposers by adapting a `claude_wrapper.py` that must log interactions, and a new domain starts from an `ONBOARDING.md` conversation that produces a `domain_spec.md`. Two reference experiments: text classification (memory systems) and TerminalBench-2 (scaffold evolution). It reports no benchmark numbers and does not describe the skill file in detail. We could not verify the exact skill text used in the paper.

---

## 10. The lab (slide 16)

Slide 16 asks you to build a mini Meta-Harness: 10-30 labels, split into search / validation / test, two seeds (zero-shot and random few-shot), log code, score and all prompts and answers per run, run a coding agent as proposer for 5 iterations with 2 harnesses each, then repeat with a scores-only proposer and compare on test.
Notes from the paper to make it fair (App. D): start with a search set that is **hard for the baseline** and small enough for about 50 evaluations; log in JSON with consistent names; write the interface validation test first; keep evaluation outside the proposer; spend 3-5 short runs debugging the skill. Because of Section 9, run each condition more than once and compare **medians over candidates**, not the single best. Slide 17 only points to the next lesson (when to admit a harness change and keep old skills).

---

## Revision bullets

- Harness = stateful code that decides what a frozen model sees. Objective: $H^\ast=\arg\max_H\mathbb E[r(\tau,x)]$. It is search over programs, with no gradient.
- Older text optimisers see 0.002-0.026 M tokens per step; Meta-Harness up to 10 M (385 to 5,000 times more); the proposer reads selectively with `grep` and `cat`.
- Three parts: coding-agent proposer (Claude Code, Opus 4.6, a skill file), filesystem of code, scores and raw traces, Pareto frontier. No parent rule. Candidates must pass validation; scoring is outside the proposer.
- One iteration: read, hypothesise, write $k$ harnesses, validate, evaluate, log. Classification 20 iterations (40 candidates); math 40 iterations (109).
- Proposer reads a median of 82 files per iteration: 41% code, 40% traces, 6% scores, 13% other.
- Text classification (GPT-OSS-120B): 48.6 against ACE 40.9 (+7.7) with 11.4 K against 50.8 K context; USPTO is not improved; LawBench carries it (+16).
- Ablation: median 34.6 (scores), 34.9 (+summary), 50.0 (full); the full median beats both ablation bests (41.3, 38.7).
- Against other optimisers: median 50.0 against 32.6 to 39.1; matches their final score within about 4 evaluations.
- OOD: 73.1 against 70.2. Math: 38.8 against 34.1 with no retriever (+4.7), 0.7 above dense k=5, no model hurt.
- TerminalBench-2: Opus 76.4 against 74.7 (+1.7, $z\approx0.26$), Haiku 37.6 against 35.5; same 89 tasks for search and test; bootstrap helps 7 of 89 tasks.
- Limits: no limitations section; same-task test; one proposer; one run; hidden cost; best-of-$K$ bias (+10.8 at $n=100$, $K=40$).

## Checks and differences (kept at the end on purpose)

| Item | Slide / library says | Paper / code says | Status |
|---|---|---|---|
| arXiv ID | library: 2611.08615 | 2603.28052 (page 1 of the PDF); 2611.08615 is the s3 paper | corrected |
| Venue "COLM 2026" (slide 1) | stated | arXiv text names no venue; the authors' project page BibTeX lists COLM 2026 (per the guide chapter) | confirmed online (guide), not in the paper |
| "Up to 6x gap" (slide 2) | as stated | Sec. 1, citing another paper [47]; not tested here | confirmed as a claim, unverified |
| Context per step (slide 3) | GEPA 0.008 ... Meta-Harness 10.0 | Table 1 (OPRO 0.002 omitted on the slide); authors' own estimates | confirmed |
| "More than 20 earlier candidates per step" (slide 7) | stated | Sec. 1 cites App. A; App. A has no such number | not found in the cited place |
| 82 files; 41/40/6% (slide 7) | stated | Table 8 (13% "other" not on the slide) | confirmed |
| 4x less context (slide 8) | +7.7 over ACE | $50.8/11.4=4.46$; $48.6-40.9=7.7$ | confirmed |
| "60 proposals with only four" | Sec. 1 | Sec. 4.1 says 40 candidates; axes end at 40 | paper inconsistency, could not resolve |
| Candidates per iteration | slide: 40 and 109 harnesses | 109 from 40 iterations; "typical run" 60 in 20 | confirmed numbers, $k$ varies |
| Ablation (slide 9) | 34.6 / 41.3, 34.9 / 38.7, 50.0 / 56.7 | Table 3 | confirmed; denominators for the counts not stated |
| Corpus "over 500,000" (slide 10) | stated | 535,356 (Table 10) | confirmed |
| Math search set | slide: 250 problems | Sec. 4.2: 250; App. D advice: "88 problems for math retrieval" | paper inconsistency; 250 used |
| "Best hand-built 74.7%" (slide 11) | Terminus-KIRA | ForgeCode 81.8% exists but could not be reproduced by the authors | slide incomplete |
| TB-2 baseline in the search run | slide silent | App. A: 64.4%; Table 7 leaderboard: 74.7% | unexplained in the paper; could not verify |
| TB-2 gain on 7 of 89 tasks (slide 13) | stated | App. B.3 | confirmed; per-task losses not reported |
| Iterations 4-6 "completion logic" (slide 12) | stated | only iteration 4; 5 is a prompt edit, 6 is smart waiting | slide imprecise |
| Delta values in the log | not on slide | paper $-5.6$, $-6.7$; from the scores $-5.5$, $-6.6$ | rounding difference |
| Slide 14 limits | list of five | no Limitations section; "scorer outside" is slide wording | partly slide-only |
| Official code results | none | repos report no new benchmarks; TB-2 artifact: 76.4% on 89 tasks, 5 attempts; Easy 100.0, Medium 81.1, Hard 64.7 | confirmed (self-reported) |
| Cost in money | slide: none | paper reports no dollar cost | could not verify |

Every number above was recomputed in Python or node (ratios, averages, differences, standard errors, binomial best-of-$K$, hit-rate arithmetic, additive effects from the log).
