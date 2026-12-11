# SWE-Gym and SWE-smith: how to build a coding RL environment at scale (a question-driven lesson)

Deck: `slides/rl-env-case-studies_swe-smith-and-swe-gym.pdf` (27 slides). Main sources: the **SWE-Gym paper** (Pan, Wang, Neubig, Jaitly, Ji, Suhr, Zhang; ICML 2025, arXiv 2412.21139 v2) and the **SWE-smith paper** (Yang, Lieret, Jimenez, et al.; NeurIPS 2025 Datasets and Benchmarks track, spotlight, arXiv 2504.21798 v2), plus the official repositories (`SWE-Gym/SWE-Gym`, `SWE-bench/SWE-smith`, site `swesmith.com`), the Hugging Face dataset `SWE-bench/SWE-smith`, the Epoch AI review of SWE-bench Verified, and the verified chapter `guide/51-swe-gym.md`. Paper PDFs were re-read in full and web pages re-checked on 11 Dec 2026.
Rule: the papers and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*.
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons in this RL-environment series: [02 Reasoning Gym](02-reasoning-gym.md), [03 ART-E](03-art-e-email-agent.md), [04 Bespoke Labs](04-bespoke-multi-turn-tool-use.md), [05 Agent World Model](05-agent-world-model.md). Full derivations: `guide/51-swe-gym.md`.

---

## 0. The flow of the deck

One question drives the deck: **where do thousands of gradable coding tasks come from?** The deck gives two answers: collect real GitHub issues and build an environment for each (SWE-Gym), or break working code on purpose and reuse one environment per repository (SWE-smith).

<svg viewBox="0 0 860 230" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="ar19" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="30" width="190" height="80" rx="10"/></g>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="230" y="30" width="190" height="80" rx="10"/></g>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="450" y="30" width="190" height="80" rx="10"/></g>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="670" y="30" width="180" height="80" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="10" y="130" width="190" height="80" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="230" y="130" width="190" height="80" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="130" width="190" height="80" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="670" y="130" width="180" height="80" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar19)">
<path d="M200,70 L228,70"/><path d="M420,70 L448,70"/><path d="M640,70 L668,70"/>
<path d="M200,170 L228,170"/><path d="M420,170 L448,170"/><path d="M640,170 L668,170"/>
</g>
<g text-anchor="middle" fill="#222">
<text x="105" y="50" font-weight="bold" fill="#3b5bdb">SWE-Gym: real issues</text><text x="105" y="68">64,689 raw issues,</text><text x="105" y="84">358 repos, then 11</text><text x="105" y="100">chosen carefully</text>
<text x="325" y="50" font-weight="bold">Env per task, by hand</text><text x="325" y="68">200 human hours,</text><text x="325" y="84">10,000 CPU hours,</text><text x="325" y="100">6 TB of images</text>
<text x="545" y="50" font-weight="bold">The grader chooses</text><text x="545" y="68">491 passing rollouts</text><text x="545" y="84">for SFT; 2,636 labels</text><text x="545" y="100">for a verifier</text>
<text x="760" y="50" font-weight="bold">Train and select</text><text x="760" y="68">32B: 7.0 to 20.6%</text><text x="760" y="84">verifier: 20.6 to 32.0%</text><text x="760" y="100">(Verified, Pass@1 and Best@16)</text>
<text x="105" y="150" font-weight="bold" fill="#2b8a3e">SWE-smith: made bugs</text><text x="105" y="168">128 PyPI packages,</text><text x="105" y="184">one env per repo,</text><text x="105" y="200">built in about 18 h</text>
<text x="325" y="150" font-weight="bold">Break working code</text><text x="325" y="168">LM, procedural, PR</text><text x="325" y="184">mirror, combine;</text><text x="325" y="200">LM writes the issue</text>
<text x="545" y="150" font-weight="bold">Validate then filter</text><text x="545" y="168">keep bugs that break</text><text x="545" y="184">1+ tests (2-min limit);</text><text x="545" y="200">50,137 tasks kept</text>
<text x="760" y="150" font-weight="bold">Train and evaluate</text><text x="760" y="168">5,016 rollouts,</text><text x="760" y="184">cap 3 per task,</text><text x="760" y="200">40.2% on Verified</text>
</g>
<text x="430" y="228" text-anchor="middle" fill="#666">Idea chain: make tasks, grade them with unit tests, keep only passing rollouts, then either scale the data (SWE-smith) or scale the selection (SWE-Gym).</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3-4 (scarcity, anatomy), 6-7 (building SWE-Gym), 8 (train on passing rollouts), 9 (results), 10 (verifier), 11 (lessons), 13-14 (SWE-smith idea, env per repo), 16 (validate, issue text), 17 (scale and cost), 18-19 (training, results), 20 (data quality) | full sections with questions |
| EXAMPLE | 15 (the bug-strategy table), 24 (try-it steps) | become a widget, tables and a short section |
| COMPARE | 21 (SWE-Gym vs SWE-smith) | one table plus derived per-unit numbers |
| REFERENCE | 1, 2 (title, outcomes), 5, 12 (dividers), 25-26 (ideas, discussion), 27 (links) | answered or listed at the end; slide 22's claims become the verified table in Section 14 |

### Background box: words you need first

- **Repository (repo)**: a project's folder history on a site like GitHub. A **commit** is one saved state; a **base commit** is the state just before a change.
- **Issue**: a bug report or feature request written by a human. A **pull request (PR)** is a proposed change plus the discussion around it.
- **Patch / diff**: a text file listing added and removed lines. Applying a patch is editing the repo by script.
- **Unit test**: a small program that checks one behaviour of the code and passes or fails.
- **FAIL_TO_PASS (F2P)**: tests that fail before a fix and must pass after it. **PASS_TO_PASS (P2P)**: tests that pass before and must still pass after.
- **Docker image**: a packaged snapshot of a machine - the repo plus the exact system and library versions, so runs are reproducible. A **container** is a running copy of an image.
- **Agent**: a model in a loop: it sees the repo and issue, outputs an action (usually a shell command or file edit), the environment runs it, and the output goes back in. The loop wrapper is the **scaffold** (SWE-agent, OpenHands, MoatlessTools are three scaffolds).
- **Rollout / trajectory**: one full agent run on one task: the sequence of observations and actions, ending with a patch.
- **Fine-tuning / SFT**: updating model weights by imitating example text. **Rejection-sampling fine-tuning (RFT)**: imitate only the examples that passed the test.
- **On-policy**: trajectories sampled from the model being trained. **Off-policy**: trajectories from another model (a "teacher" such as Claude).
- **Verifier / outcome reward model (ORM)**: a model trained to judge a trajectory (success or not) from its text.
- **Pass@k**: with $k$ tries, the chance that at least one try succeeds. **Pass@1 / resolution rate**: success of a single try. **Best@k**: the success rate of the one try a verifier picks out of $k$.
- **SWE-bench**: the standard test set of 2,294 real GitHub tasks from 12 Python repos. **Verified** is a human-checked 500-task subset; **Lite** is a 300-task easier subset.
- **Yield**: the fraction of attempts that succeed (a dataset word, here).

---

## 1. The problem: good coding tasks are scarce (slides 3-4)

### Q1.1 Why is RL on coding hard to set up, when maths is easy?

A model can attempt a maths problem anywhere; a coding agent needs a *place to work*. The paper lists the requirements (Sec. 1): real SWE "requires interaction with an executable runtime that has been prepared with the appropriate software dependencies and reproducible test suites". Both papers repeat the bottleneck: SWE-smith's abstract says existing datasets hold "at most 1,000s of training instances from 11 or fewer GitHub repositories" and that building them takes "hundreds of hours of human labor" with "several terabytes of storage". Unit tests fix the reward side - the reward is automatic and checkable - so the *environment*, not the reward function, is what is scarce. (Slide 3's "Labs want coding RL environments more than any other kind" is course framing, not from either paper: *slide-only (unverified)*.)

### Q1.2 What is inside one task? (slide 4)

Write the task as a tuple (guide Step 1, from Sec. 3):

$$x = (R_0,\; q,\; \mathcal{F},\; \mathcal{P},\; E)$$

| Part | Meaning | Words |
|---|---|---|
| $R_0$ | repo snapshot at the base commit | for SWE-Gym, on average 971 non-test files and 340,675 non-test lines (Table 2) |
| $q$ | the issue text | the prompt; 239.8 words on average (Table 2) |
| $\mathcal{F}$ | FAIL_TO_PASS tests | on average 10.0 per SWE-Gym task |
| $\mathcal{P}$ | PASS_TO_PASS tests | total tests average 760.8 |
| $E$ | the Docker image with pinned dependencies | one per task in SWE-Gym |

The agent edits the repo, producing a final state $R_T$ (a git patch $\Delta = R_T - R_0$). The reward is an AND over all tests:

$$\mathcal{R}(\tau) = \prod_{t \in \mathcal{F} \cup \mathcal{P}} \mathbb{1}\big[\text{test } t \text{ passes on } R_T \text{ inside } E\big] \in \{0,1\}$$

One broken PASS_TO_PASS test zeroes the reward. **Why both sets?** $\mathcal{F}$ alone rewards making new tests pass at any cost; $\mathcal{P}$ alone rewards the empty patch. Together: "fix the issue without breaking anything".

**Which tasks deserve to exist?** The keep rule (Sec. 3.1): apply the human gold patch $\Delta^\star$ to $R_0$ and keep the task only if

$$\text{pass}(R_0 + \Delta^\star) \gt \text{pass}(R_0)$$

Without this, a task could have $\mathcal{F} = \emptyset$ and the empty patch would score 1: no signal.

### Q1.3 What are SWE-bench, Lite and Verified?

SWE-bench: 2,294 test tasks from 12 Python repos, collected from real PRs (Sec. F.2 of SWE-smith). Its **train split** (19,008 instances) has patches but no executable environment or reward, so it only supports imitation (SWE-Gym Sec. 2, Table 1). **Lite** (300) and **Verified** (500) are subsets: Lite selects single-file, well-described tasks for cheap running; Verified was human-annotated and screened (see Section 14 for its caveats). Both papers report all their training gains on Lite and Verified.

---

## 2. SWE-Gym I: from real issues to executable tasks (slides 6-7)

<svg viewBox="0 0 900 330" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="a19b" markerWidth="9" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0,0 L9,4 L0,8 z" fill="#333"/></marker></defs>
<text x="450" y="22" text-anchor="middle" font-size="15" font-weight="bold">SWE-Gym construction funnel (Sec. 3.1)</text>
<rect x="15" y="45" width="275" height="86" rx="8" fill="#e8f0fe" stroke="#3367d6"/>
<text x="152" y="66" text-anchor="middle" font-weight="bold">SEART GitHub search</text>
<text x="152" y="84" text-anchor="middle">Python, created before 1 Jul 2022,</text>
<text x="152" y="100" text-anchor="middle">500+ stars, 300+ lines of code,</text>
<text x="152" y="116" text-anchor="middle">500+ PRs, 100+ contributors</text>
<rect x="330" y="45" width="245" height="86" rx="8" fill="#e8f0fe" stroke="#3367d6"/>
<text x="452" y="66" text-anchor="middle" font-weight="bold">358 repositories</text>
<text x="452" y="84" text-anchor="middle">SWE-Bench extraction script:</text>
<text x="452" y="100" text-anchor="middle">PR + linked issue + tests</text>
<text x="452" y="116" text-anchor="middle">-> 64,689 instances (Raw)</text>
<rect x="615" y="45" width="270" height="86" rx="8" fill="#fff4e5" stroke="#e8710a"/>
<text x="750" y="66" text-anchor="middle" font-weight="bold">11 repos, 2,438 tasks</text>
<text x="750" y="84" text-anchor="middle">"numerous instances" per repo,</text>
<text x="750" y="100" text-anchor="middle">all disjoint from SWE-bench</text>
<text x="750" y="116" text-anchor="middle">(contamination), Lite subset: 230</text>
<line x1="290" y1="88" x2="328" y2="88" stroke="#333" marker-end="url(#a19b)"/>
<line x1="575" y1="88" x2="613" y2="88" stroke="#333" marker-end="url(#a19b)"/>
<rect x="180" y="165" width="270" height="92" rx="8" fill="#fce8e6" stroke="#c5221f"/>
<text x="315" y="188" text-anchor="middle" font-weight="bold">Hand-built environments</text>
<text x="315" y="206" text-anchor="middle">dependencies read from each</text>
<text x="315" y="222" text-anchor="middle">repo's files "at the time of issue</text>
<text x="315" y="238" text-anchor="middle">creation": about 200 human hours</text>
<rect x="490" y="165" width="245" height="92" rx="8" fill="#fce8e6" stroke="#c5221f"/>
<text x="612" y="188" text-anchor="middle" font-weight="bold">Execution validation</text>
<text x="612" y="206" text-anchor="middle">gold patch must pass MORE</text>
<text x="612" y="222" text-anchor="middle">tests than the base repo;</text>
<text x="612" y="238" text-anchor="middle">about 10,000 CPU core hours</text>
<line x1="450" y1="131" x2="352" y2="163" stroke="#333" marker-end="url(#a19b)"/>
<line x1="450" y1="131" x2="590" y2="163" stroke="#333" marker-end="url(#a19b)"/>
<line x1="490" y1="211" x2="594" y2="211" stroke="#333" marker-end="url(#a19b)"/>
<rect x="675" y="165" width="210" height="92" rx="8" fill="#e6f4ea" stroke="#137333"/>
<text x="780" y="188" text-anchor="middle" font-weight="bold">One image per task</text>
<text x="780" y="206" text-anchor="middle">released for reproducibility;</text>
<text x="780" y="222" text-anchor="middle">6 TB in total</text>
<text x="780" y="238" text-anchor="middle">(2.46 GB per task)</text>
<rect x="15" y="165" width="135" height="92" rx="8" fill="#f1f3f4" stroke="#5f6368"/>
<text x="82" y="192" text-anchor="middle" font-weight="bold">Raw kept too</text>
<text x="82" y="212" text-anchor="middle">64,689 instances</text>
<text x="82" y="228" text-anchor="middle">for future work</text>
<text x="450" y="300" text-anchor="middle" fill="#666">Keep rate: 2,438 of 64,689 = 3.8%. The red boxes are the parts SWE-smith later removes.</text>
</svg>

### Q2.1 How does 64,689 become 2,438?

Three sieves (Sec. 3.1). First, repo selection: SEART GitHub search with "Python repositories that were created before July 1, 2022 and have more than 500 stars, with at least 300 lines of code, more than 500 pull requests (PRs) and 100 contributors. This results in 358 repositories." Second, SWE-Bench's extraction script turns qualifying PRs (with linked issues and tests) into 64,689 raw instances - "over three times larger than the 19k instances" of SWE-bench train and "nearly ten times as many repositories", but with no runtime and no assurance the tests discriminate. Third, the authors "focus on 11 repositories with numerous instances" (pandas, MONAI, moto, mypy, dvc, dask, modin, pydantic, conan, hydra, bokeh), hand-build environments, run execution validation, and keep 2,438 tasks - a keep rate of $2438/64689 = 3.8\%$. Slides 6 lists exactly this: 358 repos, 64,689 raw, 11 runnable, 2,438 kept (confirmed).

### Q2.2 Why did building environments take about 200 human hours?

Three reasons (Sec. 3.1). (1) Python "lack[s] a universal package installation method", so dependencies for each old commit are fussy to pin. (2) The environments must reflect the *date* of each issue: they were configured from "relevant configuration files (e.g., requirements.txt), CI scripts, or documentation from the repository snapshot at the time of issue creation". (3) Why not a generic script? The Nebius team's automatic setup script (Golubev et al., compared in App. A) "simply discard[s] instances that fail the setup process", which "biases the environment away from tasks with complex dependencies". Hand configuration keeps hard tasks in. The price: "approximately 200 human annotation hours and 10,000 CPU core hours", and pre-built images "totaling 6 TB". Per kept task that is $200\times60/2438 = 4.9$ minutes of human time, 4.1 CPU core-hours, and $6000/2438 = 2.46$ GB of storage (recomputed).

### Q2.3 Are SWE-Gym tasks harder than SWE-bench's?

Yes, by Table 2's averages: gold patches edit 69.8 lines across 2.5 files and 4.1 functions, against 32.8 lines, 1.7 files, 3.0 functions for SWE-bench; issue texts are longer (239.8 vs 195.1 words); repos have fewer files (971 vs 2,944) but similar lines of code. The paper also notes models score consistently lower on SWE-Gym than on SWE-bench (Sec. 3.3 and App. B.4), attributing it partly to "sophisticated repositories like pandas and MONAI" and partly to overfitting of models and scaffolds to SWE-bench. Two extra honest notes (our readings from Fig. 2): the distribution is long-tailed (pandas alone holds 737 tasks = 30.2%, bokeh 26 = 1.1%), so the *effective* number of repositories is $1/\sum p_j^2 = 6.1$ of 11; and SWE-Gym Lite (230 tasks, single-file edits, gold patch 10.6 lines) is the prototype-friendly slice used for fast experiments.

---

## 3. SWE-Gym II: the grader chooses the training data (slide 8)

### Q3.1 What does "training on passing rollouts" mean mathematically?

Run strong "teacher" models on the tasks; run the test suite on each patch; keep only $\mathcal{R} = 1$; fine-tune the student on those trajectories. This is **rejection-sampling fine-tuning** (RFT), which the paper calls "filtered behaviour cloning" (Sec. 4.1). With kept set $\mathcal{D}^+ = \{\tau : \mathcal{R}(\tau) = 1\}$ the loss is

$$\mathcal{L}(\theta) = -\frac{1}{|\mathcal{D}^+|}\sum_{\tau \in \mathcal{D}^+}\sum_k \log \pi_\theta(a_k \mid h_k)$$

and its expectation (guide P1, proved there) is

$$\mathbb{E}[\mathcal{L}] = \mathrm{KL}\big(q_{\text{s}}(\,\cdot \mid \mathcal{R}=1)\,\Vert\,\pi_\theta\big) + H\big(q_{\text{s}}(\,\cdot \mid \mathcal{R}=1)\big) + \text{const}$$

So RFT is imitation of the sampler's *success-conditioned* behaviour. Two consequences used later: the student never sees tasks the sampler cannot solve (88% of SWE-Gym tasks), and on-policy RFT's first gradient is a REINFORCE policy-gradient step with a 0/1 reward and no baseline and no negative push for failures (guide P2). Training details (App. B.2): torchtune full fine-tuning, learning rate $10^{-4}$, at most 5 epochs, batch 8, 32,768-token context, 2-8 H100s.

### Q3.2 How much data came out, and what did it cost?

Table 10 inventories every sampling run; Table 8 the totals: 6,048 trajectories of which **491 passed** (yield 8.12%; with Table 10's accounting, 6,716 attempts and 7.31%). Roughly 1 rollout in 12-14 became training data:

| Run (Table 10) | success / attempts | yield | rollouts per success |
|---|---|---:|---:|
| GPT-4o on Lite, $t=0$, 30 turns (D0) | 19 / 230 | 8.26% | 12.1 |
| GPT-4o on Lite, $t \in \{0.2..0.8\}$ (D1 add) | 87 / 1,150 | 7.57% | 13.2 |
| Claude 3.5 Sonnet on Lite, 50 turns | 67 / 230 | 29.1% | 3.4 |
| GPT-4o on full set, $t=0$ and $t=1$ | 299 / 4,876 | 6.13% | 16.3 |
| all (Table 8 accounting) | 491 / 6,048 | 8.12% | 12.3 |

Costs (recomputed): 104.8M final-context tokens were produced ($5{,}557\times17{,}218 + 491\times18{,}579$) of which 9.1M (8.7%) are kept, i.e. about 213,000 tokens of final context per kept trajectory. Because an API re-reads the growing context each turn, the *billed* tokens are several times more (a simple linear-growth model with $T=19$ turns ending at about 19,000 tokens bills $L(T+1)/2 = 190{,}000$ per trajectory: our model, not the paper's). Paper Sec. 3.2: solving a task "cost[s] usually \$1 or more" with frontier models, so a kept trajectory costs roughly $12.3 \times 1 \approx$ USD 12 of sampling. That is what slide 8's sentence means: **"The grader chooses the training data"** - and the grader's pass rate sets the price.

> *Interactive widget `swe-yield` is in the HTML version.*

Coverage: the 491 trajectories solve only 294 unique tasks (Table 7 dedup), i.e. $294/2438 = 12.1\%$ of SWE-Gym was ever solved by the teachers, with 1.67 kept trajectories per solved task.

### Q3.3 So is SWE-Gym a reinforcement-learning paper?

The *environment* is an RL environment (states, actions, executable reward), but the main algorithm is imitation with a filter. There is no gradient from the reward into the policy in the OpenHands experiments; the reward only selects data and labels the verifier. The paper itself puts "Self-Improvement with Reinforcement Learning" under future work (Sec. 6). This is the same distinction as in the Reasoning Gym lesson (training = GRPO there, RFT here).

---

## 4. SWE-Gym III: results of fine-tuning (slide 9)

### Q4.1 What did the 491 trajectories buy? (Table 3)

| Benchmark | model | zero-shot | fine-tuned | change |
|---|---|---:|---:|---:|
| SWE-bench Verified (500) | Qwen2.5-Coder 7B | 1.8% | 10.6% | +8.8 |
| SWE-bench Verified (500) | Qwen2.5-Coder 14B | 4.0% | 16.4% | +12.4 |
| SWE-bench Verified (500) | Qwen2.5-Coder 32B | 7.0% | 20.6% | +13.6 |
| SWE-bench Lite (300) | 7B | 1.0% | 10.0% | +9.0 |
| SWE-bench Lite (300) | 14B | 2.7% | 12.7% | +10.0 |
| SWE-bench Lite (300) | 32B | 3.0% | 15.3% | +12.3 |

Gains grow with model size, and the diagnostics move the right way: empty-patch rate falls by 4.6-31.6 points everywhere except 32B Verified (+4.3); stuck-in-loop rate (repeating the same action 3 times) falls by 4.6-18.6 points except 32B Lite (+1.5, "due to its already low loop rate"). Zero-shot, "even the largest 32B model is trapped in 29.4% of SWE-Bench Verified tasks". Read the score changes against binomial noise (recomputed): standard error is 1.8 points at 20.6% on 500 tasks, so $z = 6.4$ for the 32B jump; but the paper's own "±" values (e.g. 20.6 ± 2.1) are never defined (guide Erratum E5). Also instructive: average turns *increase* after fine-tuning (32B Lite 15.5 to 29.3) because the trained agent works instead of looping - length is a diagnostic, not the target.

### Q4.2 Why did self-training fail? (slide 9, bottom)

Letting the fine-tuned 32B sample its own data (6 rollouts per task at $t=0.5$, 868 successes) and retraining the *base* 32B on 868 on-policy + 491 off-policy trajectories dropped Lite from 15.3% to 8.7%. The paper's words: "self-improvement is not yet working", with hypotheses "PPO, or with a stronger base model". Our reading (marked as ours, not the paper's): without a negative gradient the model is never told its own sloppy runs are bad, it only imitates them; and with a 5.9% on-policy yield concentrated on easy tasks, the mixture pulls quality down. Contrast the MoatlessTools scaffold, where iterative self-improvement did help: 7B went from 7.0% to 9.0% to 10.0% over two RFT iterations and 32B from 19.0% to 19.7% to 19.7% (Table 4); short-horizon scaffolds zero-shot at 7%/19% versus OpenHands' 1%/3% for the same models, because constraining the action space substitutes for planning ability.

### Q4.3 What is the slide's summary sentence testing?

That the pipeline is: strong models try, the tests grade, only passing attempts survive, Qwen2.5-Coder 7B/14B/32B are fine-tuned on them. Every element is confirmed above. The slide's "491 rollouts" is Table 8's count; note the same 491 are later *reused* as part of verifier data - one dataset, two uses.

---

## 5. SWE-Gym IV: a verifier picks the best try (slide 10)

<svg viewBox="0 0 900 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="a19c" markerWidth="9" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0,0 L9,4 L0,8 z" fill="#c5221f"/></marker></defs>
<text x="450" y="20" text-anchor="middle" font-size="15" font-weight="bold">Pass@k vs Best@k, SWE-bench Verified, 32B agent + 32B verifier (Fig. 3)</text>
<line x1="100" y1="265" x2="680" y2="265" stroke="#333"/>
<line x1="100" y1="265" x2="100" y2="45" stroke="#333"/>
<line x1="100" y1="192" x2="680" y2="192" stroke="#ddd"/><line x1="100" y1="119" x2="680" y2="119" stroke="#ddd"/><line x1="100" y1="46" x2="680" y2="46" stroke="#ddd"/>
<text x="92" y="196" text-anchor="end">30%</text><text x="92" y="123" text-anchor="end">40%</text><text x="92" y="50" text-anchor="end">50%</text>
<text x="100" y="285" text-anchor="middle">1</text><text x="230" y="285" text-anchor="middle">2</text><text x="360" y="285" text-anchor="middle">4</text>
<text x="490" y="285" text-anchor="middle">8</text><text x="620" y="285" text-anchor="middle">16</text>
<text x="400" y="262" text-anchor="middle" fill="#666" font-size="12">number of rollouts k (axis labels at k = 1, 2, 4, 8, 16)</text>
<text x="40" y="160" text-anchor="middle" transform="rotate(-90 40 160)">resolved (%)</text>
<polyline points="100,294 230,252 360,184 490,122 620,72" fill="none" stroke="#137333" stroke-width="2.5"/>
<polyline points="100,294 230,278 360,241 490,207 620,180" fill="none" stroke="#e8710a" stroke-width="2.5"/>
<circle cx="100" cy="294" r="4" fill="#333"/>
<circle cx="230" cy="252" r="4" fill="#137333"/><circle cx="360" cy="184" r="4" fill="#137333"/><circle cx="490" cy="122" r="4" fill="#137333"/><circle cx="620" cy="72" r="4" fill="#137333"/>
<circle cx="230" cy="278" r="4" fill="#e8710a"/><circle cx="360" cy="241" r="4" fill="#e8710a"/><circle cx="490" cy="207" r="4" fill="#e8710a"/><circle cx="620" cy="180" r="4" fill="#e8710a"/>
<text x="630" y="70" font-size="12" fill="#137333">42.8</text><text x="630" y="184" font-size="12" fill="#e8710a">32.0</text>
<text x="498" y="118" font-size="12" fill="#137333">37.8</text><text x="498" y="211" font-size="12" fill="#e8710a">29.3</text>
<text x="498" y="225" font-size="11" fill="#e8710a" opacity="0.85">(text says 29.8)</text>
<line x1="620" y1="76" x2="620" y2="176" stroke="#c5221f" stroke-dasharray="4,3" marker-end="url(#a19c)"/>
<text x="642" y="125" font-size="12" fill="#c5221f">gap 10.8 pts:</text>
<text x="642" y="140" font-size="12" fill="#c5221f">verifier error</text>
<text x="740" y="60" font-size="12" fill="#137333">Pass@k (oracle)</text>
<text x="740" y="80" font-size="12" fill="#e8710a">Best@k (verifier)</text>
<text x="740" y="120" font-size="12">Best@k grows about</text>
<text x="740" y="136" font-size="12">3.3 points per doubling</text>
<text x="740" y="152" font-size="12">(fit on k = 2..16,</text>
<text x="740" y="168" font-size="12">recomputed: 19.15 + 3.33 log2 k)</text>
</svg>

### Q5.1 How is the verifier built, and what does it see?

An outcome reward model: 32B Qwen2.5-Coder-Instruct fine-tuned to emit `YES`/`NO` after reading the whole trajectory $\tau = [o_1, a_1, \dots, o_n, a_n]$ (Sec. 5.1.1, prompt in App. B.6). Training data: 443 off-policy (teacher) successes + 875 on-policy successes from the fine-tuned 32B (kept only within 32k tokens), i.e. 1,318 positives, plus 1,318 sampled failures to balance: **2,636 trajectories, 50/50** (slide 10's "half passing and half failing" confirmed). At inference the reward is the normalised next-token probability over the two judgement tokens:

$$r(\tau) = \frac{e^{l_y}}{e^{l_y} + e^{l_n}}$$

Only the *difference* of log-probabilities matters, and because the same constant is added to every candidate's logit, the 50/50 balance distorts calibration but never the argmax ranking (guide P6) - so balancing is free for selection.

### Q5.2 What exactly are Pass@k and Best@k?

Paper definitions (Sec. 5.1.1): "Pass@k, the proportion of tasks with at least one successful solution among k samples, and (2) Best@k, the success rate of the highest-reward trajectories selected by the verifier from k samples per task. Pass@k measures solution discovery (upper bound for Best@k); Best@k evaluates verifier accuracy." Always Pass@1 $\le$ Best@k $\le$ Pass@k. Means and variances use 100 random $k$-subsets of $M$ rollouts following Lightman et al. (App. B.1). If you instead have $n \ge k$ samples with $c$ successes, the exact estimator is (same derivation as in the DeepSeek-R1 chapter)

$$\widehat{\text{Pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$$

because a random $k$-subset contains no success only if all $k$ draws come from the $n-c$ failures. Example ($n=16$, $c=3$, recomputed): 0.188, 0.350, 0.607, 0.900, 1.000 for $k = 1, 2, 4, 8, 16$.

> *Interactive widget `passk` is in the HTML version.*

### Q5.3 What limits Best@k? (the math behind the gap)

Model a binary verifier with recall $\rho$ (P(YES | correct)) and false-positive rate $\varphi$ (P(YES | wrong)). For $k=2$, conditioning on the four YES/NO patterns when exactly one candidate is correct gives $\tfrac12(1+\rho-\varphi)$, so

$$\text{Best@}2 = p^2 + 2p(1-p)\cdot\tfrac12(1+\rho-\varphi) = p + p(1-p)(\rho - \varphi)$$

The gain over random picking is $p(1-p)J$ with $J = \rho-\varphi$ (Youden's J): a useless verifier ($\varphi = \rho$) returns exactly Pass@1. As $k$ grows the YES pool fills with about $kp\rho$ correct and $k(1-p)\varphi$ wrong candidates, so

$$\lim_{k \to \infty}\text{Best@}k = \frac{p\rho}{p\rho + (1-p)\varphi} = \text{precision of the verifier on the pool}$$

Worked example (recomputed, $p=0.3$, $\rho=0.8$, $\varphi=0.2$): Best@k = 0.300, 0.426, 0.553, 0.620, 0.631 for $k = 1,2,4,8,16$ against Pass@k = 0.300, 0.510, 0.760, 0.942, 0.997 - the verifier saturates at its precision (63.2%) while the oracle goes to 1. That is the structural reason Fig. 3's gap widens from 0.0 to 10.8 points over $k = 1..16$.

> *Interactive widget `swe-verifier` is in the HTML version.*

### Q5.4 What did the verifier actually buy, and where are the paper's own inconsistencies?

Headline (text values): Pass@k 20.6 $\to$ 37.8 ($k=8$) $\to$ 42.8 ($k=16$); Best@k 20.6 $\to$ 29.8 ($k=8$) $\to$ **32.0** ($k=16$, +11.4 over Pass@1), which the paper calls a new state of the art for open-weight agents (Table 9). Selector efficiency $\eta_k = (\text{Best@}k - \text{Pass@}1)/(\text{Pass@}k - \text{Pass@}1)$ (recomputed) is 0.38, 0.48, 0.53, 0.51 at $k = 2, 4, 8, 16$: the verifier converts about half of what sampling reaches. Three ablations: (a) LoRA fine-tuning of the verifier beats full fine-tuning, 29.8@8 vs 27.2@8 ("potentially due regularization"); (b) the Fig. 8 data mix: off-policy-only plateaus near 22%, on-policy-only improves modestly, the mixture reaches about 27@8 - the verifier must see the distribution it will judge (covariate shift, guide P7); (c) on the MoatlessTools scaffold the 7B verifier plateaus after $k=4$ (20.9 $\to$ 21.0, Fig. 4/7 labels) while the 32B verifier keeps climbing, "suggesting that verifier size significantly affects scaling behavior".

**Slide vs paper check on Best@8:** the slide (and the paper's *text*) say 29.8 at $k=8$, but the v2 figure itself labels Best@8 = **29.3** and 29.8 at $k=9$ (verified in the Fig. 3 label list). So slide 10's table row "8 | 37.8% | 29.8%" quotes the text value; the plotted point is 29.3. Using the figure value, $\eta_8$ drops from 0.53 to 0.51; nothing else changes. The 8-to-16 step is worth 2.2 (text) or 2.7 (figure) points.

**Lingma 52B..72B check:** Table 5 lists Lingma SWE-GPT 72B at 22.0 Lite / 30.2 Verified; Table 9 lists the same 72B model at 28.8 Verified (sourced from swebench.com). Both values stay in v2 unexplained; SWE-smith's Table 3 also uses 28.8. Treat 28.8 as the leaderboard value and 30.2 as Table 5's citation of the Lingma paper - the two sources disagree and the paper does not reconcile them (guide Erratum E2).

**Cost check (recomputed, guide Step 9):** with one rollout at USD 1.50 and a verifier call at USD 0.10, cost per resolved issue is 7.3 (k=1), 42.9 (k=8) and 80.0 (k=16); the marginal cost from 8 to 16 is $8 \times 1.6 / 0.022 \approx$ USD 582 per additional resolved task. Selection is not free: past $k \approx 8$, money likely buys more inside a better verifier or a better policy.

Also worth naming: the abstract's "up to 19% absolute gains" never matches a stated pairing (+13.6 agent, +11.4 verifier; guide Erratum E3), and on the Moatless scaffold the text says the 32B verifier improves "19.7 to 26.3%" while Fig. 4's label at $k=8$ reads 26.0 (figure/text difference of 0.3 points; cause unstated in the paper).

---

## 6. What SWE-Gym teaches about scaling (slide 11)

### Q6.1 More rollouts or more tasks? (slide 11's first two lines)

Training-time scaling (Sec. 5.2): subsample the 491 trajectories at 25/50/100% three ways (random; deduplicated by instance, at most 294; repositories added alphabetically). Verification: resolve rate climbs steadily "with no signs of saturation at 491" trajectories (Fig. 5), and dedup variants track the random curve until dedup bites (Fig. 9). The conclusion, quoted: "SWE-Gym's current size and repository diversity are likely not performance bottlenecks - further improvements could likely be achieved by simply sampling more agent trajectory data". So slide 11's "More rollouts: scores kept rising" and "The bottleneck: compute to sample rollouts, not the number of tasks" are both the paper's own reading, and SWE-smith is the paper's proposed cure for the *environment* half of the bill (Sec. 6: "Automatic Environment Synthesis" via "automated environment creation, test-case generation, or task generation").

### Q6.2 Why cap the rollouts per task? (slide 11's "easy-task bias")

The 7B MoatlessTools study samples every Lite task 30 times at $t=1$: 172 successes over $6{,}900$ rollouts (yield 2.5%), spread as a long tail (Fig. 6). Uncapped, training data weight $w_i \propto s_i$ (how easy a task is for the sampler): the top group of tasks supplies most trajectories. The caps convert to a success histogram (guide Step 10, recomputed): $N(1)=36$ solved at least once, $N(2)-N(1) = 26$ at least twice, $N(3)-N(2) = 20$ at least three times, i.e. 10 solved exactly once and 6 exactly twice, and the 20 often-solved tasks hold $150/172 = 87.2\%$ of the uncapped data. Capping:

$$N(m) = \sum_i \min(s_i, m), \qquad N(m) - N(m-1) = \#\{i : s_i \ge m\}$$

| cap | size $N$ | Lite resolve (Table 6) |
|---|---:|---:|
| 1 | 36 | 9.0% |
| 2 | 62 | **9.7%** |
| 3 | 82 | 7.7% (also 43.7% empty patches: noisy) |
| no cap | 172 | 9.3% |

Cap 2 wins "slightly outperforming the full dataset and improving training speed" (Sec. 4.3; ties ranked by fewest model rounds). Honesty check (recomputed): 9.7 vs 9.3 on 300 tasks gives $z = 0.17$ - inside binomial noise. The lesson is the *bias* the fix targets, not a measured win. SWE-smith adopted the same trick with cap 3.

> *Interactive widget `swe-capping` is in the HTML version.*

### Q6.3 What limits does SWE-Gym admit? (slide 11's last line)

Sec. 6: environment diversity ("number of repositories, types of tasks, and programming languages"), "Manual environment setup does not scale", self-improvement is "modest", and no human-in-the-loop. Two more from the data: unit tests under-specify the issue (a patch can pass without truly fixing - see Q17.2), and the teacher ceiling applies: pure RFT cannot exceed the teacher's solved-task behaviour. The slides' "Python only, few repositories, environments built by hand" matches the paper's list plus the 11-repo fact.

---

## 7. SWE-smith I: invert the loop (slides 13-14)

### Q7.1 What exactly is inverted?

SWE-Gym (like SWE-bench) finds task instances *first* (a PR that fixes an issue and changes tests), then builds a bespoke environment per instance. SWE-smith: "The core principle of SWE-smith's collection strategy is to define an execution environment first, and then synthesize task instances within the environment. Conceptually, this is a simple inversion of SWE-bench's approach" (Sec. 2). One environment per repository serves hundreds of tasks, and the task is created by *bugging* the code (the reverse patch of the bug is the solution - App. A.1: "Reverting this patch is effectively the solution").

<svg viewBox="0 0 900 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="a19d" markerWidth="9" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0,0 L9,4 L0,8 z" fill="#333"/></marker></defs>
<text x="450" y="20" text-anchor="middle" font-size="15" font-weight="bold">SWE-smith pipeline (Sec. 2, Fig. 2, Fig. 9; App. A-D)</text>
<rect x="15" y="40" width="200" height="88" rx="8" fill="#e8f0fe" stroke="#3367d6"/>
<text x="115" y="62" text-anchor="middle" font-weight="bold">1. Repository to env</text>
<text x="115" y="80" text-anchor="middle">SWE-agent installs the repo</text>
<text x="115" y="96" text-anchor="middle">(max 100 steps, avg $0.72,</text>
<text x="115" y="112" text-anchor="middle">17 steps, about 8 min review)</text>
<rect x="262" y="40" width="200" height="88" rx="8" fill="#fff4e5" stroke="#e8710a"/>
<text x="362" y="62" text-anchor="middle" font-weight="bold">2. Make bug candidates</text>
<text x="362" y="80" text-anchor="middle">LM Modify / LM Rewrite,</text>
<text x="362" y="96" text-anchor="middle">13 procedural AST edits,</text>
<text x="362" y="112" text-anchor="middle">PR mirroring, combine bugs</text>
<rect x="509" y="40" width="200" height="88" rx="8" fill="#fff4e5" stroke="#e8710a"/>
<text x="609" y="62" text-anchor="middle" font-weight="bold">3. Validate by execution</text>
<text x="609" y="80" text-anchor="middle">keep only patches that break</text>
<text x="609" y="96" text-anchor="middle">1+ passing test; 2-minute</text>
<text x="609" y="112" text-anchor="middle">runtime limit</text>
<rect x="756" y="40" width="129" height="88" rx="8" fill="#e6f4ea" stroke="#137333"/>
<text x="820" y="62" text-anchor="middle" font-weight="bold">4. Issue text</text>
<text x="820" y="80" text-anchor="middle">LM writes a GitHub-style</text>
<text x="820" y="96" text-anchor="middle">report with reproduction</text>
<text x="820" y="112" text-anchor="middle">code (2.54 cents each)</text>
<line x1="215" y1="84" x2="260" y2="84" stroke="#333" marker-end="url(#a19d)"/>
<line x1="462" y1="84" x2="507" y2="84" stroke="#333" marker-end="url(#a19d)"/>
<line x1="709" y1="84" x2="754" y2="84" stroke="#333" marker-end="url(#a19d)"/>
<rect x="15" y="170" width="275" height="88" rx="8" fill="#e6f4ea" stroke="#137333"/>
<text x="152" y="192" text-anchor="middle" font-weight="bold">The deliverable (slide 17)</text>
<text x="152" y="210" text-anchor="middle">50,137 tasks from 128 repos,</text>
<text x="152" y="226" text-anchor="middle">295 GB, USD 1,360,</text>
<text x="152" y="242" text-anchor="middle">about 18-20 human hours</text>
<rect x="330" y="170" width="280" height="88" rx="8" fill="#e8f0fe" stroke="#3367d6"/>
<text x="470" y="192" text-anchor="middle" font-weight="bold">5. Expert rollouts (slide 18)</text>
<text x="470" y="210" text-anchor="middle">SWE-agent + Claude 3.7 Sonnet,</text>
<text x="470" y="226" text-anchor="middle">17,906 attempts on 8,686 tasks,</text>
<text x="470" y="242" text-anchor="middle">36% resolve, cap 3 -> 5,016 kept</text>
<rect x="650" y="170" width="235" height="88" rx="8" fill="#e6f7ea" stroke="#137333"/>
<text x="767" y="192" text-anchor="middle" font-weight="bold">6. Train and evaluate (slide 19)</text>
<text x="767" y="210" text-anchor="middle">RFT Qwen2.5-Coder 7B/32B</text>
<text x="767" y="226" text-anchor="middle">-> SWE-agent-LM-32B</text>
<text x="767" y="242" text-anchor="middle">40.2% Pass@1 on Verified</text>
<line x1="290" y1="214" x2="328" y2="214" stroke="#333" marker-end="url(#a19d)"/>
<line x1="610" y1="214" x2="648" y2="214" stroke="#333" marker-end="url(#a19d)"/>
<text x="450" y="288" text-anchor="middle" fill="#666">One Docker image per repository (125 images for 128 repos) instead of one per task: 295 GB vs 6 TB.</text>
</svg>

### Q7.2 How does a repository become an environment? (slide 14, step by step)

1. **Pick** (Sec. 2.1): the 5,000 most-downloaded PyPI packages as of 18 Nov 2024, sorted by GitHub stars, keeping stars $\ge 1{,}000$, dropping the 12 SWE-bench test repositories and checking licenses (App. A.2) → **128 repositories**. The slide's "Popular PyPI packages with 1,000+ stars, minus SWE-bench's 12" compresses this rule (confirmed).
2. **Install** (Sec. 2.1): SWE-agent, "on the latest commit for at most 100 steps", is asked to "install the codebase and run the test suite". App. A.2 details: the installer LM is claude-3-5-sonnet-20241022 with a \$2 cost cap and 150-call cap; runs average \$0.72 and 17 steps; most finish in two minutes.
3. **Check** (Sec. 2.1): a person reviews the installer's trajectory and confirms **more than 80% of existing tests pass**. A.2: review takes 3-20 minutes per repo; the effort over 128 repos is "an estimated 18 human hours" (17 repos were given up on). Slide 14's "about 8 minutes per repository" comes from Sec. 2.1's own decomposition: about 7 minutes to parse install steps + about 1 minute for the test-output parser, reused per test framework (see Q10.2).
4. **Package** (Sec. 2.1): "a Docker image for the repository. All its tasks share it" - 125 unique (repo, commit) images, 290.54 GB in App. C.1, rounded to 295 GB in Table 2.

### Q7.3 Why does sharing an environment save so much?

Storage and setup both scale with *repositories* instead of *tasks*: 128 images vs 50,137 (and SWE-bench ships "2294 unique Docker images, each at a size of at least several gigabytes"). The paper's estimate: 50k SWE-smith tasks under SWE-bench's scheme would need "50 to 150 TBs of storage... a 500x difference" (Sec. 2.2, vs their own 295 GB; note $295 \times 500 = 147.5$ TB). The second saving is human: SWE-bench's costliest step is writing install specs for every historical version; SWE-smith needs them once per repo. The cost is a changed task distribution: bugs at the *current* commit, not historical real bugs, and issue texts written by an LM (Sections 8-9 examine the consequences).

---

## 8. SWE-smith II: the bug factory (slide 15)

### Q8.1 What are the five strategies, and where do their numbers come from?

Slide 15's table is Table 1 of the paper (columns and values match exactly):

| Strategy (slide wording) | paper name | candidates | kept (yield %) | USD per candidate |
|---|---|---:|---:|---:|
| LM modifies code | LM Modify | 31,950 | 17,887 (56.0%) | 0.38 |
| Random code change | Procedural Modification | 38,866 | 15,641 (40.2%) | 0.00 |
| Combine two bugs | Combine (file + module) | 10,416 | 10,092 (96.9%) | 0.00 |
| LM rewrites function | LM Rewrite | 11,908 | 4,173 (35.0%) | 3.93 |
| Undo a real PR | PR Mirroring | 6,934 | 2,344 (33.8%) | 5.53 |
| all | | 100,074 | 50,137 (50.1%) | 2.32 average |

The recomputed LLM bill of the candidates is $31950\times0.0038 + 11908\times0.0393 + 6934\times0.0553 \approx$ USD 973, matching the paper's "USD 1000 to generate bugs" (Sec. 2.2). Table 10 gives per-transformation detail: the 13 procedural edits (App. B.2, Table 8) range from "shuffles method definitions" (yield 1.88%) to "inverts a conditional" (49.44%); file-combining yields 97.43% and module-combining 96.16%.

> *Interactive widget `swe-strategy` is in the HTML version.*

### Q8.2 Why do the yields differ so much?

The keep criterion is execution: does the bug **break a previously passing test**? Three mechanisms (Sec. 2.2, B.1-B.4).

- **LM Modify** shows the function and asks for bugs ("chaos monkey testing", Fig. 11), so most rewrites change real behaviour - but many land where no test looks (yield 56.0%).
- **LM Rewrite** only asks for a fresh implementation from the header and docstring; the model may reproduce the original behaviour, so 65% of candidates break nothing (yield 35.0%).
- **Combine** starts *from already validated* bugs, then merges 2-4 of them from the same file or module (Algorithms 1-2), so it re-validates a near-certain regression (96.9%, and its marginal cost is zero because the ingredients were paid once).
- **PR Mirror** asks an LM to reverse a real PR's edits in the current code; whole-file rewrites are expensive (5.53 cents, whole files vs functions) and one in three candidates still breaks nothing.
- **Procedural** edits are free (pure AST operations) but crude - many changes are no-ops for the test suite.

Note the paper's own text/Table inconsistency here: C.1 calls PR mirroring the lowest-yield strategy at "13.18%", while Table 10 computes 2344/6934 = 33.8%. The two are consistent only on different denominators (all scraped PRs vs attempted candidates); the paper does not explain, so quote both and prefer the table for the slide's claim.

### Q8.3 Do the synthetic bugs behave like real ones? (the paper's own checks)

Three audits (App. B.4, C.2). (1) Sanuity on django: of 100 real SWE-bench task instances, SWE-smith's PR mirroring "successfully recovered 92 of 100", and 84 of the 92 "break identical F2P test(s)". (2) The flask case study: SWE-bench's collection turned 2,434 PRs into 11 flask tasks (11/2434 = 0.45%) after about 38 hours - $38\times60/11 = 207$ minutes of human time per instance; SWE-smith's run on the same repo produced 267 instances from 402 candidates with 47 total machine minutes ($47/267 = 0.18$ min/instance) and \$2.47 of API calls. (3) Bug coverage: across flask's 11 SWE-bench instances only 15 of 207 unique tests are ever broken (7.25%); across 267 SWE-smith instances, 422 of 474 tests are broken by some task (89.0%) - real PRs only ever manifest a sliver of a repo's test suite, while synthetic bugs sweep the whole suite ("exposure" argument, Fig. 17, C.1). The honest limitation (C.2): SWE-smith instances "do not yield instances appropriate for evaluation" - F2P tests are visible to the agent, and no leakage checks exist, which is why evaluation stays on SWE-bench Verified.

---

## 9. SWE-smith III: validate the bug, then write the issue (slide 16)

### Q9.1 What is the exact keep rule? (slide 16, first two lines)

Per candidate (Sec. 2.1): apply the patch, run the test suite, "only keep patches that break one or more existing, passing tests (referred to as Fail-to-Pass or F2P test(s))", and "limit testing runtime to two minutes" - slow-hanging bugs are discarded. A kept instance is then pushed to a **mirror repository** as a branch at a `base commit` and becomes a SWE-bench-shaped record (App. A.1: `repo`, `instance_id`, `base_commit`, `patch`, `problem_statement`, `created_at`, `FAIL_TO_PASS`, `PASS_TO_PASS`). A SWE-smith quirk worth knowing: the stored patch is the bug itself and "reverting this patch is effectively the solution"; since no new tests are synthesised, "All FAIL TO PASS bugs are visible and runnable in the repository at inference time" (A.1).

### Q9.2 How is the issue text generated? (slide 16, last two lines)

The chosen recipe (Sec. 2.1 end; full prompt Fig. 18): the LM sees a random SWE-bench Verified problem statement as a style demonstration, the bug patch, the list of F2P tests, the source of one F2P test, and the execution log of running the tests; it outputs GitHub-style text with reproduction code, and the prompt forbids mentioning pytest or explaining the fix ("DO NOT explain the fix/what caused the bug itself"). Cost: 2.54 cents on average (Sec. 2.2; the slide's "about 2.5 cents each" confirmed). The demonstration step matters: the generated issue should look like a real report, with the same messiness ("If the demonstrations include human 'flavor text'... your output should also include human 'flavor text'").

### Q9.3 Does the issue text matter, and can it leak? (the ablation, Table 5)

Four issue styles were compared on 600 PR-mirror instances each, training a 7B student on at most 259 trajectories (the smallest cell) and evaluating on Verified:

| Issue text | trajectories | resolve rate |
|---|---:|---:|
| fixed templates | 259 | 6.4% (±1.5) |
| F2P test code + logs | 390 | 7.3% (±1.9) |
| LM generated | 328 | **7.7%** (±1.5) |
| original (real) issue | 319 | 7.8% (±1.8) |

Two lessons. First, LM-written issues match real ones (7.7 vs 7.8; difference well inside noise) - so issue writing is automatable. Second, leaking structure hurts in a specific way: fixed templates give "31% fewer unique actions" in expert behaviour (379 vs 550) because every task looks the same, and test-based issues make the expert *skip reproduction*: of 500 runs, the LM-issue-trained student "attempts to reproduce the bug for 379 of the runs. The model trained on test-based issues only does so for 127 cases, a 66% decrease" (recomputed: $(379-127)/379 = 66.5\%$). Showing the check itself teaches the model to bypass diagnostics.

---

## 10. SWE-smith IV: scale and cost (slide 17)

### Q10.1 The three headline numbers, verified

| Slide 17 | Paper value | Where |
|---|---|---|
| 50,137 tasks from 128 repositories | 50,137 / 128 | abstract, Sec. 2.2, Table 1 |
| \$1,360 total | "SWE-smith took \$1360 to create (\$1000 to generate bugs, \$160 for automatic repository installation with SWE-agent, \$200 to generate issues for 10K bugs)" | Sec. 2.2 |
| 295 GB vs 6 TB | Table 2 (App. C.1: "125 Docker images... 290.54 GBs") | Table 2 |
| one author, about 20 hours | "Creating SWE-smith took one author ~20h of human labor" (Sec. 2.1); "an estimated 18 human hours" for the 128-repo review (App. A.2) | Sec. 2.1 |

Per kept task (recomputed): $1360/50137 = 2.7$ cents, $295\times1000/50137 = 5.9$ MB, and $18\times1000/50137 = 0.36$ human hours per thousand tasks (or 0.40 h if the 20-hour figure is used) against SWE-Gym's 2.46 GB and 82.0 hours per thousand. Two honest caveats from the paper's own arithmetic: (a) the \$200 issue line at 2.54 cents each buys about 7,900 issues, and 2.54 cents over all 50,137 instances would be USD 1,273 - the line items do not sum cleanly; the reliable figure is the total (2.7 cents/task) and Table 1's Total cost of 2.32 cents per instance times 50,137 = USD 1,163 sits between them. (b) "average 381 task instances per repository" (Sec. 2.2) does not match $50137/128 = 392$; likely an earlier snapshot count (unresolved, minor).

> *Interactive widget `swe-funnel` is in the HTML version.*

### Q10.2 How much human time, exactly? (slide 17's "20 hours" vs slide 14's "8 minutes")

Both numbers are in the paper and count different things. Sec. 2.1 decomposes the manual work into "(1) parsing the correct installation setup procedures from the agent trajectory (about 7 min per repository), and (2) implementing the parser for test outputs (about 1 min per repository)" and totals "Creating SWE-smith took one author ~20h of human labor". App. A.2 says the same review pass over 128 repos took "an estimated 18 human hours", and App. G says "around 8 minutes total per repository". Recomputed: $128 \times 8\,\text{min} = 17.1$ hours, consistent with the 18-hour figure and with 20 hours as the rounder total. So: 8 minutes per repo is the reviewed part; 18-20 hours is the whole project; the slide quotes both faithfully. Against SWE-Gym's 200 hours this is "a tenth of the human time" (10-11x less, recomputed), which the guide's Erratum E6 confirms.

### Q10.3 Are SWE-smith's tasks as hard as real ones?

A trained difficulty rater (Qwen2.5 32B with LoRA, 75.3% test accuracy, trained on 1,699 human difficulty annotations from the SWE-bench Verified campaign, labels scored easy=1/medium=5/hard=9, App. E) rates SWE-smith per strategy: LM Modify 3.30, Procedural 3.60, PR Mirror 4.88, LM Rewrite 5.27, Combine 5.72 (Table 14, Fig. 19), against SWE-bench 5.01, SWE-bench Verified 3.96, Lite 3.89, and SWE-gym 5.62. So SWE-smith spans a similar difficulty band to the real benchmarks. Note the paper's prose says "average difficulty score for SWE-smith (5.27-5.72 across bug generation strategies)" (Sec. 2.2) - that range covers only the two hardest strategies and understates the spread shown in its own Table 14 (3.3 to 5.7); a minor inconsistency to flag.

---

## 11. SWE-smith V: from tasks to a trained model (slides 18-19)

### Q11.1 How were the 5,016 training trajectories collected? (slide 18)

Slide 18 verified line by line (Sec. 4 and Fig. 16 of Table 16):

1. Claude 3.7 Sonnet in the SWE-agent harness, at most **75 steps** and a **\$2 cost cap** per run (App. F.1: terminated by steps, cost or context; the student later uses the gpt-4o cost function of April 2025 as its meter).
2. Attempts: **17,906** runs over **8,686 unique task instances** = 17.3% of the dataset, about 2.06 attempts each.
3. **6,457 successes** = "a 36% resolve rate of all 17,906 attempts" (recomputed: 36.06%). The pool came from the paper's ablations (an "initial set of 5,105 trajectories") plus a final curation pass that ran the expert on all LM-Rewrite (3,574 instances → 1,003 trajectories) and PR-Mirror (1,049 → 349) instances, whose bug types had proven most useful.
4. The easy-task remedy learned from SWE-Gym: cap each task at **3** successes → **5,016** final trajectories (of which the final model's table reports 5k; the 7B model's table entry says 2k).

The final training set's bug mix (Table 17): PR Mirror 1,848, Procedural 1,495, LM Rewrite 1,532, LM Modify 11, Combine (file) 123 + (module) 7 - LM Modify nearly vanished because its trajectories were weak training data (see Section 12). Trajectories average 58 turns (Table 16: "meaning an LM typically takes 29 actions"). Training (App. F.1): full fine-tuning with torchtune, learning rate $5\times10^{-5}$, at most 3 epochs, 32,768-token context, 2-8 H100s; expert trajectories are converted from function-calling format to the XML format the student emits ("fine-tuning directly on the expert trajectories does not work").

### Q11.2 What are the results? (slide 19)

| System | Verified (Pass@1) | Lite | train size |
|---|---:|---:|---|
| SWE-agent-LM-32B | **40.2%** | 30.7% | 5,016 |
| SWE-agent-LM-7B | 15.2% | 11.7% | 2k |
| SWE-gym-32B (SWE-Gym paper) | 20.6% | 15.3% | 491 |
| R2E-Gym-32B | 34.4% | - | 3.3k (from Table 3 of SWE-smith) |
| Qwen3-235B-A22B (OpenHands) | 34.4% | - | open weights, 235B |
| SWE-fixer-72B | 32.8% | 24.7% | 110k (no env) |
| Lingma-SWE-GPT-72B | 28.8% | - | (Table 9 value) |

"State of the art among open source models" (abstract) at the time. Scaling ablation (Fig. 1 right): 14.3% at 100 trajectories, 27.8 at 400, 33.4 at 800(1.6k... see Fig. 23/1: 27.8 at 200? The labelled points are 14.3, 27.8, 33.4, 40.2 for 100/400/1600?? Fig. 1 right labels 14.3, 27.8, 33.4, 40.2 against "100 200 400 800 1.6k 3.2k 5.0k" - treat the four labels as the paper's shown milestones), and the Pass@k curve over six runs rises 40.2, 44.5, 49.0, 51.5, 53.4, 54.8 (Fig. 22) - about +4 to +5 points per early doubling, recomputed slope 5.8 per doubling over k=1..6. Against R2E-Gym's reported 51% the paper explicitly warns the number is "not comparable... as each instance is attempted 26 times" (Sec. 5). Confounds when comparing 20.6 (SWE-Gym) to 40.2: different scaffold (SWE-agent vs OpenHands), different teacher (Claude 3.7 vs GPT-4o/Claude 3.5), 5,016 vs 491 trajectories, and different task distribution - scale is the paper's claim, but the whole stack changed at once. The paper's own controlled check: at the same 500-trajectory budget, with trajectory generation on 1,000 random SWE-smith instances by SWE-agent + Claude 3.5 Sonnet (800 instances) or GPT-4o (200 instances), SWE-smith data reaches **28.2%** on Verified, "a relative difference of +8.2% with Pan et al. (2024) and +0.7% with Jain et al. (2025)" (Sec. 4). Reference-number check: 28.2 vs the published 20.6 is a 36.9% relative difference, so the cited baselines must be other numbers in those papers' comparable settings (R2E-Gym at about 28.0 fits the +0.7%); the paper does not print those baselines, so treat the +8.2%/+0.7% as *could not fully verify here*.

### Q11.3 What does the trained agent still fail at? (Sec. 4.2)

- **Efficiency is good**: 24.9 steps per resolved task vs Claude 3.7's 29.1 (overlap subset: 24.8 vs 25.6), and self-reported submissions score 60% correct vs Claude's 63%.
- **Repetition is the signature failure**: more than 25% of its trajectories contain a repetitive base-command run of length 10+ (Claude: under 4%); "repetitive sequences of length 10 correspond to an 89% failure probability"; 73% of the longest repeats are `str_replace_editor view` calls. Scaffold warnings and resampling cut the repetition (Fig. 27) but resolution *fell* slightly to 192/500 = 38.4% - repetition looks like a symptom of being stuck, not the disease.
- **53% of failures are terminated by step/cost limits** (Fig. 8), often before any source edit ("stuck at localization/reproduction").
- **Generalization to other languages fails**: on the paper's new SWE-bench Multilingual (300 tasks, 9 languages), Claude 3.7 gets 43.0%, SWE-agent-LM-32B only 8.4% and the base Qwen 32B 6.5% - the fine-tune buys almost nothing over base outside Python (the improvement has $z = 0.9$ on 300 tasks, recomputed), with the authors' spot-check hypothesis that learned edits stay Python-flavoured.

---

## 12. SWE-smith VI: what made the data good? (slide 20)

### Q12.1 Which bug types train best? (slide 20, line 1)

Four strategy ablations, 1,000 instances each, trajectories capped at 507 for fairness (Table 4):

| bug type | trajectories | Verified resolve |
|---|---:|---:|
| LM Modify | 802 | 5.7% (±1.5) |
| LM Rewrite | 507 | 8.8% (±1.7) |
| Procedural | 745 | 8.6% (±1.8) |
| PR Mirror | 557 | **9.2%** (±1.7) |

PR mirroring wins "expected, since they are most reflective of SWE-bench". The LM Modify drop is the noteworthy science: its bugs are mostly simple assignment swaps (App. E: "a=a; b=b is changed to a=b; b=a"), so students learn shallow patterns. Note the significance boundaries: 9.2 vs 5.7 on 500 eval tasks gives $z = 2.1$ (recomputed), real but not overwhelming; the slide's "helped most (9.2%) / helped least (5.7%)" is exactly Table 4.

### Q12.2 Why would more repositories beat harder tasks? (slide 20, lines 3-4)

Two experiments (Sec. 4.1). **Difficulty**, surprisingly, does not predict training value: expert resolve rates fall 58.6% → 41.0% → 17.0% for easy/medium/hard instances (so difficulty is real), but students trained on fixed difficulty-score bands 2/4/6/8 score 12.4%, 10.8%, 13.6%, 12.2% on Verified - no monotone trend, spread 2.8 points, no error bars given. The paper: "we do not observe strong correlation between increased difficulty and downstream performance". The plausible mechanism (ours, not the paper's): what matters is behaviour diversity and correctness, and hard instances mostly contribute *failures* to a rejection-sampled pool. **Repositories**, by contrast, help log-style: at 700 Procedural trajectories, training over 5/25/50/100 repositories gives 10.3/11.5/12.9/15.1% (Fig. 5; least-squares slope about 1.1 points per doubling, recomputed), "an approximately logarithmic relation between model performance and number of repositories" - diversity of codebases, not per-instance hardness, moves the score. Complementary: **specialization** works cheaply - fine-tuning on 700 SymPy-only trajectories lifts SymPy performance from 13.6% to 21.2% (7B) and 33.3% to 42.4% (32B) while dropping general Verified by only 1.3 and 1.9 points (Fig. 4).

### Q12.3 What is slide 20's "LM-written issues worked as well as real ones" worth?

It is Table 5 (Section 9, Q9.3): 7.7 vs 7.8. The slide compresses "comparable" into "as well as" - accurate, with the caveat that both sit inside ±1.8 standard errors (recomputed $z = 0.06$), so the right reading is "no measurable difference", and per-task counts are small (259-390 trajectories per cell).

---

## 13. Side by side (slide 21)

> *Interactive widget `swe-funnel` is in the HTML version.*

| Property | SWE-Gym (paper) | SWE-smith (paper) |
|---|---|---|
| Task source | real issues + real gold patches | synthesised bugs; solution = reverse of the bug patch |
| Tasks | 2,438 (Lite 230) | 50,137 (= 20.6x) |
| Repositories | 11 (effective 6.1) | 128 |
| Environment | Docker per task, 6 TB | Docker per repo (125 images), 295 GB |
| Human time | about 200 h | 18 h reviewed, "about 20h" total |
| Direct cost | not stated (sampling about USD 12 per kept trajectory) | USD 1,360 total |
| Agent training | RFT on 491 teacher trajectories (OpenHands) | RFT on 5,016 Claude-3.7 trajectories (SWE-agent) |
| Best score | 20.6% Verified (Pass@1); 32.0% with verifier (Best@16) | 40.2% Verified (Pass@1) |
| Hidden tests | none either (both are *training* sets) | explicitly not for evaluation (F2P visible) |

What the comparison must not claim: that data source alone explains 20.6 → 40.2. Scaffold, teacher and data volume all changed (Section 11.2), and the SWE-smith paper's own same-budget check (28.2%) is the honest apples-to-apples anchor. What the table does establish: per-environment storage dropped about 420x (2.46 GB → 5.9 MB per task) and human time per 1,000 tasks dropped about 200x while repositories grew 11 -> 128 - the *scalability* claim, which is the paper's actual thesis ("an order of magnitude larger than all previous works", abstract).

---

## 14. A caution about the yardstick (slide 22)

Both papers evaluate on SWE-bench Verified; slide 22's three numbers are checkable against the Epoch AI study the slide cites ("What skills does SWE-bench Verified evaluate?"):

| Slide 22 claim | Verified value | Status |
|---|---|---|
| ~90% of tasks are small fixes, under an hour for an expert | Epoch rates 39% of the 500 tasks "trivial" (under 15 min) and 52% "small" (15-60 min): 91% under an hour | confirmed |
| 12 repositories supply all 500 tasks | "software issues from 12 real world GitHub repositories" (SWE-smith Sec. F.2) | confirmed |
| 5-10% of tasks have errors | Epoch: 85 of 500 tasks unsolved by any top-5 submission; manual audit of 40 of them found 14 invalid, giving a 5-10% error estimate | confirmed |

Two extra context points the slide does not include. First, the difficulty annotations behind SWE-smith's rater (the 1,699-instance Verified *candidate* pool) put only 78.0% under an hour (24.5% + 53.5%, App. E) - the pool is broader than the screened 500 the models actually answer. Second, Verified has known limitations beyond error rate: contamination and scaffold dependence (why both papers also keep SWE-bench's 12 repos *out* of their training sets - SWE-Gym's repos are "separate from those used in SWE-Bench to avoid contamination", Sec. 3; SWE-smith removes "all 12 SWE-bench test repositories", Sec. 2.1). Read both papers' gains as progress on a benchmark that mostly measures "fix small, well-specified bugs in 12 familiar Python repos".

---

## 15. Six design rules from both papers (slide 23)

| Slide rule | Where each paper earned it |
|---|---|
| 1. Grade with tests that fail before the fix and pass after it | SWE-Gym's keep rule: gold patch "passes more unit tests than the original code" (Sec. 3.1); SWE-smith: keep bugs that break "one or more existing, passing tests" (Sec. 2.1) |
| 2. Share one environment across many tasks | SWE-smith's whole design (Sec. 2.2): 125 images for 50k tasks; a 500x storage estimate |
| 3. Check every task automatically before you keep it | SWE-Gym: execution-based validation script; SWE-smith: 2-minute execution validation of every candidate |
| 4. Add more repositories before harder tasks | SWE-smith Fig. 5 (repos log curve), difficulty ablation flat (2/4/6/8 → 12.4/10.8/13.6/12.2); SWE-Gym: diversity "not yet a bottleneck" but sampling is |
| 5. Cap passing rollouts per task | SWE-Gym Table 6 (cap 2, "easy-task bias" from Tong et al. analogy); SWE-smith cap 3 (Sec. 4) |
| 6. Keep benchmark repositories out of training | SWE-Gym Sec. 3 "separate from those used in SWE-Bench to avoid contamination"; SWE-smith removes the 12 repos (Sec. 2.1) |

---

## 16. Try it, and the reading list (slides 24, 27)

Slide 24's four steps, verified against the official sources:

1. **Look**: `load_dataset("SWE-bench/SWE-smith")` - the dataset is real (fields: `instance_id`, `patch`, `FAIL_TO_PASS`, `PASS_TO_PASS`, `image_name`, `repo`, `problem_statement`; the card documents the 50,137-instance release; the viewer now lists more rows as the dataset has grown - https://huggingface.co/datasets/SWE-bench/SWE-smith).
2. **Run one**: with the `swesmith` library, `registry.get_from_inst(task)` returns a per-repo profile whose `get_container(task)` starts the task's Docker container (SWE-smith GitHub README).
3. **Evaluate**: run an agent over a sample of tasks and score patches with the F2P/P2P lists - no GPU needed for small samples if the model is an API model.
4. **Make tasks**: point the toolkit at a new Python repository; install with SWE-agent, review the trajectory, then let the strategies and the issue writer run.

Reading list (slide 27): SWE-Gym paper and repository/data/models (https://arxiv.org/abs/2412.21139, https://github.com/SWE-Gym/SWE-Gym); SWE-smith paper, toolkit and documentation (https://arxiv.org/abs/2504.21798, https://swesmith.com); Epoch AI's Verified analysis (https://epoch.ai/publications/what-skills-does-swe-bench-verified-evaluate); the verified chapter `guide/51-swe-gym.md`, and for background the GRPO/verifier chapters 30-32 of the guide.

---

## 17. Ideas and discussion questions (slides 25-26)

### Q17.1 The Indian-version ideas on slide 25 - what do the papers actually support?

- **Tasks from Indian open-source Python projects**: the SWE-smith toolkit is repo-agnostic within Python (Sec. 6's caveat is language, not provenance); any repo, "1,000+ stars" or not, can be processed - the 80% test-passing gate and the 2-minute limit are the real constraints.
- **Issue text in Hindi or Hinglish**: the natural experiment behind Table 5: swap only the issue text of the same bug, same tests. Prediction to test: resolve rates may drop if models under-read Hinglish (SWE-smith found style variation *within* English was nearly free).
- **Bugs in Indic text-processing code**: SWE-smith's own repo list already includes `mozillazg/python-pinyin` (汉字转拼音) and `Mimino666/langdetect` (Table C), and transliteration/encoding bugs are exactly AST-visible (off-by-one slicing, wrong normalization functions), so the procedural strategies apply directly.

### Q17.2 The four discussion questions, with the papers' evidence

1. **What kinds of real bugs can bug injection never produce?** Bugs that need *history* and *intent*: performance/resource regressions (unit tests rarely assert timings), cross-service failures, test-environment flakiness, race conditions, and security holes that no current test detects - the keep rule "break 1+ previously passing tests" can only catch what the existing suite watches. Note also SWE-smith's own scope statement: mechanisms "rely heavily on the Python specific ast library" (Sec. 6).
2. **The issue writer saw the fix. How do you stop it leaking?** SWE-smith's prompt already forbids explaining the fix; the Table 5 experiment shows *what to measure* (reproduction behaviour, 379 vs 127) and one leak source to avoid (handing the F2P test to the issue writer). Concrete additions (our reading): ablate issue text on a held-out slice, check issue-vs-gold-patch n-gram overlap, keep the demonstration issue's verbosity level, and forbid file names from the diff.
3. **How could a model pass the tests without a real fix?** Three routes visible in the data: edit the F2P test itself (why SWE-bench evaluation re-applies official test files and why SWE-smith stresses "you DON'T have to modify the testing logic" in its prompt, Fig. 20); hard-code inputs the tests use; or delete the asserting code path - exactly why the reward needs PASS_TO_PASS as well as FAIL_TO_PASS (Q1.2). SWE-bench's own audit story (14 of 40 audited unsolved tasks invalid) shows test bugs are a benchmark problem too, not only an agent exploit.
4. **Why might more repositories help more than harder tasks?** Different repos contribute different failure *behaviours* (APIs, test setups, error styles) to a rejection-sampled pool, while harder instances mostly raise the *reject* rate - evidence: Fig. 5's log curve vs the flat difficulty ablation, plus the diversity findings in SWE-Gym's Fig. 9 (repository-sorted data performed comparably to random once dedup was applied).

---

## Revision bullets

- One task = $(R_0, q, \mathcal{F}, \mathcal{P}, E)$; reward is the AND over F2P and P2P; keep a task only if the gold patch passes more tests than the repo.
- SWE-Gym: 358 repos filtered, 64,689 raw instances, 11 repos, 2,438 executable tasks (3.8% keep), SWE-Gym Lite 230; about 200 human hours, 10,000 CPU core hours, 6 TB (4.9 min, 4.1 core-h, 2.46 GB per task).
- RFT = behaviour cloning of the teacher's success-conditioned distribution: $\mathrm{KL}(q_{\text{s}}(\cdot \mid \mathcal{R}=1)\Vert\pi_\theta)$; yield 8.12% (491 of 6,048), 294 unique tasks covered, about 12 rollouts per kept trajectory.
- Verified: 7B 1.8 → 10.6, 14B 4.0 → 16.4, 32B 7.0 → 20.6; Lite 32B 3.0 → 15.3; self-training regressed 15.3 → 8.7; MoatlessTools self-improved 7.0 → 10.0 (7B), 19.0 → 19.7 (32B).
- Verifier: 2,636 trajectories (443+875 positives, balanced), $r = e^{l_y}/(e^{l_y}+e^{l_n})$; Pass@k 20.6/37.8/42.8 vs Best@k 20.6/29.8 or 29.3 (text vs figure)/32.0 at $k=1/8/16$; LoRA 29.8@8 vs full FT 27.2@8; data mix (off+on policy) beats either alone.
- Best@2 $= p + p(1-p)(\rho-\varphi)$; $\lim_k \text{Best@}k = p\rho/(p\rho+(1-p)\varphi)$ = precision; pooled Pass@k is far below $1-(1-\bar p)^k$ by Jensen (42.8 vs 97.5 at $k=16$).
- Scaling: no saturation at 491 trajectories; bottleneck is sampling compute; capping $N(m) = \sum\min(s_i,m)$, cap 2 best (9.7%), 87.2% of uncapped data from the 20 easiest of 36 solved tasks.
- SWE-smith: env-first inversion; 128 repos ($\ge$1,000-star PyPI, minus 12 benchmark repos), SWE-agent installs (\$0.72, 17 steps), 80% test gate, one image per repo (125 images, 295 GB).
- Bug factory: LM Modify 56.0% yield (0.38 cents/candidate), Procedural 40.2% (free), Combine 96.9% (free), LM Rewrite 35.0% (3.93 cents), PR Mirror 33.8% (5.53 cents); total 50,137 kept of 100,074 candidates (50.1%); candidate LLM bill about USD 973 = "USD 1000 to generate bugs".
- Issue text: LM-written with a demonstration + patch + one F2P test + logs (2.54 cents); LM 7.7% vs original 7.8% in the student ablation; test-in-issue leaks the check (reproduction attempts 379 → 127).
- Costs: USD 1,360 total, 2.71 cents/task, 5.9 MB/task, 18-20 human hours (8 min x 128 repos = 17.1 h); SWE-bench-style flask collection vs SWE-smith: 207.3 vs 0.18 min per instance.
- Training: 17,906 attempts on 8,686 tasks (17.3% of data), 36% resolve = 6,457, cap 3 → 5,016; torchtune lr $5\times10^{-5}$, 3 epochs; results 40.2% Verified / 30.7% Lite (32B), 15.2% (7B), same-budget 28.2%.
- Data quality: PR Mirror best (9.2%), LM Modify worst (5.7%); difficulty bands 2/4/6/8 → 12.4/10.8/13.6/12.2 (no trend); repos 5→100 gives 10.3 → 15.1 (about +1.1 per doubling); specializing on SymPy +8.8 points for 32B at −1.9 general.
- Failure modes: 53% of failures hit step/cost limits; >25% of trajectories repeat actions of length 10+ (89% failure at length 10); Multilingual: 8.4% vs Claude 43.0%.
- Verified caution (Epoch AI): 91% of the 500 tasks take an expert under an hour (39% under 15 min), 12 repos, 5-10% flawed tasks; both papers keep benchmark repos out of training.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / source says | Status |
|---|---|---|---|
| Funnel numbers (slide 6) | 358 / 64,689 / 11 / 2,438 | Sec. 3.1, same values | confirmed |
| Build cost (slide 7) | 200 h, 10k CPU-h, 6 TB | "approximately 200 human annotation hours and 10,000 CPU core hours", "totaling 6 TB" | confirmed |
| 491 rollouts, self-training 15.3 → 8.7 (slides 8-9) | as stated | Sec. 4.2, Table 8: 5,557 failures + 491 successes = 6,048 | confirmed |
| Results (slide 9) | 10.6 / 16.4 / 20.6 | Table 3 | confirmed |
| Verifier data (slide 10) | 2,636, half and half | 443 + 875 = 1,318 positives, 1,318 negatives | confirmed |
| **Best@8** | 29.8% | text 29.8; v2 Fig. 3 label at k=8 is **29.3** (29.8 sits at k=9) | paper typo (both kept; slide quotes the text) |
| Lingma 72B | not on slide | Table 5: 30.2 Verified; Table 9: 28.8 (swebench.com); SWE-smith also 28.8 | paper inconsistency, unreconciled |
| Verifier gain figure/text | not on slide | abstract "up to 19% absolute gains" matches no stated pairing (+13.6, +11.4); Moatless Best@8: text 26.3 vs Fig. 4 label 26.0 | paper inconsistencies (E3 + our check) |
| Easy-task cap (slide 11) | cap of 2 helped | Table 6: 9.7 vs 9.3, but $z = 0.17$ on 300 tasks | confirmed, weak evidence |
| SWE-smith env steps (slide 14) | 100 steps, 8 min, 80% tests | Sec. 2.1 ("at most 100 steps", ">80%", ~7 + ~1 min); App. A.2 (18 h for 128 repos, "\$2" and 150-call caps on the installer LM) | confirmed (100 steps is Sec. 2.1; A.2 adds 150 LM calls) |
| Bug-strategy table (slide 15) | yields 56.0/40.2/96.9/35.0/33.8; costs 0.38/0/0/3.93/5.53 cents; kept 17,887/15,641/10,092/4,173/2,344 | Table 1 exact; candidates from Table 10 (procedural 38,866 of 13 edits; combine 10,416) | confirmed |
| PR-mirror yield | 33.8% | Table 10: 33.8%; C.1 text: "13.18%" | paper inconsistency (different denominators; unresolved) |
| Issue cost (slide 16) | about 2.5 cents | "2.54 cents on average" (Sec. 2.2) | confirmed |
| Scale and cost (slide 17) | 50,137 / 128 / \$1,360 / 295 GB / about 20 h | abstract, Sec. 2.2, Table 2; hours: "~20h" (Sec. 2.1) and "18 human hours" (App. A.2); App. C.1 says 290.54 GB | confirmed |
| Average per repo | not on slide | paper: 381; recomputed: 50,137/128 = 392 | paper inconsistency (minor, unresolved) |
| Trajectory pipeline (slide 18) | 8,686 tasks, 17,906 tries, 36%, cap 3, 5,016 | Sec. 4: 17.3% of dataset, "36% resolve rate", cap 3 → "final 5,016 training set" | confirmed (36.06% recomputed) |
| Results (slide 19) | 40.2 / 30.7 / 15.2; R2E-Gym 34.4 | Table 3; same-budget check 28.2%; "not comparable to Table 3" for R2E's 51% (26 attempts) | confirmed |
| Same-size comparison | not on slide | "+8.2% with Pan et al.... +0.7% with Jain et al." - reference numbers not printed; vs published 20.6 the gap is 36.9% | could not fully verify |
| Difficulty claim (slide 20) | "Harder tasks did not clearly give better models" | expert resolve 58.6/41.0/17.0; students 12.4/10.8/13.6/12.2 (spread 2.8, no error bars) | confirmed |
| SWE-smith prose "5.27-5.72 across bug generation strategies" | not on slide | Table 14 spans 3.30-5.72 per strategy | paper inconsistency (prose understates spread) |
| Human time (slide 17) | one author, about 20 hours | Sec. 2.1: "~20h"; App. A.2: 18 h; App. G: "around 8 minutes total per repository" (128 x 8 min = 17.1 h) | confirmed (two figures in the paper, consistent) |
| Cost line items | not on slide | 1,000 + 160 + 200 = 1,360; but 2.54 cents x 10,000 = 254 ≠ 200, and over 50,137 issues = 1,273 | paper inconsistency (line items do not sum cleanly) |
| Verified caution (slide 22) | ~90% small, 12 repos, 5-10% errors | 39% + 52% = 91% small; 12 repos (papers); Epoch AI: 14/40 audited invalid, 5-10% estimate | confirmed (Epoch AI) |
| Dataset and toolkit (slide 24) | `SWE-bench/SWE-smith`, container per task | HF dataset real (fields verified); `registry.get_from_inst(task).get_container(task)` in the README | confirmed |
| "Labs want coding envs most" (slide 3) | as stated | not in either paper | slide-only (unverified) |
| SWE-smith venue (slide 27) | NeurIPS 2025 spotlight | NeurIPS 2025 Datasets and Benchmarks track, spotlight poster (neurips.cc virtual page; Princeton and Stanford blogs) | confirmed |
| Table 16 model-date typo | not on slide | "claude-3-5-sonnet-20250219" in Table 16 (mixing 3.5's date format with 3.7's) | paper typo (noted) |
| Trajectory inventory | not on slide | text: 5,105 (ablations) + 1,352 (curation) = 6,457; Table 16 rows sum to 8,546 incl. 624 comparison runs; overlap unexplained | could not fully verify |

Every number above was recomputed in Python and in the node tests for the widgets (`/private/tmp/claude-501/s/514594242100/scratchpad/wtest/dwtest_swe.js`); the sweep scripts are in the scratchpad (`swe_calc1.py`, `swe_calc2.py`).
