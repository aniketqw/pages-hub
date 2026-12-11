# InfiniteWeb: generated websites as training worlds for GUI agents (a question-driven lesson)

Deck: `slides/rl-env-case-studies_infinite-web.pdf` (46 slides). Main sources: the **InfiniteWeb paper** (Zhang, Wang, Zhang, Guo, Li, Li, Lu; Peking University, Nanjing University, Microsoft Research Asia; arXiv 2601.04126 v3, 30 Jun 2026, also ACL 2026 Main; read in full from `papers/13_InfiniteWeb.pdf`), the **official repository** `github.com/microsoft/FIVE-UI-Evol` and the **project page** `infiniteweb-ai.github.io` (both checked 11 Dec 2026), the **released dataset card** (626 websites, 10,199 HTML files), and the upstream benchmarks **OSWorld-Verified** and **Online-Mind2Web** for the split checks. Verified values are also collected in `guide/54-infiniteweb.md`; every number stated below was recomputed (see the checks at the end).
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Arguments of our own are labelled "our reading".
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lesson: [03 ART·E](03-art-e-email-agent.md). Full derivations: `guide/54-infiniteweb.md`.

---

## 0. The flow of the deck

One problem drives the whole deck: **a GUI agent has almost nowhere to practise, because hand-built benchmarks are too small, so an LLM pipeline produces practice websites together with their own graders.**

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar22" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="150" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="190" y="40" width="170" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="390" y="40" width="170" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="590" y="40" width="150" height="90" rx="10"/></g>
<g stroke="#c2255c" fill="#fff0f6"><rect x="770" y="40" width="80" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar22)"><path d="M160,85 L188,85"/><path d="M360,85 L388,85"/><path d="M560,85 L588,85"/><path d="M740,85 L768,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="85" y="62" font-weight="bold">1. Bottleneck</text><text x="85" y="82">hand-built benchmarks:</text><text x="85" y="100">1,800 person-hours</text><text x="85" y="118">for 369 OSWorld tasks</text>
<text x="275" y="62" font-weight="bold">2. Generate the world</text><text x="275" y="82">seed + design image,</text><text x="275" y="100">tasks, one spec,</text><text x="275" y="118">tests, code, evaluator</text>
<text x="475" y="62" font-weight="bold">3. Trust the reward</text><text x="475" y="82">TCTDD on task paths</text><text x="475" y="100">95/100 human check,</text><text x="475" y="118">partial credit</text>
<text x="665" y="62" font-weight="bold">4. Train and measure</text><text x="665" y="82">GRPO, UI-TARS-7B,</text><text x="665" y="100">128 browsers,</text><text x="665" y="118">OSWorld +6.9</text>
<text x="810" y="68" font-weight="bold">5. Lesson</text><text x="810" y="88">quality of</text><text x="810" y="106">worlds,</text><text x="810" y="124">not count</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: too few worlds, so generate them; make them consistent, correct and diverse; make the reward dense and honest; prove transfer.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3-4 (bottleneck, motto), 5-7 (glance, vs AWM, world model), 9-13 (pipeline, inputs, tasks, spec, TCTDD), 15 (frontend), 18-22 (quality checks and ablations), 24-27 (evaluator and reward), 29 (training), 31-35 (results, difficulty, transfer), 36 (limits) | full sections with questions |
| EXAMPLE | 14 (forklift fix), 16 (cost), 25 (evaluator code), 40 (RailYatra) | "try it" blocks and widgets |
| REFERENCE | 1, 2 (title, outcomes), 8, 17, 23, 28, 30, 37 (dividers), 38-39, 41-43 (India ideas), 44 (discussion), 45-46 (reading) | answered or listed at the end |

### Background box: words you need first

- **GUI agent**: a model that looks at **screenshots** and acts: click at $(x,y)$, type text, scroll.
- **Web environment (a "world")**: a website plus tasks plus a program that grades the tasks.
- **State, observation, action**: the state is everything inside the site; the observation is the screenshot the agent sees; the action is the click or keystroke.
- **localStorage**: the browser's built-in key-value storage. Pages share data through it without a server.
- **Reward (evaluator)**: a number for one task attempt. A **checkpoint** is one Boolean condition worth a fixed weight.
- **Dense vs binary reward**: binary gives 0 or 1; dense gives partial credit in between.
- **GRPO** (from guide chapters 30-31): for one task the agent writes $G$ rollouts; the **advantage** of rollout $i$ is $\hat A_i=(R_i-\bar R)/\sigma_R$. Above-average rollouts are pushed up. A flat group (all equal rewards) teaches nothing.
- **Rollout**: one full task attempt: screenshots and actions up to the last step.
- **TDD** (test-driven development): write tests first, then code, then fix code until tests pass. **TCTDD** = the same, but only for task paths.
- **Seed**: a short description of what the site does ("forklift dealer"). **Design image**: a screenshot of how it should look.
- **Common Crawl**: a public archive of billions of web pages.
- **WebGen-Bench**: a benchmark that scores generated websites by agent-executed tasks. **OSWorld-Verified**: desktop benchmark (real apps). **Online-Mind2Web**: live real websites (web). **MobileWorld**: phone apps.
- **UI-TARS-1.5-7B**: a 7-billion-parameter vision-language agent that reads screenshots. **Agent S2**: a stronger system (GPT-4.1 planner + UI-TARS-72B grounding).
- **Welch's t**: a t-test for two groups with different variances; used by the paper for significance.
- **Macro vs micro average**: macro = mean over groups (here: app domains); micro = mean over all tasks, weighted by group sizes.

---

## 1. The bottleneck: where does a GUI agent practise? (slides 3-4)

### Q1.1 What is a GUI agent, and why train it with reinforcement learning?
The paper opens (Sec. 1) with the picture: vision-language models can be "end-to-end trained with reinforcement learning algorithms as GUI agents" to understand screenshots and act. RL needs many attempts and a score, so it needs many environments. The abstract names the blocker: "training such agents is hindered by the scarcity of suitable environments".

### Q1.2 What exists today, and why is it not enough? (slide 3)

| Family on the slide | Representatives | Paper's verdict (Sec. 1-2) |
|---|---|---|
| Hand-built benchmarks | MiniWoB++, WebArena, OSWorld | "provide valuable testbeds but suffer from fundamental limitations in scale and diversity"; they are "manually constructed, requiring significant human effort" |
| Synthetic trajectories | OS-Genesis, AgentTrek, WebSailor-V2, AgentSynth | "still operate within the same benchmark environments", so training stays on "a small set of specific applications" |

The cost is concrete: OSWorld needed "approximately 1,800 person-hours for 369 tasks" (Limitations), which is $1800/369\approx4.88$ person-hours per task. And the scale is concrete: benchmarks "contain only tens to hundreds of applications, insufficient for training agents that can generalize across the vast diversity of real-world websites" (Sec. 1).

### Q1.3 The slide says LLM-written sites fail at three things. Which?
Sec. 1 lists three "intertwined challenges":

- **Consistency**: pages generated separately get "different backend interface signatures, conflicting data formats" - each page looks fine, cross-page flows break.
- **Correctness**: code "frequently contains functional bugs that compound over long-horizon tasks", and wrong rewards "can destabilize reinforcement learning".
- **Diversity**: models repeat "task patterns and homogeneous visual styles, risking agent overfitting".

### Q1.4 What is the fix? (slide 4)
The slide's motto maps to three mechanisms (Sec. 1, 3):

| Challenge | Mechanism | One line |
|---|---|---|
| Consistency | **Unified Specification** | everything "derived from tasks"; one spec shared by all pages |
| Correctness | **TCTDD** | tests "derived from task specifications"; refine code until task-relevant tests pass |
| Diversity | seeds + design images | function from the seed, look from a real screenshot |

**Takeaway:** do not fix bad pages; change the order of generation so consistency, coverage and testability hold by construction.

---

## 2. The system at a glance, next to AWM, and as a world model (slides 5-7)

### Q2.1 What are the headline numbers? (slide 5)

| Slide 5 claim | Source | Recheck |
|---|---|---|
| \$1.93 per website, median 20 min | Sec. 4.7 | $0.36\times\$0.625+0.34\times\$5.00=\$1.925\approx\$1.93$ |
| 8-10 tasks per site, at most 12 pages | App. B | "task count range 8–10 per website"; "maximum 12 pages per website" |
| +6.9 OSWorld points, 24.5 → 31.4 | Sec. 4.4 | $31.4-24.5=6.9$ |
| Builder GPT-5, reasoning "high", temperature 0.7 | Sec. 4.1, App. B | confirmed |
| Learner UI-TARS-1.5-7B, GRPO | Sec. 4.4, App. B | confirmed |
| 600 tasks, at steps 200 / 400 / 600 | Sec. 4.4, Table 2 | confirmed |

### Q2.2 How is this different from Agent World Model? (slide 6)

| | AWM (lesson 05) | InfiniteWeb |
|---|---|---|
| Agent sees | tool results (JSON) | screenshots |
| Agent acts | MCP tool calls | click, type, scroll |
| State | SQLite database | browser localStorage |
| Reward | code + GPT-5 judge | code only, partial credit |
| Learner | Qwen3 (4B-14B) | UI-TARS-1.5-7B |
| Parallel envs | 1,024 | 128 |

Same recipe on both slides: "Same recipe: LLM writes the world, code checks it, GRPO trains on it." (slide's own phrasing; it matches the guide's comparison table and the AWM paper.) The differences follow from what the agent sees: a pixel agent needs a *rendered* world, so the world must be a real visual website, which is why design diversity is a first-class goal here.

### Q2.3 The website as a POMDP (slide 7)

| Part | In InfiniteWeb | Paper support |
|---|---|---|
| State $s$ | all localStorage keys plus the current URL | Sec. 3.4: localStorage "is the browser's built-in persistent key–value storage" |
| Observation $o$ | screenshot only | Sec. 4.4: the agent interacts with screenshots |
| Action $a$ | click$(x,y)$, type, scroll, finish | App. B (rollout config) |
| Transition $T$ | the site's own generated JavaScript | Sec. 3.3-3.4 |
| Reward $r$ | evaluator score in $[0,1]$, at the end | Sec. 3.5 |
| Horizon | at most 15 steps | App. B: "maximum 15 steps per episode" |

It is *partially* observable because the cart, orders and instrumentation flags are off-screen. The reward is **terminal**: one number per trajectory. Note the paper never uses the word "POMDP"; the table is a faithful re-reading of Sec. 3.3-3.5 and App. B (the guide made the same note).

---

## 3. At scale: two inputs from Common Crawl (slides 9-10)

<svg viewBox="0 0 900 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="pw" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="15" y="30" width="150" height="72" rx="8" fill="#f1f3f5" stroke="#495057"/>
<text x="90" y="55" text-anchor="middle" font-weight="bold">Common Crawl page</text>
<text x="90" y="75" text-anchor="middle">headless render, screenshot,</text>
<text x="90" y="91" text-anchor="middle">robots.txt + illegal filter</text>
<rect x="15" y="150" width="150" height="50" rx="8" fill="#e7ecff" stroke="#3b5bdb"/>
<text x="90" y="171" text-anchor="middle" font-weight="bold">Website seed</text>
<text x="90" y="189" text-anchor="middle">"forklift dealer"</text>
<rect x="15" y="218" width="150" height="50" rx="8" fill="#fff0f6" stroke="#c2255c"/>
<text x="90" y="239" text-anchor="middle" font-weight="bold">Design image</text>
<text x="90" y="257" text-anchor="middle">full-page screenshot</text>
<line x1="90" y1="102" x2="90" y2="147" stroke="#444" marker-end="url(#pw)"/>
<line x1="90" y1="200" x2="90" y2="215" stroke="#444" marker-end="url(#pw)"/>
<rect x="225" y="80" width="185" height="128" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="317" y="102" text-anchor="middle" font-weight="bold">1. Unified Specification</text>
<text x="317" y="123" text-anchor="middle">8-10 tasks</text>
<text x="317" y="141" text-anchor="middle">pages (max 12), data models,</text>
<text x="317" y="159" text-anchor="middle">wrapped interfaces</text>
<text x="317" y="185" text-anchor="middle" font-style="italic">one shared spec</text>
<rect x="470" y="30" width="185" height="88" rx="8" fill="#fff9db" stroke="#e8890c"/>
<text x="562" y="52" text-anchor="middle" font-weight="bold">2. Task-centric backend</text>
<text x="562" y="72" text-anchor="middle">data, tests and code in parallel,</text>
<text x="562" y="90" text-anchor="middle">TCTDD loop (max 8 rounds)</text>
<rect x="470" y="160" width="185" height="88" rx="8" fill="#fff0f6" stroke="#c2255c"/>
<text x="562" y="182" text-anchor="middle" font-weight="bold">3. Design-guided frontend</text>
<text x="562" y="202" text-anchor="middle">VLM style extraction,</text>
<text x="562" y="220" text-anchor="middle">shared frame, per-page HTML+CSS+JS</text>
<line x1="170" y1="130" x2="222" y2="140" stroke="#444" marker-end="url(#pw)"/>
<line x1="410" y1="105" x2="467" y2="70" stroke="#444" marker-end="url(#pw)"/>
<line x1="410" y1="180" x2="467" y2="205" stroke="#444" marker-end="url(#pw)"/>
<text x="428" y="150" text-anchor="middle" font-style="italic">stage 2 and 3 in parallel</text>
<rect x="705" y="80" width="185" height="128" rx="8" fill="#e3fafc" stroke="#0c8599"/>
<text x="797" y="102" text-anchor="middle" font-weight="bold">4. Evaluators</text>
<text x="797" y="124" text-anchor="middle">flags in business code,</text>
<text x="797" y="142" text-anchor="middle">one JS grader per task,</text>
<text x="797" y="160" text-anchor="middle">weighted checkpoints,</text>
<text x="797" y="178" text-anchor="middle">R in [0, 1]</text>
<line x1="655" y1="74" x2="702" y2="126" stroke="#444" marker-end="url(#pw)"/>
<line x1="655" y1="204" x2="702" y2="166" stroke="#444" marker-end="url(#pw)"/>
<rect x="470" y="262" width="420" height="30" rx="8" fill="#f8f0fc" stroke="#862e9c"/>
<text x="680" y="281" text-anchor="middle" font-weight="bold">OUTPUT: website + tasks + evaluators - about \$1.93 and 20 min (median) each</text>
<line x1="797" y1="208" x2="790" y2="259" stroke="#444" marker-end="url(#pw)"/>
</svg>

(Q3 follows.)
### Q3.1 How do seeds and designs become a scaling story? (slide 10)
App. B: sample a page from Common Crawl, "render it in a headless browser and capture a full-page screenshot as the design image", then "use an LLM to analyze the visual content of the screenshot" to write the seed. Pages that violate robots.txt or hold illegal content are dropped. The slide's "billions of crawled pages → seed × design pairs" is the right scaling *direction* (Common Crawl really is billion-scale, so pairs are cheap to draw); no pair count is stated in the paper, so treat the number as slide arithmetic.

### Q3.2 Does the design image come from a different page than the seed? (slide 10)
The slide says the design image is "often from a different page". App. B describes one page giving both the screenshot and (via the LLM description) the seed, so per the paper they come from the same page. *slide-only (unverified)*; we follow the paper.

**Takeaway:** diversity here is not imagined by an LLM. It is borrowed: two real-web artefacts per site (what to be, how to look).

---

## 4. Stage 1: tasks first, then one shared specification (slides 11-12)

### Q4.1 Why are tasks generated before anything else?
Sec. 3.2: "everything should be derived from tasks". Four reasons (first two are the paper's, last two are the guide's analysis and ours):

1. **Coverage by construction.** "each task step implies one or more interface calls" (Sec. 3.2), and data generation guarantees the catalogue contains what tasks need - otherwise the task would be unsolvable and "every rollout would get 0", a flat group.
2. **Consistency.** One signature list is shared by all pages by construction, instead of probabilistic agreement.
3. **Testability.** A task with exact values ("add the first result under \$200") has one verifiable outcome, which a test and an evaluator can check.
4. **Diversity for free.** Tasks depend on the seed, so "a booking website generates reservation-related tasks", an e-commerce site shopping tasks (Sec. 3.2).

The task prompt (Fig. 14) enforces this: concrete values, clear decision criteria, "tasks should NOT depend on any external services", and step lists with actions only. Its own examples:

- BAD: "Compare products and select the best one" - GOOD: "Compare two laptops and select the one with more RAM under \$1000".
- BAD: "Search for headphones and add to cart" - GOOD: "Search for wireless headphones under \$200 with 4+ star rating and add the first result to cart".

"Verify"/"Validate" steps are forbidden (Fig. 14): the evaluator, not the script step list, says what "done" means.

### Q4.2 What exactly does the shared spec contain? (slide 12)
Three artefacts derived from the tasks (Fig. 4, 15, 16):

- **Data models**: entities with fields and types; generation volumes are typed "many" (10-20 items, e.g. Product), "few" (3-5, e.g. Brand), "none" (runtime only, e.g. Cart, Order) (Fig. 16).
- **Pages**: at most 12 (App. B), designed "single-user" with no login pages (Fig. 15: "DO NOT include authentication/login pages").
- **Interfaces**: one signature list every page must use (Fig. 17).

### Q4.3 Why wrap interfaces? (slide 12)
The "wrapping rule" asks: "Would a user type this value into a form or select it from a UI?" (Fig. 18). System-managed parameters are hidden and read from state instead: `addToCart(userId, sessionId, productId, quantity)` becomes `addToCart(productId, quantity)`. The hidden list on the slide - `userId`, `sessionId`, `cartId`, `authToken`, `locale`, `currency` - matches Fig. 18's categories (user identity, system context, authentication, environment). Two payoffs: the UI layer cannot forget to pass a session id (a whole class of cross-page bugs removed), and the interface matches what a GUI agent can control - it never types a `sessionId` (our reading).

### Q4.4 How much consistency does the shared spec buy? (our toy model)
Suppose a page generated independently picks the agreed signature with probability $s$, independently per page. A task crossing $k$ pages then works with probability $s^k$, and a $P$-page site is fully consistent with probability $s^P$:

| $s$ | $s^4$ (a 4-page task) | $s^{12}$ (a site) |
|---|---|---|
| 0.90 | 0.6561 | 0.2824 |
| 0.95 | 0.8145 | 0.5404 |
| 0.99 | 0.9606 | 0.8864 |

Even 99% per-page agreement leaves a 12-page site fully consistent only 88.6% of the time. A shared spec turns the probability into 1 - the failure term disappears rather than shrinks. This is a model, not a paper claim; its face validity is App. C.4, where the agent that keeps everything in context produces 4.9 pages per site against 12.6 (see Q11.4).

---

## 5. Stage 2: the task-centric backend, TCTDD (slides 13-14)

### Q5.1 Why generate data first? (slide 13)
Data must agree with both the models and the tasks: "if a task requires finding products under \$50, we ensure the generated product catalog contains such items" (Sec. 3.3). If the data lacks the item, the task is impossible, all rewards are 0, and GRPO learns nothing from it. Placeholder images are swapped for real photos from Unsplash / Picsum (Fig. 26).

### Q5.2 Why are tests and code written in parallel, from the same data?
"TCTDD works as follows: based on task specifications and generated data, test cases and implementation code are generated in parallel; then tests are run and iteratively fixed until all pass" (Sec. 3.3). The example test: with data holding \$29.99 and \$45.00 items, the "under \$50" test "will verify that exactly these products are returned". This is the CodeT insight (Sec. 2): agreement between two independently generated artefacts is evidence of correctness. The honest weakness (our reading): the *same* LLM writes both, so a shared misreading of the task can pass silently (see Q9.4).

### Q5.3 What does the loop look like, and how often does it converge?

<svg viewBox="0 0 640 170" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="lp" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="20" y="30" width="120" height="50" rx="8" fill="#f1f3f5" stroke="#495057"/><text x="80" y="50" text-anchor="middle" font-weight="bold">data + tests</text><text x="80" y="68" text-anchor="middle">+ code</text>
<rect x="200" y="30" width="120" height="50" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="260" y="50" text-anchor="middle" font-weight="bold">run tests</text><text x="260" y="68" text-anchor="middle">in Node</text>
<rect x="440" y="30" width="120" height="50" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="500" y="50" text-anchor="middle" font-weight="bold">all pass</text><text x="500" y="68" text-anchor="middle">site accepted</text>
<rect x="200" y="110" width="180" height="44" rx="8" fill="#ffe3e3" stroke="#c92a2a"/><text x="290" y="128" text-anchor="middle" font-weight="bold">fail: LLM gets the failing test,</text><text x="290" y="145" text-anchor="middle">expected vs actual, and the code</text>
<line x1="140" y1="55" x2="197" y2="55" stroke="#444" marker-end="url(#lp)"/>
<line x1="320" y1="55" x2="437" y2="55" stroke="#444" marker-end="url(#lp)"/>
<text x="378" y="48" text-anchor="middle">pass</text>
<path d="M320 68 C 360 105, 380 125, 383 128" fill="none" stroke="#c92a2a" marker-end="url(#lp)"/>
<path d="M235 107 C 210 95, 200 90, 198 83" fill="none" stroke="#c92a2a" marker-end="url(#lp)"/>
<text x="575" y="55" text-anchor="middle" fill="#846358" font-size="12">max 8 rounds</text>
<text x="575" y="72" text-anchor="middle" fill="#846358" font-size="12">most pass in 1-3</text>
<text x="575" y="89" text-anchor="middle" fill="#846358" font-size="12">1.5% stay unfixed</text>
</svg>

Facts (Sec. 3.3, App. A.3, App. E): "most websites require 1–3 iterations to pass all tests, with a maximum of 8 iterations allowed", and "only 1.5% remained unfixed after the maximum 8 TCTDD iterations". A constant-rate repair model (our illustration, not the paper's): if each round independently fixes a failing site with probability $q$,
$$(1-q)^8=0.015\;\Rightarrow\;q=1-0.015^{1/8}\approx0.408,$$
so the chance to pass within 1, 2, 3 rounds is 0.408, 0.650, 0.793 - consistent with "most ... 1-3". Real rounds are not identical (easy bugs go first), so read this as a fit, not a mechanism.

### Q5.4 Try it: the forklift dealer (slide 14, Table 4)

| Iteration | Result |
|---|---|
| 1 | Tasks 1, 2, 4-10 pass; Task 3 "Schedule demo for product" fails: "Demo request should be submitted"; 9/10 passed |
| Auto-fix | "submitDemoRequest() returns undefined instead of a success object", so the LLM "generates a corrected implementation" |
| 2 | 10/10 passed |

Across all sites, 1.5% remain failing after 8 rounds (App. E). Note what kind of bug this loop catches: a *silent* wrong return. A perfect agent would have earned reward 0 on a broken site, and RL would have learned the wrong lesson - this is why correctness precedes RL.

### Q5.5 Why is task-centric correctness *enough* for RL (but not for a product)?
Sec. 3.3: agents "interact only with a narrow, task-induced subspace", so "correctness outside this subspace does not contribute to the learning signal". Formally (our proof): with $R\in[0,1]$ and $P_\pi$ the probability a trajectory touches buggy behaviour,
$$\big|J_{\text{buggy}}(\pi)-J_{\text{true}}(\pi)\big|=\big|\mathbb E_\pi[R_{\text{buggy}}-R_{\text{true}}]\big|\;\le\;P_\pi(\tau\text{ touches buggy code}).$$
*Proof.* On non-touching trajectories the rewards agree, so the difference is 0; on touching ones, $|R_{\text{buggy}}-R_{\text{true}}|\le1$. Expectation preserves it. $\square$

<svg viewBox="0 0 640 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<rect x="15" y="15" width="400" height="270" rx="12" fill="#f8f9fa" stroke="#495057"/>
<text x="35" y="40" font-weight="bold">All behaviours of the generated site</text>
<ellipse cx="215" cy="170" rx="175" ry="92" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="215" y="115" text-anchor="middle" font-weight="bold">task-induced subspace</text>
<text x="215" y="135" text-anchor="middle">(trajectories plausible policies take</text>
<text x="215" y="153" text-anchor="middle">on the 8-10 tasks)</text>
<ellipse cx="215" cy="205" rx="105" ry="42" fill="#fff9db" stroke="#e8890c"/>
<text x="215" y="200" text-anchor="middle">TCTDD-tested</text>
<text x="215" y="217" text-anchor="middle">task paths</text>
<circle cx="415" cy="60" r="9" fill="#c92a2a"/>
<text x="435" y="57" fill="#c92a2a">bug off the task paths:</text>
<text x="435" y="73" fill="#c92a2a">never affects the reward</text>
<circle cx="330" cy="150" r="9" fill="#c92a2a"/>
<text x="452" y="145" fill="#c92a2a">bug inside the subspace,</text>
<text x="452" y="161" fill="#c92a2a">untested: can corrupt R,</text>
<text x="452" y="177" fill="#c92a2a">bounded by P(touch bug)</text>
<text x="452" y="245" fill="#2b8a3e">human check: 95/100 tasks</text>
<text x="452" y="263" fill="#2b8a3e">+ evaluators correct (App. E)</text>
<text x="452" y="281" fill="#2b8a3e">1.5% of sites still failing</text>
</svg>

TCTDD spends its budget where the probability mass is. A product cannot say this: its users go everywhere. Two caveats (App. A.2 and our reading): exploration at temperature 1.0 can still wander into untested branches near task pages; and "happy path" tests (Fig. 28) say nothing about how wrong actions are handled - if a wrong click crashes the page, the agent never learns recovery.

**Takeaway:** correctness is a budget; spend it where the policy walks.

---

## 6. Stage 3: the design-guided frontend (slide 15)

### Q6.1 How does a screenshot steer HTML?
Three steps (Sec. 3.4):

1. **Visual style extraction**: a VLM reads the design image and outputs "the color system", "typography hierarchy", "spacing rules", "component styling" as one global style constraint (Fig. 21).
2. **Page design**: per page - content blocks, "routing logic via URL parameters" (e.g. `product.html?id=p12`), responsive "grid systems and breakpoints".
3. **Page realization**: first a unified framework (shared header, footer, CSS variables), then per-page HTML + CSS + "a JavaScript UI layer that connects elements to the backend SDK using a data-attribute–driven pattern (e.g., data-populate, data-action)" (Sec. 3.4). Finally "we inject an initialization script into the homepage that writes the generated data to localStorage" - that is how state survives page changes with no server.

### Q6.2 Why does this stage matter for results we see later?
It is the reason the same environment can be re-rendered in a phone-sized viewport: websites with "responsive layout design" transfer to MobileWorld "without additional fine-tuning" (Sec. 4.1), worth +3.9 points (Sec. 4.4). It is also the stage where the comparison with Claude-Code later becomes stark: the baseline, which accumulates the whole codebase in one context, produces 4.9 pages per site against 12.6 (App. C.4, see Q11.4).

---

## 7. Stage 4: evaluators - a code reward with partial credit (slides 24-27)

### Q7.1 How does the grader know what happened?
Two kinds of variables (Sec. 3.5):

- **Existing variables**: state the site stores anyway ("cart contents, user preferences").
- **Instrumentation variables**: new flags "tracking task-specific progress", named like `task1_searchCompleted`, set "when the corresponding functions execute" - and per the instrumentation prompts, placed inside the named business function (e.g. `searchNeighborhoods`), **before the return statement**, wrapped in try-catch so "site behaviour unchanged" (Figs. 30-31).

The evaluator is "a JavaScript evaluator function that checks variables", and it is explicitly built for "partial completion rather than only binary success/failure" (Sec. 3.5). One flag sequence the paper gives: "search query submitted, product viewed, item added to cart, and checkout completed".

### Q7.2 Read the real example (slide 25, Fig. 12)
Task: "Subscribe to newsletter with weekly specials" on a restaurant site. The generated code (Fig. 12) has three checkpoints:

| CP | Condition (on final localStorage state $s_H$) | Weight |
|---|---|---|
| CP1 | attempt exists, `isTestEmail`, wants weekly specials | 0.35 |
| CP2 | stored subscription record matches the attempt's id and email | 0.30 |
| CP3 | on-site confirmation references the same subscription id | 0.35 |

Our formalisation (the paper states this in words plus code; the formula is ours):
$$R_k(\tau)=\sum_{j} w_j\,\mathbf 1\big[c_j(s_H)\big],\qquad 0\le R_k\le1.$$
The all-or-nothing reading of the "binary reward" used in Sec. 4.6's comparison (our assumption, flagged in the paper's errata):
$$R^{\text{bin}}(\tau)=\mathbf 1\big[R_k(\tau)=1\big].$$

> *Interactive widget `iw-evaluator` is in the HTML version.*

All $2^3=8$ checkpoints patterns for the Fig. 12 weights give 6 distinct rewards (0.35 and 0.65 each occur twice), and one row of the pattern table is nearly unreachable in practice: CP2 and CP3 both need the attempt's id, so 0.30 or 0.70 without an attempt cannot happen (our reading of the code). "completing only the subscription attempt earns 0.35 points" (Fig. 12 caption).

### Q7.3 Why does partial credit matter so much for GRPO?
GRPO normalises inside the group:
$$\hat A_i=\frac{R_i-\bar R}{\sigma_R},\qquad \bar R=\frac1G\textstyle\sum_i R_i.$$
If $\sigma_R=0$, every advantage is 0: no gradient. Sec. 4.6 calls a task **discriminative** when "at least one trajectory in a group receives different scores", i.e. $\sigma_R\gt0$. The paper's counting test (Sec. 4.6, Fig. 8): run UI-TARS-1.5-7B on "4,000 generated tasks with 4 trajectories per task":

$4{,}000\times4=16{,}000$ rollouts. Binary reward: 174 discriminative tasks, i.e. $174/4000=4.35\%$. Dense: 767, i.e. $19.2\%$. Ratio $767/174=4.41$, the paper's "4.4×". "Dense reward enables learning from 4.4× more tasks" (Fig. 8 caption).

> *Interactive widget `iw-group` is in the HTML version.*

**The counting guarantee (our proof).** Under the natural binary reading above, dense-discriminative includes binary-discriminative: if a group mixes $R^{\text{bin}}=1$ and $0$, then it also mixes dense $1$ and something $\lt1$, so $\sigma\gt0$. So $767\ge174$ is structural, not luck: the extra 593 tasks are ones where nobody fully finished but rollouts differed in progress.

**Back-solving the missing rate.** If every task had the same binary success probability $p$, then $1-p^4-(1-p)^4=0.0435$ gives $p\approx0.0111$ - far below the average task completion of 7.4% (Table 3). The reconciliation (our reading, worked as a mixture): many tasks have $p\approx0$ and a few moderate ones, and zeros suppress non-flat groups:

| mixture | share | $p$ | $P_{\text{disc}}$ at $G$=4 | $G$=8 |
|---|---|---|---|---|
| hopeless | 0.70 | 0.00 | 0 | 0 |
| hard | 0.20 | 0.10 | 0.344 | 0.570 |
| medium | 0.10 | 0.50 | 0.875 | 0.992 |
| **weighted** | | **0.07** | **0.156** | **0.213** |

A homogeneous $p=0.07$ set would give 0.265 at $G=4$: heterogeneity roughly halves usable groups, and that is exactly the regime the dense reward was built for (it feeds the 70% "impossible" block, where binary gives literally nothing).

> *Interactive widget `zero-signal` is in the HTML version.*

### Q7.4 Why is this reward hard to hack, and what remains risky? (slide 27)
App. A.2: the design "prevents shortcuts (directly manipulating localStorage fails instrumentation checks) while providing richer training signals". Three guards: flags are set only inside business-logic functions, not by the UI; the agent can act only through pixels (its action space has no console); checkpoints cross-check consistency between records (CP2 compares a stored record against the attempt; faking one key is not enough). What remains risky (our reading, as the slide says): the evaluator checks flags, not the rendered screen; overpaying the attempt step can reward half-done work - a policy that always stops after CP1 earns 0.35 every time, while full flow with success rate $p$ earns $p\cdot1+(1-p)\cdot0.35$ (0.415 at $p=0.1$, 0.675 at $p=0.5$), so the optimum is unchanged but the *path* is shaped; and the same LLM writes site and evaluator (shared blind spots, see Q9.4). The paper does not test any hacking attempt; the slide's open-risks list is our reading.

---

## 8. What does one environment cost? (slide 16, Appendix F numbers)

### Q8.1 The cost arithmetic
Sec. 4.7: "approximately 0.36M input tokens and 0.34M output tokens" per site, at GPT-5 batch pricing "\$0.625/M input, \$5.00/M output":
$$\text{USD }0.36\times0.625+\text{USD }0.34\times5.00=\text{USD }0.225+\text{USD }1.700=\text{USD }1.925\approx\text{USD }1.93.$$
Output tokens are $1.700/1.925=88\%$ of the bill: websites are expensive to *write*, cheap to read. At 8-10 tasks per site that is about \$0.19-\$0.24 per task.

> *Interactive widget `iw-cost` is in the HTML version.*

### Q8.2 Time and throughput
"The median generation time is approximately 20 minutes per website", and sites are independent ("Since each website is generated independently, multiple websites can be generated in parallel"). The Limitations section: "generation accounts for only 6.9% of total training time due to embarrassingly parallel execution (600 websites in approximately 125 minutes)". Arithmetic: serial time $600\times20=12{,}000$ min, so effective parallelism $12000/125=96$. If 125 min is 6.9% of the total, the full pipeline took about $125/0.069\approx1{,}812$ min $\approx30.2$ h, leaving roughly 28 h of RL (our inference from two stated numbers).

### Q8.3 Compared to building by hand
OSWorld: 1,800 person-hours for 369 tasks = 4.88 person-hours per task. The paper's claim: the current cost is "orders of magnitude lower than manual benchmark construction" (Limitations). Note the unit mismatch in the slide's juxtaposition: \$1.93 buys API calls, 4.88 person-hours buys humans; the real comparison is that 600 training sites cost $\approx$ \$1,155 (the slide's "\$1,160" rounds this up) in API money and one wall-clock afternoon.

### Q8.4 A wording tension worth knowing (slide 5 vs Limitations)
Sec. 4.4 trains on "600 tasks"; with 8-10 tasks per site that needs only ~60-75 sites, yet Limitations says "600 websites in approximately 125 minutes". The released dataset holds 626 websites / 10,199 HTML files (dataset card, checked 11 Dec 2026), so 600 websites were indeed generated; how the two counts map is not stated anywhere. Marked: could not verify (see checks E3).

---

## 9. Do the generated sites actually work? (slides 18-22)

### Q9.1 The four checks (slide 18)

| Check | Question | Where | Runs in production? |
|---|---|---|---|
| TCTDD tests | do task paths work? | every site, Sec. 3.3 | yes |
| WebGen-Bench | can an agent finish the tasks on the built site? | 101 sites, Sec. 4.2 | measurement only |
| GPT-5 judge | does the build match the design? | 200 sites, Sec. 4.3 | measurement only |
| Humans | are tasks and evaluators right? | 100 + 100, App. D-E | measurement only |

Slide 18's comparison to AWM ("AWM checked by execution; same spirit") is consistent with the AWM lesson.

### Q9.2 What is WebGen-Bench and what does it show? (slide 19, Table 1)
Setup (Sec. 4.2): 101 websites; each method gets "the same website seed and a homepage design image"; all use GPT-5 with reasoning effort "high"; an agent attempts each task and the outcome is "Passed if the task is fully completed", "Partial" for progress, or "Failed". The paper had to add design images to WebGen-Bench ("Since the original WebGen-Bench does not include design images, we match each test website with a design image extracted from Common Crawl"), given to all methods for fairness. Baselines: Codex (v0.46.0), Claude-Code (v2.0.0), Bolt.diy (v0.0.7).

| Builder (GPT-5 backbone) | Functional | Design valid. | Overall (Table 1) | Overall (Table 5, 3 runs) |
|---|---:|---:|---:|---:|
| Bolt.diy | 58.4 | 41.7 | 67.0 | 67.1 ± 1.8 |
| Claude-Code | 67.3 | 61.1 | 74.3 | 75.8 ± 2.4 |
| Codex | 72.8 | 76.4 | 81.2 | 80.8 ± 0.4 |
| InfiniteWeb | **80.9** | **82.8** | **85.6** | 85.6 ± 1.2 |

Reading: the biggest margins sit exactly where the pipeline should help - Functional testing ($80.9-72.8=8.1$ over Codex) and Data Management (82.7 vs 75.6). Codex wins only Data Display (96.2 vs 94.1). Also note "Overall" is not the plain mean of the six category columns (InfiniteWeb's six-column mean is 85.97 vs 85.6); the passing rule Presumably is Passed + 0.5 × Partial, WebGen-Bench's own metric - our reading, unverified.
One internal inconsistency (App. C.1's own checks): Table 1 and Table 5 disagree slightly (67.0 vs 67.1; 74.3 vs 75.8; 81.2 vs 80.8). The t-tests use the Table 5 numbers. Could not verify why.

### Q9.3 How are the visuals judged? (slide 20)
LLM-as-judge pairwise (GPT-5) on 200 sites: design image + two full-page screenshots, judged on five dimensions (layout, colour, typography/spacing, components, overall). Win rates (Table 8): vs Claude-Code $85.4\pm0.5\%$, vs Bolt.diy $84.2\pm0.8\%$, vs Codex $69.3\pm0.7\%$. Human check: 100 sampled comparisons, "91% agreement rate with the automated GPT-5 evaluations" (App. D), disagreements being close calls. Two caveats (our reading): an LLM judges LLM output; ties are output by the protocol but not broken down in the paper.

### Q9.4 The human check on tasks and evaluators - and what 5% noise would do (slide 21)
App. E: 100 sampled tasks, judged on (1) "whether the task description is clear and executable" and (2) "whether the automatic evaluator correctly determines task completion"; 95 passed. The slide's "5% noise reaches the reward; GRPO must tolerate it" is the classroom extension (our model, not in the paper). Model an evaluator with false-positive rate $\alpha$ and false-negative rate $\beta$:

$$\mathbb E[\tilde R\mid\tau]=\alpha+(1-\alpha-\beta)\,R(\tau),
\qquad
\text{precision of reported successes}=\frac{p(1-\beta)}{p(1-\beta)+(1-p)\alpha}.$$

*Derivation.* For $R=1$: $\mathbb E[\tilde R]=1-\beta$; for $R=0$: $\mathbb E[\tilde R]=\alpha$; both agree with the linear form. For the policy gradient, $\mathbb E[\nabla_\theta\log\pi]=0$ kills the constant $\alpha$ term, so noise only *scales* the gradient by $(1-\alpha-\beta)$. But that argument needs errors independent of *how* the agent acted - a systematic false positive rewards one specific wrong behaviour and becomes reward hacking, not noise.

> *Interactive widget `iw-noise` is in the HTML version.*

At $\alpha=\beta=0.05$ and the measured base success $p=7.4\%$ (Table 3): precision of reported successes is $\frac{0.074\cdot0.95}{0.074\cdot0.95+0.926\cdot0.05}=0.603$ - roughly $40\%$ of announced successes would be fake. And on a task the agent can never solve, a 5% false-positive rate still makes $1-(1-\alpha)^G$ of groups non-flat ($18.5\%$ at $G=4$, $33.7\%$ at $G=8$): gradient toward whatever the lucky rollout did. This is the formal reason the paper stresses evaluator correctness before training. (The $\alpha,\beta$ split is illustrative; the paper reports only the joint 95/100.)

### Q9.5 What do the ablations isolate? (slide 22, Fig. 7, Tables 5-6)

| Variant | WebGen-Bench overall | What it isolates |
|---|---:|---|
| Full pipeline (GPT-5) | 85.6 ± 1.2 | - |
| w/o TCTDD loop | **82.6** ± 1.4 (Table 6) | the repair loop adds 3.0 points, $t=2.82$ |
| GPT-4.1 builder | 77.4 ± 1.4 | backbone swap: $-8.2$ points, $t=7.70$ |
| Claude-Code with GPT-5 | 75.8 ± 2.4 (Table 5) | single-agent baseline |

**The 80.6/82.6 detective story** (slide 22 prints the caution). The v3 text (Sec. 4.6) says removing TCTDD "reduces the overall score by 5.0 points" and still "achieves 80.6%". Test which number the paper's own statistics agree with. Welch's $t$ with three runs each:
$$SE=\sqrt{1.2^2/3+1.4^2/3}\approx1.0646,\qquad t=\frac{85.6-\bar x}{SE}.$$
With 82.6: $t=3.0/1.0646=2.82$ - the paper reports $t=2.82$. With 80.6: $t=5.0/1.0646=4.70$ - no match. **82.6 (a 3.0-point drop) is the consistent value; the text's "5.0 points / 80.6%" is a typo.** The slide is right to warn.

Two readings from the ablation pair: even without the repair loop, the architecture alone (spec + parallel stages) "still achieves ... comparable to Codex" (80.6/82.6 vs Codex 80.8-81.2); and a structured pipeline with a weaker model (GPT-4.1 giving 77.4) still beats a raw coding agent with a stronger model (Claude-Code 75.8 with GPT-5): "our approach remains competitive even with a weaker backbone model" (Sec. 4.6).

---

## 10. Training: GRPO on a screenshot agent (slide 29)

### Q10.1 The full configuration (App. B)

| Setting | Value |
|---|---|
| Policy | UI-TARS-1.5-7B (GRPO, DeepSeekMath's method) |
| Optimiser | AdamW, lr $10^{-6}$, bf16, gradient clip 1.0 |
| Batch / epochs | global batch 16, 1 PPO epoch, clip ratio 0.2-0.3 |
| Discount | $\gamma=0.95$ |
| Rollout | 128 parallel environments, 8 trajectories per task, at most 15 steps, temperature 1.0 |
| Data | 200 / 400 / 600 tasks |

### Q10.2 The rollout budget, and one open question
One pass over 600 tasks with $G=8$ is $600\times8=4{,}800$ trajectories, at most $4{,}800\times15=72{,}000$ screenshot-action steps. The end-of-episode evaluator score is "the reward for the whole trajectory" (slide 29; consistent with Sec. 3.5's terminal design). With a only terminal reward, a discounted credit at step $t$ would be $\gamma^{H-t}R$: at $H=15$ the first action gets a weight $0.95^{14}R\approx0.49R$ - how (or whether) $\gamma$ enters the trajectory-level GRPO advantage is not explained (could not verify). The rest is standard: the advantage is computed per task from the $G=8$ rewards and applied to the sampled tokens, with the PPO clip.

<svg viewBox="0 0 860 150" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="tl" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="10" y="30" width="150" height="70" rx="8" fill="#e7ecff" stroke="#3b5bdb"/><text x="85" y="55" text-anchor="middle" font-weight="bold">UI-TARS-1.5-7B</text><text x="85" y="75" text-anchor="middle">screenshot in,</text><text x="85" y="90" text-anchor="middle">click / type / scroll out</text>
<rect x="210" y="30" width="150" height="70" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="285" y="55" text-anchor="middle" font-weight="bold">site JavaScript</text><text x="285" y="75" text-anchor="middle">transition T,</text><text x="285" y="90" text-anchor="middle">localStorage state</text>
<rect x="410" y="30" width="150" height="70" rx="8" fill="#e3fafc" stroke="#0c8599"/><text x="485" y="55" text-anchor="middle" font-weight="bold">Evaluator</text><text x="485" y="75" text-anchor="middle">reads s_H,</text><text x="485" y="90" text-anchor="middle">R in [0, 1]</text>
<rect x="610" y="30" width="140" height="70" rx="8" fill="#fff9db" stroke="#e8890c"/><text x="680" y="55" text-anchor="middle" font-weight="bold">GRPO update</text><text x="680" y="75" text-anchor="middle">group of G = 8,</text><text x="680" y="90" text-anchor="middle">A_i = (R_i - mean)/std</text>
<g stroke="#555" fill="none" marker-end="url(#tl)"><path d="M160,65 L207,65"/><path d="M360,65 L407,65"/><path d="M560,65 L607,65"/></g>
<path d="M680 100 C 680 135, 300 140, 120 102" fill="none" stroke="#555" marker-end="url(#tl)"/>
<text x="400" y="135" text-anchor="middle" fill="#555">new weights after the group update (128 browsers run rollouts in parallel)</text>
</svg>

---

## 11. Does training on fake websites help real ones? (slides 31-35)

### Q11.1 The main scaling result (slide 31)
"We generate 600 tasks spanning diverse website categories" and train UI-TARS-1.5-7B with GRPO (Sec. 4.4). Three benchmarks with three different roles (Sec. 4.1):

- **Online-Mind2Web** - "live websites"; used to "measure in-domain generalization" (same *kind* of world: web).
- **OSWorld-Verified** - "real desktop applications"; "measure out-of-domain transfer" (websites → desktop).
- **MobileWorld** - mobile GUI tasks, "without additional fine-tuning" (websites → phones, via responsive layouts).

| Benchmark | Base | +200 | +400 | +600 | gain | relative | share of remaining errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online-Mind2Web | 23.0 ± 0.9 | 25.3 ± 1.0 | 27.3 ± 1.4 | 28.7 ± 1.2 | +5.7 | +24.8% | 7.40% |
| OSWorld-Verified (15 steps) | 24.5 ± 1.2 | 27.3 ± 0.9 | 29.7 ± 1.1 | 31.4 ± 1.0 | +6.9 | +28.2% | 9.14% |
| MobileWorld | 6.4 | - | - | 10.3 | +3.9 | +60.9% | 4.17% |

All values match Fig. 1 and Tables 2, 7, 9; recomputed columns: gain $b_1-b_0$; relative $(b_1-b_0)/b_0$; error share $(b_1-b_0)/(100-b_0)$ - MobileWorld's large *relative* number is a small-base effect. Significance (App. C.2, Welch vs base, $n=3$ runs): +200 $t=2.96$, +400 $t=4.47$, +600 $t=6.58$; recomputed from the table means/stds, all match. The slide's "no plateau yet at 600" matches the paper's own framing: Fig. 1's "Dashed lines indicate potential for further scaling" and "The improvement scales with the amount of training data" (Sec. 4.4) - a projection, not a measured claim. A three-point trend cannot separate log from linear growth, and step gains already shrink: OSWorld $+2.8,+2.4,+1.7$; Mind2Web $+2.3,+2.0,+1.4$.

> *Interactive widget `iw-scaling` is in the HTML version.*

### Q11.2 Where do the OSWorld points come from? (slide 32, Table 2)
Base → +600 by domain: Chrome $22.9\to36.9$ (+14.0), GIMP $51.9\to69.2$ (+17.3), Thunderbird $26.7\to40.0$ (+13.3), OS utilities $34.8\to45.8$ (+11.0), Writer $39.1\to47.8$ (+8.7), Multi-Apps $3.8\to9.7$ (+5.9), VS Code $63.0\to65.2$ (+2.2), Calc $11.7\to12.8$ (+1.1), VLC $34.2\to35.3$ (+1.1), Impress $29.7\to29.8$ (+0.1).

**OSWorld's "Overall" is a task-weighted (micro) average, not the mean of domains (macro).** With the official domain task counts (OSWorld repo `test_nogdrive.json`, Chrome 45, GIMP 26, Calc 47, Impress 47, Writer 23, Multi-Apps 93, OS 24, Thunderbird 15, VLC 17, VS Code 23; 360 tasks, checked 11 Dec 2026): base micro mean $=\sum_d s_d n_d/360\approx24.57$ (reported 24.5), macro mean $=31.78$; +600 micro $\approx31.28$ (reported 31.4). The micro reading matches. Contributions to the weighted gain: Chrome $14.0\cdot45/360=1.75$, Multi-Apps $1.52$, GIMP $1.25$, OS $0.73$, Writer $0.56$, Thunderbird $0.55$; Calc, VLC, Impress, VS Code together add $\approx0.35$ - so the headline +6.9 is carried by six domains.

Two honest details from Table 2: at +200 some domains *drop* (VS Code $63.0\to55.1$, VLC $34.2\to25.5$, Writer $39.1\to34.8$) before recovering - early RL on web tasks can disturb desktop skills, and diversity repairs it (our reading); and after +600 the 7B model's 31.4 slightly exceeds Claude-4-Sonnet (31.2) and OpenCUA-32B (29.7) *in this 15-step, OSWorld-Verified setting* - a table-mate comparison, not a general claim.

### Q11.3 What does the Online-Mind2Web detail say? (slide 31, Table 7)
By difficulty (base, +200, +400, +600): easy $46.9, 54.3, 48.2, 56.8$; medium $18.9, 18.2, 27.3, 23.1$; hard $5.3, 7.9, 5.3, 9.2$. Note the buckets are **not monotone** (medium peaks at +400, easy dips at +400): with 300 tasks split by human step count, per-bucket swings of a few points are within noise (our reading). Checking the benchmark: the official split is 83 easy (≤5 steps), 143 medium (6-10), 74 hard (≥11) out of 300 (Online-Mind2Web paper, arXiv 2504.01382, checked 11 Dec 2026). Least-squares weights on Table 7's four rows come out as $(0.267, 0.475, 0.273)$, summing to 1.016 and reproducing the reported "Overall" within 0.03 - weighting by the official split over-predicts by about +0.3 pp on every row (e.g. base 23.29 vs 23.0). So the paper likely scored a slightly different subset (expired live tasks are common); not stated - could not verify.

### Q11.4 Quality, not quantity (slide 33, Table 9, App. C.4)
Same 600-task GRPO, only the site builder changes:

| Training sites | Mind2Web | OSWorld | MobileWorld |
|---|---:|---:|---:|
| none (base) | 23.0 | 24.5 | 6.4 |
| Claude-Code-built | 23.7 (+0.7) | 25.2 (+0.7) | 5.1 (-1.3) |
| InfiniteWeb-built | 28.7 (+5.7) | 31.4 (+6.9) | 10.3 (+3.9) |

"Training on Claude-Code-generated websites yields marginal or even negative improvements ... This demonstrates that data quality, not quantity, drives the improvement" (App. C.4). The authors' mechanism is context management: InfiniteWeb feeds "each generation step with only directly relevant specifications", while Claude-Code "accumulates the full codebase in context, leading to cross-page inconsistencies, reduced scalability (4.9 vs. 12.6 pages per website), and less complete business logic as the context grows". Two notes: 12.6 exceeds the configured "maximum 12 pages" (App. B) - the dataset card's ~16 HTML files per site suggests "pages" counts generated files beyond the 12 planned ones (could not verify); and Claude-Code-built sites even *hurt* MobileWorld (-1.3) - bad environments are not free.

### Q11.5 Are the generated tasks hard or broken? (slide 34, Table 3)

| Env | Agent | Score (%) | Steps (successful) |
|---|---|---:|---:|
| InfiniteWeb | UI-TARS-1.5-7B | 7.4 | 10.3 |
| InfiniteWeb | Agent S2 (GPT-4.1 planner + UI-TARS-72B) | 14.1 | 10.9 |
| OSWorld | UI-TARS-1.5-7B | 24.5 | 9.0 |
| OSWorld | Agent S2 | 27.3 | 9.3 |

"Score" here is "the average task completion rate (%)" (Table 3 caption) - partial-credit scoring on InfiniteWeb, so the two columns are not strictly on one scale (our reading). Arithmetic: $24.5/7.4=3.31$ and $27.3/14.1=1.94$ - the paper's "2–3× lower" covers these loosely (one ratio is below 2). Discriminability: "a 6.7 percentage point gap between Agent S2 and UI-TARS, compared to 2.8 on OSWorld" - $14.1-7.4=6.7$, $27.3-24.5=2.8$ confirmed; in ratio terms Agent S2 is $1.91\times$ UI-TARS on InfiniteWeb vs $1.11\times$ on OSWorld. Caveats (our reading): only two agents; both InfiniteWeb scores are small so ratios inflate; the number of InfiniteWeb tasks behind Table 3 is not stated, and no std is given; and "harder" alone is bad for GRPO (flat groups) - it is the dense reward that makes these hard tasks trainable (Q7.3).

### Q11.6 What transfers? (slide 35, App. A.1)
The authors filter for "strong positive transfer" cases ("the baseline failed consistently across all repeated runs while the trained model succeeded consistently") and find three habits:

| Habit | Case | Baseline vs trained |
|---|---|---|
| Exploration persistence | VS Code: set language to Arabic | gives up after 5 steps ("Arabic is not in the visible range") vs types "Arabic", finishes within 15 |
| Flow completeness | Ubuntu Software: install Spotify | calls done at the search page after 4 steps vs installs, authenticates, finishes in 13 |
| Loop avoidance | Thunderbird: attach a file | attaches in 4 steps, then open/cancel ×11 vs done cleanly in 5 |

"These capabilities are domain-agnostic" (App. A.1): *habits* transfer, not app knowledge. That explains the Table 2 pattern: GIMP, Chrome, Thunderbird, OS utilities and Writer gains (GUI navigation plus finishing flows) vs Calc's +1.1 and Impress's +0.1 - spreadsheets and slide-precision need domain knowledge that web forms never exercise (our reading, consistent with the paper's framing).

---

## 12. Limits (slide 36)

The paper's three (Limitations):

| Limit | Paper wording |
|---|---|
| Single-website scope | "Cross-website tasks, such as comparing prices across multiple shopping sites ... not yet covered"; Multi-Apps still gains (3.8 → 9.7) |
| Web only | "Generating native mobile application environments ... is a direction for future work" (+3.9 via responsive layouts only) |
| Generation cost | "approximately 20 minutes per website, at a cost of \$1.93 per site"; parallel, so 6.9% of training time |

The slide's additions, correctly labelled as ours: **single user** - the generator prompts are explicit ("single-user use only", "DO NOT include authentication/login pages", Fig. 15; no OTP, roles, other users); **calm world** - no pop-ups, CAPTCHAs, slow pages or server errors are modelled (our reading); **scale shown** - 600 tasks is a demonstration, not "infinite" (our reading); and from Q9.4: the same LLM writes site, tests and evaluator, so correlated errors are bounded only by the 100-task human sample.

---

## 13. An InfiniteWeb for India (slides 37-43)

These slides are a class plan, not paper content; everything here is lesson exercise material built on the paper's mechanisms. What to borrow or change (slide 38-41): `.in` and Indic-language pages as seeds and design images; tasks with concrete values in rupees ("₹1,25,000", dates DD/MM), PNRs and IFSC codes; TCTDD extended with Indian rules (GST, quota arithmetic); make the wrapped "environment" parameters (locale, currency) into task variables instead of hidden state; keep weighted checkpoints as-is; and replace single-user no-login with OTP steps, a fake SMS panel, KYC and a second user - because the prompt-level ban on login pages (Fig. 15) is the cleanest lever the paper left untested. Fictional brands only ("RailYatra", not IRCTC), synthetic people whose IDs fail checksums, and never a live portal (slide 42).

**Try it: the RailYatra checkpoint design (slide 40).** Task: "sleeper seats, Pune → Nagpur, 12/12, lower berth for the 64-year-old, pay by UPI". Models: Train, Station, Availability, Passenger, Booking. Interfaces: `searchTrains(from, to, date, cls)`, `book(train, pax)`, `payUPI(vpa)`. TCTDD data: 2 trains on the route, 1 with sleeper seats left. Checkpoints and weights (slide 40): search 0.20, train+seats 0.20, senior+berth 0.30, UPI+PNR 0.30. Take four rollouts: (i) search only, (ii) search + train chosen, (iii) + senior passenger, (iv) everything *except* search: rewards $0.20,\ 0.40,\ 0.70,\ 0.80$; mean $0.525$, population std $0.2385$, advantages $-1.363, -0.524, +0.734, +1.153$. Two lessons: the smallest $|$advantage$|$ is not the weakest rollout (it is rollout (ii), closest to the mean); and (iv) wins despite skipping the search - checkpoints that are not prerequisites let shortcuts score (our reading; whether that is wrong depends on whether the task demands the search). Both numbers are the iw-evaluator widget's rail preset.

### A class project in four steps (slide 43)
1. Pilot: 20 sites, 2 families, 1 language. 2. Check 50 tasks by hand, as in App. E. 3. Scale to 200-600 sites. 4. GRPO on a 7B GUI model; test on held-out Indian sites plus Online-Mind2Web. Budget at the paper's rate: $600\times\$1.93\approx\$1{,}160$.

---

## Reading list (slides 45-46)

- Paper: arXiv 2601.04126 (v3; ACL 2026 Main). Read: Sec. 1 and Fig. 3 (big picture), Sec. 3.2-3.5 (pipeline), Sec. 4.2-4.6 and App. A-C (results and ablations), App. B (hyper-parameters), Limitations.
- Code: `github.com/microsoft/FIVE-UI-Evol` (InfiniteWeb subfolder). Project page: `infiniteweb-ai.github.io`. Dataset: HF `WhiteFlamesCN/InfiniteWeb-Dataset` (626 websites).
- The benchmarks it stands on: WebGen-Bench (arXiv 2505.03733), OSWorld (2404.07972) and Online-Mind2Web (2504.01382), MobileWorld (2512.19432), and UI-TARS (2501.12326) for the agent. GRPO background: DeepSeekMath (2402.03300), guide chapters 30-31.

## Revision bullets

- Bottleneck: hand-built benchmarks are small and costly (OSWorld: 1,800 person-hours / 369 tasks = 4.88 h/task); trajectory synthesis stays inside the same apps. Fixes: consistency → one spec; correctness → TCTDD; diversity → real seeds and designs.
- Pipeline: (1) tasks first (8-10 per site, concrete values, actions only, no external services), spec derived from tasks (data models many/few/none, ≤12 pages, wrapped interfaces); (2) backend: data first, tests and code in parallel, TCTDD loop max 8 rounds (most 1-3; 1.5% unfixed); (3) frontend from a design image; (4) evaluator per task. Stages 2/3 parallel, both read the spec.
- Reward: $R=\sum_j w_j\mathbf 1[c_j(s_H)]$, Fig. 12 weights 0.35/0.30/0.35, attempt alone = 0.35; binary assumption $\mathbf 1[R=1]$; flags set inside business functions, try-catch, before return; shortcut via localStorage fails checks.
- GRPO: $\hat A_i=(R_i-\bar R)/\sigma_R$; flat group = no gradient; discriminative task = non-flat group; 4,000 tasks × 4 rollouts: 174 (4.35%) binary vs 767 (19.2%) dense, 4.4×; dense-discriminative ⊇ binary-discriminative (our proof); homogeneous $p$ back-solves to 0.011 vs mean 7.4% → heterogeneity explains the gap.
- Noise model (ours): $\mathbb E[\tilde R]=\alpha+(1-\alpha-\beta)R$; gradient scales by $1-\alpha-\beta$; precision $\frac{p(1-\beta)}{p(1-\beta)+(1-p)\alpha}=0.60$ at $p=0.074$, $\alpha=\beta=5\%$.
- Cost: $0.36\times0.625+0.34\times5=\$1.925$/site (88% output), median 20 min, 600 sites ≈ 125 min (96× parallel), 6.9% of training time; OSWorld by hand 4.88 person-h/task; "600 tasks" (Sec. 4.4) vs "600 websites" (Limitations) unresolved; dataset = 626 sites.
- Quality gates: WebGen-Bench 85.6 vs Codex 81.2 (t=6.57), Claude-Code 74.3/75.8 (t=6.33), Bolt.diy 67.0/67.1 (t=14.81); visual win rates 85.4/84.2/69.3%, human agreement 91%; human task check 95/100.
- Ablations: without TCTDD 82.6 (text's 80.6 + "5.0 points" is a typo; $t=2.82$ matches 82.6); GPT-4.1 77.4 → structure beats backbone (GPT-4.1-pipeline 77.4 > Claude-Code-with-GPT-5 75.8).
- Training: UI-TARS-1.5-7B, GRPO, lr 1e-6, batch 16, clip 0.2-0.3, γ 0.95, 128 envs, $G=8$, ≤15 steps, T=1.0; 4,800 rollouts per pass, ≤72,000 steps.
- Results (+600): OSWorld-Verified 24.5 → 31.4 (+6.9; error share 9.14%), Online-Mind2Web 23.0 → 28.7 (+5.7), MobileWorld 6.4 → 10.3 (+3.9); OSWorld overall is micro-averaged (24.57 recomputed vs macro 31.78); Claude-Code-built sites: +0.7/+0.7/-1.3 → quality, not quantity.
- Table 3: InfiniteWeb UI-TARS 7.4 / Agent S2 14.1 vs OSWorld 24.5 / 27.3; ratios 3.31× and 1.94× ("2-3×"), agent gap 6.7 vs 2.8 pp; "Score" is average task completion rate, not binary success.
- Transfer habits: persistence, flow completeness, loop avoidance; domain-agnostic; Calc (+1.1) and Impress (+0.1) stay flat - knowledge-heavy apps need knowledge, not habits.
- Limits: one website per task, web-only worlds, per-site cost; plus (ours): single user/no login, calm world, 600-task scale, same-LLM evaluator blind spots.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / external source says | Status |
|---|---|---|---|
| Slide 3 cost | OSWorld "~1,800 person-hours" | Limitations: "approximately 1,800 person-hours for 369 tasks" (4.88 h/task) | confirmed |
| Slide 3 app count | "tens to hundreds of apps" | Sec. 2: "only tens to hundreds of applications" | confirmed |
| Slide 3 trajectory work | "new data, same old apps" | Sec. 2: synthesizers "still operate within the same benchmark environments" | confirmed |
| Slide 7 POMDP framing | state/observation/action/transition table | word "POMDP" never appears in the paper; components match Sec. 3.3-3.5 and App. B | confirmed (framing is ours/slides') |
| Slide 5 "600 tasks, 200/400/600 steps" | as stated | Sec. 4.4 "600 tasks"; Table 2 +200/+400/+600 | confirmed |
| Slide 5 tasks per site | "8–10 tasks per site · ≤ 12 pages" | App. B: "task count range 8–10", "maximum 12 pages" | confirmed |
| Slide 5 cost | "\$1.93 · ~20 min" | Sec. 4.7: $0.36\times0.625+0.34\times5=1.925\approx1.93$, median ~20 min | confirmed |
| Slide 10 seed/design pairing | design image "often from a different page"; "billions → seed × design pairs" | App. B: one page yields the screenshot (design) and the seed (LLM description of it) | same-page; slide claim *slide-only (unverified)*; pair-count arithmetic direction only |
| Slide 12 wrapping | hidden: userId, sessionId, cartId, authToken, locale, currency | Fig. 18 lists exactly those categories | confirmed |
| Slide 13 images | Unsplash / Picsum | Fig. 26: only those two services | confirmed |
| Slide 14 forklift | 9/10 → 10/10; `submitDemoRequest` returned undefined | Table 4: same; LLM fixed it in one round | confirmed |
| Slide 16 cost table | 0.36M in / 0.34M out; \$1.93; 20 min; 125 min for 600; 6.9%; "\$1,160" | Sec. 4.7 + Limitations agree; $600\times1.925=1{,}155$ (slide's 1,160 is a round-up) | confirmed; rounding noted |
| Slide 16 benchmark | "1,800 person-hours, 369 tasks" | Limitations | confirmed |
| Slide 19 Table 1 | 67.0 / 74.3 / 81.2 / 85.6 | Table 1 matches; Table 5 says 67.1 / 75.8 / 80.8 | confirmed in Table 1; Table 1 vs Table 5 mismatch unresolved (paper-internal) |
| Slide 20 judge | 85.4 / 84.2 / 69.3%; humans agree 91% | Table 8 and App. D | confirmed |
| Slide 21 | 95/100; 1.5% unfixed | App. E: same numbers | confirmed; "5% noise ... GRPO must tolerate it" is our reading (not paper text) |
| Slide 22 ablation | 82.6 + caution that text says 80.6 / -5.0 | Table 6: 82.6 ± 1.4; Welch $t=2.82$ consistent only with 82.6 (with 80.6, $t=4.70$) | corrected: 82.6, drop 3.0 points (paper-text typo) |
| Slide 22 Claude-Code 75.8 | Table 5 value | App. C.1 and t=6.33 use 75.8 ± 2.4 | confirmed |
| Slide 26 | 174 vs 767, 4.4×; "advantage = reward − group mean" | Sec. 4.6, Fig. 8: same counts; ratio $767/174=4.41$; the GRPO formula also divides by the std | counts confirmed; formula on slide is simplified |
| Slide 27 hacking | shortcut blocked; pixels only; risks untested | App. A.2: "directly manipulating localStorage fails instrumentation checks"; action space is pixels (App. B) | confirmed in spirit; the risk list is our reading |
| Slide 29 hyper-parameters | full table | App. B: all values match (lr 1e-6, AdamW, bf16, clip 1.0, batch 16, 1 PPO epoch, clip 0.2-0.3, γ 0.95, 128 envs, 8 traj, 15 steps, T 1.0) | confirmed |
| Slide 31 main table | 23.0→28.7; 24.5→31.4; 6.4→10.3; easy 46.9→56.8, hard 5.3→9.2 | Fig. 1, Tables 2, 7, 9 | confirmed; "no plateau yet" = the paper's own projection (dashed lines), not a measurement |
| Slide 32 per-app | +14.0 Chrome ... +0.1 Impress; VS Code 63.0→55.1 at 200 | Table 2 | confirmed |
| Slide 33 | 4.9 vs 12.6 pages; +0.7/+0.7/-1.3 | App. C.4 (12.6 exceeds the configured ≤12; dataset card ~16 HTML files/site) | confirmed numbers; page-count definition could not be verified |
| Slide 34 | "2–3× lower scores"; gaps 6.7 vs 2.8 | Table 3: $24.5/7.4=3.31$, $27.3/14.1=1.94$; $14.1-7.4=6.7$, $27.3-24.5=2.8$ | confirmed; one ratio is below 2×; task count of Table 3 not stated (could not verify); "Score" is partial-credit task completion |
| Slide 35 cases | Arabic / Spotify / attachment | App. A.1 Figs. 9-11 (5 vs 15 steps; 4 vs 13; loop ×11 vs 5) | confirmed |
| Slide 36 limits | three paper limits + single user / calm world / scale | Limitations section matches the three; login ban is in Fig. 15; "calm world" and scale remarks are ours | confirmed split (paper vs our reading) |
| Slide 40 RailYatra | weights 0.20/0.20/0.30/0.30 | an exercise of the deck, not a paper claim | slide exercise (not a paper claim) |
| OSWorld domain counts (Q11.2) | - | repo `test_nogdrive.json`: 45/26/47/47/23/93/24/15/17/23 = 360 (verified 11 Dec 2026); micro mean 24.57 matches 24.5 | confirmed online |
| Online-Mind2Web split (Q11.3) | - | official split 83/143/74 of 300 (arXiv 2504.01382); Table 7 weights over-predict by ~0.3 pp | split confirmed; residual unexplained (could not verify) |
| Binary reward definition (Q7.2) | - | paper does not define the 0/1 reward of Sec. 4.6; we assume $\mathbf 1[R=1]$ | could not verify (our assumption) |
| Table 1 "Overall" rule (Q9.2) | - | not the six-column mean (85.97 vs 85.6); exact pass recipe not stated | could not verify |

Every number above was recomputed (Python: advantages, discriminative counts, noise model, cost, Welch's t, micro/macro means, log fits; Node: the widget maths). The figures in the paper are images, so the two figure-only counts (767, 174) are read from Sec. 4.6's text, which states them explicitly.
