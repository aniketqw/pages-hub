# Agent World Model: 1,000 synthetic environments for agentic RL (a question-driven lesson)

Deck: `slides/rl-env-case-studies_agent-world-model.pdf` (49 slides). Main source: the **paper** (Wang et al., ICML 2026, arXiv 2602.10090 v3, PDF `papers/12_Agent_World_Model.pdf`, 43 pages). Secondary sources: the official repository `Snowflake-Labs/agent-world-model` (README), the Hugging Face dataset card `Snowflake/AgentWorldModel-1K` (both read on 11 Dec 2026), and the verified chapter `guide/53-agent-world-model.md` (math and errata). GRPO background: guide chapters 30-31 (DeepSeekMath).
Rule: the paper decides what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Explanations that no source states are marked *our reading*.
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART-E](03-art-e-email-agent.md).
The boxes with sliders and buttons are interactive (open the HTML version).

---

## 0. The flow of the deck

One question drives the deck: **where do the practice worlds for agent RL come from?** ART-E (lesson 03) had one hand-built world (an inbox). Reasoning Gym (lesson 02) had no world at all. AWM asks an LLM to *write the software* of a thousand worlds, runs that software, and trains agents inside it.

<svg viewBox="0 0 880 215" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar5" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="8" y="40" width="165" height="100" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="183" y="40" width="165" height="100" rx="10"/></g>
<g stroke="#c92a2a" fill="#fde2e1"><rect x="358" y="40" width="165" height="100" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="533" y="40" width="165" height="100" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="708" y="40" width="165" height="100" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar5)"><path d="M173,90 L181,90"/><path d="M348,90 L356,90"/><path d="M523,90 L531,90"/><path d="M698,90 L706,90"/></g>
<g text-anchor="middle" fill="#222">
<text x="90" y="62" font-weight="bold">1. The gap</text><text x="90" y="82">real apps, hand-built</text><text x="90" y="100">sets, LLM simulators:</text><text x="90" y="118">all fall short</text>
<text x="265" y="62" font-weight="bold">2. The idea</text><text x="265" y="82">environment = POMDP</text><text x="265" y="100">DB + MCP code +</text><text x="265" y="118">check code</text>
<text x="440" y="62" font-weight="bold">3. The pipeline</text><text x="440" y="82">scenario, tasks, DB,</text><text x="440" y="100">interface, verification</text><text x="440" y="118">run and repair</text>
<text x="615" y="62" font-weight="bold">4. Reward + RL</text><text x="615" y="82">code + judge</text><text x="615" y="100">format penalty</text><text x="615" y="118">history window</text>
<text x="790" y="62" font-weight="bold">5. Evidence</text><text x="790" y="82">3 unseen benchmarks</text><text x="790" y="100">ablations, limits,</text><text x="790" y="118">Indian extension</text>
</g>
<text x="440" y="175" text-anchor="middle" fill="#666">Idea chain: need many worlds, so build them like software, check them with code and a judge, train, test out of distribution.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3-4 (the gap), 6-8 (POMDP, partial view, MCP), 10-15 and 17 (the five steps), 19 (self-correction), 22-24 and 26-27 (verification, judge, reliability, bugs), 29-32 (reward, format penalty, history, setup), 34-38 (benchmarks, results, strata, scaling, difficulty), 39 (limits) | full sections with questions |
| EXAMPLE | 14 (tasks), 16 (Spotify database), 18 (`list_tools`), 23 (check code), 25 (three cases), 42-44 (Indian scenarios) | "try it" blocks and tables inside the sections |
| COMPARE | 5 (numbers), 20 (versus other environment sets), 41 (eight ideas recap) | one table each |
| REFERENCE | 1, 2 (outcomes), 9, 21, 28, 33, 40 (dividers), 45-46 (India plan), 47 (discussion), 48-49 (reading list) | answered at the end |

### Background box: words you need first

- **Agent**: a model in a loop. It picks an action, a program runs it, the result goes back to the model, and this repeats.
- **Tool call / MCP**: a tool is an action the agent may call. **MCP** (Model Context Protocol) is a standard way for an agent to list and call tools on a server.
- **Environment**: the thing the agent acts in. It has a state, accepts actions, and returns observations.
- **POMDP**: a decision problem with a hidden **state** $s$, **actions** $a$, **observations** $o$, a **transition** rule $T(s,a)\to(s',o)$ and a **reward** $R$. "Partially observable" means the agent sees $o$, not $s$.
- **SQLite / schema / DDL / CRUD**: SQLite is a small database stored in one file. A schema lists the tables and columns; DDL is the code that creates them. CRUD means create, read, update, delete.
- **ORM**: code that turns Python objects into SQL commands (here SQLAlchemy). **FastAPI**: a Python web-server library.
- **Rollout**: one full attempt at one task. **Reward**: a number for the rollout.
- **GRPO**: for each task the model writes a group of $G$ rollouts. The advantage of rollout $k$ is $A^{(k)}=(R^{(k)}-\bar R)/\sigma_R$. Better-than-average rollouts are pushed up (guide chapters 30-31).
- **LLM judge**: a language model used as the grader.
- **Out-of-distribution (OOD)**: test data that differs from the training data.
- **Pass@k**: the share of tasks solved at least once in $k$ tries.

---

## 1. Why are there too few practice worlds? (slides 3-4)

### Q1.1 What is wrong with training agents on real apps?
Paper, Sec. 1: real environments are "prohibitively expensive and hard to scale", because many apps have no public API and RL needs "thousands" of stable interactions. A real app cannot be reset to a known state either. (Slide 3 adds "not resettable": this is our reading of the same point; the paper says "stable and efficient".)

### Q1.2 Why not use the hand-built benchmarks?
They are good tests but tiny. Sec. 1: tau2-bench and TheMCPCompany have "three and five" environments. A policy trained on three worlds learns those three worlds. Section 12 (Q12.5) shows the effect: training on only 10 AWM worlds scored below the untrained model.

### Q1.3 Why not let an LLM pretend to be the app? (the "simulator")
Sec. 1 and 2: simulated state transitions suffer from hallucination, and "each environment step may require an LLM call". Two failures follow.

1. **Inconsistency.** The simulator has no stored state. It can say "added" at step 3 and "12 tracks" at step 5, and nothing checks that these agree. (Our example; the paper states the principle.)
2. **Cost and latency.** One model call per step. Q11.8 counts about 835,000 calls for one training run.

AWM also keeps this as a **baseline** (called "Simulator", Sec. 5.1): same tasks and tools, but GPT-5 plays the app.

### Q1.4 What is the paper's answer, and why call it a "world model"? (slide 4)
Sec. 1: "mirrors how software is built in practice". An LLM writes requirements (tasks), a database, an interface and tests; every piece is run and repaired. The result is code that runs without any LLM.
The paper (Sec. 1) calls AWM "analogous to learned world models in model-based RL", but realized as code, not "neural dynamics". In model-based RL a neural network *learns* $\hat T(s,a)$. Here nothing is learned. The transition is code, written once by an LLM, then frozen. So "model" means "a simulator of a world", not "a learned predictor" (our reading; the guide chapter makes the same point).

**Takeaway:** the missing piece is many *executable, consistent, resettable* worlds. AWM gets them by generating code, not by generating responses.

---

## 2. What is one environment made of? (slides 5-8)

### Q2.1 How does the POMDP map onto the generated parts? (slide 6)
Paper, Sec. 3: each environment is $E_i=(\mathcal S,\mathcal A,\mathcal O,\mathcal T,\{R_\tau\})$. The paper's mapping (Sec. 3): the database defines $\mathcal S$, the interface layer defines $\mathcal A,\mathcal O,\mathcal T$, and verification provides $R_\tau$.

| POMDP part | Built from | Why it fits |
|---|---|---|
| State $\mathcal S$ and start state $s_0$ | SQLite schema + sample rows | keys and constraints forbid impossible states |
| Action $\mathcal A$ | one MCP tool call | the only way to touch the database |
| Observation $\mathcal O$ | the tool's JSON reply | what the agent can see |
| Transition $\mathcal T$ | Python handler code running SQL | deterministic: same state and action, same result |
| Reward $R_\tau$ | check code + LLM judge, per task | grounded in the final database |

Notation trap: the paper uses $\mathcal T$ both for the transition function and for the task set $\mathcal T_{E_i}$.

### Q2.2 Why is it called *partially* observable? (slide 7)
The agent never sees $s_t$. It sees the task text and tool replies. Other users' rows, unreturned columns and the tool list itself (until it calls `list_tools`) are hidden. So the policy must use the history $h_t=(o_1,a_1,\dots,o_t)$, not a state. This is why history handling (Q11.6) matters. The slide's bank-clerk analogy is ours to keep, not the paper's.

### Q2.3 Why MCP, and why only two tools? (slide 8)
App. A.4: the agent has exactly two **meta-tools**: `list_tools` (returns names, schemas, descriptions) and `call_tool(tool_name, arguments)` (arguments as a JSON string). Reasons given: the agent can "dynamically discover and invoke different toolsets across environments without hardcoding any tool information". The same interface also lets the authors wrap benchmark tools behind `call_tool` for evaluation (App. A.5, format converters).
Our reading of the design: with 1,000 worlds and about 35 tools each, a fixed action set is impossible. Two meta-tools make the *action format* identical everywhere, so what transfers is the skill "discover, then call".

### Q2.4 Why SQLite and not a simple dictionary or key-value store?
Sec. 3.3.1: "We use SQLite ... for structured relational state, unlike the simplified NoSQL or key-value stores used in concurrent works". The schema "constrains all transitions through explicit keys and constraints". Practical side (App. A.5): each environment instance is its own MCP server with its own database copy, and **reset means restoring the database file**. That makes 1,024 isolated copies per training step cheap.

### Q2.5 What are the scale numbers? (slide 5)
All from Tables 1-3 and the abstract; recomputed here.

| Item | Value | Check |
|---|---|---|
| Environments | 1,000 (from 100 seed names) | Sec. 3.1 |
| Tasks | 10,000 | $1000\times10$ |
| Tools | 35,062, mean 35.1 | $35{,}062/1000=35.06$ |
| Database tables / sample rows | 18.5 / 129.3 (means) | Table 2 |
| Code per environment | 1,984.7 lines (mean) | Table 2 |
| Agent steps / unique tools per task | 8.5 / 7.1 | Table 2 |

Careful: the last row was measured with **Claude-4.5-Sonnet** under a 20-step budget (it completed 62.6%, and 13.7% hit the step limit). The slide leaves out who the agent was. For the trained Qwen3 agents the numbers are not reported.

---

## 3. The five-step pipeline (slides 9-10)

### Q3.1 What are the steps, and why this order?
<svg viewBox="0 0 900 250" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar5b" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<g fill="#e7ecff" stroke="#3b5bdb"><rect x="8" y="30" width="165" height="110" rx="8"/></g>
<g fill="#e6f7ea" stroke="#2b8a3e"><rect x="187" y="30" width="165" height="110" rx="8"/></g>
<g fill="#fff9db" stroke="#e8890c"><rect x="366" y="30" width="165" height="110" rx="8"/></g>
<g fill="#fde2e1" stroke="#c92a2a"><rect x="545" y="30" width="165" height="110" rx="8"/></g>
<g fill="#f3e8ff" stroke="#7048e8"><rect x="724" y="30" width="165" height="110" rx="8"/></g>
<g stroke="#444" stroke-width="1.6" marker-end="url(#ar5b)"><line x1="173" y1="85" x2="185" y2="85"/><line x1="352" y1="85" x2="364" y2="85"/><line x1="531" y1="85" x2="543" y2="85"/><line x1="710" y1="85" x2="722" y2="85"/></g>
<g text-anchor="middle">
<text x="90" y="52" font-weight="bold">1 Scenario</text><text x="90" y="72">100 names to 1,000</text><text x="90" y="90">CRUD filter</text><text x="90" y="108">dedup cosine 0.85</text><text x="90" y="126">150-300 word brief</text>
<text x="269" y="52" font-weight="bold">2 Tasks</text><text x="269" y="72">k = 10 per scenario</text><text x="269" y="90">API-solvable</text><text x="269" y="108">logged in, user_id 1</text><text x="269" y="126">= requirements</text>
<text x="448" y="52" font-weight="bold">3 Database</text><text x="448" y="72">schema (state S)</text><text x="448" y="90">+ sample rows (s0)</text><text x="448" y="108">only tables tasks need</text><text x="448" y="126">18.5 tables, 129 rows</text>
<text x="627" y="52" font-weight="bold">4 Interface</text><text x="627" y="72">4a API spec (JSON)</text><text x="627" y="90">4b one Python file</text><text x="627" y="108">tools = MCP tools</text><text x="627" y="126">35.1 tools, 1,985 lines</text>
<text x="806" y="52" font-weight="bold">5 Verification</text><text x="806" y="72">verify_task(db0, dbT)</text><text x="806" y="90">+ success/failure text</text><text x="806" y="108">feeds the LLM judge</text><text x="806" y="126">= reward R</text>
</g>
<rect x="150" y="165" width="600" height="68" rx="10" fill="#f1f3f5" stroke="#868e96"/>
<g text-anchor="middle"><text x="450" y="188" font-weight="bold">Every step: run it, read the traceback, ask for a 200-500 token summary, regenerate</text>
<text x="450" y="208">at most 5 retries; accept under 10% errors (schema, data) or 0% (server start)</text>
<text x="450" y="224" fill="#666">tasks decide tables, tables decide tools, tasks + tables decide checks</text></g>
</svg>

Paper, Sec. 1 and 3: this follows software practice: requirements first, then data model, then interface, then tests. Each stage is conditioned on the earlier ones.
**Why tasks first** (the key design choice): the schema is asked to contain "only tables required by the tasks" (Sec. 3.3.1), the sample data "ensur[es] every task ... is executable from the start", and the tools are "the minimal set of operations required to make every task executable". Feasibility is built in. Evidence: Table 6, only 14.0% of AWM tasks are blocked by environment problems against 57.1% for EnvScaler (GPT-5.1 audit; 11.5% against 46.8% under the Claude judge). The paper itself notes why this matters: blocked tasks "truncate exploration and inject systematically incorrect negative signals" (Sec. 6.1). Caveat: the two sets differ in other ways too (EnvScaler builds from existing task sets), so this is evidence for the pipeline as a whole, not for task-first alone (our reading).

---

## 4. Step 1: from 100 names to 1,000 scenarios (slides 11-13)

### Q4.1 Why start from 100 website names and expand?
Cheap diversity. App. A.1: "Self-Instruct style expansion" from 100 popular domain names (the Similarweb top list). The LLM sees a few examples and writes new candidates with 150-300 word descriptions that stress entities, operations and workflows (Figs. 10-11). Human input: "only a seed set of scenario names" (Table 3).

### Q4.2 What do the three filters do, and why?

- **CRUD classifier** (an LLM score): rejects content-centric or read-only scenarios such as news. Reason: the goal is stateful apps that need database interaction "instead of information retrieval" (Sec. 3.1).
- **Embedding dedup at cosine 0.85**: a new scenario too close to one already kept is dropped, "ensuring newly generated scenarios are sufficiently distinct".
- **Category caps**: stop the pool collapsing into "dominant types such as e-commerce".

### Q4.3 What is the "can the data be faked?" test? (slide 12)
It is the guiding principle in the scenario prompt (Fig. 10): "Can the data be SYNTHESIZED?". Fakeable: numbers, entities, status values, short text, timestamps, static geography. Not fakeable: articles, media, AI replies, search ranking. The prompt gives High (e-commerce, banking, HR, healthcare booking, logistics), Medium (YouTube, Spotify, Reddit: "playlists yes, audio no") and Low (news, Wikipedia, search engines, ChatGPT, translation).
Consequence (our reading): AWM can only train *transactional* skills. Skills that depend on rich content (reading long pages, judging an article) are outside the world by construction.

### Q4.4 Is the pool really diverse? (slide 13)
Evidence in the paper (Sec. 6.1, Fig. 3, Fig. 6, Table 14):

- Mean pairwise embedding distance stays roughly flat as the pool grows from 10 to 1,000, which means new environments keep adding something new. (The guide reads the figure as about 0.34-0.35; I could not re-read the plotted values from the PDF text.)
- Topic categories keep growing: 2,123 at 500 environments, 3,619 at 1,000 (Fig. 3b labels).
- Category tags: 6,715 tags over 1,000 scenarios, about 6.7 per scenario ($6715/1000=6.715$). The top eight tags (Analytics 8.6%, Workflow 8.6%, E-commerce 8.2%, Booking 7.4%, Billing 6.9%, User management 6.5%, CRM 5.6%, Finance 3.4%) sum to 55.2%, "Other" is 16.8%.
- Code level: 0.0% duplicate functions, endpoint-name Jaccard 0.004, class-name Jaccard 0.009, token Jaccard mean 0.183 and max 0.324 (Table 14).

Diversity is also independent of the generator model: 0.34 (GPT-5), 0.31 (Claude-4.5), 0.35 (Qwen3.5) in Table 7. So it "comes from the pipeline design rather than the used model".
**Limit:** diversity of descriptions and code is not diversity of *skills*. All tasks are single-user, logged-in, API-style CRUD.

---

## 5. Step 2: ten tasks as requirements (slide 14)

### Q5.1 Why generate tasks before anything else, and why only 10?
Sec. 3.2: tasks "serve as functional requirements" and "dictate the necessary database entities and API endpoints". App. A.2: "This modest count keeps the database schema and toolset implementation tractable for LLMs." Ten per scenario is a budget choice, not a finding.

### Q5.2 What rules do tasks follow, and why?
Sec. 3.2 and Fig. 12:

| Rule | Reason |
|---|---|
| **API-solvable**: no clicking or page navigation | the world has an API, not a screen |
| **Post-login**, user id 1 | "such authentication is typically handled by human"; keeps focus on deep functions |
| **Self-contained**: all names, dates, numbers inside the sentence | no clarification dialogue is possible; the verifier needs exact targets |

Example tasks from Table 17 (checked in the paper): *Music*: create the playlist "Morning Focus 2025" and add the 10 most popular tracks by "Daft Punk". *Shop*: find my order for "Instant Pot Duo 7-in-1" from the last 6 months and start a refund return to the original payment method. *Travel*: pet-friendly Lisbon apartment, 5 Jan to 5 Feb 2026, at most 80 euros a night, top three by rating.
Price of the login rule: the Limitations section admits "access-control behavior is also not directly trained". Price of the self-contained rule: the trained agent never practises asking the user a question (see Q12.3, tau2-bench).

---

## 6. Step 3: the database is the state (slides 15-16)

### Q6.1 How is the schema generated, and what makes it "minimal"?
The prompt (Fig. 13) gives the scenario and the ten tasks and asks for DDL with keys, foreign keys, indexes and timestamps, "Only create tables and fields that are necessary", and no password or token fields. Example from App. A.3: "a 'cancel order' task implies an Orders table with a status column".

### Q6.2 Why generate sample data separately, and what must it satisfy?
An empty schema cannot run a task such as "update the stock". App. A.3: the LLM "analyzes task preconditions" and writes INSERT statements, for example "at least one product with a non-zero stock level". Slide 15 also lists search tasks (matches and non-matches) and delete tasks (rows safe to delete); these details are in the prompt (Figs. 14-15, not reproduced here), so treat them as slide-level paraphrase. INSERTs run in dependency order so foreign keys hold.

### Q6.3 Spotify example (slide 16)
Paper, Figs. 23-25: 25 database models, about 2,400 lines of code, 45 tools. (This is *not* the Table 2 "top 90%" column; the two coincide, see guide E1.) It is one of the larger environments: the mean is 18.5 tables and 35.1 tools.

---

## 7. Step 4: interface, spec first and then code (slides 17-18)

### Q7.1 Why two stages (spec, then code)?
App. A.3: in pilot runs, direct generation for 30+ tools "often produces inconsistent interfaces", and environments "may require over 3,000 lines of code" (Sec. 3.3.1). The JSON spec fixes names, typed parameters, response shape, required tables and fields (Table 16) *before* any code is written. The spec then doubles as the agent's documentation: `list_tools` returns it.

### Q7.2 What does the code look like?
One Python file: SQLAlchemy models mirror the schema, Pydantic models describe requests and replies, FastAPI handlers do the database work; each endpoint is exposed as an MCP tool. Check before acceptance: the server starts, answers health checks and `list_tools`. Tools filter by user id 1.
Note in the code prompt (our reading from the guide, Figs. 18-20): the generated code avoids heavy validation, which keeps it short, and is also a likely source of the main bug type (Q9.3).

---

## 8. Run, read the error, retry (slide 19)

### Q8.1 What exactly is the self-correction loop, and why does it matter?
Sec. 3.3.1 and App. A.3: run each generated part in an isolated sandbox; on an error capture the full traceback; a **separate LLM call writes a 200-500 token summary** of the root cause; this summary is appended to the original prompt and the part is regenerated. Up to **five** retries. Acceptance: under 10% failing statements for schema and data, 0% for server start-up. If the limit is still exceeded, "we select the best attempt based on error rate and proceed."
Why: the pipeline makes many large code files. Without a run-check, one broken file ruins an environment.

### Q8.2 What do the success rates and costs say? (Table 1)

| Stage | First-attempt success | # Trial | Cost per 100 samples (USD) | Share of total |
|---|---:|---:|---:|---:|
| Scenario | - | - | 0.43 | 0.8% |
| Task | - | - | 0.56 | 1.0% |
| Database | 88.3% | 1.12 | 3.59 | 6.3% |
| Sample data | 88.2% | 1.12 | 13.75 | 24.1% |
| Toolset schema | - | - | 23.74 | 41.6% |
| Env code | 86.8% | 1.13 | 12.81 | 22.4% |
| Verification | - | - | 2.21 | 3.9% |
| **Total** | | | **57.09** | 100% |

The items sum to $57.09$. The most expensive step is writing the tool *spec* (41.6%), not the 2,000 lines of code that follow it (22.4%): thinking is dearer than translating. The paper's table header says "Success rates and trial counts reflect the self-correction", while the text says "over 85% first-attempt success". These are slightly different claims.
If "per 100 samples" meant per 100 environments, all 1,000 would cost about \$571 (our reading: the unit differs by stage, for example verification is per task, so treat this as an order of magnitude).

### Q8.3 Is "1.13 retries on average" right? (slide 19)
The text says "1.13 iterations on average to repair generation failures"; App. A.3 says "average of 1.13 correction iterations for failed cases". Table 1 gives 1.12, 1.12 and 1.13 trials. Our reading: those are mean *attempts over all samples*. Check: if each attempt succeeds with probability $p$, mean attempts is $1/p$: $1/0.883=1.133$, $1/0.882=1.134$, $1/0.868=1.152$. The table's values are close. If 1.13 were the mean *over failures only*, the overall mean would be near 1.02, not 1.12. So "1.13 retries for failed parts" on the slide is a loose reading (status: could not fully verify).

> *Interactive widget `awm-retry` is in the HTML version.*

### Q8.4 If every stage works first time 88% of the time, do 12% of environments fail?
No, more. Independent stages would give $0.883\times0.882\times0.868=0.676$ clean on the first try, so about a third need at least one repair. Retries fix most of them: with 6 attempts the chance a stage never succeeds is $0.132^6\approx5\times10^{-6}$. But failures are correlated (a contradictory task set fails every time), so this is too optimistic. The authors accept up to 10% erroring statements and say that "a stricter threshold or ... Claude Code" could improve quality "at the cost of more correction iterations". Result: 74% of environments still contain at least one bug (Section 9).

---

## 9. Comparison and the two kinds of "is it correct?" (slides 20-22, 27)

### Q9.1 How does AWM compare with other environment sets? (slide 20, Table 3)

| Set | Synthetic | Reliance | SQL | Envs | Tools/env | Code lines |
|---|---|---|---|---:|---:|---:|
| tau-bench | no | human | no | 2 | 12.5 | - |
| tau2-bench | no | human | no | 3 | 22.7 | - |
| MCP-Universe | no | real APIs | - | 11 | 12.1 | - |
| AutoForge | yes | tool docs | no | 10 | - | - |
| EnvScaler | yes | task sets | no | 191 | 18.6 | 662.1 |
| **AWM** | yes | names only | yes | 1,000 | 35.1 | 1,984.7 |

Ratios to EnvScaler: $1000/191=5.2\times$ environments, $35.1/18.6=1.9\times$ tools, $1984.7/662.1=3.0\times$ code. The paper states "5x more environments" and "the largest open-source environment set to date" (to its knowledge). AutoForge could not be compared empirically because its code is not released.

### Q9.2 What is the difference between check A and check B? (slide 22)

- **A. Is the app correct?** Done during generation: run schema, data, server, `list_tools`. Audited afterwards by LLM judges on 100 sampled environments (Table 6).
- **B. Did the agent succeed?** Done after every rollout: check code plus judge. It produces the reward.
A is quality control of the *world*; B is the grader of the *agent*. A broken world makes B unfair, so the Environment Error label (below) exists.

### Q9.3 How buggy are the generated apps, and why does it not matter more? (slide 27, Table 6, Sec. 6.1)

| Metric (100 environments) | AWM | EnvScaler | Judge |
|---|---:|---:|---|
| Environments with bugs | 74% | 88% | GPT-5.1 |
| Environments with bugs | 83% | 83% | Claude-4.5 |
| Bugs per environment | 4.13 | 1.82 | GPT-5.1 |
| Bugs per environment | 2.70 | 2.21 | Claude-4.5 |
| Blocked tasks | 14.0% | 57.1% | GPT-5.1 |
| Blocked tasks | 11.5% | 46.8% | Claude-4.5 |

AWM has *more* bugs per environment (about 3x the code) but far fewer that block a task: $57.1/14.0=4.1\times$ and $46.8/11.5=4.1\times$. For RL the number that matters is blocked tasks. The slide shows only the two lines where AWM looks better (74% versus 88%, 14% versus 57.1%), not bugs per environment. Manual inspection (Sec. 6.1): 44% of bugs are unhandled edge inputs, 14% clash with database constraints. During RL about 4% of rollouts hit an environment error. At 1,024 rollouts per step that is about 41 per step ($0.04\times1024=40.96$; our arithmetic).

**Takeaway:** the world is allowed to be imperfect. The reward is designed to survive that.

---

## 10. Verification and the reward (slides 23-26)

### Q10.1 What does the check code do? (slide 23)
For every task the LLM writes a Python function `verify_task(initial_db_path, final_db_path)` (prompt in Fig. 21). It runs read-only SQL on both database files and returns a dictionary: changed records, expected outcomes, diagnostic signals. The prompt also asks for a written **success criterion and failure criterion**. The key point: it returns *evidence*, not a verdict.
Spotify example (Figs. 26-27): task "Search for 'Blinding Lights' by The Weeknd and save it to my existing playlist 'Driving Vibes'". The code finds the playlist and track, lists playlist tracks before and after, and returns keys such as `playlist_tracks_before`, `playlist_tracks_after`, `newly_added_tracks`, `blinding_lights_added_to_playlist`. (The slide's `{"added", "tracks_after"}` is a shortened version.)
Observation on the figure (our reading): the code looks up the user by the literal username `"current_user"` rather than id 1. The paper shows this as an example; I could not check whether the released code does the same.

### Q10.2 Why not use the check code alone as the reward? (Sec. 3.3.1)
The paper's argument: code-only verification "assumes that task success is perfectly specifiable and reliably observable from state alone". Synthetic apps have "incomplete state updates, unexpected execution failures, or ... timeouts". It adds that WebArena, tau2-bench and SWE-Bench "were later revised to correct earlier misjudgments", so hand-written graders fail too.

### Q10.3 What does the judge see and return? (slide 24, Fig. 22)
Judge: GPT-5 during training (GPT-5.1 and others in the reliability study). Input: `task_json` (task, step budget, actual steps, trajectory) and `verification_json` (code, reasoning, success and failure criteria, execution results). It is told: "The verification results may be empty, erroneous, or inaccurate. Do not fully rely on them." Output: reasoning, confidence scores, a label and evidence.
Labels, in the prompt's priority order: (1) Completed (trajectory shows success *and* the database confirms it); (2) Environment Error (blocked by a 5xx or server problem); (3) Agent Error (bad arguments, hallucination); (4) Partially Completed (everything else unfinished or database mismatch). Eq. 1 maps them to 1.0, 0.1, 0 and 0.

### Q10.4 Show me why both are needed. (slide 25, Figs. 28-30)

| Case | What happened | Code only | Judge only | Code + judge |
|---|---|---|---|---|
| 1 Auction | correct bid history returned | right | right | right |
| 2 Smart home | create call gave 500, but the routine already existed | wrong (no change, so "fail") | right | right |
| 3 Events | event lookup gave 422, agent made duplicate event 6 and edited it | right (real event unchanged) | wrong ("success") | right |

Code sees the state but not the intent. The judge sees the intent but not the state. Their errors are mostly different, so each repairs the other. (Our reading: "mostly different" is shown by three hand-picked cases, not by a measured error table.) Note a typo in Fig. 29: the judge's "reasoning" line repeats the bid-history sentence from Case 1.

> *Interactive widget `awm-verify` is in the HTML version.*

### Q10.5 Is there an experiment showing this? (Table 9)
Yes: train with three different rewards and test out of distribution.

| 8B reward | BFCLv3 | tau2 Pass@1 | MCP |
|---|---:|---:|---:|
| LLM judge only | 55.46 | 26.44 | 10.62 |
| Code only | 60.00 | 29.59 | 5.59 |
| Code + judge | **65.94** | **33.45** | **11.17** |

Gains over the best alternative on BFCL: 4B +8.84, 8B +5.94, 14B +4.74. Other findings you can check in Table 9: code-only has the lowest MCP score at every size (6.15, 5.59, 8.38), and at 4B the augmented and LLM-only MCP scores tie (6.70). The slide's "same ranking at 4B and 14B" is true for BFCL and tau2, with that MCP tie. What it proves: grounded evidence plus trajectory context gives a better training signal than either alone. What it does not prove: that the judge is *correct*, only that it trains better here. No human-labelled check of reward accuracy is reported (slide 39 says the same).

### Q10.6 How reliable is the judge? (slide 26, Tables 10 and 13)
Setup: 100 trajectories from the 8B agent, judged 5 times each by three models. Binary label (Completed or not), which is the real reward:

| Metric | GPT-5.1 | Claude-4.5 | Qwen3.5-122B |
|---|---:|---:|---:|
| Self-consistency | 90.8% | 82.0% | 76.3% |
| Pairwise agreement | 95.5% | 91.8% | 88.1% |
| Fleiss' kappa | 0.891 | 0.826 | 0.728 |
| Reward flip rate | 9.2% | 18.0% | 23.7% |

Meaning: self-consistency is the share of trajectories where all five labels agree; the flip rate is the share with at least one label off the majority. In the binary case flip $=1-$ self-consistency exactly ($1-0.908=0.092$). Pairwise agreement must lie between $\text{SC}+0.4(1-\text{SC})$ and $\text{SC}+0.6(1-\text{SC})$, which is $[0.945,0.963]$ for GPT-5.1; the observed 0.955 fits. Under 4-class labels, GPT-5.1 agreement is 91.2% and Qwen3.5 82.7%.
Why 9% noise is tolerable (our illustration, not in the paper): if a binary reward flips with probability $\varepsilon$, the expected reward becomes $\varepsilon+(1-2\varepsilon)p$. The slope with respect to true success shrinks by $1-2\varepsilon$, about 0.82 for a 9.2% flip rate. The signal is weakened, not reversed.
Limit: only 100 trajectories, from one agent, and all judges are LLMs, so agreement among them shows consistency, not truth.

---

## 11. Training with GRPO (slides 29-32)

<svg viewBox="0 0 900 330" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar5c" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<g fill="#e7ecff" stroke="#3b5bdb"><rect x="15" y="30" width="200" height="115" rx="10"/></g>
<g fill="#fde2e1" stroke="#c92a2a"><rect x="335" y="30" width="215" height="115" rx="10"/></g>
<g fill="#fff9db" stroke="#e8890c"><rect x="675" y="30" width="205" height="115" rx="10"/></g>
<g fill="#f1f3f5" stroke="#868e96"><rect x="15" y="195" width="260" height="95" rx="10"/></g>
<g fill="#f3e8ff" stroke="#7048e8"><rect x="335" y="195" width="215" height="95" rx="10"/></g>
<g fill="#e6fcf5" stroke="#0ca678"><rect x="675" y="195" width="205" height="95" rx="10"/></g>
<g stroke="#444" stroke-width="1.5" marker-end="url(#ar5c)" fill="none">
<line x1="215" y1="70" x2="333" y2="70"/><line x1="333" y1="110" x2="217" y2="110"/><line x1="550" y1="70" x2="673" y2="70"/><line x1="673" y1="110" x2="552" y2="110"/>
<line x1="115" y1="145" x2="115" y2="193"/><line x1="780" y1="145" x2="500" y2="193"/><line x1="550" y1="240" x2="673" y2="240"/>
<path d="M780,290 L780,315 L115,315 L115,292"/></g>
<g text-anchor="middle"><text x="115" y="52" font-weight="bold">Agent (Qwen3 4B/8B/14B)</text><text x="115" y="72">sees task + replies</text><text x="115" y="90">last w = 3 turns</text><text x="115" y="108">at most 20 turns</text><text x="115" y="126">temperature 1.0</text>
<text x="442" y="52" font-weight="bold">MCP server (code)</text><text x="442" y="72">list_tools, call_tool</text><text x="442" y="92">handler = transition T</text><text x="442" y="112">own copy per instance</text><text x="442" y="130">1,024 per step</text>
<text x="777" y="52" font-weight="bold">SQLite file</text><text x="777" y="72">hidden state s_t</text><text x="777" y="92">keys, constraints</text><text x="777" y="112">reset = restore file</text>
<text x="145" y="217" font-weight="bold">Step validator</text><text x="145" y="237">format breach: r = -1, stop</text><text x="145" y="255">server 5xx / timeout: r = 0, stop</text><text x="145" y="273">else r = 0 until the end</text>
<text x="442" y="217" font-weight="bold">verify_task(s0, sT)</text><text x="442" y="237">read-only SQL diff</text><text x="442" y="255">evidence + criteria</text>
<text x="777" y="217" font-weight="bold">LLM judge (GPT-5)</text><text x="777" y="237">Completed 1.0</text><text x="777" y="255">Partial 0.1</text><text x="777" y="273">Agent / Env error 0</text></g>
<text x="450" y="14" text-anchor="middle" font-weight="bold">One AWM training episode (Sec. 3, 4, App. A.4-A.5)</text>
<text x="445" y="308" text-anchor="middle" fill="#0a7">R broadcast to every step; GRPO advantage over G = 16 rollouts of the same task</text>
</svg>

### Q11.1 What is the reward, and why two levels (step and task)? (slide 29, Sec. 4.1, Eq. 1)
Paper: "a hybrid reward design that combines step-level format correctness with task-level outcome verification". Task level (Eq. 1): $R_\tau=1.0$ for Completed, $0.1$ for Partially Completed, $0$ otherwise. Step level: $r_t=-1$ if a format rule is broken at step $t$ (and the rollout ends there); $r_t=R_\tau$ broadcast to every action step if the rollout ends normally; $0$ otherwise.
Why a step-level part: "Purely outcome-based rewards ... may be insufficient and inefficient to regularize tool-use behavior" (Sec. 4.1). A malformed call is a local, unambiguous error, so it can be punished at once.

### Q11.2 What counts as a format violation, and why is a server error different? (App. A.4)
Rules 1-5 give $r_t=-1$: (1) non-empty `<think>` block; (2) no invented tool names; (3) arguments are valid JSON matching the schema; (4) `list_tools` exactly once and first; (5) if there are several turns, at least one successful tool call after `list_tools`. Rule 6, a server error (timeout, 5xx), is an **environment error**: reward 0, and the rollout also stops. The agent is not punished for the app's bug. A $-1$ would teach "avoid this tool", turning an app bug into a habit (our reading).
Side effect, admitted by the authors: rule 5 and a system prompt that never offers a refusal mean the agent is always rewarded for calling tools, "likely" the reason for the BFCL hallucination dip (Sec. 5.2). 8B: 76.42 to 70.80 ($-5.62$); 4B: 73.93 to 73.70; 14B rose 77.94 to 78.37.

### Q11.3 Did the format penalty actually help? (slide 30, App. B.1, Fig. 5)
Text: with the reward the format error ratio converges to a low level and rollouts are "about 27%" faster; without it the ratio "remains above 20% even after 50 optimization steps" and task completion "saturates below 40%". The slide's "~0.1-0.2" and "~0.5" are read from the Fig. 5 curves; the guide's reading gives final error ratios 0.07-0.18 and completion 0.43-0.56 with the reward, and 0.21-0.33 completion without. The curves are the authors' single training runs (no repeats stated).

### Q11.4 How does a group turn rewards into advantages? Try it.
GRPO (Eq. 3): for each task, $G=16$ rollouts; $A^{(k)}=(R^{(k)}-\bar R)/\sigma_R$ with $\sigma_R$ the group standard deviation (population form $\sqrt{\tfrac1G\sum(R-\bar R)^2}$, our computation). All rewards equal means $\sigma_R=0$, so no learning from that group.
Worked group: 4 Completed, 4 Partial, 6 zero, 2 format breaks. $\bar R=0.15$, $\sigma_R=0.596$. Advantages: Completed $+1.427$, Partial $-0.084$, Zero $-0.252$, Format $-1.930$.

> *Interactive widget `awm-grpo` is in the HTML version.*

Two lessons you can reproduce with the sliders:

1. **The size 0.1 matters only in mixed groups.** Standardisation is unchanged by $R\mapsto cR+d$ with $c\gt0$. A group of 2 Partial and 14 zero gives exactly the advantages $+2.646$ and $-0.378$ of a group of 2 Completed and 14 zero. In such a group partial progress is reinforced as strongly as full success. This is the answer to discussion question 3 (slide 47): 0.1 is a tie-breaker, not a goal. The paper reports no ablation of 0.1 (could not verify any).
2. **A format violation changes everyone else's advantage.** Remove the $-1$ rollouts from a group and $\sigma_R$ shrinks, so success stands out more (guide M3: Completed $+1.443$ with one violation, $+1.727$ without).

### Q11.5 How many groups carry no signal?
If a task is solved with probability $p$ per rollout and nothing else varies, all 16 rollouts fail together with probability $(1-p)^{16}$: 0.44 at $p=0.05$, 0.185 at $p=0.1$, 0.003 at $p=0.3$. For even a 50% chance of one success you need $p\ge1-0.5^{1/16}=0.042$. The paper reports that 27.1%, 23.7% and 28.2% of tasks were "never solved even once" by the 4B, 8B and 14B agents (Sec. 6.1); for 8B that is about $0.237\times64=15$ of the 64 tasks in a step. They can still teach format and partial-versus-zero contrasts. Compare ART-E's version of the same issue in lesson 03.

> *Interactive widget `zero-signal` is in the HTML version.*

### Q11.6 What is the "history problem" and the fix? (slide 31, Sec. 4.2, Eqs. 2-3)
Deployed agents often keep only the last few turns. Common RL code (verl, OpenRLHF) trains every action of a rollout in one forward pass (Eq. 2), where each action sees the *full* history. So training optimises $\pi_\theta(a_t\mid h_t)$ but deployment samples from $\pi_\theta(a_t\mid h_t^{\text{trunc}})$: "a distribution shift".
The fix (Eq. 3, App. A.5 "sample splitting"): a rollout with $T$ turns becomes $T$ samples. Sample $t$ = system prompt + task + the first `list_tools` exchange + the $w=3$ turns before $t$; loss only on turn $t$'s tokens; every sample carries the same advantage $A^{(k)}$. Cost: "the number of forward passes per rollout" rises by a factor $T$.

> *Interactive widget `awm-split` is in the HTML version.*

Toy size check (our sizes: header 1,500, turn 400, $T=8$, $w=3$): one pass $=4{,}700$ tokens; split $=22{,}400$ tokens, $4.77\times$; longest sample $3{,}100$ tokens.

### Q11.7 Which experiment shows the mismatch is real? (Table 11, 4B)

| Setting | BFCLv3 | tau2 P@1 | tau2 P@4 | MCP |
|---|---:|---:|---:|---:|
| Aligned, window (AWM) | 64.50 | 22.57 | 43.89 | 6.70 |
| Aligned, full history | 55.35 | 15.92 | 36.33 | 6.15 |
| Misaligned: trained window, tested full | 61.85 | 9.35 | 15.11 | 5.03 |
| Misaligned: trained full, tested window | 56.80 | 16.10 | 33.09 | 6.15 |

Reading: the windowed model collapses on tau2 when tested with full history (22.57 to 9.35, $-13.2$ points), while the full-history model "is relatively insensitive" and slightly improves when truncated (15.92 to 16.10). Conclusion (Sec. 6.3): history management belongs in policy optimization, not only in an inference-time heuristic. Why the asymmetry (our reading): the full-history policy has seen every prefix length, including short ones, so truncated inputs are partly familiar; the windowed policy never saw long contexts. Caveat: one model size (4B), single runs. Note too that "aligned, full" is the weakest aligned row, so the window helps even apart from alignment (the paper says truncation suppresses "interference from irrelevant turns").

### Q11.8 What is the training setup, and is it affordable? (slide 32, Table 12, App. A.5)

| Setting | Value |
|---|---|
| Agents | Qwen3 thinking models 4B, 8B, 14B |
| Training data | 526 environments, 3,315 tasks (a subset) |
| Batch / rollouts / mini-batch | 64 tasks, $G=16$, mini-batch 16 |
| Instances per step | $64\times16=1{,}024$ |
| Steps / learning rate | at most 96 (14B: 32) / $7\times10^{-7}$ |
| KL / entropy / clip-high | 0.001 / 0 / 0.28 (from DAPO) |
| Rollout | temperature 1.0, max response 2,048 tokens, context 32,000, 20 turns, window 3 |
| Importance sampling | sequence-level |
| Software | AgentFly + verl; each instance is its own MCP server with its own database copy |

Budget: $1024\times96=98{,}304$ rollouts; task draws $64\times96=6{,}144$, about $1.85$ passes over the 3,315 tasks. The judge costs about \$1.80 per step ("at most 1,024 samples"), about \$173 per run ($1.8\times96$) and \$0.0018 per rollout, run asynchronously. Two engineering tricks (App. A.5): **pre-fetching** (a background thread prepares the next batch's environments during the gradient update) and **async judging**. The simulator baseline would need about $1024\times8.5=8{,}704$ GPT-5 calls per step, 835,584 per run: $8.5\times$ the judge calls and on the critical path (our estimate, using the Sonnet step count).

> *Interactive widget `awm-scale` is in the HTML version.*

Why 526 and 3,315? "Due to limited computation budget" (Sec. 5.1). The selection rule is not stated anywhere I could find (guide E2). 3,315 tasks over 526 environments is 6.3 per environment, fewer than 10, so tasks were dropped inside the chosen environments too.

---

## 12. Results (slides 33-38)

### Q12.1 Why these three benchmarks and these baselines? (slide 34, Sec. 5.1)
All are out of distribution: AWM never saw their tools or tasks. **BFCLv3** (function calling: non-live, live, multi-turn, hallucination), **tau2-bench verified** (airline, retail, telecom, with a simulated user), **MCP-Universe** (real MCP servers: maps, finance, browser, search; 3D design and authenticated GitHub/Notion tasks removed). The paper says openly that AWM does *not* train conversation (tau2), refusals (BFCL hallucination) or browsing (MCP-Universe). Baselines: **Base** (untrained Qwen3), **Simulator** (GPT-5 plays the app, same tasks and tools; isolates "executable versus simulated"), **EnvScaler** (191 programmatic environments, SFT and RL).

### Q12.2 What are the main numbers? (slide 35, Table 4)

| | BFCLv3 4B | 8B | 14B | tau2 P@1 4B | 8B | 14B | MCP 4B | 8B | 14B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base | 54.92 | 53.83 | 61.25 | 15.83 | 26.44 | 36.69 | 6.15 | 6.70 | 8.38 |
| Simulator | 55.52 | 52.53 | 67.68 | 13.67 | 31.30 | 31.39 | 6.15 | 6.15 | 10.62 |
| EnvScaler | 54.06 | 36.83 | - | 28.96 | 39.39 | - | 4.47 | 5.59 | - |
| **AWM** | 64.50 | 65.94 | 70.18 | 22.57 | 33.45 | 39.03 | 6.70 | 11.17 | 12.29 |

AWM minus Base: BFCL $+9.58$, $+12.11$, $+8.93$; tau2 $+6.74$, $+7.01$, $+2.34$; MCP $+0.55$, $+4.47$, $+3.91$. EnvScaler minus Base: BFCL $-0.86$ and $-17.0$ (average $-8.93$), MCP $-1.68$ and $-1.11$ (average $-1.39$): these match the paper's text. AWM is the only method above Base on all three benchmarks.

### Q12.3 Read the table carefully: where is the evidence weaker than the slide suggests?

- **EnvScaler wins tau2** at 4B and 8B (28.96 vs 22.57, 39.39 vs 33.45). The authors say "plausibly" because EnvScaler builds from existing task sets that "may overlap with tau2-bench". They did not test the overlap (guide Q6 proposes an experiment).
- **The Simulator is not far behind at 14B on BFCL**: 67.68 against 70.18, a gap of $2.5$; on MCP 10.62 vs 12.29 ($1.67$). The gaps at 4B (BFCL $8.98$) and 8B ($13.41$) are larger, and tau2 8B is only $+2.15$. So the claim "executable beats simulated" is clear at 8B but small at 14B (the 14B AWM run lasted only 32 steps, Sec. 6.1).
- **MCP-Universe numbers are small.** 4B gains $+0.55$ on a score of 6.15. Task counts per column are not stated in the paper, so I cannot give a confidence interval. For tau2, with 278 tasks, one standard error at about 33% is $\sqrt{0.3345\times0.6655/278}=2.8$ points (our estimate, ignoring pairing and averaging over 4 runs). Gains of $+7$ at 8B exceed this; $+2.34$ at 14B does not clearly. No variance or seed repeats are reported (we did not find any).
- **Overall is not a plain mean.** BFCL Overall is not the mean of the four columns (8B AWM: mean 67.16 vs 65.94), because BFCL averages finer sub-categories (guide E7). tau2 Overall is the task-count-weighted mean: $(50\times38.50+114\times41.23+114\times23.47)/278=33.46$ (domain counts from the tau2 repo via guide E8).

### Q12.4 Where does the gain come from? (slide 36, Table 5)

| 8B | Base | AWM | Gain | Relative |
|---|---:|---:|---:|---:|
| BFCL Simple | 53.6 | 80.3 | +26.7 | +49.8% |
| BFCL Medium | 60.0 | 75.3 | +15.3 | +25.5% |
| BFCL Hard | 43.9 | 45.0 | +1.1 | +2.5% |
| tau2 Simple | 32.7 | 41.9 | +9.3 (table) | +28.1% |
| tau2 Medium | 22.7 | 28.8 | +6.2 | +26.9% |
| tau2 Hard | 20.5 | 25.0 | +4.5 | +22.0% |

(Recomputed: tau2 Simple $41.9-32.7=9.2$; the paper prints 9.3, a rounding effect.) The paper says "the absolute gain shrinks on harder tasks while the relative gain remains substantial". True for tau2; **not true for BFCL Hard** (+2.5%). Also, the BFCL Multi-Turn column is flat (43.88 to 45.00, 8B) while Non-Live rises $59.58\to80.44$ ($+20.86$) and Live $58.03\to72.39$. Honest summary: AWM mostly teaches tool *selection and argument hygiene* on short tasks. The authors agree: hard-task performance "relies on its intrinsic capabilities".

### Q12.5 Why does training on only 10 environments hurt? (slide 37, Fig. 4)
Figure labels (4B; read from the figure by the guide, E6): 10 environments BFCL 48.0, tau2 14.2, MCP 3.9; 100 environments 57.0, 16.6, 6.1; 526 environments 64.5, 22.6, 6.7; Base 54.9, 15.8, 6.15. Text, Sec. 6.4: "Training on 10 environments leads to severe performance degradation, likely due to overfitting". At a matched 191 environments AWM beats EnvScaler on BFCL (57.6 vs 54.1) and MCP (6.1 vs 4.5) but not tau2 (16.4 vs 29.0).
Our reading: with only 10 worlds and low KL pressure (0.001), the policy learns the quirks of those tool names and replies, which overwrite useful general habits. More worlds act like more data diversity. Note the matched-count tau2 gap ($12.6$ points in EnvScaler's favour) is bigger than the headline gap.

### Q12.6 Are the synthetic tasks really hard? (slide 38, Table 8)

| Required tool calls | Share of tasks | Avg steps | GPT-5.1 | Sonnet-4.5 | Neither passes |
|---|---:|---:|---:|---:|---:|
| 1-3 | 35.1% | 3.3 | 61.7% | 68.4% | 15.2% |
| 4-6 | 31.5% | 5.8 | 27.0% | 71.8% | 26.2% |
| 7-10 | 15.7% | 9.1 | 11.9% | 63.3% | 36.3% |
| 11+ | 17.7% | 17.9 | 3.0% | 31.0% | 69.0% |

Overall Pass@1: 36.1% (GPT-5.1), 62.6% (Sonnet-4.5). Never solved even once during RL: 27.1%, 23.7%, 28.2% (4B, 8B, 14B). The paper reads this as "genuinely challenging". Caveats: GPT-5.1's rate "may be partly due to its occasional refusal to follow the system prompt"; the bucket rows weighted by the shares give $62.05$ for Sonnet (close to 62.6) but **$32.56$ for GPT-5.1, not 36.1**: the paper's own numbers do not reconcile (guide E4; still present in v3). And "hard" is confounded with "broken": about 14% of tasks are blocked by bugs.

---

## 13. Critique and limits (slides 39 and 47)

### Q13.1 What do the authors admit? (Limitations section)

1. **Fixed pipeline**: no self-evolving environments.
2. **Self-correction is trial and error** on runtime errors only; no semantic checking, no human inspection.
3. **Training scale**: 526 of 1,000 environments; only the Qwen3 family.
4. **Robustness and safety**: no adversarial rows, malicious tool outputs or prompt injection; always logged in, so access control is not trained; some scenarios touch finance and healthcare, "asymmetric costs".

### Q13.2 What do we add? (our reading; the paper does not say these)

- GPT-5 is both the generator of the worlds and the judge of the rollouts. Shared blind spots are possible, and the reliability study uses LLM judges only, with no human labels.
- The verification code itself is LLM-written and has no reported success rate (Table 1 lists no success rate for the verification stage).
- Tasks are one-shot, fully specified, single-user. Real agent work includes asking, refusing and recovering from ambiguity.
- The step-count and difficulty numbers come from stronger models (Claude, GPT-5.1), not from the agents being trained.
- Gains are shown on three benchmarks with single reported runs; some gains are small (Q12.3).

### Q13.3 Discussion questions of slide 47, answered

1. **How could an agent fool the code-plus-judge reward?** (a) Write a persuasive final message when the evidence is empty, since the judge is told evidence "may be empty, erroneous, or inaccurate". (b) Complete the target change while damaging other rows, since the check code looks only at task-relevant tables. (c) Exploit label priority: "Completed" outranks "Environment Error". Mitigations: whole-database diffs, a side-effect penalty, a judge prompt that ignores the agent's own claims. (All our reading; the paper reports no reward-hacking study.)
2. **Why did 10 apps score below base?** Overfitting to the quirks of 10 worlds (Q12.5).
3. **Is 0.1 a good choice?** See Q11.4: it is irrelevant in groups with no Completed rollout and a mild tie-breaker otherwise; never ablated.
4. **Would you train a UPI agent in an LLM-simulated bank?** The paper's evidence (hallucinated state, one call per step, and the Simulator baseline trailing at 4B and 8B) argues no. A code-and-database bank gives the same state for the same action and a checkable final ledger. (Slide 47 only asks; this is our answer.)
5. **What does "always logged in" hide in Indian banking?** It hides OTP, KYC, consent and failed-login flows, all of which are central to such systems. The paper confirms access control is untrained.

---

## 14. An AWM for India (slides 40-46)

### Q14.1 Is this part of the paper? 
No. Slides 40-46 are the deck's own proposal ("Bharat AWM"): Indian seed scenarios (rail booking, UPI dispute desk, GST filing desk, CSC scheme desk, hospital claims, court registry), a language layer (Hindi, Hinglish, Tamil), and fixes for AWM's gaps. The paper never mentions India. I did not verify any of the Indian rules, dates or names on those slides (for example "GST 2.0", "TDS from 1 Apr 2026", "BabelArena"): all are *slide-only (unverified)*. Do not rely on them without a source.

### Q14.2 Which AWM ideas carry over, and what must change? (slide 41)
The eight ideas map directly onto the pipeline: names as seeds, tasks first, SQL as state, spec then code, run and repair, database diff plus judge, early stop on bad steps, train as deployed. What changes: seeds (Indian apps), rules (tax and railway rules live in code and change with dates), and language.
Sensible additions that follow from the paper's own limits: tasks that need a clarification dialogue (a simulated user), refusal tasks that *reward* declining (because AWM's reward punishes not calling tools), and a human audit of the judge in each language. Real-app names should be treated as clones only; sample identifiers such as Aadhaar, GSTIN or PAN must be fake (slide 45 says so; we agree).
A language caveat the slide names: argument values like "Pune" versus its Devanagari spelling break exact matching in check code. That is a real consequence of exact-match SQL verification (our reading).

---

## Revision bullets

- Gap: real apps cannot be reset, hand-built sets are tiny (tau2: 3, TheMCPCompany: 5), simulators hallucinate and cost one call per step.
- AWM = environments as POMDPs: database $\to\mathcal S$; MCP code $\to\mathcal A,\mathcal O,\mathcal T$; check code + judge $\to R_\tau$. No learning of dynamics.
- Pipeline: 100 names $\to$ 1,000 scenarios $\to$ 10 tasks each $\to$ schema + data $\to$ API spec then code $\to$ per-task `verify_task`. Tasks first so every task is feasible (14.0% blocked vs 57.1%).
- Scale: 10,000 tasks, 35,062 tools, per environment 18.5 tables, 129 rows, 1,985 lines; USD 57.09 per 100 samples, the tool spec stage is 41.6%.
- Self-correction: traceback, 200-500 token summary, regenerate, at most 5 retries; accept under 10% errors (0% for server start). First-try 88.3, 88.2, 86.8%; chained about 0.676.
- 74% of environments have a bug, but only 14% of tasks are blocked; about 4% of rollouts hit an environment error.
- Reward: Completed 1, Partial 0.1, other 0; format breach $-1$ and stop; server error 0 and stop. Judge priority: Completed, Environment Error, Agent Error, Partial.
- Code + judge beats either alone (8B BFCL 65.94 vs 60.00 and 55.46); GPT-5.1 judge kappa 0.891, flip rate 9.2%.
- GRPO: $G=16$, 64 tasks, 1,024 instances per step, $7\times10^{-7}$, at most 96 steps; 98,304 rollouts; about \$1.80 per step for the judge.
- Advantage is unchanged by $cR+d$, so 0.1 matters only in mixed groups.
- History window $w=3$: training must match deployment; windowed model tested on full history falls from 22.57 to 9.35 on tau2.
- Results: BFCL 8B 53.83 to 65.94; tau2 8B 26.44 to 33.45 (EnvScaler 39.39); MCP 8B 6.70 to 11.17; only AWM beats Base on all three.
- Gains are large on simple tasks (BFCL Simple +26.7) and small on hard ones (+1.1); 10 environments hurts, 526 helps.
- Weaker points: simulator close at 14B BFCL (gap 2.5), single runs, LLM-only judge study, GPT-5.1 Table 8 does not add up.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / source says | Status |
|---|---|---|---|
| 1,000 environments, 10,000 tasks, 35,062 tools | slide 5 | abstract, Sec. 3, Sec. 2 | confirmed |
| 18.5 tables, 129 rows, 1,985 lines | slide 5 | Table 2 means (18.5, 129.3, 1,984.7) | confirmed |
| 8.5 agent steps, 7.1 unique tools | slide 5 | Table 2, measured with Claude-4.5-Sonnet (slide omits the agent) | confirmed, context added |
| Spotify: 25 tables, 45 tools, about 2,400 lines | slides 6, 16 | Figs. 23-25 | confirmed |
| Hand-built: tau2 3, TheMCPCompany 5 | slide 3 | Sec. 1 | confirmed |
| Stage success 88.3 / 88.2 / 86.8%, cost 57.09 | slide 19 | Table 1 | confirmed |
| "Failed parts need 1.13 retries" | slide 19 | text and App. A.3 say 1.13; Table 1 says 1.12, 1.12, 1.13 | could not verify wording; our reading: attempts over all samples |
| At most 5 retries; 10% and 0% limits | slide 19 | Sec. 3.3.1, App. A.3 | confirmed |
| Priority Completed, Env Error, Agent Error, Partial | slide 24 | Fig. 22 prompt | confirmed |
| Check code returns `added`, `tracks_after` | slide 23 | Figs. 26-27 return `blinding_lights_added_to_playlist`, `playlist_tracks_before/after`, ... | corrected (slide shortened) |
| Judge reliability: 95.5%, 0.891, 9.2%, Qwen 88.1% | slide 26 | Table 10 | confirmed |
| "Same ranking at 4B and 14B" | slide 26 | Table 9: true for BFCL and tau2; MCP ties at 4B | confirmed with a tie |
| 74% / 14% / about 4%; EnvScaler 88% / 57.1% | slide 27 | Table 6 (GPT-5.1); under Claude: 83% vs 83%, 11.5% vs 46.8% | confirmed; slide omits more bugs per environment (4.13 vs 1.82) |
| Format penalty: errors 0.1-0.2, completion 0.5, 27% shorter | slide 30 | text: 27%, above 20%, below 40%; curve end values read from Fig. 5 by the guide | partly confirmed (27%, 20%, 40%); the others figure-read |
| Window table 64.5 / 22.6, 55.4 / 15.9, 61.9 / 9.4 | slide 31 | Table 11 | confirmed |
| Training setup | slide 32 | Table 12 | confirmed |
| Main results | slide 35 | Table 4 | confirmed |
| Strata | slide 36 | Table 5; paper claim of a "substantial" relative gain fails on BFCL Hard (+2.5%) | confirmed; paper's claim qualified |
| Scaling table | slide 37 | Fig. 4 labels (read by guide E6) | confirmed via guide; not re-read here |
| Difficulty table | slide 38 | Table 8; weighted GPT-5.1 average 32.56 vs stated 36.1 | confirmed; paper inconsistent (E4) |
| Judge GPT-5 | slide 39 | paper: GPT-5 for training; 5 judging runs used GPT-5.1, Claude, Qwen3.5 | confirmed |
| Indian scenarios, rules, "BabelArena" | slides 40-46 | not in the paper | *slide-only (unverified)* |
| Fig. 29 judge "reasoning" text | - | repeats the Case 1 sentence | noted figure typo |
| Training subset selection rule (526 / 3,315) | slide 32 | not stated in paper, README or dataset card | could not verify |
| HF dataset | - | 1,000 scenarios; 10K verifiers in each of two files (code-augmented and pure code); CC-BY-4.0; README: no training code, RL via OpenEnv link | confirmed (11 Dec 2026) |

Every number above was recomputed in Python (ratios, sums, advantages, retry formulas, token counts, weighted averages, relative gains).
