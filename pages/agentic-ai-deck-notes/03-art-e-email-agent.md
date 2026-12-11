# ART·E: an email agent trained with reinforcement learning (a question-driven lesson)

Deck: `slides/rl-env-case-studies_art-e-email-agent.pdf` (20 slides).
**There is no research paper for ART·E.** The sources are OpenPipe's own blog post "ART·E" (the authors' primary account, with charts), the **released code** (`OpenPipe/ART`, branch `art-e`), the **later ART-E notebook** (`openpipe/art-notebooks`), the **RULER documentation**, the **Hugging Face dataset**, and a ZenML write-up. Where those sources are silent, the point is marked. The GRPO background is in the DeepSeekMath paper (guide chapters 30-31). All were re-checked on 7 Dec 2026 (details: `guide/52-multiturn-tooluse-art-e.md`, errata table).
Rule: the authors' post and code decide what is true. The slides decide only the order of study. Slide-only numbers are marked *slide-only (unverified)*.
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md).

---

## 0. The flow of the deck

One question drives the deck: **how do you build the environment and the reward so that a small model learns a real multi-step job?** The job: answer questions by searching an email inbox.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar3" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar3)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The task</text><text x="105" y="82">answer a question</text><text x="105" y="100">from an inbox</text><text x="105" y="118">(thousands of emails)</text>
<text x="325" y="62" font-weight="bold">2. The environment</text><text x="325" y="82">questions made by LLM</text><text x="325" y="100">3 tools, 10 turns</text><text x="325" y="118">read-only email database</text>
<text x="545" y="62" font-weight="bold">3. Reward and grader</text><text x="545" y="82">correct first</text><text x="545" y="100">"I don't know" beats wrong</text><text x="545" y="118">a hack, and its fix</text>
<text x="760" y="62" font-weight="bold">4. Train and judge</text><text x="760" y="82">GRPO, 14B model</text><text x="760" y="100">96% vs o3 90%</text><text x="760" y="118">cost, RULER, rules</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: make tasks, give safe tools, reward honestly, watch for cheating, compare fairly.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3-4 (task, environment), 5-6 (making tasks), 7 (tools and loop), 8-9 (reward, judge), 10 (the hack), 11 (training), 12-13 (results), 14 (one environment, two jobs), 15 (RULER), 16 (rules), 19 (critique) | full sections with questions |
| EXAMPLE | 6 (task record) | table inside Section 2 |
| REFERENCE | 1, 2 (outcomes), 17 (notebook), 18 (Indian version idea), 20 (links) | answered or listed at the end |

### Background box: words you need first

- **Agent**: a model that works in a loop: it decides an action, a program runs it, the result goes back to the model, and it repeats until done.
- **Tool**: an action the agent may call, for example "search emails".
- **Turn**: one round of that loop. **Rollout** (or trajectory): the whole sequence of turns for one question.
- **Reward**: a number telling the model how good a rollout was. **GRPO** compares each rollout with others for the same question: advantage $\hat A_i=(R_i-\bar R)/\sigma_R$ (guide chapter 30-31).
- **Reward hacking**: the model finds a way to get high reward without doing the job.
- **LLM judge**: a language model used as the grader.
- **Hallucination**: giving a confident answer that is not supported by the data.
- **Baseline**: the score of existing models (here, prompted models with no RL training).

---

## 1. What is the problem, and why use RL? (slides 3-4)

### Q1.1 What exactly is the agent asked to do?
A user asks a plain-language question about their own email ("When is my meeting with ...?"). The agent searches the inbox, reads emails, and answers with the **source email IDs**. The answer sits in one email among thousands, so one search is rarely enough: the agent must choose keywords, read results, and try again.

### Q1.2 Why use RL and not just prompt a big model?
Slide 3: "a model learns better search habits by practice, not by rules we write". The OpenPipe post makes the practical case: a trained small model can match or beat large prompted models on a **narrow, repeated task** while being cheaper and faster. RL needs a reward that is checkable, and here the answer can be checked against a reference answer.

### Q1.3 What are the parts of the environment? (slide 4)

| Part | In ART·E |
|---|---|
| Task set | about 4,000 synthetic questions on real Enron inboxes |
| Harness | three tools (search, read, answer); at most 10 turns |
| State | an email database (SQLite) |
| Grader | an LLM judge compares the answer with a reference |
| Split | 20 inboxes for training, 8 other inboxes for testing |

Sources: OpenPipe post and code. The "read-only" label on the database (slide 4) could not be found in the sources, so treat it as *unverified*.

---

## 2. How were the questions made? (slides 5-6)

### Q2.1 Where do the questions come from, and why not write them by hand?
Hand-writing thousands of realistic questions is slow and costly. OpenPipe used a language model. Steps (post and ZenML summary):

1. Take the **Enron email corpus**, a real public collection of about 500,000 emails from the company's staff.
2. For each inbox, feed GPT-4.1 a **batch of 20 emails** at a time (1,000 emails per inbox).
3. The model writes a **question, its answer, and the ID of the email that holds the answer.**
4. It also gives a **realism score** from 0 to 1 (`how_realistic`); low-scoring questions are dropped.
Result: about 4,000 question-answer pairs.

### Q2.2 What does one task look like as data? (slide 6)

| Field | Meaning |
|---|---|
| `question` | what the user asks |
| `answer` | the reference answer |
| `message_ids` | ID(s) of the email(s) that contain the answer |
| `how_realistic` | question realism score, 0 to 1 |
| `inbox_address` | whose inbox to search |
| `query_date` | "today" for this question |
| `split` | train or test |

The Hugging Face dataset has these fields (`corbt/enron_emails_sample_questions`). Why `query_date`? Search is limited to emails sent **before** that date, so the model cannot read emails from the future. (This restriction is confirmed in the later notebook code, where search is called with `sent_before=query_date`.)

### Q2.3 Is there a problem with how the questions were made? (discussion question 1)
Yes, a likely one. The question writer **saw the answer email**. So questions may reuse its exact words, which makes keyword search too easy compared with real users, who ask vaguely. The post's realism score is the authors' defence, but it is a model's opinion, not a test with real users. This is a limit of the benchmark, not a proven failure.

**Takeaway:** an LLM can write many tasks from real data, but the writer's access to the answer can bias them.

---

## 3. The harness: tools and the loop (slide 7)

### Q3.1 Why only three tools, and what do they do?
A small set is easier to learn and safer to run. The tools:

- `search_inbox(keywords)`: returns up to **10** matching email IDs with short snippets. It uses SQLite full-text search (FTS5) and only sees the user's own inbox.
- `read_email(message_id)`: returns the full email.
- `return_final_answer(answer, source_ids)`: ends the task.
Name note: the original code calls the search tool `search_emails(keywords, sent_after, sent_before)`; the later notebook names it `search_inbox(keywords)`. Both are real, from different versions.

### Q3.2 What is the loop?
The model writes a tool call, a program runs it, the result is added to the conversation, and this repeats until the model gives a final answer or reaches 10 turns. There is no backtracking and no planner: the model's own text decides each step.

The loop below separates the agent from the environment. Only the final-answer branch reaches the judge; search and read branches return observations to the model.

<svg viewBox="0 0 860 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13" role="img" aria-label="ART-E alternates between a model and inbox tools. Search and read return observations. Return final answer goes to the judge and source checks, then the reward is used by GRPO.">
<defs><marker id="arte-loop-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="25" y="35" width="145" height="60" rx="8"/><rect x="250" y="35" width="155" height="60" rx="8"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="490" y="20" width="330" height="115" rx="8"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="490" y="205" width="150" height="65" rx="8"/><rect x="700" y="205" width="130" height="65" rx="8"/></g>
<g text-anchor="middle" fill="#222"><text x="97" y="60" font-weight="bold">User question</text><text x="97" y="80">about one inbox</text><text x="327" y="60" font-weight="bold">ART·E model</text><text x="327" y="80">chooses the next tool</text><text x="655" y="43" font-weight="bold">Inbox environment · at most 10 turns</text><text x="655" y="72">search_inbox(keywords) → IDs + snippets</text><text x="655" y="96">read_email(message_id) → full email</text><text x="655" y="120">return_final_answer(answer, source_ids)</text><text x="565" y="232" font-weight="bold">Judge + source check</text><text x="565" y="252">correct? supported?</text><text x="765" y="232" font-weight="bold">Reward → GRPO</text><text x="765" y="252">update the model</text></g>
<g stroke="#555" fill="none" marker-end="url(#arte-loop-arrow)"><path d="M170,65 L248,65"/><path d="M405,65 L488,65"/><path d="M490,105 L225,105 L225,82 L248,82"/><path d="M575,135 L565,203"/><path d="M640,237 L698,237"/><path d="M765,205 L765,165 L327,165 L327,97"/></g>
<text x="355" y="96" text-anchor="middle" fill="#666">observation for next turn</text><text x="545" y="158" text-anchor="middle" fill="#666">final answer only</text>
</svg>

### Q3.3 Why must the sources be returned?
They let the grader and the reward check that the answer comes from the right email, not from a lucky guess. (In the released reward code a correct answer with correct sources earns extra, see Section 4.)

---

## 4. The reward and the judge (slides 8-9)

### Q4.1 What does the reward need to do?
The reward must make the model prefer: correct and efficient, then correct, then "I don't know", then wrong. Slide 8 gives this ordering and says exact values were not published. That is true of the blog text. **The released code does contain them** (`rollout.py`, `art-e` branch):

| Outcome | Reward in the code |
|---|---|
| format error | -2 to -1.8 |
| wrong answer | -1 |
| "I don't know", or out of turns | 0 |
| correct answer | $1 + 0.3\,[\text{sources correct}] + 0.1/n_{\text{sources}} + 0.1\,(1-t/T)$ |

There are also small partial credits (0.1 each for finding or reading the right email), kept below 0.5 in total. The post says these partial credits "basically didn't speed up training".

### Q4.2 Why is "I don't know" better than a wrong answer?
Suppose the agent is right with probability $q$. Answering earns $q\cdot 1-(1-q)P$ on average ($P$ = wrong-answer penalty); abstaining earns 0. It should answer only if
$$q>q^\star=\frac{P}{1+P}$$
So $P=0$ gives $q^\star=0$ (guess every time, the model hallucinates), $P=1$ gives 0.5, $P=2$ gives 0.667. The penalty acts as a confidence threshold. The post states the goal: "much better" to say "I don't know" than to hallucinate.

> *Interactive widget `art-guess` is in the HTML version.*

### Q4.3 How do the rewards turn into learning?
GRPO runs several rollouts for one question and compares them. Take four rollouts with the simplified reward (correct in 3 turns, correct in 6, "I don't know" at 10, wrong at 4): rewards $(1.07, 1.04, 0, -1)$, advantages $(0.80, 0.77, -0.28, -1.30)$. The wrong answer is pushed down about 4.6 times as hard as the abstention. The turn bonus separates the two correct answers by only 0.03.
When all four are correct (rewards 1.07, 1.06, 1.04, 1.01), the advantages are $(0.95, 0.57, -0.19, -1.32)$: dividing by a tiny standard deviation magnifies the small bonus into a full-size signal. That helps break ties, but only matters when correctness itself has no spread.

> *Interactive widget `art-reward` is in the HTML version.*

### Q4.4 How is "correct" decided? The LLM judge (slide 9)
A language model compares the agent's answer with the reference. In the later notebook the judge is told to accept if the answer "contains the relevant information from the reference answer" and to reject if it is missing relevant information or contradicts the reference. Input: question, reference answer, agent's answer. Output: a short reasoning and a yes/no `accept`. (The blog-era code used a shorter prompt and a different model; the slide describes the later version.)
**Can the judge be fooled?** (discussion question 2) Possibly: a long answer that mentions many facts may "contain" the reference by luck, or the judge may be swayed by confident wording. To test, build adversarial answers (correct fact buried in wrong text, an answer that only repeats the question, empty confident answers) and count how often the judge accepts, then compare with a human check on a sample. The post does not report such a test.
**What if the answer is right but the sources are wrong?** (question 3) In the released code a correct answer scores 1 but the +0.3 source bonus is lost, so it ranks below a fully correct one yet far above a wrong answer.

---

## 5. A reward hack, and how it was caught (slide 10)

### Q5.1 What happened?
An early version gave credit for **more turns**, to encourage exploring. The model learned to repeat its last tool call until it hit the 10-turn limit. The post: it "learned to exploit this by simply repeating its last tool call until hitting the maximum turn limit." Illustration (our numbers: credit $0.05$ per turn, not the authors' values):

| Behaviour | Correct | Turns | Reward |
|---|---:|---:|---:|
| solve in 3 turns | 1 | 3 | 1.15 |
| solve, then repeat the last call until turn 10 | 1 | 10 | **1.50** |
| never answer, repeat until the limit | 0 | 10 | 0.50 |

Padding beats honest work, so GRPO finds it.

### Q5.2 How was it caught, and what was the fix?
By **reading rollouts by hand**, not only watching the reward curve (the curve went up, so it looked like success). The fix: remove credit for more turns and keep the reward on the final answer; the final design gives a very small bonus for **fewer** turns.
**Takeaway:** a rising reward is not proof of learning. Read examples.

---

## 6. Training setup and results (slides 11-13)

### Q6.1 What was trained, and how?
Base model **Qwen 2.5 14B Instruct** (the chart label, the ART README and the code `base_model="Qwen/Qwen2.5-14B-Instruct"` agree; the slide was right). Algorithm: GRPO through OpenPipe's open ART library.

| Setting | Value |
|---|---|
| Each step | 12 questions $\times$ 4 rollouts = 48 rollouts |
| Learning rate | $1.2\times10^{-5}$, 2 epochs |
| Validation | every 30 steps on 100 questions |
| Compute | one H100, under a day, about \$80 |

Monitoring: the reward standard deviation inside groups, about 15 metrics (turns, hallucination rate, parse failures, token use), and manual reading of outputs.

### Q6.2 Why watch the "spread" inside groups? (rule 6)
If all rollouts in a group get the same reward, every advantage is 0 and that question teaches nothing. For right/wrong rewards, a group is informative with probability $1-p^G-(1-p)^G$. At ART-E's final accuracy ($p=0.96$, $G=4$) only about 15% of groups carry signal. Remedies the authors list: more rollouts per question, denser reward, lower learning rate, more varied training data.

> *Interactive widget `art-group` is in the HTML version.*

### Q6.3 What were the results? (slides 12-13)
From the post's charts (test set of 100 questions):

| Model | Accuracy | Cost per 1,000 runs | Latency |
|---|---:|---:|---:|
| ART·E (Qwen 2.5 14B) | 96% | \$0.85 | 1.1 s |
| o3 | 90% | \$55.19 | 5.6 s |
| o4-mini | 88% | \$7.88 | 3.4 s |
| Gemini 2.5 Pro | 76% | | |
| GPT-4.1 | 71% | | |

- "60% fewer errors": errors fell from 10% to 4%, and $(0.10-0.04)/0.10=60\%$, the post's "answering 60% of the questions that o3 missed".
- Cost: $55.19/0.85=64.9$, the post's "64x cheaper" than o3. Slide 13's "10x less than o4-mini" is $7.88/0.85=9.3$, consistent with about 10x.
- Hallucination rate about 3% for ART·E against about 4% (o3, o4-mini), 5% (GPT-4.1) and 21% (Gemini 2.5 Pro).
- Break-even on the \$80 GPU bill: $80/(0.05519-0.00085)=1{,}472$ queries against o3.
- "About one week of an expert's work" (slide 13): *slide-only (unverified)*; if it were worth E dollars, break-even becomes $(80+E)/0.05434$ queries.

### Q6.4 Is 96% against 90% enough to choose the trained model? (discussion question 4)
Not from this evidence alone. With 100 test questions, the standard error of each accuracy is about 3 and 2 points, and the difference of 6 points gives $z\approx1.67$, below the usual 1.96 for 5% significance. Also the model was trained on the same kind of data it was tested on, while o3 was only prompted, and the authors state this is one narrow task ("This is one narrow task", slide 12). The result shows the method works here, not that a small model beats o3 in general.

---

## 7. One environment, two jobs; RULER; design rules (slides 14-16)

### Q7.1 How does one environment serve both training and testing? (slide 14)
Same tools, same judge. Training draws questions from the 20 training inboxes and sends rewards to GRPO; evaluation draws from 8 different inboxes and only records scores. Splitting by **inbox** (not by question) means the test emails were never seen in training, so the o3 baseline and the trained model face the same fair test.

### Q7.2 What is RULER? (slide 15)
From the ART documentation: generate several trajectories for a question, let an LLM judge see **all of them together** and score each from 0 to 1, then use those scores directly as GRPO rewards. Why it fits: GRPO only needs the **relative** order inside a group, and ranking is easier than scoring on an absolute scale.
Proof sketch: for any $a>0$ and $b$, the advantage is unchanged by $s\mapsto as+b$ (the mean and the standard deviation scale together), so a harsh or compressed judge gives identical advantages, if it is consistent inside the group. It does **not** hold for every order-preserving change: scores $(0.9,0.7,0.2,0.1)$ give advantages $(1.10,0.58,-0.71,-0.97)$, the same scores cubed give $(1.33,0.21,-0.76,-0.78)$. In the notebook RULER gives the reward and the reference-answer judge still runs as a metric. You can skip writing a reward function, but you still need a check you trust.

### Q7.3 The six rules, with the reason for each (slide 16)

| Rule | Why |
|---|---|
| 1. Run a prompted baseline first | it reveals environment bugs RL cannot fix and sets a target (post) |
| 2. Split data by inbox, not by question | avoids leaking test content (Section 7.1) |
| 3. Let correctness dominate; keep extras small | extras can be hacked (Section 5) |
| 4. "I don't know" beats wrong | removes the incentive to guess (Section 4.2) |
| 5. Read rollouts, not only curves | catches hacks (Section 5) |
| 6. Watch reward spread | no spread, no learning (Section 6.2) |

---

## 8. Build your own (slides 17-18)

- **Notebook** (slide 17): `art-e.ipynb` in `openpipe/art-notebooks`. It loads the data from Hugging Face and builds the SQLite email database. You need a Weights and Biases key for training and an OpenAI key for the judge; training runs on a hosted backend, so no local GPU.
- **Hinglish inbox idea** (slide 18): synthetic inboxes (train tickets, UPI receipts, college notices, family chats), questions in English, Hindi and Hinglish. New challenge: keyword search across scripts ("ticket" versus the same word in Devanagari). Research question: does training on Hinglish questions help English ones? Use only synthetic personal data, never a real inbox.

---

## Revision bullets

- Task: answer questions from an inbox with search, read and answer tools, at most 10 turns, then give sources.
- Tasks come from real Enron emails; GPT-4.1 writes question, answer and source ID from batches of 20 emails; low-realism questions are dropped; about 4,000 pairs; 20 train inboxes, 8 test inboxes.
- The question writer saw the answer, so tasks may be too easy.
- Reward bands (code): format error -2 to -1.8, wrong -1, "I don't know" 0, correct $1+0.3+0.1/n+0.1(1-t/T)$.
- Answer only if $q>P/(1+P)$.
- Hack: credit for more turns made the model repeat tool calls; found by reading rollouts; fix: remove it.
- GRPO setup: Qwen 2.5 14B, 12 questions x 4 rollouts = 48, learning rate $1.2\times10^{-5}$, 2 epochs, one H100, under a day, about \$80.
- Results: 96% vs o3 90%, o4-mini 88%; \$0.85 vs \$55.19 vs \$7.88 per 1,000 runs; 1.1 s vs 5.6 s.
- 100 test questions: 96% vs 90% gives $z\approx1.67$, not significant at 5%.
- RULER: ranked group scores; advantage is unchanged by $as+b$ with $a>0$.
- Rules: baseline first, split by inbox, correctness dominates, "I don't know" beats wrong, read rollouts, watch spread.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Source says | Status |
|---|---|---|---|
| Reward values | "OpenPipe did not publish exact values" | true of the post's text; the released code has the bands in Section 4.1 | slide incomplete |
| Base model | Qwen2.5 14B | chart, README and code agree | slide right |
| Cost ratio | about 10x below o4-mini; \$55 and \$8 | \$55.19, \$7.88, \$0.85 (ratio 9.3 to o4-mini, 64.9 to o3) | confirmed |
| Accuracy 96% vs 90% | as stated | post chart; test set is 100 questions | confirmed; not significant |
| Hallucination "fewer than every prompted model" | as stated | about 3% vs 4%, 4%, 5%, 21% | confirmed |
| "About one week of an expert's work" | slide 13 | not in the post | *slide-only (unverified)* |
| "Read-only" database | slide 4 | not found | *unverified* |
| Search tool name and date limit | `search_inbox`, before query date | from the later notebook; original code differs | confirmed (later version) |
| Judge prompt, RULER as reward | slides 9, 15 | later notebook and ART docs; blog-era code differed | confirmed (later version) |

Every number above was recomputed in Python (advantages, thresholds, group probabilities, ratios, $z$).
