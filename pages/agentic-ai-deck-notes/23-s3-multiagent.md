# s3: teaching a swarm of small models to organise itself (a question-driven lesson)

Deck: `slides/multi-agent-systems_s3-slides.pdf` (24 slides). Main source: the **s3 paper** (Jha, Faria, Li, Geng, Brahman, Smith, Tsvetkov, Kleiman-Weiner, Jaques; arXiv **2611.08615** v2, 2 Dec 2026, cs.MA; local copy `papers/17_s3_Swarms_Cooperative_MARL.pdf`, 24 pages plus a reference tail). Second sources: the project page https://scalingswarms.com and the repository `KJha02/scalingswarms` (found by web search; the page links only to the paper and the authors, so it is a project site and **no training code could be found**), and our verified chapter `guide/70-s3-multiagent.md`.
Rule: the paper decides what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Explanations that are not in a source are marked *our reading*.
**ID check.** The arXiv id on page 1 of the PDF is 2611.08615, and the slide title matches it. (An earlier library label mixed up ids for another paper; this one is correct.)
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART·E](03-art-e-email-agent.md), [15 RL and GRPO](15-rl-grpo.md) (the group-relative advantage used here), [08 Meta-Harness](08-meta-harness.md) (a hand-built harness, the opposite choice).

---

## 0. The flow of the deck

One question drives the deck: **if we give a team of identical small models one shared goal and two messaging tools, can reinforcement learning (RL) discover who should share what and when, better than a hand-designed team structure and better than just running the model many times?**

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar23" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar23)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">fixed team designs</text><text x="105" y="100">break; let RL find</text><text x="105" y="118">the organisation</text>
<text x="325" y="62" font-weight="bold">2. The method</text><text x="325" y="82">swarm, 2 tools, team</text><text x="325" y="100">reward, team-relative</text><text x="325" y="118">advantage, async harness</text>
<text x="545" y="62" font-weight="bold">3. The evidence</text><text x="545" y="82">2 tasks that scale</text><text x="545" y="100">in opposite ways;</text><text x="545" y="118">RQ1 to RQ4</text>
<text x="760" y="62" font-weight="bold">4. Why and limits</text><text x="760" y="82">emergent protocol,</text><text x="760" y="100">public-goods dilemma,</text><text x="760" y="118">what is not shown</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: fixed designs are guesses, so learn; the team is the unit; compare with best-of-N; check why it works.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 3-4 (problem), 5-6 (swarm, tools), 7-8 (reward), 9 (team advantage), 10 (async harness), 11 (fair baseline), 12-13 (two tasks), 15 (setup), 16-19 (RQ1-RQ4), 20-21 (emergent protocol, public goods), 22 (limits) | full sections with questions |
| EXAMPLE | none: the deck keeps its toy numbers inside KEY slides 7-9 | worked as "try it" blocks and widgets |
| COMPARE | 14 (opposite scaling), 23 (discussion questions) | Sections 5 and 8 |
| REFERENCE | 1 (title), 2 (goals), 24 (takeaways) | listed in the checks table |

### Background box: words you need first

- **Agent**: here, one running copy of a language model that can call tools.
- **Swarm / team**: $N$ agents that work on the same problem at the same time. In s3 all agents are copies of **one set of weights** $\pi_\theta$ (the policy).
- **Harness**: the code around the model that decides what it sees and which tools it has (see lesson 08).
- **Orchestrator**: a "boss" agent that splits a task and merges the results. **Debate**: agents argue in rounds. **Role**: a fixed job such as "planner". These are the hand-designed organisations s3 wants to avoid.
- **Policy gradient / RL**: change the model weights so that actions that led to higher reward become more likely. **Reward**: one number for a whole attempt.
- **GRPO** (group relative policy optimisation): sample $G$ attempts at the same problem, and give each attempt the advantage $A=(R-\text{mean})/\text{std}$ (lesson 15). **Advantage**: how much better than its group an attempt was.
- **Dec-POMDP**: a decentralised, partially observable game. Each agent sees only its own history, and all agents share one reward. "Cooperative" means they win or lose together.
- **Token allowance $L$**: the maximum number of tokens one agent may generate (8,192 here).
- **Best-of-$N$**: run $N$ independent copies, and count the attempt as solved if any copy is right.
- **Public-goods dilemma**: everyone gains if all contribute, but each person gains more by waiting for the others to contribute.
- **SFT** (supervised fine-tuning): train the model on example demonstrations before RL. **Online SFT**: train on the successful attempts the current policy produced.
- **Seed**: a random start. The paper evaluates each method with 6 seeds, and reports mean $\pm$ SE (standard error).

---

## 1. The problem and the idea (slides 3, 4, 5, 6)

### Q1.1 What is wrong with the usual way of building LLM teams?
The paper's introduction (Sec. 1) says most systems use an organisation chosen by their designers: "A central orchestrator decomposes the task", agents "debate in rounds", or "each agent is given a role". It calls these "fixed guesses about how a team should work" and says orchestrated systems "duplicate work, flood each other with updates, and fail to reconcile" disagreeing sub-agents (it cites other papers for this, refs 9 and 12). Slide 3's list of failures ("duplicate work, too many messages, no agreement") is a fair paraphrase of that sentence. *Our reading:* a hand design cannot know in advance which task needs a leader and which needs peers, so it is wrong for some task.

### Q1.2 What does "let the team learn its own organisation" mean concretely? Who decides roles?
Nobody. The paper's Fig. 1 contrasts a static harness (a controller, or a leader) with s3, where agents "decide for themselves how long to work alone and when to share findings or read teammates' messages, with no predefined organization or roles". The only things fixed are the two tools, the shared goal and the token allowance. Everything else (who speaks, how often, to whom, in what order) is behaviour that RL can reinforce or remove.

### Q1.3 What is the swarm exactly? Is it a mixture of different models?
No. Sec. 3.1: "All agents share one policy $\pi_\theta$, but each agent $i$ has its own history, its own private observations, and its own copy of the task tools." So it is one model used $N$ times. Agents never see each other's reasoning or tool results; they share information "only through messages they choose to send and read". Two design details remove shortcuts: names are drawn from `agent_1`..`agent_64` and teammates are shown in shuffled order, so a policy cannot learn "agent_2 is the collector" (Sec. 3.1).

### Q1.4 What are the two tools, and why is there no penalty for messages?
`message(to, text)` sends text to one teammate or to all. `read_messages()` returns the unread messages. Sec. 3.1: "There is no limit on the number of tool calls or messages within the token allowance, and no separate reward or penalty for messaging." Why? Because any message price would be a hand-made guess about how much talk is right, which is what the paper tries to avoid. Talk is not free anyway: every message costs the sender tokens, and the team reward charges tokens (Section 2 below). So the pressure to be brief comes from the shared budget, not from a per-message fee (our reading).

### Q1.5 Why is "agents choose whether to read" important?
When a message arrives, the harness inserts only a notification that lists unread counts by sender. The text appears only after the agent calls `read_messages()` (Sec. 3.1). This keeps reading a learned decision, and it is what makes "read before send" a measurable behaviour later (Section 7).

### Q1.6 What is the Dec-POMDP formalisation for? Do I need it for the exam?
It names the setting: a tuple $\langle\mathcal I,\mathcal S,\{\mathcal A_i\},P,\{\Omega_i\},O,R,H\rangle$ with agents $\mathcal I=\{1..N\}$, joint state $\mathcal S$ (task states, histories, message queues, budgets), text actions $\mathcal A_i$, observations $\Omega_i$ (private input, tool results, notifications, messages it chooses to read), one shared reward $R$ and a finite horizon $H$ (each agent writes at most $L$ tokens). It says three things: decentralised (no one sees everything), partially observable (no one sees others' reasoning), cooperative (one $R$). Agent $i$ samples $a_i\sim\pi_\theta(\cdot\mid h_i)$ from its own history. This is not on the slides but it is the formal frame of Sec. 3.1.

---

## 2. The team reward (slides 7, 8)

### Q2.1 What is the reward, and what does each symbol mean?
Eq. 1 of the paper:

$$
R=S\Big(1-\lambda\min\Big(1,\ \frac{\sum_{i=1}^N|\tau_i|}{NL}\Big)\Big),\qquad \lambda=0.25 .
$$

- $S\in\{0,1\}$: 1 if **at least one** agent reaches the correct final answer.
- $|\tau_i|$: tokens agent $i$ generated (reasoning, tool calls and messages all count, Sec. 3.1).
- $NL$: the whole team allowance. The ratio $f=\sum|\tau_i|/(NL)$ is the **fraction of the allowance spent**.
- $\lambda=0.25$: the most a success can lose to cost. So a success scores between $0.75$ and $1$, and a failure scores $0$.

Examples (recomputed): $f=0.03\Rightarrow R=0.9925$; $f=0.4\Rightarrow 0.9$; $f=0.5\Rightarrow 0.875$; $f\ge1\Rightarrow 0.75$. Slide 7 writes "share of tokens used"; this is $f$.

> *Interactive widget `s3-reward` is in the HTML version.*

### Q2.2 Why is the cost a fraction, and not a token count?
Sec. 3.2: "its effect is the same regardless of team size: a team of any size that spends half its allowance pays the same cost." A raw count would punish a 16-agent team 4 times more than a 4-agent team for behaving the same way. The fraction lets one policy trained at $N=4$ face the same incentive at $N=16$.

### Q2.3 Why charge the cost only on success? A cost on every team looks fairer.
Sec. 3.2 gives the reason in one sentence: "Charging failures would reward a failing team for quitting early." Try it in the widget: press "variant: cost on every team". A team that expects to fail then earns $-\lambda f$, which is largest at $f=0$, so the best move is to stop at once. That kills exploration on hard problems. With the paper's rule, a failure earns $0$ whatever it spends, so stopping early earns nothing extra; among successes, cheaper wins. Because $\lambda\lt1$, "any success earns more than any failure". With $\lambda\ge1$ the ordering can break (also in the widget). The paper never tests $\lambda=0$ (App. I says the cost text is in the prompt "as in all runs reported here"); what would happen at $\lambda=0$ is our prediction only.

### Q2.4 Why reward the best outcome (max) and not the sum or the average? (slide 8)
Sec. 3.2 gives all three arguments:

| Reward | Paper's reason | Our reading in one line |
|---|---|---|
| Sum over agents | "A sum would make a larger team worth more simply because it is larger" | expected reward $Np$ grows with $N$ even with no cooperation |
| Average over agents | "encourages agents to solve the problem separately and then argue toward a consensus" | each agent is paid for its own correctness, so helping others pays nothing |
| Max (best member) | "adding agents helps only if they contribute" | a message that turns a failure into a success is rewarded; duplicated success is not |

The slide's wording "Any help to the team is rewarded" is right in spirit. The word "average ... agents solve alone, then agree" is the paper's.

### Q2.5 Is there a sanity check that the reward formula matches the reported training numbers?
Yes (our check, from the paper's Table 6 and App. M). Aggregation s3 at the end of training has success $0.933$ and token efficiency $29.61$. Efficiency is success divided by the fraction of allowance used, so $f=0.933/29.61=0.0315$ (about 1,030 tokens per 4-agent team out of $4\times8{,}192$). Predicted mean reward $0.933\,(1-0.25\times0.0315)=0.926$, which matches the reported $0.926$. So trained teams are very terse.

---

## 3. Team-relative advantage and the loss (slide 9)

### Q3.1 What is the advantage, and how does it differ from GRPO?
For each problem the trainer samples $G=8$ **independent team attempts** (new names, histories and message boards). Eq. 2:

$$
A_g=\frac{R_g-\bar R}{\sigma_R+\epsilon},\qquad \epsilon=10^{-8},
$$

and "every token generated by every member of team $g$ receives the advantage" $A_g$ (Sec. 3.3). It is exactly GRPO, "with the team, not the single response, as the unit being compared" (lesson 15). Nothing new in the formula; the new part is **what is grouped**.

<svg viewBox="0 0 860 250" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<defs><marker id="s2a" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="20" y="95" width="120" height="60" rx="8" fill="#f1f3f5" stroke="#495057"/>
<text x="80" y="120" text-anchor="middle" font-weight="bold">problem x</text><text x="80" y="140" text-anchor="middle">G = 8 attempts</text>
<rect x="190" y="20" width="170" height="40" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="275" y="45" text-anchor="middle">team 1 (4 agents)</text>
<rect x="190" y="70" width="170" height="40" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="275" y="95" text-anchor="middle">team 2</text>
<text x="275" y="135" text-anchor="middle">...</text>
<rect x="190" y="180" width="170" height="40" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="275" y="205" text-anchor="middle">team 8</text>
<line x1="140" y1="115" x2="188" y2="42" stroke="#444" marker-end="url(#s2a)"/><line x1="140" y1="122" x2="188" y2="90" stroke="#444" marker-end="url(#s2a)"/><line x1="140" y1="138" x2="188" y2="200" stroke="#444" marker-end="url(#s2a)"/>
<rect x="400" y="20" width="120" height="200" rx="8" fill="#fff9db" stroke="#e8890c"/>
<text x="460" y="45" text-anchor="middle" font-weight="bold">R_g (Eq. 1)</text><text x="460" y="75" text-anchor="middle">0.95</text><text x="460" y="97" text-anchor="middle">0.90</text><text x="460" y="130" text-anchor="middle">...</text><text x="460" y="205" text-anchor="middle">0.00</text>
<rect x="560" y="20" width="130" height="200" rx="8" fill="#ffe3e3" stroke="#c92a2a"/>
<text x="625" y="45" text-anchor="middle" font-weight="bold">A_g (Eq. 2)</text><text x="625" y="75" text-anchor="middle">(R - mean)</text><text x="625" y="93" text-anchor="middle">/ (std + eps)</text><text x="625" y="130" text-anchor="middle">+1.02, +0.90,</text><text x="625" y="150" text-anchor="middle">..., -1.28</text>
<rect x="725" y="20" width="120" height="200" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="785" y="45" text-anchor="middle" font-weight="bold">every token</text><text x="785" y="63" text-anchor="middle">of every member</text><text x="785" y="81" text-anchor="middle">gets A_g</text>
<text x="785" y="125" text-anchor="middle" fill="#c92a2a">masked from loss:</text><text x="785" y="143" text-anchor="middle" fill="#c92a2a">prompts, tool</text><text x="785" y="161" text-anchor="middle" fill="#c92a2a">results, received</text><text x="785" y="179" text-anchor="middle" fill="#c92a2a">messages</text>
<line x1="360" y1="40" x2="398" y2="70" stroke="#444" marker-end="url(#s2a)"/><line x1="520" y1="120" x2="558" y2="120" stroke="#444" marker-end="url(#s2a)"/><line x1="690" y1="120" x2="723" y2="120" stroke="#444" marker-end="url(#s2a)"/>
<text x="430" y="243" text-anchor="middle">Comparing whole teams on the same problem is the baseline: no per-agent credit estimate.</text>
</svg>

### Q3.2 Why a team-level group, and not 32 agents compared with each other?
App. D: "Treating the members of one team as independent samples would count one outcome N times and compare teammates with each other, although they share the same reward." The 4 members of a team have the same $R$, so they are not 4 independent outcomes. The sample is the team. (The individual-reward control, Section 6, is the one place that normalises over all agents.)

### Q3.3 Who gets credit? One agent may have done all the work.
Sec. 3.3: "The comparison between independent teams on the same problem replaces per-agent credit assignment: behavior that separates successful teams from failed ones is reinforced, and behavior common to both cancels out." App. D adds that messages, reads, moves and private reasoning all get the same advantage, and "we do not estimate each agent's contribution, as difference rewards or counterfactual baselines do". Our reading: giving every token the same return is the standard policy-gradient estimator (the score of every generated token times the same return), plus a group baseline. The price is noise: App. E says that "one agent's actions account for a smaller share of the outcome as N grows, so its training signal becomes noisier". In an "anyone can succeed" task, agent $i$'s marginal effect is $(1-p)^{N-1}$: $1,0.67,0.30,0.06,0.002$ for $N=1,2,4,8,16$ at $p=0.333$ (our derivation, recomputed).

### Q3.4 Let me see the numbers. What advantages come out, and what does the token cost add?
Five successful teams with $f=(0.2,0.4,0.6,0.9,1.0)$ and three failures give $R=(0.95,0.90,0.85,0.775,0.75,0,0,0)$, mean $0.528$, std $0.413$, and

$$A=(+1.021,+0.900,+0.779,+0.597,+0.537,-1.278,-1.278,-1.278).$$

Without the cost, all successes would get $+0.775$ and all failures $-1.291$. So the cost **ranks** the successes by efficiency but never lets an expensive success fall below a failure. For binary rewards with $k$ successes out of 8, a success gets $A=+2.646,+1.732,+1.000$ for $k=1,2,4$ and a failure $-0.378,-0.577,-1.000$. A rare success gets a big push. (All recomputed.)

> *Interactive widget `s3-adv` is in the HTML version.*

### Q3.5 What happens if all 8 teams get the same reward?
All $A_g=0$: no signal. This matters at the start of aggregation training, where few teams succeed (our reading: the paper's Table 6 reports about 3% success at the start). With $G=8$ and success rate $p=3\%$, the chance that a group is all-fail is $p^8+(1-p)^8=78.4\%$. (App. C notes that such groups still count towards the collection budget.) Rare successes then get $A=+2.65$, which is what lets learning start without any demonstrations.

> *Interactive widget `s3-zero` is in the HTML version.*

### Q3.6 Why are received messages masked from the loss?
Eq. 3 trains only on tokens an agent generated:

$$
\mathcal L_{PG}(\theta)=-\frac1{|B|}\sum_{g\in B}\frac1{|T_g|}\sum_{t\in T_g}m_t\,\rho_t\,A_g,\quad \rho_t=\frac{\pi_\theta(a_t\mid c_t)}{\mu(a_t\mid c_t)},\quad m_t=\mathbb 1[0.2\le\rho_t\le5.0].
$$

App. D: "an agent is never trained to reproduce what another agent wrote." Our reading: a message is already trained once, as the **sender's** generated tokens. Training the receiver on it too would count it twice and teach agents to imitate each other's text.

### Q3.7 What are $\rho_t$, $m_t$, and why is there a mask? Why do the tokens get averaged twice?
$\mu$ is the policy that actually sampled the token. It can differ from $\pi_\theta$ because rollouts may lag the trainer by up to 4 updates (App. I). $\rho_t$ corrects for this. The mask $m_t$ (the IcePop idea) drops tokens whose ratio left $[0.2,5]$ and is "held fixed when differentiating" (Sec. 3.3). The loss averages over tokens in a team, then over teams, "so teams with more agents or longer rollouts do not receive more weight" (Sec. 3.3, App. D). The mask has a hidden cost: it breaks the identity that the expected score is zero, so the exploration runs add **score centering** (App. A.1) to remove the drift. This is detail for a reader of the appendix; the slides skip it.

---

## 4. The asynchronous harness and the fair baseline (slides 10, 11)

### Q4.1 Why no turns? What is "asynchronous" here?
Sec. 3.1: each agent "generates text, calls tools, and resumes when its own tool result returns". One agent can keep searching or share a discovery while another waits. Rounds would force "the entire swarm progressing at the pace of its slowest member". Idle agents (a response without a tool call) use no tokens and are woken when a message arrives. *Our reading of why this matters for training:* a discovery message helps only if it can arrive while the receiver is still working. The paper's own sentence: without this "an agent may finish most of its search before its partners can contribute".

<svg viewBox="0 0 860 330" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<defs><marker id="s1a" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<text x="430" y="20" text-anchor="middle" font-weight="bold">One swarm episode (Sec. 3.1, App. F): N copies of one policy, no leader, no roles, no turn order</text>
<rect x="20" y="35" width="190" height="120" rx="10" fill="#e7ecff" stroke="#3b5bdb"/><text x="115" y="58" text-anchor="middle" font-weight="bold">agent_17</text><text x="115" y="80" text-anchor="middle">private history</text><text x="115" y="98" text-anchor="middle">own task copy + tools</text><text x="115" y="116" text-anchor="middle">allowance L = 8,192</text><text x="115" y="140" text-anchor="middle" fill="#555">reasoning never shared</text>
<rect x="230" y="35" width="190" height="120" rx="10" fill="#e7ecff" stroke="#3b5bdb"/><text x="325" y="58" text-anchor="middle" font-weight="bold">agent_3</text><text x="325" y="80" text-anchor="middle">private history</text><text x="325" y="98" text-anchor="middle">own task copy</text>
<rect x="440" y="35" width="190" height="120" rx="10" fill="#e7ecff" stroke="#3b5bdb"/><text x="535" y="58" text-anchor="middle" font-weight="bold">agent_42 (idle)</text><text x="535" y="80" text-anchor="middle">spends no tokens;</text><text x="535" y="98" text-anchor="middle">wakes on a new message</text>
<rect x="650" y="35" width="190" height="120" rx="10" fill="#e7ecff" stroke="#3b5bdb"/><text x="745" y="58" text-anchor="middle" font-weight="bold">agent_9</text><text x="745" y="80" text-anchor="middle">generation chunked in</text><text x="745" y="98" text-anchor="middle">requests of 1,024 tokens</text>
<rect x="160" y="220" width="540" height="55" rx="10" fill="#fff9db" stroke="#e8890c"/><text x="430" y="243" text-anchor="middle" font-weight="bold">Message board (one per team attempt)</text><text x="430" y="263" text-anchor="middle">message(to, text)  /  read_messages()</text>
<line x1="115" y1="155" x2="250" y2="218" stroke="#2b8a3e" stroke-width="1.8" marker-end="url(#s1a)"/><text x="130" y="195" font-size="12" fill="#2b8a3e">send</text>
<line x1="600" y1="218" x2="745" y2="157" stroke="#c92a2a" stroke-width="1.8" marker-end="url(#s1a)"/><text x="690" y="205" font-size="12" fill="#c92a2a">notification: unread counts only</text>
<line x1="325" y1="218" x2="325" y2="157" stroke="#444" marker-end="url(#s1a)"/><text x="333" y="195" font-size="12">read</text>
<rect x="20" y="292" width="820" height="30" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="430" y="312" text-anchor="middle">Team reward R = S (1 - 0.25 min(1, total tokens / N L)); S = 1 if ANY agent is correct</text>
</svg>

### Q4.2 Why cut generation into 1,024-token chunks?
Sec. 3.1: the inference server has limited slots, a token budget per batch and limited KV-cache memory (the stored attention keys and values of each history). Long generations "occupy sequence slots", so a few agents could monopolise the server while teammates wait. A request "ends early at a tool call or the end of a response; otherwise the agent continues from its exact generated prefix". The boundaries let others progress and give points where notifications can be inserted, "without adding a new turn or an instruction to the model". It is an engineering fix for fairness, and it does not change the policy.

### Q4.3 What is the "fair baseline" on slide 11, and why can the claim not be made without it?
More agents help even if they never talk. If one agent solves a search with probability $p$, then $N$ independent agents solve it with $1-(1-p)^N$ (Eq. 5). So "our 4-agent team beats one agent" proves nothing. Table 1 of the paper therefore trains **solo** agents with the same problems, the same number of agent trajectories per update, the same per-agent allowance and the same optimiser, and evaluates $N$ independent copies as best-of-$N$. Table 5 shows the match in exploration: 16 problems $\times$ 32 solo episodes $=512$ trajectories per update, the same as 128 teams $\times$ 4 agents. So any remaining gain must come from agents *using each other's information*. The slide is right; the number 512 is from our guide chapter and App. I (Table 5).

> *Interactive widget `s3-bestofn` is in the HTML version.*

---

## 5. The two tasks and why they scale in opposite ways (slides 12, 13, 14)

### Q5.1 Why two tasks? Why not one benchmark?
Sec. 4.1: communication can help a swarm "combine information that its members hold privately or coordinate the search for information they have yet to discover". These put different demands on the policy as $N$ grows. The paper trains with $N=4$ and tests up to 16 to see both.

### Q5.2 Information aggregation: what is the task and why can no agent succeed alone?
Sec. 4.2: each of the $N$ agents receives one private integer from 1 to 99 written in English ("forty-two"). The swarm must return all $N$ numbers in ascending order, "keeping equal numbers from different agents as separate entries", and it succeeds if any agent submits the full correct list. Each agent knows only its own number, so every agent must **give** its number and **collect** the others. Sorting is easy; the hard parts are sharing, reading, tracking who owns which value, and submitting only after hearing from everyone. Training uses 4 numbers; evaluation problems hold 16 numbers and use the first $N$ (App. H).

### Q5.3 Why does aggregation get harder as the team grows? (slide 12 bound)
Sec. 4.1, Eq. 4: if each of the $N-1$ transfers a recipient needs (send, read, record correctly) succeeds independently with probability $q\lt1$, a recipient has everything with probability $q^{N-1}$. A union bound over the $N$ possible recipients gives

$$
P_{coord}(N)\le\min\big(1,\ N\,q^{N-1}\big),
$$

which "eventually decays exponentially in $N$ at fixed $q$". The slide's formula matches. The bound is loose: for $q=0.7$ it equals 1 up to $N=6$ and is $0.66$ at $N=8$ (recomputed). The single-recipient column is more telling: for $q=0.9$, $q^{N-1}=0.73$ at $N=4$ and $0.21$ at $N=16$. Sec. 4.1 and App. E add three more effects that grow with $N$:

- **Context load:** each agent receives $N-1$ messages, and an all-broadcast swarm makes $N(N-1)$ deliveries (12 at $N=4$, 240 at $N=16$).
- **State explosion:** an inbox can be in $2^{N-1}$ states, "8 with four agents and 32,768 with sixteen". The policy must learn a rule such as "wait for $N-1$ distinct senders", not a table.
- **Credit dilution:** the noisier signal from Q3.3.

### Q5.4 Decentralised exploration: what is the task and what is the tree?
Sec. 4.2: each agent explores its **own copy** of an unknown tree of rooms. Each junction has $b=3$ doors, corridors need 10 moves between junctions, and one of the $b^d$ terminal rooms is the exit. Tools: `move(room)` and `look()`. "The first agent to reach the exit solves the task for the swarm and ends the episode." At depth 3 the tree has 391 rooms and 27 terminal rooms, and a full depth-first search can take 780 moves (recomputed from Table 3: rooms $=1+bc\sum_{k=0}^{d-1}b^k=391$, full search $=2\times390=780$), "usually beyond what a reasoning model can afford within its 8,192-token allowance". So one agent usually cannot search everything, but any one agent may find the exit alone. Door order is the same for all agents by design, so "agents with similar search habits retrace the same paths" (this makes independent search correlated; see Section 6).

### Q5.5 Which curves are the "opposite scaling" of slide 14?
Rising: best-of-$N$ search $1-(1-p)^N$ (Eq. 5), which "rises with $N$". Falling: aggregation reliability $q^{N-1}$. The figure below is **computed** (our illustration with $p=0.333$, the per-agent rate implied by the solo policy's 80.2% at $N=4$, and $q=0.9$). It is not a figure from the paper.

<svg viewBox="0 0 620 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<line x1="60" y1="250" x2="470" y2="250" stroke="#333"/><line x1="60" y1="30" x2="60" y2="250" stroke="#333"/>
<text x="265" y="285" text-anchor="middle">team size N</text>
<text x="60" y="267" text-anchor="middle" font-size="12">1</text><text x="140" y="267" text-anchor="middle" font-size="12">4</text><text x="246.7" y="267" text-anchor="middle" font-size="12">8</text><text x="353.3" y="267" text-anchor="middle" font-size="12">12</text><text x="460" y="267" text-anchor="middle" font-size="12">16</text>
<text x="52" y="254" text-anchor="end" font-size="12">0</text><text x="52" y="145" text-anchor="end" font-size="12">0.5</text><text x="52" y="34" text-anchor="end" font-size="12">1</text>
<polyline points="60.0,176.7 86.7,127.9 113.3,95.3 140.0,73.5 166.7,59.0 193.3,49.4 220.0,42.9 246.7,38.6 273.3,35.7 300.0,33.8 326.7,32.6 353.3,31.7 380.0,31.1 406.7,30.8 433.3,30.5 460.0,30.3" fill="none" stroke="#2b8a3e" stroke-width="2.2"/>
<polyline points="60.0,30.0 86.7,52.0 113.3,71.8 140.0,89.6 166.7,105.7 193.3,120.1 220.0,133.1 246.7,144.8 273.3,155.3 300.0,164.8 326.7,173.3 353.3,181.0 380.0,187.9 406.7,194.1 433.3,199.7 460.0,204.7" fill="none" stroke="#c92a2a" stroke-width="2.2"/>
<text x="480" y="45" font-size="12" fill="#2b8a3e">exploration: 1-(1-p)^N,</text><text x="480" y="61" font-size="12" fill="#2b8a3e">p = 0.333 (baseline gets STRONG)</text>
<text x="480" y="200" font-size="12" fill="#c92a2a">aggregation: q^(N-1), q = 0.9</text><text x="480" y="216" font-size="12" fill="#c92a2a">(coordination gets HARD)</text>
<line x1="140" y1="30" x2="140" y2="250" stroke="#868e96" stroke-dasharray="4,4"/><text x="145" y="245" font-size="12" fill="#555">train N = 4</text>
</svg>

> *Interactive widget `s3-scaling` is in the HTML version.*

### Q5.6 Slide 14's table says "Aggregation: success falls fast, baseline weak". Is that what the paper shows?
Partly. The paper says the *pressure* grows with $N$ (Eq. 4), and that for exploration "independent best-of-N already improves as agents are added" (Sec. 5.3). But s3 on aggregation does not "fall fast": it keeps "useful success" up to 12 agents and only at 16 do "all methods struggle". The slide's table compresses a modelling argument into an empirical claim. Marked: slide wording only partly supported.

---

## 6. Setup and results: RQ1 to RQ4 (slides 15, 16, 17, 18, 19)

### Q6.1 What exactly was trained, and with what budgets? (slide 15)
Sec. 3.4 and App. A/I (Tables 4-5):

| | Information aggregation | Decentralised exploration |
|---|---|---|
| Model | Qwen3-0.6B | Qwen3-1.7B |
| Start | base model | 50 SFT updates on scripted demonstrations |
| RL updates, training team size | 200, 4 agents | 200, 4 agents |
| Teams per update | 256 (32 problems $\times$ 8) | 128 (16 problems $\times$ 8) |
| Per-agent allowance | 8,192 work + 1,024 final | 8,192 |
| Learning rate | $5\times10^{-7}$ | $2.5\times10^{-7}$ |

Evaluation: 32 held-out problems, 6 seeds, one attempt per problem per seed, $N\in\{1,2,4,6,8,12,16\}$ with **no retraining**. Tests are paired two-sided $t$-tests over the 6 seed means, with Bonferroni correction and effect size $d_z$. Slide 15 matches.

### Q6.2 Why does exploration need SFT first but aggregation not? (slide 19)
RL can only strengthen behaviour that happens. In the base 1.7B model the exploration behaviour is too poor (Sec. 5.4: without SFT "RL raises swarm success only modestly" and there is no significant gain over solo best-of-four). The guide chapter adds, from App. K/L, that early messages from the base model are often fabricated; we quote that as chapter-level evidence. In aggregation the prompt shows an example broadcast, so the 0.6B base model occasionally succeeds (about 1.6% on held-out, Table 7), and the rare-success push of Q3.5 bootstraps learning (our reading).

### Q6.3 RQ1: which control tests what? (slide 16)

| Learner (Table 1) | What it removes | Success at $N=4$ (Table 7) |
|---|---|---|
| **s3** | nothing | **93.2%** |
| online SFT | the baseline and the RL objective: imitate successful teams | 34.9% |
| individual reward | the shared objective, but messaging stays | 12.5% |

Sec. 5.1: both controls "receive the same collection budget as s3, so additional interaction or successful examples alone do not explain its advantage". s3 beats individual reward by 80.7 points ($d_z=11.15$) and online SFT by 58.3 ($d_z=5.72$), both corrected $p\lt0.001$. "Each s3 agent broadcasts its number about once" (Fig. 3, Sec. 5.1) while controls send more messages, but "a few agents send most of them". So the gain is not more talk. *What it proves:* the shared objective, and learning from a baseline (not imitation), cause it. Slide numbers match.

### Q6.4 Why does imitation of successful teams (online SFT) reach only 35%? (slide 23, question 3)
The paper says online SFT "imitates the actions of successful swarms" (Sec. 5.1). Our reading, partly from the guide chapter's derivation: it has no baseline and no token cost, so it copies everything done in successful teams, including redundant messages and behaviour that did not matter, and a lone success gets weight 1 where s3 gives $+2.65$. App. K.2 shows it "keeps the starting mix" of conversation structures instead of moving to one broadcast each. The exact share of the gap that each cause explains is not measured in the paper.

### Q6.5 RQ2: do messages help search? (slide 17)
Sec. 5.2: "Removing messages while retaining the shared reward lowers four-agent success by 19 percentage points" (corrected $p\lt0.01$, $d_z=2.21$), and the room overlap of s3 is "nearly half" that of the no-communication control. Table 7 (success at $N=4$):

| Learner | Start | Final |
|---|---|---|
| s3 | 84.9 | 89.6 |
| s3: individual reward | 84.9 | 90.6 |
| Solo (SFT+RL), best-of-4 | 81.8 | 80.2 |
| s3: no communication | 69.8 | 70.3 |
| s3: no SFT | 2.6 | 13.5 |
| Solo RL (no SFT), best-of-4 | 12.0 | 15.1 |

*What the control proves:* messages are used "to divide the search, rather than simply adding more independent attempts". Fig. 6c supports it: with no communication, success drops when the exit lies behind the second or third door, because all agents tend to take the first door. s3 succeeds "at about the same rate wherever the exit is".

### Q6.6 Slide 17 says "A shared reward alone is not enough". What does it mean?
It is the no-communication result: same shared reward, no messages, 70.3% (only $+0.5$ over its start). The shared reward needs a channel to act on. In exploration, though, individual reward is as good as shared reward (90.6 vs 89.6, "no significant success difference").

### Q6.7 How strong is "s3 beats best-of-N"? Read the statistics honestly.
Table 8 (paired gain over solo best-of-$N$, points): $N=1$: $-8.3$; $2$: $+4.7$; $4$: $+9.4\pm3.1$; $6$: $+7.3\pm1.7$; $8$: $+0.5$; $12$: $-1.6$; $16$: $0.0$. Our check: $t=9.38/3.13=3.0$, $d_z=t/\sqrt6=1.22$ (matches Table 9), $p\approx0.030$; with two comparisons in the family the corrected value is about $0.06$, so the $N=4$ gain is **not** significant after correction (the paper says so: "significant before Bonferroni correction but not after"). At $N=6$: $t=4.19$, $d_z=1.71$, corrected $p\approx0.017$, significant. Efficiency differences are not significant at any size. At $N=1$ s3 is *worse* than solo by 8.3 points: a policy trained to divide work does worse when alone (our reading). So the honest claim is "modest, size-dependent gains in exploration", and the large gains are in aggregation.

### Q6.8 RQ3: why does the lead in aggregation matter, and where is "25×" from? (slide 18)
Aggregation at $N=8$: s3 beats individual reward by $54.69\pm3.6$ points and online SFT by $52.60\pm3.4$ (Table 9). The abstract says s3 solves "over 25× more coordination problems than the strongest baseline". The success rates themselves are plotted, not tabulated. Our derivation: each rate is an average of $6\times32=192$ attempts, so it moves in steps of $1/192=0.52$ points. The two differences then force s3 $=105/192=54.7\%$, individual reward $=0\%$ and online SFT $=4/192=2.1\%$; the ratio is $26.3\times$ (**derived, not read from a figure**). The lead holds through $N=12$ (corrected $p\lt0.01$, $d_z\ge3.24$), and at 16 "all methods struggle". In exploration, "four agents nearly match six solo-trained agents": our check, $\ln(1-0.896)/\ln(1-0.333)=5.6$ independent agents.

### Q6.9 RQ4: slide 19's table. Which cells are tested?
| Ingredient | Aggregation | Exploration | Status |
|---|---|---|---|
| Shared reward | essential (93.2 vs 12.5) | not needed (89.6 vs 90.6) | slide "Helps, not essential" is a mild paraphrase: the paper says no significant difference |
| Communication | slide says "Essential" | +19 points | **no no-communication ablation exists for aggregation**; it is true only by construction ("adding independent agents cannot substitute", Sec. 4.1) |
| SFT warm start | not used | necessary | confirmed (Sec. 5.4) |

The paper's summary (Sec. 5.4): individual reward works "when an agent can earn its own reward by finding the exit" but not "when success depends on teammates sharing private information". "Shared rewards support both forms of coordination, so swarms can adapt even when we do not know the structure of a problem in advance." That is the practical argument for the team reward.

---

## 7. How the organisation emerges (slides 20, 21)

### Q7.1 What protocol did the swarm discover in aggregation? (slide 20)
Sec. 6 (Fig. 6a): early in training, about half of teams contain an agent that never sends its number and most of the rest exchange direct messages. Partway through, teams switch to broadcasts, first repeating them, and "by the end about 80% settle on one broadcast per agent" (the slide's 80% matches). The share of agents that read the inbox before sending falls "to nearly zero" (Fig. 6b), so they send first and read later. No leader appears: all agents send about equally. App. K adds numbers (final 4.19 broadcasts and 0.03 direct messages per team; message templates become shorter and uniform). We quote these from the appendix as secondary detail.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui, sans-serif" font-size="13">
<defs><marker id="s4a" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<text x="20" y="20" font-weight="bold">Team reward (s3)</text>
<rect x="20" y="30" width="250" height="70" rx="8" fill="#ffe3e3" stroke="#c92a2a"/><text x="145" y="55" text-anchor="middle">early: about half the teams</text><text x="145" y="75" text-anchor="middle">have an agent that never</text><text x="145" y="92" text-anchor="middle">sends; the rest use DMs</text>
<rect x="305" y="30" width="250" height="70" rx="8" fill="#fff9db" stroke="#e8890c"/><text x="430" y="55" text-anchor="middle">middle: broadcasts,</text><text x="430" y="75" text-anchor="middle">first repeated</text>
<rect x="590" y="30" width="250" height="70" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="715" y="55" text-anchor="middle">end: about 80% of teams</text><text x="715" y="75" text-anchor="middle">one broadcast each,</text><text x="715" y="92" text-anchor="middle">sent before reading</text>
<line x1="270" y1="65" x2="303" y2="65" stroke="#444" marker-end="url(#s4a)"/><line x1="555" y1="65" x2="588" y2="65" stroke="#444" marker-end="url(#s4a)"/>
<text x="20" y="135" font-weight="bold">Individual reward</text>
<rect x="20" y="145" width="820" height="35" rx="8" fill="#f1f3f5" stroke="#495057"/><text x="430" y="168" text-anchor="middle">my number only helps YOU, so I wait and read first; more agents read before sending; many never send; success 12.5%</text>
</svg>

### Q7.2 How do we know the shared reward caused one-broadcast-each, and not luck?
Sec. 6: early in training, the few teams that already use one broadcast per agent "succeed about 30 percentage points more often than swarms that converse through direct messages on the same problem with the same policy". Same problem and same policy means the comparison is fair, and it is the quantity that GRPO's advantage reinforces (Q3.3). Table 10 gives $+30.0\pm3.2$ for updates 1-100 and $+6.9\pm0.7$ later, when almost all teams broadcast and there is less to separate (our reading). Table 10 also shows 48% of s3 teams are "one broadcast each" in updates 101-200.

### Q7.3 What is the public-goods problem, and why does individual reward make agents silent? (slide 21)
Sec. 6: "an agent's own number only helps its teammates, so each one is better off waiting for the others to share first. When every agent waits, no one shares. A shared reward removes the dilemma, because an agent gains whenever any teammate answers correctly." Under individual reward, "more and more of them read their teammates' numbers before sending their own, and many eventually never send at all" (Fig. 6b). Exploration has no such conflict: a teammate's report raises *my* chance of reaching the exit, which "is why individual-reward swarms still do well there".

Our toy model (not in the paper): agent $i$ is right only if all $N-1$ others send, each with probability $s$. Individual reward: sending pays $s^{N-1}-c$ and silence pays $s^{N-1}$, so silence always wins. Team reward: success needs my number to reach someone, so sending pays $s^{N-1}$ and silence pays $0$. At $N=4$, $s=0.5$, $c=0.02$: $0.105$ vs $0.125$ under individual reward; $0.125$ vs $0$ under team reward (recomputed).

> *Interactive widget `s3-public` is in the HTML version.*

### Q7.4 Is there a reason to think the failure causes change as the swarm learns?
Yes (App. K.2, Table 11, our quote of the table). Early on, 53% of failures are "an agent never messaged". For late s3, 71% of failures are "had all numbers, answer contains a wrong number", i.e. transcription errors, not communication errors. Under individual reward, 74% of failures still involve an agent that never messaged. So the shared reward fixes the communication, and the remaining errors are of a different kind.

---

## 8. Limits and discussion (slides 22, 23)

### Q8.1 What does the paper say it did not show? (slide 22)
Sec. 7: "Our experiments are limited to two tasks, small models, and one training run per condition, so additional runs may change some of our findings." The six seeds are **evaluation** seeds. Training variance is unmeasured. The observed failures: wrong answers despite having all the information, repeated searching of a teammate's work, and trusting an unverified report. The authors suggest training agents "to track what their partners know and whether their reports are justified". Our additions (guide chapter, not stated as limits by the authors): exploration needs scripted demonstrations, the gain over best-of-$N$ is modest, and the shared door order makes the independent baseline weaker than it would be with random door order (Sec. 4.2 says habits are shared by design).

### Q8.2 Answers to the slide 23 discussion questions
1. *Why reward the best outcome, not the average?* Q2.4: the average pays each agent for its own correctness, which promotes solving alone and then arguing; and in aggregation it recreates the public-goods problem.
2. *Why charge tokens only on success?* Q2.3: otherwise a failing team gains by quitting.
3. *Why does imitation reach only 35%?* Q6.4: no baseline, no cost term, imitates redundant behaviour; the exact split of causes is not measured.
4. *Where would s3 fail in a real system?* Our reading, not tested: tasks where success cannot be checked automatically (the reward needs a verifier), tasks with many more agents (Eq. 4 pressure, all methods fail at 16), and settings where a wrong report is trusted. The paper itself names the last failure.

---

## 9. Try it: check your understanding

> *Interactive widget `grpo-adv` is in the HTML version.*

Questions to answer without looking back:

1. A group has 8 teams, 2 succeed with $f=0.5$ each. Compute $R$ and $A$ for all teams. (Use the advantage widget to check.)
2. Why does the swarm with individual reward do well on exploration and badly on aggregation?
3. At $N=8$ with $q=0.9$, what is $q^{N-1}$? What is the best-of-$N$ rate at $p=0.333$?

(Answers: 1. $R=0.875$ for the two successes, $0$ for the rest; mean $0.219$, std $0.379$; $A=+1.73$ and $-0.577$. 2. Q7.3. 3. $0.9^7=0.478$ and $0.961$.)

---

## Revision bullets

- s3 = one policy, $N$ copies, two tools (`message`, `read_messages`), no roles, no leader, no turn order; asynchronous with 1,024-token chunks.
- Reward $R=S(1-0.25\min(1,f))$: best-of-team success, token cost only on success. Max, not sum or average.
- Advantage: GRPO with the team as the unit, $G=8$ teams per problem, same $A_g$ for every generated token of every member; received messages masked.
- Fair baseline: solo agents with the same trajectories and token allowance, evaluated as best-of-$N$.
- Aggregation: $P\le\min(1,Nq^{N-1})$ falls. Exploration: $1-(1-p)^N$ rises. A rising baseline must be beaten.
- Results: aggregation 93.2 vs 34.9 vs 12.5 at $N=4$; exploration 89.6 vs 80.2 (best-of-4; +9.4, not significant after correction), no communication 70.3.
- Emergent protocol: about 80% one broadcast each, before reading. Individual reward gives the public-goods dilemma.
- Limits: two synthetic tasks, small models, one training run per condition.

## Checks and differences

| Item | Slide says | Paper / code says | Status |
|---|---|---|---|
| arXiv id | 2611.08615 (2026) | 2611.08615 v2, 2 Dec 2026 (page 1 of the PDF) | confirmed |
| Reward formula | $R=S\times(1-0.25\times\text{share})$ | Eq. 1, $\lambda=0.25$ | confirmed |
| Advantage, $G=8$ teams | team-relative, masked messages | Eq. 2, Sec. 3.3, App. D | confirmed |
| 1,024-token chunks, unread counts only | as stated | Sec. 3.1 | confirmed |
| Aggregation bound $N q^{N-1}$ | as stated | Eq. 4 (union bound) | confirmed |
| 391 rooms, 780 moves | as stated | Sec. 4.2, Table 3 (recomputed) | confirmed |
| 93% / 35% / 13% | RQ1 | Table 7: 93.2 / 34.9 / 12.5 | confirmed |
| "Messages off: 19 points" | RQ2 | 19.27 pts, $d_z=2.21$ | confirmed |
| "Over 25× at 8 agents" | RQ3 | abstract says "over 25×"; Sec. 5.3 says "more than twenty times"; exact rates are plotted only | confirmed (ratio 26× is our derivation from Table 9) |
| "4 s3 agents ≈ 6 solo agents" | RQ3 | Sec. 5.3; we compute 5.6 | confirmed |
| Communication "Essential" for aggregation | RQ4 table | no ablation exists; true by construction | corrected (not tested) |
| Shared reward "Helps, not essential" for exploration | RQ4 table | no significant difference (89.6 vs 90.6) | corrected (softer wording) |
| "About 80% broadcast once, before reading" | slide 20 | Sec. 6, Fig. 6 | confirmed |
| "Aggregation success falls fast" | slide 14 | argued by Eq. 4; s3 keeps success to $N=12$ | corrected (only the bound falls) |
| Fixed-design failures ("duplicate work, too many messages") | slide 3 | Sec. 1, citing other papers | confirmed (as the paper's claim about others) |
| s3 beats best-of-$N$ at $N=4$ | slides 17-18 imply a clear win | +9.4 points; not significant after Bonferroni | corrected (nuance) |
| "$L$ includes the final-answer tokens?" | not stated | Eq. 1 uses "total allowance $NL$"; App. A lists 8,192 work + 1,024 final | could not verify |
| Official code | not stated | scalingswarms.com and `KJha02/scalingswarms` hold a project page; no training code found | could not verify |
| Toy public-goods payoffs, $\lambda=0$ behaviour, $N=1$ explanation | not in slides | our reading, not in the paper | our reading |
