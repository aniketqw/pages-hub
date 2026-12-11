# Decoding and sampling: how a language model becomes text (a question-driven lesson)

Deck: `slides/decoding-sampling_decoding-sampling-slides.pdf` (22 slides).
Main sources: the **nucleus-sampling paper** — A. Holtzman, J. Buys, L. Du, M. Forbes, Y. Choi, *The Curious Case of Neural Text Degeneration*, ICLR 2020, arXiv:1904.09751 v2 — and the **authors' own code** (`github.com/ari-holtzman/degen`, file `gen.py`, checked 11 Dec 2026). The other decoding methods on the slides come from their own primary sources: top-k — Fan, Lewis, Dauphin 2018; length normalization — Wu et al. 2016 (GNMT); min-p — Nguyen et al. 2024 (arXiv:2407.01082); repetition penalty — Keskar et al. 2019 (CTRL, arXiv:1909.05858, official `generation.py`); typical sampling — Meister et al. (TACL 2023); contrastive search — Su et al. 2022; mirostat — Basu et al. 2021. The GPT-2 greedy figure (slide 5) is from M. Labonne's post *Decoding Strategies in Large Language Models* (2023), whose figure we downloaded and read.
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*.
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART·E](03-art-e-email-agent.md). Full derivations and proofs: `guide/15-decoding-sampling.md`.

---

## 0. The flow of the deck

One problem drives the whole deck: **at every step the model hands you a probability distribution over ~50,000 tokens, and somebody must pick exactly one.** Who picks, and how, is the decoding rule — and it decides whether the text loops, babbles, or reads like a person.

<svg viewBox="0 0 860 200" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12">
<defs><marker id="ar12" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="8" y="40" width="158" height="100" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="181" y="40" width="158" height="100" rx="10"/></g>
<g stroke="#c92a2a" fill="#ffe9e3"><rect x="354" y="40" width="158" height="100" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="527" y="40" width="158" height="100" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="700" y="40" width="152" height="100" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar12)"><path d="M166,90 L179,90"/><path d="M339,90 L352,90"/><path d="M512,90 L525,90"/><path d="M685,90 L698,90"/></g>
<g text-anchor="middle" fill="#222">
<text x="87" y="60" font-weight="bold">1. Raw material</text><text x="87" y="78">q( v | context ) over</text><text x="87" y="94">all |V| = 50,257 tokens</text><text x="87" y="110">(slide 2)</text><text x="87" y="126">decoding = pick one</text>
<text x="260" y="60" font-weight="bold">2. Maximize</text><text x="260" y="78">greedy, beam search</text><text x="260" y="94">loops, bland, too short</text><text x="260" y="110">(slides 3-11)</text><text x="260" y="126">Table 1: rep 73.66%</text>
<text x="433" y="60" font-weight="bold">3. Sample</text><text x="433" y="78">draw from the full</text><text x="433" y="94">distribution: tail gibberish</text><text x="433" y="110">(slide 12)</text><text x="433" y="126">PPL 22.73 vs human 12.38</text>
<text x="606" y="60" font-weight="bold">4. Shape and cut</text><text x="606" y="78">temperature, top-k,</text><text x="606" y="94">top-p, min-p, rep. penalty</text><text x="606" y="110">(slides 13-19)</text><text x="606" y="126">nucleus HUSE 0.97</text>
<text x="776" y="60" font-weight="bold">5. Measure</text><text x="776" y="78">PPL, Zipf, Self-BLEU,</text><text x="776" y="94">repetition, HUSE</text><text x="776" y="110">(paper Secs 4-6)</text><text x="776" y="126">then pick per task</text>
</g>
<text x="430" y="175" text-anchor="middle" fill="#666">Idea chain: one distribution, two natural mistakes (maximize it, or trust it all), three ways to cut the tail, and five metrics that judge a decoder against human text.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (the decoding problem), 3 (greedy), 6 (myopia), 7 (loops), 8 (beam), 10 (length norm), 11 (beam verdict), 12 (sampling), 13 (temperature), 14 (top-k), 15-16 (nucleus), 17 (min-p), 18 (three cuts), 19 (repetition penalty), 20 (further methods) | full sections with questions |
| EXAMPLE | 4 (greedy example), 5 (real GPT-2), 9 (beam example) | "try it" numbers inside the KEY sections |
| COMPARE | 16 and 18 (peaked vs flat), 21 (which task gets which rule) | tables |
| REFERENCE | 1 (title), 22 (reading list) | listed at the end |

The paper's evaluation machinery (likelihood, Zipf, Self-BLEU, repetition, HUSE — Secs 4-6) is on **no slide**; it gets its own section, because the slides' story ends at "how to cut" while the paper's argument ends at "how we know the cut is right".

### Background box: words you need first

- **Token**: one piece of text the model reads or writes (a word, part of a word, or punctuation). **Vocabulary** $V$: the fixed list of possible tokens; for GPT-2, $\lvert V\rvert = 50{,}257$.
- **Logit** $u_v$: a raw, unnormalized score the model outputs for token $v$. Any constant can be added to all logits without changing the probabilities.
- **Softmax**: the map that turns logits into probabilities: $q(v) = e^{u_v}/\sum_{v'} e^{u_{v'}}$.
- **Argmax**: "the index of the largest value". **Greedy** decoding feeds the argmax token into the next step.
- **Deterministic**: same input gives same output, every run.
- **Beam search**: keep the $B$ (beam width) best partial sequences, not just one.
- **Log-probability**: the sum of $\log q$ along a sequence; products of probabilities become sums, which avoids underflow.
- **Perplexity (PPL)**: $e$ to the power of the average negative log-probability of a text under the model. Lower PPL = the model finds the text more predictable.
- **Entropy** $H$: the average information (surprise) of a distribution, in bits. A sure thing has $H=0$; a uniform lottery has $H=\log_2 n$.
- **Unreliable tail**: the tens of thousands of tokens that each carry a tiny probability but together carry real mass.
- **Renormalization**: after deleting tokens, divide the surviving probabilities by their total so they sum to 1 again.
- **EOS**: the end-of-sequence token; generating it stops the text.
- **KL divergence**: a distance-like number between two distributions; 0 when they are identical.
- **Zipf's law**: word frequency falls off as a power of the frequency rank; the exponent $s$ summarizes vocabulary diversity.
- **Self-BLEU**: BLEU score of each generated text against all other generated texts; lower means the texts are more varied.
- **HUSE**: a combined human and statistical evaluation from Hashimoto et al. 2019: a classifier tries to tell human text from model text using only model probability and human typicality scores.

---

## 1. The raw material: 50,257 probabilities (slide 2)

### Q1.1 What exactly does a language model output?
At each step $t$ the model outputs one logit $u_v$ for every token $v \in V$, and softmax turns them into a distribution. The deck writes it $q_\theta(v \mid y_{\lt t}, x)$: $x$ is the prompt, $y_{\lt t}$ are the tokens generated so far, $\theta$ is the model. The paper writes the same thing as $P(x \mid x_{1:i-1})$ (Sec. 3). The model never chooses a word; it only ever hands over this list.

### Q1.2 How do the steps add up to a whole text?
The chain rule factorizes the sequence (paper Eq. 1):

$$
P(x_{1:m+n}) = \prod_{i=1}^{m+n} P(x_i \mid x_1 \dots x_{i-1}).
$$

Generation walks this product one factor at a time: pick token $y_t$ using $q_\theta(\cdot \mid y_{\lt t}, x)$, append it, repeat. The **decoding rule** is the map from the distribution at step $t$ to the token $y_t$. So a decoder never sees more than one distribution at a time — but as the deck says, everything downstream (greedy, beam, temperature, top-k, top-p) is a different answer to the same question.

### Q1.3 Why is the rule a choice at all? The model was trained well.
Because the training objective (likelihood) and the decoding objective (which text to output) are different things. The paper's opening claim: maximization-based decoding methods "such as beam search lead to degeneration — output text that is bland, incoherent, or gets stuck in repetitive loops" (Abstract). Their three headline results (Abstract): (1) maximization "is an inappropriate decoding objective for open-ended text generation"; (2) the model's distribution has "an unreliable tail which needs to be truncated during generation"; (3) Nucleus Sampling is currently the best available strategy for "long-form text that is both high-quality ... and as diverse as human-written text".

> *Interactive widget `softmax-temp` is in the HTML version.*

**Takeaway:** one distribution per step, one token out. Every remaining slide tunes that pick-and-transform step.

---

## 2. Maximizing: greedy and beam (slides 3-6, 8-10)

### Q2.1 What is greedy decoding? (slide 3)
Output the argmax every step:

$$
y_t = \operatorname{argmax}_{v \in V} q_\theta(v \mid y_{\lt t}, x).
$$

It is deterministic, needs no extra computation, and has no memory of the future: the slide's "no randomness, no lookahead" is exactly right, and no lookahead is where the trouble starts.

### Q2.2 How can "always take the best" end up with a worse text? (slides 4-6)
The deck's weather example (all numbers recomputed). Step 1: **bright** 0.50, **sunny** 0.35, **cold** 0.15. Greedy takes *bright*. Given "bright", step 2: outside 0.50, today 0.30, again 0.20 — sequence probability $0.50 \times 0.50 = 0.2500$. But given "sunny" the continuation is far more confident: outside 0.95 — so *sunny outside* has probability $0.35 \times 0.95 = 0.3325$. Greedy can never reach it: it "locked in bright before ever seeing step 2". Even *cold outside* ($0.15 \times 0.60 = 0.09$) beats greedy's own *bright today*.

> *Interactive widget `dec-tree` is in the HTML version.*

Read the widget: greedy is optimal only while $0.35 \times P(\text{outside} \mid \text{sunny}) \ge 0.25$, i.e. $P(\text{outside} \mid \text{sunny}) \ge 0.25/0.35 = 0.7143$. Myopia is not a bug in one example; it is structural ("what's best right now?" ignores "what leads to the best overall sequence?").

### Q2.3 Does a real model behave this way? (slide 5)
Yes — this is GPT-2 greedy-decoding "I have a dream" from Labonne's post (the figure we extracted from the blog page; the slide's numbers are verified): the greedy chain is " of → being → a → doctor → ." with per-token probabilities ** of** 15.20%, **being** 9.68%, **a** 30.59%, **doctor** 2.86%, **.** 22.93%. Greedy commits to each step's top token even when the top token itself is barely probable (2.86%!). The blog's beam search (2 beams) on the same prompt then finds "I have a dream. I have a dream" — a **higher** sequence score (−0.69 vs greedy path −1.16) that is also repetitive. Higher probability is not quality; remember that result, it is the paper's whole point.

### Q2.4 What is beam search, and why does it fix Q2.2? (slides 8-9)
Keep the $B$ best partial sequences ranked by total log-probability $\sum_t \log q_\theta(y_t \mid y_{\lt t},x)$; every step, extend all of them by every token and keep the top $B$ of the $B \times \lvert V\rvert$ candidates; return the best when all beams end. The slide's 4 steps say exactly this, and its warning is exact: $B=1$ *is* greedy, because "there is only ever one sequence to keep".
On the example with $B=2$ (slide 9): step 1 prunes cold (0.15); step 2, over the kept candidates, ranks *sunny outside* 0.3325 first and *bright outside* 0.2500 second. Beam keeps sunny alive across the step boundary and returns the global optimum 0.3325. All 9 sequences, recomputed: sunny outside 0.3325, bright outside 0.2500, bright today 0.1500, bright again 0.1000, cold outside 0.0900, cold today 0.0375, cold again 0.0225, sunny today 0.0105, sunny again 0.0070.

### Q2.5 Why do beams compare raw log-probabilities unfairly? (slide 10)
Each extra token multiplies in one more factor in $[0,1]$, so long sequences lose on raw probability even when they are more confident per token. Wu et al. 2016 (GNMT) instead score

$$
s(Y) = \frac{\log P(Y \mid X)}{lp(Y)}, \qquad lp(Y) = \frac{(5 + \lvert Y\rvert)^{\alpha}}{(5+1)^{\alpha}}.
$$

The slide's worked pair, recomputed with $\alpha = 0.6$: A = two tokens at 0.60 gives $\log P = -1.0217$, $lp = 1.0969$, $s = -0.9314$; B = four tokens at 0.75 gives $-1.1507$, $lp = 1.2754$, $s = -0.9022$. Raw prefers A ($-1.0217 \gt -1.1507$) purely for being shorter; normalized, B wins ($-0.9022 \gt -0.9314$), as the slide table shows. Two small corrections to the slide: (a) GNMT's full score is $s(Y,X) = \log P(Y\mid X)/lp(Y) + cp(X;Y)$ and includes a **coverage penalty** term; (b) the paper states "$\alpha \in [0.6-0.7]$ was usually found to be best" — the deck's "$\alpha \in (0,1)$" (slide body) is the allowed formula range, the deck's table ($\alpha = 0.6$) is the example value.

### Q2.6 If beams are not enough, why not search for the exact best sequence?
Two reasons. (a) It is not computable: exact argmax over $50{,}257^{n+1}$ sequences is intractable for recurrent nets and Transformers (paper, Sec. 3, citing Chen et al. 2018). (b) It would not help: even exact search prefers the low-probability trap. Toy from the guide (recomputed): after the context, EOS has probability 0.3 ($\log = -1.2040$) but a 10-token continuation has probability $0.6 \times 0.85^9 \times 0.5 = 0.0695$ ($\log = -2.6666$): exact MAP decoding outputs the **empty continuation**. Dividing by length ($-0.2424$ per token) flips the choice; GNMT's $lp(11) = 1.8013$ does not ($s = -1.4804$ still loses to $-1.2040$). This is the paper's Fig. 10 in miniature — that is the next section.

---

## 3. Why maximization degenerates (slides 7 and 11)

### Q3.1 What did the paper measure about loops? (slide 7)
Repetition is **self-reinforcing**. Paper Fig. 4: the probability of "I don't know." climbs with each repetition, from about 0.4 toward 1.0. Caption (quoted on the slide): "The probability of a repeated phrase increases with each repetition, creating a positive feedback loop. We found this effect to hold for the vast majority of phrases we tested, regardless of phrase length or if the phrases were sampled randomly rather than taken from human text." The slide's quote is accurate.

> *Interactive widget `dec-loop` is in the HTML version.*

Why argmax cannot escape: once the repeat token tops the list, the next input is the same context plus one more repeat — so it tops the list again. Argmax is a deterministic map; a state that regenerates itself is a **fixed point**, and the decoder is stuck forever. (The rising curve in the widget is our calibration of Fig. 4's endpoints; the paper gives the picture, not a formula.) This is measured, not just illustrated: greedy loops in **73.66%** of generations and beam $b=16$ in **28.94%**, against **0.28%** for human text (Table 1).

### Q3.2 What does widening the beam do? (slide 11, first half)
Three measured effects, all bad or neutral:

| Effect | Paper evidence | Recomputed / note |
|---|---|---|
| More search finds emptier text | Fig. 1 caption: with $b \ge 64$, GPT-2 Large and XL "prefer to stop generating immediately" | length bias: the empty continuation is a single factor $\le 1$; every real continuation is a product of many |
| Length falls with beam width | Fig. 10: average length "goes down linearly with beam width"; distinct trigrams "constant and extremely low" | a *linear* fall, not a plateau |
| Beam repetition is worse than it looks | Fig. 9 caption: beam "becomes less repetitive ... as beam width increases ... largely because average length gets shorter" | shorter text has fewer chances to loop |

### Q3.3 Is beam search failing because the search is bad? (slide 11, second half)
No — and this is the deep part. A **search error** would mean good, high-probability sentences exist and beam failed to find them. The paper asks exactly this (Sec. 4.3) and answers with evidence: natural text has *much lower* per-token probability than beam output (Figs. 2 and 6; PPL 12.38 vs 1.48). "Natural language rarely remains in a high probability zone for multiple consecutive time steps, instead veering into lower-probability but more informative tokens." Why? The conjecture (Sec. 4.3): "Grice's Maxims of Communication ... show that people optimize against stating the obvious. Thus, making every word as predictable as possible will be disfavored." So the **mode of the distribution is the wrong target**, and better models under the same objective stay wrong: "such models are forced to favor the lowest common denominator" (Sec. 4.3). Fixing this by "training larger models or improving neural architectures" is "unlikely".

<svg viewBox="0 0 860 260" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif">
  <defs><marker id="a12b" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>
  <line x1="60" y1="220" x2="820" y2="220" stroke="#333" marker-end="url(#a12b)"/>
  <line x1="60" y1="220" x2="60" y2="24" stroke="#333" marker-end="url(#a12b)"/>
  <text x="440" y="248" text-anchor="middle" font-size="13">timestep t</text>
  <text x="24" y="122" text-anchor="middle" font-size="13" transform="rotate(-90 24 122)">P(token | context)</text>
  <polyline fill="none" stroke="#1971c2" stroke-width="2.5" points="75,80 115,66 155,72 195,60 235,58 275,54 315,52 355,50 395,48 435,48 475,46 515,46 555,44 595,44 635,42 675,42 715,41 755,40 795,39"/>
  <polyline fill="none" stroke="#e8590c" stroke-width="2" points="75,150 95,62 115,196 135,120 155,208 175,76 195,168 215,52 235,186 255,138 275,206 295,70 315,158 335,100 355,214 375,92 395,176 415,62 435,200 455,128 475,86 495,210 515,148 535,66 555,192 575,110 595,214 615,76 635,168 655,96 675,204 695,140 715,62 735,182 755,120 775,196 795,90"/>
  <text x="640" y="34" font-size="13" fill="#1971c2">beam search: high, flat, rising as it loops</text>
  <text x="440" y="238" font-size="13" fill="#e8590c" text-anchor="middle">human: high variance, dips to low-probability informative tokens</text>
</svg>

*(Sketch in the style of the paper's Fig. 2 to make the reading easier — not real data. The real figure plots the per-token probability of beam and human text given the same context.)*

### Q3.4 So where does beam search actually belong?
Where outputs have one right answer. Paper Sec. 2.2 calls translation, data-to-text and summarization **directed generation** ("output is a constrained transformation of the input") and states generation there "is usually performed using beam search; since output is tightly scoped by the input, repetition and genericness are not as problematic". The slide's split (beam for translation/summarization/code; sampling strategies for chat and stories) matches. One slide claim needs correcting: beam search is not "often just as repetitive as greedy" — Table 1 says beam $b=16$ repeats in 28.94% of generations vs greedy's 73.66%. Beam is *less* repetitive than greedy but about **100x too repetitive** next to human 0.28%, and Fig. 9 explains why widened beams look better: their outputs get shorter.

**Takeaway:** maximize → you land on loops and the bland; the problem is the target, not the search.

---

## 4. Sampling, and the unreliable tail (slide 12)

### Q4.1 What does "just sample" mean?
Treat the list as what it is — a probability distribution — and draw:

$$
y_t \sim q_\theta(\cdot \mid y_{\lt t}, x).
$$

A token with probability 0.05 now fires about one run in 20 (slide 12). This immediately breaks the loop above: the repeat no longer has to win every step. On Labonne's own GPT-2 example, top-k sampling produced "I have a dream job and I want to" and nucleus sampling (p=0.5) produced "I have a dream. I'm going to" — repetition gone.

### Q4.2 So why isn't pure sampling the answer?
Because of the **unreliable tail** — "tens of thousands of candidate tokens with relatively low probability that are over-represented in the aggregate" (Sec. 1; the slide's framing sentence). Toy with real numbers (recomputed): $\lvert V\rvert = 50{,}000$; a head of five tokens $0.40, 0.20, 0.10, 0.05, 0.05$ (mass 0.80); the remaining $0.2$ spread evenly over $49{,}995$ tokens — each with probability $0.2/49{,}995 = 4.0 \times 10^{-6}$.

| Quantity | Value |
|---|---|
| one tail token's probability | $4.0 \times 10^{-6}$ |
| expected tail draws in a 200-token generation | $200 \times 0.2 = 40$ |
| P(no tail token in 200 steps) | $0.8^{200} = 4.15 \times 10^{-20}$ |

No single tail token is likely; the tail **as a whole** fires 40 times per generation. And each draw poisons the context for everything after it — Sec. 4.2: the model is "sampling too many unlikely tokens and creating context that makes it difficult to recover the human distribution of text". The result is visible: the paper's Fig. 1 pure-sampling unicorn continuation invents "Bolivian Cavalleros"; Fig. 3 coins the species "umidauda".

> *Interactive widget `dec-tail` is in the HTML version.*

The evaluation numbers agree (Table 1): pure sampling matches human **Zipf** (0.93 vs 0.93) and repetition (0.22% vs 0.28%) but scores its own text at **PPL 22.73** vs human 12.38 — too surprising — and its HUSE is only 0.67. Section 6.2: of the stochastic schemes "the output of full sampling is clearly the hardest to understand".

**Takeaway:** maximize → loops; sample → the tail talks. The fix must keep the head's shape and amputate only the tail.

---

## 5. Temperature: reshape the distribution first (slide 13)

### Q5.1 What is temperature?
Scale the logits before the softmax (paper Eq. 4):

$$
p(x = V_l \mid x_{1:i-1}) = \frac{\exp(u_l / t)}{\sum_{l'} \exp(u_{l'} / t)}.
$$

$T \lt 1$ stretches logit gaps and sharpens; $T \gt 1$ compresses and flattens. Because logits are only defined up to a constant, the same rule in probability form is (our derivation):

$$
q_T(v) = \frac{q_1(v)^{1/T}}{\sum_{v'} q_1(v')^{1/T}},
\qquad \frac{q_T(a)}{q_T(b)} = \exp\!\Big(\frac{u_a - u_b}{T}\Big).
$$

So temperature *raises every probability to the power $1/T$ and renormalizes* — it can never make a token impossible. Three exact facts (our proofs):

1. **Ranking never changes**: the ratio $q_T(a)/q_T(b) \gt 1$ exactly when $u_a \gt u_b$, for any $T \gt 0$. The slide's "temperature never changes the ranking of tokens" is mathematically true.
2. **Limits**: $T \to 0^+$ gives one-hot on the argmax (greedy); $T \to \infty$ gives the uniform distribution. Recomputed at $T = 100$: probs $0.1712, 0.1670, 0.1667, 0.1662, 0.1653, 0.1637$, entropy $2.5848$ vs the maximum $\log_2 6 = 2.5850$ bits.
3. **Entropy rises with T**: $\mathrm{d}H/\mathrm{d}T = \mathrm{Var}_{q_T}(u)/T^3 \ge 0$ (a calculus proof; in `guide/15-decoding-sampling.md`). At $T=1$ on the slide's logits $[3.0, 0.5, 0.3, 0.0, -0.5, -1.5]$, $\mathrm{Var}(u) = 1.3384$ and the derivative matches a numerical check.

### Q5.2 Recomputing the slide's table
Logits $u = [3.0, 0.5, 0.3, 0.0, -0.5, -1.5]$, tokens (France, Europe, the, a, country, Spain); entropy in bits (all recomputed in Python/nodes):

| $T$ | France | Europe | the | a | country | Spain | $H$ (bits) |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.9854 | 0.0066 | 0.0045 | 0.0024 | 0.0009 | 0.0001 | 0.1355 |
| 1.0 | 0.8062 | 0.0662 | 0.0542 | 0.0401 | 0.0243 | 0.0090 | 1.1153 |
| 2.0 | 0.4883 | 0.1399 | 0.1266 | 0.1089 | 0.0848 | 0.0515 | 2.1501 |

All three rows match the slide digit for digit. The slide's reading checks out too: at $T=2$ "the other five tokens together have over half the probability mass" — $1 - 0.4883 = 0.5117$.

### Q5.3 Does temperature kill the tail? (the paper's complaint)
Not well. On the tail toy from Section 4 (logits $\log q$):

| $T$ | tail mass | top-1 prob | note |
|---|---|---|---|
| 1.0 | 0.2000 | 0.4000 | start |
| 0.9 | 0.0691 | 0.4963 | |
| 0.8 | 0.0158 | 0.5637 | |
| 0.77 | 0.0093 | 0.5807 | first $T$ with tail below 1% |
| 0.5 | 0.0000 | 0.7442 | |

Getting the tail under 1% needs $T = 0.77$, and the top token has already moved from 0.4000 to 0.5807 — temperature sharpens **everything**, because it rescales every ratio. Paper evidence that this hurts: Fig. 9 — "sampling with temperatures lower than 0.9 severely increase repetition", and Sec. 3.3 — lowering $t$ "improves generation quality at the cost of decreasing diversity" (Caccia et al. 2018; Hashimoto et al. 2019). Table 1's low-temperature row is the concrete case: top-$k{=}40$ with $t = 0.7$ repeats 8.86% of generations with HUSE 0.08.

### Q5.4 In what order are these steps applied in practice?
Temperature **first**, then truncation, then renormalization, then sampling — confirmed in the authors' `gen.py` (temperature softmax, then top-k/top-p mask, then `div_` renormalization, then `multinomial`) and in the same order in Hugging Face, whose sampled generation applies its warpers in the order: repetition penalty → temperature → top-k → top-p. The slide's "combining methods" paragraph (Section 9) restates this order.

<svg viewBox="0 0 860 250" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif">
  <defs><marker id="a12c" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>
  <text x="230" y="22" text-anchor="middle" font-size="12" fill="#e8590c">reshape (no zeros)</text>
  <text x="665" y="22" text-anchor="middle" font-size="12" fill="#2b8a3e">cut the unreliable tail</text>
  <rect x="10" y="40" width="120" height="62" rx="8" fill="#e7f0ff" stroke="#3b5bdb"/>
  <text x="70" y="66" text-anchor="middle" font-size="13">LM forward</text>
  <text x="70" y="86" text-anchor="middle" font-size="11">logits u (|V|)</text>
  <rect x="170" y="40" width="120" height="62" rx="8" fill="#fff4e6" stroke="#e8590c"/>
  <text x="230" y="66" text-anchor="middle" font-size="13">divide by T</text>
  <text x="230" y="86" text-anchor="middle" font-size="11">T=1 keeps q as-is</text>
  <rect x="330" y="40" width="130" height="62" rx="8" fill="#fff4e6" stroke="#e8590c"/>
  <text x="395" y="66" text-anchor="middle" font-size="13">softmax</text>
  <text x="395" y="86" text-anchor="middle" font-size="11">q over all of V</text>
  <rect x="500" y="40" width="150" height="62" rx="8" fill="#ebfbee" stroke="#2b8a3e"/>
  <text x="575" y="60" text-anchor="middle" font-size="13">truncate</text>
  <text x="575" y="76" text-anchor="middle" font-size="11">top-k: k largest;</text>
  <text x="575" y="92" text-anchor="middle" font-size="11">top-p: mass at least p</text>
  <rect x="690" y="40" width="160" height="62" rx="8" fill="#ebfbee" stroke="#2b8a3e"/>
  <text x="770" y="60" text-anchor="middle" font-size="13">renormalize</text>
  <text x="770" y="76" text-anchor="middle" font-size="11">divide kept probs by</text>
  <text x="770" y="92" text-anchor="middle" font-size="11">kept mass p' (conditioning)</text>
  <line x1="130" y1="71" x2="168" y2="71" stroke="#333" marker-end="url(#a12c)"/>
  <line x1="290" y1="71" x2="328" y2="71" stroke="#333" marker-end="url(#a12c)"/>
  <line x1="460" y1="71" x2="498" y2="71" stroke="#333" marker-end="url(#a12c)"/>
  <line x1="650" y1="71" x2="688" y2="71" stroke="#333" marker-end="url(#a12c)"/>
  <rect x="690" y="160" width="160" height="56" rx="8" fill="#f3f0ff" stroke="#7048e8"/>
  <text x="770" y="182" text-anchor="middle" font-size="13">draw y_t (sample)</text>
  <text x="770" y="202" text-anchor="middle" font-size="11">or argmax = greedy</text>
  <line x1="770" y1="102" x2="770" y2="158" stroke="#333" marker-end="url(#a12c)"/>
  <rect x="330" y="160" width="250" height="56" rx="8" fill="#f8f9fa" stroke="#868e96"/>
  <text x="455" y="182" text-anchor="middle" font-size="13">append y_t to the context</text>
  <text x="455" y="202" text-anchor="middle" font-size="11">repeat until EOS or the length cap</text>
  <line x1="688" y1="188" x2="582" y2="188" stroke="#333" marker-end="url(#a12c)"/>
  <path d="M330,188 L70,188 L70,104" fill="none" stroke="#333" marker-end="url(#a12c)"/>
  <text x="200" y="180" text-anchor="middle" font-size="11">next step t+1</text>
  <text x="430" y="240" text-anchor="middle" font-size="11" fill="#555">T=1 and no truncation = pure sampling; T to 0 = greedy; beam search replaces the last box by a search over B prefixes;</text>
  <text x="430" y="256" text-anchor="middle" font-size="11" fill="#555">Hugging Face runs the repetition penalty before the temperature; the order shown here is the authors' gen.py order.</text>
</svg>

**Takeaway:** temperature reshapes but never amputates; tail surgery requires a hard cut.

---

## 6. Top-k: truncate by count (slides 14 and 16)

### Q6.1 What is top-k? (slide 14)
Keep the $k$ most probable tokens, set the rest to zero, renormalize, sample (Fan, Lewis, Dauphin 2018 — the paper attributes top-k sampling to them in Sec. 1 and Sec. 3.2). Formally the paper defines $V^{(k)}$ as "the set of size k which maximizes $\sum_{x \in V^{(k)}} P(x)$" — the top-$k$ (our proof in `guide/15-decoding-sampling.md`, P1) — and "the distribution is then re-scaled as in equation 3". The slide's formula $q'(v) = q(v)/\sum_{u \in V^{(k)}} q(u)$ is exactly Eq. 3 with the kept set as $V^{(k)}$.
Scale note: GPT-2's published samples used "Top-k random sampling with k = 40" (quoted sentence in Radford et al. 2019), and Holtzman et al.'s Table 1 labels the combination top-$k{=}40$, $t=0.7$ "as is commonly done (Radford et al., 2019; Fan et al., 2018)".

### Q6.2 What went wrong with a fixed k? (slide 16; paper Fig. 5)
Renormalized numbers (recomputed):

| rule | peaked ("capital of ___") | flat ("favorite color ___") |
|---|---|---|
| top-k, $k=3$ | France 0.8701, Europe 0.0714, the 0.0585; kept mass $p' = 0.9266$ | blue 0.3671, red 0.3323, green 0.3006; $p' = 0.5941$ |

Slide 14's table matches; slide 16's verdict matches. The paper's own diagnosis (Sec. 3.2): "the scaling factor $p'$ can vary wildly at each time-step, in contrast to Nucleus Sampling". Two failure modes:

- **Flat context, small k**: yellow (0.1616) is "almost as likely as green (0.1786)" (slide 16) yet is discarded; the model is "at risk of generating bland or generic text" (Sec. 3.2). Extreme version, with $\lvert V\rvert = 50{,}000$: if 200 plausible tokens share mass 0.94 (0.0047 each), then $k = 5$ keeps $p' = 0.0235$ — throwing away 195 *equally good* options, and $\mathrm{KL}(P' \,\|\, P) = -\log p' = 3.7508$ nats per step. On the slide's flat toy ($k = 3$): $-\log 0.5941 = 0.5207$ nats, with no way to bound it.
- **Peaked context, large k**: junk enters and **renormalization boosts it** — dividing by $p' \lt 1$ raises every kept token. "If k is large the top-k vocabulary will include inappropriate candidates which will have their probability of being sampled increased by the renormalization" (Sec. 3.2). On a 50,000-token peaked variant (top token 0.90, four tokens at 0.02, ranks 6-640 sharing 0.015), $k = 5$ keeps $p' = 0.98$ harmlessly, but $k = 640$ keeps $p' = 0.995$ of which the junk (ranks 6-640) is $0.015/0.995 = 1.51\%$ per step — about 3 inadmissible tokens per 200-token generation. Top-p on the same distribution with $p = 0.95$ keeps **4** tokens ($p' = 0.96$), and on the flat-200 variant keeps 192 at $p = 0.9$ — the same Figure 5 contrast in counts.

---

## 7. Nucleus / top-p: truncate by cumulative mass (slides 15-16)

### Q7.1 The exact rule (slide 15; paper Eqs. 2-3)
$V^{(p)} \subset V$ is the **smallest** set with

$$
\sum_{x \in V^{(p)}} P(x \mid x_{1:i-1}) \ge p \qquad \text{(Eq. 2)}
$$

and, with $p' = \sum_{x \in V^{(p)}} P(x \mid x_{1:i-1})$,

$$
P'(x \mid x_{1:i-1}) = \begin{cases} P(x \mid x_{1:i-1})/p' & x \in V^{(p)} \\ 0 & \text{otherwise} \end{cases} \qquad \text{(Eq. 3)}
$$

Two details a first-time reader will ask about. (a) Why is the smallest such set the sorted prefix? Because any set with $m$ elements has mass at most the $m$ largest probabilities; so the first prefix with cumulative mass $\ge p$ needs no more (our proof in the guide, P1). (b) The inequality is $\ge$: **the token that crosses the threshold is kept**. The authors' code enforces exactly this — it marks "cumulative probs > p" for removal and then shifts the mask by one so the crossing token survives (checked in `gen.py`).

### Q7.2 Worked numbers, both distributions (slides 15-16)
Peaked, $p = 0.9$: cumulative $0.8062, 0.8724, \mathbf{0.9266} \ge 0.9$, so the nucleus is {France, Europe, the} — $n = 3$, $p' = 0.9266$, renormalized $0.8701, 0.0714, 0.0585$ — here identical to top-3, as the slide says. "A" (0.0401) is set to $0.0000$, exactly as the slide's last column shows.
Flat, $p = 0.9$: cumulative $0.2181, 0.4155, 0.5941, 0.7557, \mathbf{0.9019} \ge 0.9$: the nucleus is {blue, red, green, yellow, purple} — $n = 5$, renormalized $0.2418, 0.2189, 0.1980, 0.1792, 0.1621$. Orange (0.0980) is cut. (With $p = 0.95$ the nucleus would grab all six — see the caveat in Q7.5.)

> *Interactive widget `dec-truncate` is in the HTML version.*

<svg viewBox="0 0 860 340" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif">
  <text x="210" y="20" text-anchor="middle" font-size="14" font-weight="bold">Peaked: "capital of ___"</text>
  <text x="640" y="20" text-anchor="middle" font-size="14" font-weight="bold">Flat: "favorite color ___"</text>
  <line x1="30" y1="250" x2="400" y2="250" stroke="#333"/>
  <line x1="460" y1="250" x2="830" y2="250" stroke="#333"/>
  <rect x="45" y="48.8" width="40" height="201.6" fill="#51cf66"/>
  <rect x="105" y="233.5" width="40" height="16.6" fill="#51cf66"/>
  <rect x="165" y="236.5" width="40" height="13.6" fill="#51cf66"/>
  <rect x="225" y="240" width="40" height="10" fill="#ffd43b"/>
  <rect x="285" y="243.9" width="40" height="6.1" fill="#ffd43b"/>
  <rect x="345" y="247.8" width="40" height="2.2" fill="#ffd43b"/>
  <text x="65" y="44" text-anchor="middle" font-size="12">.806</text>
  <text x="125" y="228" text-anchor="middle" font-size="12">.066</text>
  <text x="185" y="232" text-anchor="middle" font-size="12">.054</text>
  <text x="245" y="236" text-anchor="middle" font-size="12">.040</text>
  <text x="65" y="268" text-anchor="middle" font-size="12">France</text>
  <text x="125" y="268" text-anchor="middle" font-size="12">Europe</text>
  <text x="185" y="268" text-anchor="middle" font-size="12">the</text>
  <text x="245" y="268" text-anchor="middle" font-size="12">a</text>
  <text x="305" y="268" text-anchor="middle" font-size="12">country</text>
  <text x="365" y="268" text-anchor="middle" font-size="12">Spain</text>
  <rect x="475" y="119.1" width="40" height="130.9" fill="#51cf66"/>
  <rect x="535" y="131.6" width="40" height="118.4" fill="#51cf66"/>
  <rect x="595" y="142.8" width="40" height="107.2" fill="#51cf66"/>
  <rect x="655" y="153" width="40" height="97" fill="#51cf66"/>
  <rect x="715" y="162.3" width="40" height="87.7" fill="#51cf66"/>
  <rect x="775" y="191.2" width="40" height="58.8" fill="#ffd43b"/>
  <text x="495" y="114" text-anchor="middle" font-size="12">.218</text>
  <text x="555" y="126" text-anchor="middle" font-size="12">.197</text>
  <text x="615" y="137" text-anchor="middle" font-size="12">.179</text>
  <text x="675" y="148" text-anchor="middle" font-size="12">.162</text>
  <text x="735" y="157" text-anchor="middle" font-size="12">.146</text>
  <text x="795" y="186" text-anchor="middle" font-size="12">.098</text>
  <text x="495" y="268" text-anchor="middle" font-size="12">blue</text>
  <text x="555" y="268" text-anchor="middle" font-size="12">red</text>
  <text x="615" y="268" text-anchor="middle" font-size="12">green</text>
  <text x="675" y="268" text-anchor="middle" font-size="12">yellow</text>
  <text x="735" y="268" text-anchor="middle" font-size="12">purple</text>
  <text x="795" y="268" text-anchor="middle" font-size="12">orange</text>
  <line x1="215" y1="44" x2="215" y2="255" stroke="#c92a2a" stroke-dasharray="5,4"/>
  <text x="215" y="295" text-anchor="middle" font-size="12" fill="#c92a2a">k=3 cut = p=0.9 cut (cum 0.9266); n = 3</text>
  <line x1="705" y1="100" x2="705" y2="255" stroke="#1971c2" stroke-dasharray="5,4"/>
  <line x1="765" y1="100" x2="765" y2="255" stroke="#c92a2a" stroke-dasharray="5,4"/>
  <text x="640" y="295" text-anchor="middle" font-size="12" fill="#c92a2a">k=3 cut: p' = 0.594 (yellow 0.162 wrongly dropped)</text>
  <text x="640" y="313" text-anchor="middle" font-size="12" fill="#1971c2">p=0.9 cut: n = 5, p' = 0.902</text>
  <text x="795" y="313" text-anchor="middle" font-size="11" fill="#e8890c">yellow = extra kept</text>
</svg>

*(Green = inside the nucleus; gold = kept by top-p but cut by top-k. Vertical scale differs between the two panels so both distributions are readable.)*

### Q7.3 What does "adapts to the confidence region" actually pin down?
This is the whole design argument, and it is an accounting identity. Nucleus pins the **mass**: the kept mass satisfies $p \le p' \lt p + q_{(n^\star)}$ (the crossing token adds at most one token's worth), so the **count** must move with the shape of the distribution — 3 tokens on the peaked toy, 5 on the flat one, thousands when the peak is barely above the tail. Top-k pins the **count** and lets the kept mass drift over $[0,1]$ — 0.9266 vs 0.5941 on the two toys above, and 0.0235 vs 0.94 on the 50k variants in the guide. Paper's phrasing (Sec. 3.2): "the number of candidates considered rises and falls dynamically, corresponding to the changes in the model's confidence region over the vocabulary which top-k sampling fails to capture for any one choice of k."

### Q7.4 What does truncation cost, exactly?
Renormalization is conditioning on the kept set: $P'(x) = P(x \mid x \in S)$. The per-step distortion in the forward direction is exactly (our proof):

$$
\mathrm{KL}(P' \,\|\, P) = \sum_{x \in S} \frac{P(x)}{p'} \log \frac{1}{p'} = -\log p'.
$$

Nucleus holds $p' \le p + q_{(n^\star)}$, so its per-step distortion is at most about $-\log p$: 0.1054 nats at $p = 0.9$, 0.0513 nats at $p = 0.95$. Top-k has **no** such bound (0.5207 nats on the flat $k=3$ toy above; 3.75 nats in the guide's 50k example at $k=5$). The backward direction is brutal: $\mathrm{KL}(P \,\|\, P') = \infty$ because $P'$ assigns probability 0 to tokens $P$ can produce — which is exactly why likelihood-based evaluation broke on truncated samplers (Section 10.3, HUSE).

### Q7.5 Which p matches human text, and what breaks at the edges?
- Fig. 8's sweep: the usual range $p \in [0.9, 1)$ "closely match[es] the human distribution of text" — while common temperatures $t \in [0.5, 1]$ and $k \in [1, 100]$ give *high* self-similarity (less diverse than human). Hugging Face's own docs say the same thing in practice terms: "In practice, LLMs use `top_p` in the 0.9-0.95 range."
- Setting $p$ very low over-truncates: when $p \le q_{(1)}$ the nucleus is one token, i.e. **greedy**, and the Fig. 4 loop is back (paper, Sec. 5.3: low parameters "over-truncate, mimicking greedy search"; Fig. 9 shows every stochastic method repeating when its parameter is too small).
- Setting $p$ **above** the head's mass reaches into the tail: on the tail toy, $p = 0.95 \gt$ head mass 0.80 gives a nucleus of 37,502 tokens; at $p = 0.9$ it is 25,003. Nucleus is not magic — choose $p$ below the plausible mass.
- Table 1's operating point: $p = 0.95$ on real GPT-2 distributions: PPL 13.13 (human 12.38), Zipf 0.95 (0.93), Self-BLEU4 0.32 (0.31), repetition 0.36% (0.28%), HUSE 0.97 — best on every human-anchored column except its own repetition, which is close but not the minimum (see Section 10).

**Takeaway:** top-k fixes the count and lets mass drift; top-p fixes the mass and lets the count drift; only the second bounds the per-step KL.

---

## 8. Min-p and the repetition penalty (slides 17-19)

### Q8.1 What is min-p sampling? (slide 17)
Scale the cutoff by the model's own peak (Nguyen et al. 2024, "Min-p Sampling"; verified against the paper): with $p_{\text{base}} \in (0,1]$,

$$
p_{\text{scaled}} = p_{\text{base}} \times p_{\max}, \qquad \text{keep } v \text{ with } q(v) \ge p_{\text{scaled}}.
$$

The slide's numbers, recomputed: peaked distribution — threshold $0.10 \times 0.8062 = 0.0806$ (actual $0.08062$), only **France** (0.8062) survives since Europe is 0.0662; flat distribution — threshold $0.10 \times 0.2181 = 0.0218$, **all six** tokens survive. The paper recommends $p_{\text{base}}$ "between 0.05 to 0.1" — matching the slide's "typically 0.05-0.1". Min-p and top-p both adapt, but from different quantities: top-p counts down a cumulative sum; min-p scales a single reference (the peak) — cheap and stable, but it can keep a token that top-p would drop when the peak is small, and vice versa.

### Q8.2 Three truncation rules, one table (slide 18)

| rule | knob pinned | peaked | flat | failure |
|---|---|---|---|---|
| top-k | count ($k$) | 3 tokens, $p' = 0.9266$ | 3 tokens, $p' = 0.5941$ | cuts good tokens on flat; admits and boosts junk on peaked for large $k$ |
| top-p | mass ($p$) | 3 tokens, $p' = 0.9266$ | 5 tokens, $p' = 0.9019$ | if $p \gt$ plausible mass it reaches into the tail |
| min-p | peak-scaled threshold | 1 token ($p' = 0.8062$) | 6 tokens ($p' = 0.9999$) | very aggressive when confident; very permissive when unsure |

Slide 18's table matches on kept counts. All three rules exist for the slide's stated reason: "how many tokens are actually plausible changes at every single step" — the fixed-count knob is the one that cannot follow.

### Q8.3 What is the repetition penalty? (slide 19)
CTRL (Keskar et al. 2019) discounts already-generated tokens at the logit level, before the softmax (verified against the paper and its official `generation.py`):

$$
q_i = \operatorname{softmax}_i\!\big(x_j / (T \cdot I(j \in g))\big), \qquad I(c) = \begin{cases} \theta \gt 1 & c \text{ true} \\ 1 & \text{else} \end{cases}
$$

Slide 19's example, recomputed exactly: logits $\text{the} = 1.2$, $\text{cat} = 0.8$, $\text{sat} = 2.0$, $\text{again} = 0.3$ give $0.2324, 0.1558, 0.5173, 0.0945$; dividing **cat**'s logit by $\theta = 1.5$ ($0.8 \to 0.5333$) gives $0.2412, 0.1238, 0.5369, 0.0981$ — the slide's "drops from 15.58% to 12.38%". Implementation details worth knowing (verified in the CTRL code and Hugging Face): CTRL's released code divides the logit of each already-generated token once (newlines skipped) with default $\theta = 1.2$; Hugging Face's implementation divides positive logits but **multiplies** negative ones (plain division on a negative logit would *raise* that token's probability: $-0.8/1.5 = -0.533 \gt -0.8$), and by default it penalizes tokens from the prompt as well, not only the generation.
Caveat: the penalty treats the symptom (which tokens repeat), not the cause (that the model's confidence climbs on each repeat — Fig. 4); it is a per-token nudge, not a loop-breaker, and it distorts the head the same way temperature does, just token-by-token.

---

## 9. Beyond the standard toolkit (slide 20)

One verified line for each, from the method papers themselves:

- **Typical sampling** (Meister, Pimentel, Wiher, Cotterell; arXiv 2022, TACL 2023 — the slide says 2022, the reading list 2023; both correct): pick tokens whose information content $-\log p(y \mid y_{\lt t})$ is close to the conditional entropy $H(Y_t \mid y_{\lt t})$ — the paper's objective minimizes $\sum_{y \in \mathcal{C}'(y_{\lt t})} \lvert H(Y_t\mid y_{\lt t}) + \log p(y\mid y_{\lt t})\rvert$ subject to cumulative mass $\ge \tau$. Motivation matches nucleus: avoid the too-predictable and the too-surprising.
- **Contrastive search** (Su et al., NeurIPS 2022; verified): among the top-$k$ candidates pick $x_t = \operatorname{argmax}_{v \in V^{(k)}} \big( (1-\alpha)\, p(v \mid w_{\lt t}) - \alpha \max_j s(h_v, h_{x_j}) \big)$, where $s$ is cosine similarity between the candidate's hidden state and the previous tokens' hidden states and $\alpha$ "regulates the importance of these two components" (confidence vs a degeneration penalty that directly punishes near-repeats).
- **Mirostat** (Basu et al., ICLR 2021; verified): "actively controls the generative process to maintain the perplexity" near a user-set target, by updating a control threshold $\mu \leftarrow \mu - \eta e$ from the observed surprise error — a feedback controller over truncation. It advertises avoiding both "boredom traps" (repetition) and "confusion traps" (incoherence) — the same two failure modes Table 1 measures.
- **Combining methods** (slide 20, last bullet): "reshape with temperature, truncate the tail with top-k and/or top-p, then sample" — confirmed as the actual order in Holtzman's `gen.py` and in Hugging Face's processor list (repetition penalty first, then temperature, top-k, top-p).

None of these replaces the argument; they re-parameterize the same "where to cut" decision by entropy, by representation similarity, by feedback control, or by stacking the knobs.

---

## 10. How the paper knows: matching the human distribution (paper Secs 4-6; no slides)

This is where the slides end and the paper begins: how do you *measure* which decoder is best?

### Q10.1 What exactly was run?
GPT-2 Large trained on WebText (Sec. 4.1; the paper says "762M parameters" in Sec. 4.1 but 774M in Fig. 1's caption; OpenAI's model card says **774M** — a paper typo, either way the same model). 5,000 text passages per method, each conditioned on a held-out WebText paragraph of 1-40 tokens, stopping at end-of-document or 200 tokens. Code and generations public (`github.com/ari-holtzman/degen`). Methods compared: greedy; beam $b = 16$ (plus widths in figures); stochastic beam $b=16$ (Gumbel top-k, confirmed in `gen.py`); pure sampling; temperature $t \in [0.1, 1.0]$; top-$k \in [5, 20480]$ at $t = 1.0$ and $t = 0.7$; nucleus $p$ from 0.1 to $0.99995\ldots$ (sweep values from Figs. 8-9 x-axes). No trained model was changed anywhere: the decoder is the only variable.

### Q10.2 The five metrics, precisely

| Metric | Definition (paper's own) | Direction |
|---|---|---|
| Perplexity of generated text | scored by the generating model: $\mathrm{PPL} = \exp(-\frac{1}{N}\sum_t \log q_\theta(y_t \mid \cdot))$; $1/\mathrm{PPL}$ is the geometric-mean token probability | closest to **human** wins, not lowest |
| Zipf coefficient | $\text{freq}(r) \propto r^{-s}$; $s = 1$ ideal; larger = vocabulary concentrated on few words | closest to human (0.93) |
| Self-BLEU | BLEU of each of 1,000 sampled generations against the other 4,999 (Sec. 5.2) | closest to human (0.31), lower = more diverse |
| Repetition % | "A phrase (minimum length 2) is considered a repetition when it repeats at least three times at the end of the generation", within the first 200 tokens (Fig. 9) | closest to human (0.28%) |
| HUSE | a discriminator on two features only — model probability + human typicality judgements (Sec. 6.1) | **higher is better** |

Why "closest to human, not lowest"? Greedy's PPL of 1.50 means each token has geometric-mean probability $1/1.50 = 0.667$ — near-certainty at every step — and its text loops 73.66% of the time. Human text lives at $1/12.38 = 0.0808$ (recomputed: also $\ln 12.38 = 2.516$ mean nats per token).

### Q10.3 The scoreboard (Table 1, all values verified against arXiv v2; $1/\mathrm{PPL}$ recomputed)

| Method | PPL | 1/PPL | Self-BLEU4 | Zipf | Rep % | HUSE |
|---|---|---|---|---|---|---|
| Human | 12.38 | 0.0808 | 0.31 | 0.93 | 0.28 | - |
| Greedy | 1.50 | 0.6667 | 0.50 | 1.00 | 73.66 | - |
| Beam, b=16 | 1.48 | 0.6757 | 0.44 | 0.94 | 28.94 | - |
| Stochastic beam, b=16 | 19.20 | 0.0521 | 0.28 | 0.91 | 0.32 | - |
| Pure sampling | 22.73 | 0.0440 | 0.28 | 0.93 | 0.22 | 0.67 |
| Sampling, t=0.9 | 10.25 | 0.0976 | 0.35 | 0.96 | 0.66 | 0.79 |
| Top-k=40 | 6.88 | 0.1453 | 0.39 | 0.96 | 0.78 | 0.19 |
| Top-k=640 | 13.82 | 0.0724 | 0.32 | 0.96 | 0.28 | 0.94 |
| Top-k=40, t=0.7 | 3.48 | 0.2874 | 0.44 | 1.00 | 8.86 | 0.08 |
| **Nucleus p=0.95** | **13.13** | **0.0762** | **0.32** | **0.95** | 0.36 | **0.97** |

How to read it (recomputed distances):

- **Maximization fails everywhere**: greedy PPL 1.50 (distance 10.88 from human) + 73.66% loops; beam $b=16$ PPL 1.48 + 28.94% loops. Stochastic beam fixes the statistics (PPL 19.20, rep 0.32%) but is "19.20 vs 12.38" too surprising and lands 0.91 Zipf.
- **Pure sampling fails on likelihood**: Zipf and repetition look human, but PPL 22.73 (distance 10.35) and HUSE 0.67.
- **Temperature**: $t = 0.9$ is the best practical setting (PPL 10.25, distance 2.13; HUSE 0.79), but Fig. 9 shows that anything below $t = 0.9$ "severely" repeats the way greedy does.
- **Top-k**: matching the numbers takes unrealistic $k$ — $k = 640$ hits PPL 13.82/Zipf 0.96/HUSE 0.94, close to nucleus but "rarely used in practice" (Sec. 5.2), with incoherent jumps (Fig. 3); the practical $k=40$ distorts PPL (6.88) or loops at $t=0.7$ (8.86%, HUSE 0.08).
- **Nucleus $p=0.95$** is closest to human on PPL (distance 0.75), Zipf (0.02) and Self-BLEU (0.01), within 0.08 points of human repetition, and best HUSE (0.97). Its repetition 0.36% is *not* the minimum among stochastic methods (pure sampling 0.22%, top-k=640 0.28%) — the paper wins by being closest on the **combination**, not first on every single column.

> *Interactive widget `dec-metrics` is in the HTML version.*

### Q10.4 The parameter sweeps are the paper's "ablations"

| Sweep | Question it answers | Finding |
|---|---|---|
| beam width (Figs. 6, 10) | is the failure a search error? | conditional PPL falls with width; length falls linearly; $b\ge64$ outputs end immediately — wider search is not better text |
| temperature (Figs. 6, 8, 9) | can shaping alone match human? | $t \approx 0.9$ approaches human PPL but common $t \in [0.5,1]$ is high self-similarity; $t \lt 0.9$ "severely" repeats |
| $k$ at $t=1$ and $t=0.7$ (Fig. 8) | can a fixed count match human? | only very high $k$ matches, and those settings face "coherency issues" (Fig. 6 caption) |
| $p$ (Figs. 8, 9) | does the mass knob hold? | $p \in [0.9, 1)$ matches human; low $p$ over-truncates toward greedy |

### Q10.5 HUSE, precisely — and why it needed surgery
Sec. 6.1: statistical metrics "are unable to measure the coherence of generated text properly", but pure human evaluation ignores diversity, so HUSE (Hashimoto et al. 2019) trains a discriminator on **two features only**: the model's probability for the text and human judgements of typicality. Setup (paper's numbers): 200 generations per method, 20 annotations each from 20 annotators — "4000 annotations per a decoding scheme"; a KNN classifier with $k = 13$ "which we found led to the higher accuracy in discrimination". HUSE is high when the classifier **cannot** tell human from model text.
The surgery: truncated samplers give probability 0 to most tokens, so human text scores near-0 probability and the task becomes trivial — "Initial exploration of applying HUSE directly led to top-k and Nucleus Sampling receiving scores of nearly 0 ... As a proxy, when generating the text used to compute HUSE, we interpolate (with mass 0.1) the original probability distribution" — confirmed in `gen.py`: the generated text is sampled from $0.9 \times P'_{\text{truncated}} + 0.1 \times P_{\text{original}}$ (the `-m` flag; the mixed-in original is the untempered distribution). This is Table 1's caption too. It is a **proxy**, and it is the honest reason the backward KL $\mathrm{KL}(P \,\|\, P') = \infty$ matters in practice: likelihood-based evaluation cannot score hard truncation directly.

### Q10.6 Design tradeoffs and limitations (paper's own + stated in text)
- Statistical metrics cannot see coherence (Sec. 6.1) — hence HUSE; but HUSE for truncated samplers is itself a smoothed proxy.
- Nucleus output "isn't perfect — the model appears to confuse whales with birds" (Sec. 6.2): truncation does not fix the model, only its sampling.
- One model family (GPT-2) and open-ended generation only. The paper itself notes that in directed generation "repetition and genericness are not as problematic" (Sec. 2.2) — beam remains standard there, and later work (Stahlberg & Byrne 2019) found even *exact* search degeneration in NMT, which supports the "mode is the wrong target" reading.
- Future work (Sec. 7): "dynamically characterize this region of confidence and include a more semantic utility function to guide the decoding process."
- Training-time complements: unlikelihood training (Welleck et al. 2020, cited in Sec. 2) attacks the same problem at the loss, not at the decoder; the paper expected combinations.
- A small reading note: Eq. 4's denominator in the paper prints "$\exp(u'_{l'} / t)$" where the numerator of the softmax should just sum $u_{l'}$ — a typo; the slide writes the standard form.

**Takeaway:** the paper's claim is not "nucleus wins one metric"; it is "nucleus is the only method that sits close to the human distribution on every measured axis at a practical parameter value".

---

## 11. Which strategy for which task? (slide 21)

| Task wants... | Examples | Typical choice | Why this works |
|---|---|---|---|
| one (or few) right outputs | translation, summarization, code | beam search, often with length normalization | directed generation: output "tightly scoped by the input" (Sec. 2.2); repetition not the main risk |
| many equally valid outputs | chat, stories, brainstorming | temperature + top-k and/or top-p (or min-p) | sampling gives diversity; truncation keeps the tail out of the text |
| exact reproducibility | debugging, evaluation runs | greedy | deterministic by construction |

The slide's table is standard practice; the paper directly supports line 1 (Sec. 2.2, beam "usually" for directed generation) and the framework default for line 2 (Hugging Face: "In practice, LLMs use `top_p` in the 0.9-0.95 range"). Line 3 is common practice rather than a paper claim — and carries a caveat: it is *not fully* reproducible across hardware; nondeterministic GPU kernels can flip near-ties even under greedy decoding (practice note; could not verify a primary source).

**One connection to the RL lessons** (not in this paper; see `guide/15-decoding-sampling.md` Sec. RL and guide chapters 30-31): GRPO rollouts are decoded with exactly these knobs. If all $G$ samples of a group get the same reward, every advantage is 0 and the prompt teaches nothing; with success probability $p$, $P(\text{all same}) = p^G + (1-p)^G$. In a toy where the correct answer's logit is 1.0 and a wrong one's is 2.0 (the model currently prefers wrong), $p_{\text{correct}}(T) = \sigma((1-2)/T)$ gives $P(\text{zero-signal}) = 0.9477$ at $T=0.2$ but $0.0816$ at $T=1.0$ (recomputed) — the RL counterpart of "greedy cannot escape the loop": temperature buys the entropy that exploration needs.

---

## 12. Reading list (slide 22)

- Holtzman, Buys, Du, Forbes, Choi — *The Curious Case of Neural Text Degeneration*, ICLR 2020 (arXiv:1904.09751): the paper for this lesson, plus code/genery at `github.com/ari-holtzman/degen`.
- Fan, Lewis, Dauphin — *Hierarchical Neural Story Generation*, ACL 2018: introduces top-k sampling.
- Wu et al. — *Google's Neural Machine Translation System* (GNMT): the beam length-normalization formula (with the coverage penalty the slide leaves out).
- Nguyen et al. — *Min-p Sampling for Creative and Coherent LLM Outputs*, 2024 (arXiv:2407.01082).
- Meister, Pimentel, Wiher, Cotterell — *Locally Typical Sampling*, TACL 2023 (arXiv 2022).
- Keskar et al. — *CTRL* (2019): the repetition penalty (paper formula + official `generation.py`).
- Su et al. — *A Contrastive Framework for Neural Text Generation*, NeurIPS 2022: contrastive search.
- Basu et al. — *Mirostat*, ICLR 2021: perplexity-controlled decoding.
- von Platen — *How to generate text* (Hugging Face blog) — and M. Labonne — *Decoding Strategies in Large Language Models* (2023), the source of slide 5's real GPT-2 figure.

Slides 1 and 22 are answered here; slides 16 and 21 became the comparison tables above.

---

## Revision bullets

- The model outputs a logit per token and softmax turns them into $q_\theta(v \mid y_{\lt t}, x)$; a decoder picks one token per step (Eq. 1 chain rule). GPT-2: $\lvert V\rvert = 50{,}257$.
- Greedy = argmax; myopic: weather example — bright outside 0.25 vs sunny outside 0.3325; greedy optimal only while $P(\text{outside}\mid\text{sunny}) \ge 0.7143$. Real GPT-2 on "I have a dream": of 15.20%, being 9.68%, a 30.59%, doctor 2.86%, . 22.93%.
- Beam: keep top $B$ by log-probability; $B=1$ = greedy; $B=2$ finds 0.3325. GNMT length penalty $s = \log P / lp$, $lp = ((5+\lvert Y\rvert)/6)^\alpha$, $\alpha \in [0.6,0.7]$ (plus a coverage penalty the slide omits).
- Maximization degenerates: Fig. 4 feedback loop (0.4 → 1.0, "vast majority of phrases"); argmax cannot leave a fixed point; $b \ge 64$ outputs stop immediately; human text is *not* the mode (PPL 12.38 vs beam 1.48; Grice's maxims conjecture; "lowest common denominator").
- Pure sampling: tail is "over-represented in the aggregate" — 20% tail mass → about 40 tail draws per 200 tokens, $P(\text{none}) = 0.8^{200} = 4.2\times10^{-20}$; PPL 22.73, HUSE 0.67 (Table 1), "umidauda" gibberish.
- Temperature (Eq. 4): $q_T \propto q^{1/T}$; ranking invariant; $T\to0$ = greedy, $T\to\infty$ = uniform; $\mathrm{d}H/\mathrm{d}T = \mathrm{Var}_{q_T}(u)/T^3 \ge 0$; slide table rows (0.9854/0.8062/0.4883 for France) verified. Kills the tail only by sharpening the head (first $T$ under 1% tail = 0.77 in the toy; top-1 rises 0.40 → 0.58); $t \lt 0.9$ "severely" repeats.
- Top-k (Fan et al. 2018): keep the $k$ largest, renormalize $q/p'$. $p'$ "can vary wildly": 0.9266 (peaked, $k=3$) vs 0.5941 (flat) vs 0.0235 (200 plausible tokens, $k=5$). $k=40$ is the GPT-2 convention; matching human statistics needs $k \approx 640$ — "rarely used in practice".
- Nucleus (Eqs. 2-3): smallest set with mass $\ge p$ (the crossing token is kept; `gen.py` shifts the mask); $p' \in [p, p + q_{(n^\star)})$; count adapts (3 vs 5 on the two toys). Truncation cost exactly $\mathrm{KL}(P'\|P) = -\log p'$ — capped at $-\log p$ (0.0513 nats at $p=0.95$); $\mathrm{KL}(P\|P') = \infty$ (why HUSE needed interpolation). Usual range $p \in [0.9, 1)$; low $p$ mimics greedy; $p$ above the plausible head mass reaches into the tail $(n = 25{,}003$ at $p=0.9$ on the 50k toy$)$.
- Min-p: keep $q(v) \ge p_{\text{base}} \cdot p_{\max}$; recommended $p_{\text{base}} \in [0.05, 0.1]$; thresholds 0.0806 (peaked, France only) and 0.0218 (flat, all six).
- Repetition penalty (CTRL): $q_i = \mathrm{softmax}(x_i/(T \cdot I_i))$, $I_i = \theta$ for used tokens; slide numbers verified (cat 0.1558 → 0.1238 at $\theta=1.5$); CTRL's code divides once per used token (default 1.2); HF divides positive logits, multiplies negative ones, includes the prompt.
- Combining order (both official sources): repetition penalty → temperature → top-k → top-p → renormalize → sample.
- Typical sampling: minimize $|{-\log p(y)} - H|$ under mass $\tau$. Contrastive search: $(1-\alpha) p(v) - \alpha \max_j \cos(h_v, h_j)$. Mirostat: controller $\mu \leftarrow \mu - \eta e$ holding perplexity at a target; avoids "bored" and "confused" traps.
- Table 1 (GPT-2 Large, 5,000 passages, ≤200 tokens, 1-40-token WebText contexts): Human 12.38 / 0.31 / 0.93 / 0.28%; Greedy 1.50, rep 73.66%; Beam16 1.48, rep 28.94%; Stochastic beam 19.20; Pure 22.73, HUSE 0.67; t=0.9 10.25, HUSE 0.79; k=40 6.88 (each token 0.145 probable — too predictable), k=40 t=0.7 3.48, rep 8.86, HUSE 0.08; k=640 13.82, HUSE 0.94; **Nucleus 0.95: 13.13 / 0.32 / 0.95 / 0.36% / HUSE 0.97 — closest to human on PPL/Zipf/Self-BLEU, best HUSE; repetition 0.36% is not the minimum (pure 0.22%).**
- HUSE: KNN $k=13$ on (model probability, human typicality); 200 generations × 20 annotators = 4,000 annotations per method; for truncated samplers the text is sampled from $0.9 P' + 0.1 P$ (proxy).
- Task routing: beam for directed generation (MT, summarization, code); temperature + top-k/top-p for open-ended; greedy for (mostly-)reproducible runs.
- RL rollouts: GRPO needs group reward spread; $P(\text{zero-signal}) = p^G + (1-p)^G$; too-low $T$ wastes groups (0.9477 at $T=0.2$ vs 0.0816 at $T=1$ in the 2-answer toy).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code / primary source says | Status |
|---|---|---|---|
| Slide 5 GPT-2 greedy probabilities | "of" 15.20%, "doctor" 2.86% | Labonne's post, figure extracted from the page: of 15.20%, being 9.68%, a 30.59%, doctor 2.86%, . 22.93% (the post's prose also rounds " of" to 17%) | confirmed |
| Slide 7 loop quote | as quoted | Fig. 4 caption matches | confirmed |
| Slide 9 beam result | B=2 returns 0.3325 | recomputed: all 9 sequences sorted; 0.3325 first (sunny outside) | confirmed |
| Slide 10 length norm | $s(Y) = \log P / lp$, $\alpha \in (0,1)$, "[0.6,0.7] best" | GNMT: $s(Y,X) = \log P(Y\mid X)/lp(Y) + cp(X;Y)$; "$\alpha \in [0.6-0.7]$ was usually found to be best" | slide incomplete: coverage penalty omitted; α range confirmed |
| Slide 11 "beam often just as repetitive as greedy" | claim | Table 1: beam 28.94% vs greedy 73.66% vs human 0.28% — less than greedy, ≈100x human | corrected |
| Slide 11 beam for directed tasks | translation/summarization | Sec. 2.2 supports (with the caveat of Koehn & Knowles 2017, Stahlberg & Byrne 2019) | confirmed |
| Slide 13 temperature table | rows T=0.5/1/2 | recomputed, digits match; entropy column added here | confirmed |
| Slide 13 "never changes the ranking" | stated | true as a math fact (our proof; not stated in the paper) | confirmed (our reading) |
| Slide 14/15/16 truncation numbers | renormalized tables | recomputed: 0.8701/0.0714/0.0585 (peaked), 0.3671/0.3323/0.3006 (flat k=3), flat top-p n=5, p'=0.9019 | confirmed |
| Slide 15 "≥ 0.90 stop here" | cumulative row 0.9266 | Eq. 2 is ≥; `gen.py` keeps the crossing token by shifting the removal mask | confirmed |
| Slide 17 min-p rule + defaults | threshold = 0.1 × peak, "typically 0.05-0.1" | Nguyen et al. 2024: $p_{\text{scaled}} = p_{\text{base}} \times p_{\text{max}}$, keep $q(v) \ge p_{\text{scaled}}$; recommend p_base 0.05-0.1 | confirmed |
| Slide 19 repetition penalty | divide logit of "cat" by 1.5; 0.1558 → 0.1238 | recomputed exactly; CTRL Eq. in Sec. 4.1 matches; official code: plain division, default 1.2, once per used token; HF adds the sign rule (divide positive, multiply negative) and includes prompt tokens | confirmed; code detail added |
| Slide 20 typical/contrastive/mirostat | one-liners | objective and formulas verified against each method paper (typical: Meister et al.; contrastive: Su et al.; mirostat: Basu et al.) | confirmed |
| Slide 20 combining order | temperature → top-k/top-p → sample | `gen.py` order identical; HF order: repetition penalty → temperature → top-k → top-p | confirmed |
| Slide 21 "greedy for reproducibility" | practice claim | common practice; also not bit-exact on GPUs (nondeterministic kernels); no primary source checked | could not verify (practice) |
| Paper GPT-2 Large size | - | Sec. 4.1 says 762M; Fig. 1 caption and OpenAI's model card say 774M | paper typo; 774M correct |
| Paper Eq. 4 denominator | - | prints $\exp(u'_{l'}/t)$; standard softmax sums $u_{l'}$ | paper typo |
| Stochastic beam in Table 1 (19.20 row) | not on any slide | Gumbel-top-k implementation confirmed in `gen.py` | confirmed |
| HUSE interpolation direction | not on any slide | `gen.py`: $-m$ = "mass of original dist to interpolate"; $0.9\,P' + 0.1\,P$ with $m = 0.1$; original mixed in is untempered | confirmed |
| Zipf toy fits | not on slides | our counts give $s = 1.058$ (diverse) and $s = 1.603$ (concentrated); recomputed by least squares | our illustration |

Every number above (temperature tables, truncation tables, tail example, worked beam example, GNMT example, penalty example, PPL conversions, Zipf fits, loop escape probabilities, GRPO zero-signal table) was recomputed in Python and cross-checked in the node widget test.
