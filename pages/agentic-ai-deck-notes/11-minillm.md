# MiniLLM: distilling a language model with reverse KL (a question-driven lesson)

Deck: `slides/knowledge-distillation_minillm-slides.pdf` (35 slides). Main sources: the **MiniLLM paper** (Yuxian Gu, Li Dong, Furu Wei, Minlie Huang; ICLR 2024; arXiv 2306.08543 — the v6 in the reading list is retitled *MiniLLM: On-Policy Distillation of Large Language Models*) and the **official code** `microsoft/LMOps/tree/main/minillm` (`losses.py`, `arguments.py`, `scripts/gpt2/minillm/train_base_xl.sh`, checked 11 Dec 2026). Verified derivations and values reused from `guide/14-minillm-distillation.md` are re-checked against the paper before being quoted here.
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*; numbers read off a paper chart are marked *chart read*.
The boxes with sliders and buttons are interactive (open the HTML version). Full RL background: guide chapters 30-32.

---

## 0. The flow of the deck

One problem drives the deck: **a small student must imitate a big teacher's text distribution, but it cannot cover everything the teacher might say — so which mistakes do we let it make?** The paper's answer: prefer the mistakes of *reverse* KL, and accept that optimising reverse KL turns distillation into on-policy RL with the teacher as the reward.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar11" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar11)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The setup</text><text x="105" y="82">LMs train on next tokens;</text><text x="105" y="100">KD swaps the target for</text><text x="105" y="118">the teacher (forward KL)</text>
<text x="325" y="62" font-weight="bold">2. The problem</text><text x="325" y="82">text has too many modes;</text><text x="325" y="100">a small student smears mass</text><text x="325" y="118">into the void, hallucinates</text>
<text x="545" y="62" font-weight="bold">3. The fix</text><text x="545" y="82">reverse KL, y sampled from the</text><text x="545" y="100">student (policy gradient) plus</text><text x="545" y="118">three stabilisers + SFT + clip</text>
<text x="760" y="62" font-weight="bold">4. The evidence</text><text x="760" y="82">Table 1 across 120M-13B,</text><text x="760" y="100">exposure bias, calibration,</text><text x="760" y="118">ablations Table 4, limits</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: pick the mistakes you can afford (reverse KL), then make the optimiser work (samples, weights, normalisation).</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2-4 (LM training, cross-entropy), 5-7 (soft targets, forward KL identity), 8 (KD, white vs black box), 9-10 (sequence objective, chain rule), 11-12 (word-level KD vs SeqKD), 13+17 (void argument), 15 (reverse KLD objective), 19-21 (on-policy RL framing), 22-23 (three fixes, algorithm), 24 (setup), 25 (headline), 27 (exposure bias), 28 (calibration), 29 (human eval), 30 (teacher scaling), 31 (response length), 32 (diversity), 33 (ablations) | full sections with questions |
| EXAMPLE | 14 (4-token toy), 16 (KL numbers), 18 (Gaussian fit, paper Fig. 2), 34 (output cases) | "try it" blocks inside Sections 5, 7, 17 |
| COMPARE | 19 (SeqKD vs MiniLLM) | one table in Section 6 |
| REFERENCE | 1 (title), 26 (full results table), 35 (reading list) | table in Section 12, reading list at the end |

### Background box: words you need first

- **Distillation (KD)**: train a small **student** model to behave like a large **teacher** model. Goal: cut inference cost, keep ability.
- **Black-box KD**: only the teacher's generated text is visible (an API). **White-box KD**: the teacher's full token distribution is visible (open weights). This paper needs white-box access.
- **One-hot target**: a vector with 1 on the true token and 0 elsewhere. **Cross-entropy**: $-\sum_v y_v \log q_\theta(v)$, the training loss per token.
- **Soft target**: the teacher's full distribution over tokens, used as the target. Hinton called the extra signal "dark knowledge": what the teacher thinks about *wrong* answers.
- **Mode**: a region where a distribution has a peak. Text responses have astronomically many modes (paraphrases, orderings).
- **Void**: a response region where the teacher puts (nearly) zero probability — nonsense sentences.
- **KL divergence**: $\mathrm{KL}[p\|q] = \sum_y p(y)\log\frac{p(y)}{q(y)}$. It is not symmetric: $\mathrm{KL}[p\|q]\ne\mathrm{KL}[q\|p]$.
- **Policy**: the model's rule for choosing the next token. **On-policy**: training samples come from the model being trained (the policy itself).
- **Reward-to-go**: the sum of rewards from the current token to the end. **Importance weight**: factor correcting an expectation that is estimated with samples from a different distribution.
- **Reward hacking**: the optimiser finds outputs that score high but are useless (repeated phrases, copied input).
- **Exposure bias**: a model trained only on human prefixes makes mistakes it never learned to recover from, because at inference it conditions on its own prefixes.
- **Rouge-L**: a precision-like overlap score between the model's response and a reference. **GPT-4 feedback**: GPT-4 rates model and reference 1-10; the paper reports their ratio.
- **ECE**: expected calibration error — how far stated confidence is from actual accuracy (lower is better). **Dist-4**: share of distinct 4-grams in generated text (higher is more varied).

---

## 1. How an LLM is trained (slides 2-4)

### Q1.1 What happens in one training step?
Given tokens $(x, y_{\lt t})$, the model outputs a distribution $q_\theta$ over the whole vocabulary. Training nudges it so that the **actual next token** $y_t$ gets more probability (slide 2). Formally, with $\mathbf{1}[\cdot]$ the indicator, the loss at one position (slide 3):

$$\mathcal L_{\text{CE}} = -\sum_{v \in V} \mathbf{1}[y_t = v]\,\log q_\theta(v \mid y_{\lt t}, x) = -\log q_\theta(y_t \mid y_{\lt t}, x).$$

Only the **true token's entry** of the distribution is scored. Minimising it is maximum-likelihood training.

### Q1.2 What does this loss ignore, and why does that matter for distillation?
Everything except the true token. Worked example (slide 4, verified): context "the cat ___", true word "sat", model outputs $q_\theta = [0.05, 0.10, 0.60, 0.05, 0.20]$ over (the, cat, sat, dog, ran):
$$\mathcal L = -\log 0.60 = 0.5108.$$
The other 40% of the model's probability mass never enters the loss, however it is arranged among wrong words. A teacher, in contrast, holds an *opinion about every wrong answer* — this is the signal distillation wants to move over. Try it: change the temperature and watch how strongly wrong answers are separated.

> *Interactive widget `softmax-temp` is in the HTML version.*

---

## 2. Soft targets: word-level KD is forward KL (slides 5-7)

### Q2.1 What does word-level KD change?
The one-hot target is replaced by the **teacher's distribution** (slide 5):
$$\mathcal L_{\text{KD}} = -\sum_{v \in V} p(v \mid y_{\lt t}, x)\,\log q_\theta(v \mid y_{\lt t}, x).$$
The teacher may be softened with a temperature $T$: $p_i^{(T)} \propto \exp(z_i / T)$ with $T = 1$ the ordinary softmax and $T \gt 1$ spreading mass so the relative confidence on wrong answers is visible. Now every vocabulary entry contributes. Worked numbers (slide 6, verified): teacher $p = [0.02, 0.05, 0.70, 0.03, 0.20]$, same student. Per-term $-p_v \log q_v = [0.0599, 0.1151, 0.3576, 0.0899, 0.3219]$, total $\mathcal L_{\text{KD}} = 0.9444$. The 20% the teacher puts on "ran" contributes 0.3219.

### Q2.2 Is this exactly forward KL, and why does that matter?
Yes — an identity that holds for any two distributions (slide 7):
$$-\sum_v p_v \log q_v = \underbrace{-\sum_v p_v \log p_v}_{H(p)} + \underbrace{\sum_v p_v \log\frac{p_v}{q_v}}_{\mathrm{KL}[p\|q]}.$$
$H(p)$ never involves $\theta$ (zero gradient), so *minimising the KD loss and minimising forward KLD are the same optimisation*. Verified numbers: $H(p) = 0.9048$, $\mathrm{KL}[p\|q] = 0.0396$, sum $0.9444$. The loss floor is $H(p) = 0.9048$, not 0: even a perfect student leaves the teacher's own uncertainty behind. (The same identity is proved in guide chapter 14, Sec. 2.)

### Q3.1 Black-box or white-box? (slide 8)
Slide 8 splits KD by access: **black-box** = train on the teacher's generated text (APIs); **white-box** = match probabilities. The paper (Sec. 1) argues white-box KD "becomes more valuable" as open-source LLMs appear, because students "receive better signals from the output distribution" — and that white-box KD "yet has to be explored" for LLMs. MiniLLM is white-box: every per-token teacher distribution is needed later for the reward and the single-step term.

---

## 4. From tokens to sequences, and the two approximations (slides 9-12)

### Q4.1 What is the standard sequence-level objective?
Slide 9 writes the standard KD objective as approximately minimising the forward KLD between response distributions:
$$\mathrm{KL}[p\|q_\theta] = \mathbb E_{x \sim p_x,\; y \sim p'} \log\frac{p(y \mid x)}{q_\theta(y \mid x)},$$
where $p'$ is either the real data distribution (**word-level KD**) or the teacher distribution (**SeqKD**). The paper's footnote 3 explains the word "approximately": for word-level KD, $y$ is sampled from data, not from the teacher — fine only "for a strong enough teacher model".

### Q4.2 How does the sequence log-ratio become per-token terms? (slide 10)
By the chain rule, $p(y \mid x) = \prod_{t=1}^T p(y_t \mid y_{\lt t}, x)$, so
$$\log\frac{p(y \mid x)}{q_\theta(y \mid x)} = \sum_{t=1}^T \log\frac{p(y_t \mid y_{\lt t}, x)}{q_\theta(y_t \mid y_{\lt t}, x)}.$$
Worked (slide 10, verified): "the cat sat down". Step 1: $p = 0.70$, $q = 0.60 \Rightarrow \log = 0.1542$; step 2: $p = 0.70$, $q = 0.50 \Rightarrow 0.3365$. Sum $= 0.4906 = \log(0.49/0.30)$ exactly: $p(y|x) = 0.49$, $q_\theta(y|x) = 0.30$. No new quantity — a sum of per-token log-ratios. (These same $r_t$ become the RL reward in Section 7.)

### Q4.3 What does each practical method give up? (slides 11-12)
Forward KLD wants two things at once: prefixes sampled from the teacher, and the student matching the teacher's *full* distribution at every step. No practical method gets both:

| Method | Context comes from | Per-token target | What is lost |
|---|---|---|---|
| Word-level KD | ground-truth data | teacher's full soft distribution | context distribution ($p' = p_{\text{data}} \approx p$ only when the teacher is strong) |
| SeqKD | the teacher itself | one-hot on the sampled / beam-search token | the soft target: the exact sequence target $-\sum_{y} p(y \mid x)\log q_\theta(y \mid x)$ has exponentially many terms (slide 12), so Kim & Rush collapse $p$ to a single point $\hat y$ |

Why not just do both? Nothing forbids it; the slide lists the costs: scoring the teacher on an existing sequence takes one parallel forward pass, while generating takes $T$ sequential decode steps per example. Later work (Agarwal et al. 2024, GKD, reading list on slide 35) does the combination — and samples the sequence **from the student**. The official GKD abstract says it "trains the student on its self-generated output sequences by leveraging feedback from the teacher on such sequences" (arxiv.org/abs/2306.13649), motivated by the train/inference mismatch; the slide's stronger claim that this "works better" than teacher sequences matches GKD's motivation but the ranking itself was not re-checked for this lesson (partly verified).

---

## 5. Why forward KLD hurts open-ended generation (slides 13-18)

### Q5.1 What is the paper's core argument?
Paper Sec. 1 (and slide 13): forward KLD "forces $q_\theta$ to cover all modes of $p$". For classification with few classes both distributions have few modes, so this is harmless. For open-ended generation the response space is huge and $p$ has *many more modes than $q_\theta$ can express*. Minimising forward KLD then "causes $q_\theta$ to assign unreasonably high probabilities to the void regions of $p$" and to sample low-quality text at free-run time. Why: minimising forward KLD is maximum-likelihood on teacher samples, whose penalty $-\log q_\theta(y)$ is unbounded whenever the student gives a teacher sample a small probability — so the student must keep *every* mode alive, and a low-capacity student does this by smearing mass, including between modes. Nothing in the loss sees the void, because void sequences are almost never drawn from $p$ ("our reading" of the mechanism, consistent with Huszar 2015 cited in the paper).

### Q5.2 Try it: the 4-token toy (slide 14)
Context "the cat ___", teacher (verified against the slide):
$p = [\text{sat } 0.49,\ \text{purred } 0.01,\ \text{flew } 0.01,\ \text{ran } 0.49]$ — two real modes, two void tokens. Give the student one "bump" of confidence (2 parameters: centre $\mu$, width $s$; family $q_i \propto \exp(-(i-\mu)^2/2s^2)$) and fit each direction (grid search, our computation):

| Fit in which KL | Found optimum | KL value | q mass on the void tokens |
|---|---|---|---|
| $\arg\min \mathrm{KL}[p\|q]$ (forward) | the bump spreads to $q = [0.25, 0.25, 0.25, 0.25]$ (as width grows, KL falls monotonically 0.650 at $s = 3$, 0.600 at $s = 10$) | $\to 0.5951$ ($=\mathrm{KL}[p\|\text{uniform}]$) | **0.50** |
| $\arg\min \mathrm{KL}[q\|p]$ (reverse) | commits to "sat": $q \approx [0.98, 0.02, \approx 0, \approx 0]$ | $\approx 0.692$ | **0.02** |

Forward's optimum puts half the student's mass on tokens the teacher rates at 2%; reverse's student says one real thing and stays near it. One-hot concentration on "sat" alone would cost $\log(1/0.49) = 0.713$; letting a little mass leak onto token 2 lowers this to 0.692.

> *Interactive widget `ml-kldir` is in the HTML version.*

Slide 14's printed students, $q_{\text{fwd}} = [0.03, 0.47, 0.47, 0.03]$ ($\mathrm{KL}[p\|q] = 2.66$) and $q_{\text{rev}} = [0.80, 0.20, 0, 0]$ ($\mathrm{KL}[q\|p] = 0.99$), are **hand-drawn illustrations**: neither is the optimum of the bump family they imply. The lesson above states the computed optima instead (*slide-only (unverified)* for the slide's own numbers; our computation for the rest).

### Q5.3 Which mistake does each direction punish? (slides 16-17)
KL is asymmetric — one number each way. Numerical example (slide 16, verified): $p = [0.70, 0.25, 0.05]$, $q = [0.40, 0.40, 0.20]$ gives $\mathrm{KL}[p\|q] = 0.2049$ and $\mathrm{KL}[q\|p] = 0.2414$.
Slide 17's two disagreement cases (verified):

| Situation | Forward term $p\log(p/q)$ | Reverse term $q\log(q/p)$ |
|---|---:|---:|
| $q$ spends on a void token ($q = 0.20$, $p = 0.01$) | $-0.030$ (sees nothing) | $0.599$ (big) |
| $q$ ignores a teacher mode ($q = 0.001$, $p = 0.30$) | $1.711$ (big) | $-0.006$ (sees nothing) |

So forward KLD punishes *under-covering* teacher mass (mode-**covering**); reverse KLD punishes *mass where the teacher has none* (mode-**seeking**). In the limit: $p(y) \gt 0$ with $q(y) = 0$ makes forward KLD $+\infty$; $q(y) \gt 0$ with $p(y) = 0$ makes reverse KLD $+\infty$ — a hallucinating student that puts probability on a region the teacher would never produce is *infinitely* punished only by reverse KL. (Worked case: $p = (0.5, 0.5, 0)$, $q = (1, 0, 0)$: $\mathrm{KL}[q\|p] = \log 2 = 0.693$, $\mathrm{KL}[p\|q] = +\infty$.)

### Q5.4 The continuous illustration: paper Figure 2 (slides 18, and the widget)
The paper's toy: teacher $p = 0.7\,\mathcal N(2, 1^2) + 0.3\,\mathcal N(9, 1.5^2)$; student = one Gaussian. Our computation (matches the figure's shapes):

<svg viewBox="0 0 720 235" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12">
<rect x="0" y="0" width="720" height="235" fill="#fff"/>
<line x1="60" y1="205" x2="660" y2="205" stroke="#333" stroke-width="1.2"/>
<line x1="60" y1="205" x2="60" y2="30" stroke="#333" stroke-width="1.2"/>
<rect x="310" y="29" width="67" height="176" fill="#ffe3e3" opacity="0.55"/>
<text x="343" y="24" font-size="11" text-anchor="middle" fill="#c92a2a">void of p</text>
<text x="160" y="222" text-anchor="middle">0</text><text x="227" y="222" text-anchor="middle">2</text><text x="293" y="222" text-anchor="middle">4</text><text x="360" y="222" text-anchor="middle">6</text><text x="427" y="222" text-anchor="middle">8</text><text x="493" y="222" text-anchor="middle">10</text><text x="560" y="222" text-anchor="middle">12</text>
<text x="360" y="233" text-anchor="middle" fill="#555">x (a one-dimensional stand-in for the space of responses)</text>
<text x="70" y="195" fill="#555">density</text>
<path d="M60.0,204.7 68.3,204.7 76.7,204.7 85.0,204.7 93.3,204.7 101.7,204.7 110.0,204.7 118.3,204.5 126.7,203.8 135.0,202.6 143.3,200.4 151.7,196.6 160.0,190.7 168.3,182.2 176.7,170.7 185.0,156.7 193.3,141.0 201.7,125.4 210.0,111.9 218.3,102.7 226.7,99.5 235.0,102.7 243.3,111.9 251.7,125.4 260.0,141.0 268.3,156.7 276.7,170.7 285.0,182.1 293.3,190.6 301.7,196.4 310.0,200.0 318.3,202.1 326.7,203.0 335.0,203.1 343.3,202.8 351.7,202.0 360.0,200.9 368.3,199.4 376.7,197.5 385.0,195.2 393.3,192.6 401.7,189.7 410.0,186.7 418.3,183.7 426.7,180.9 435.0,178.4 443.3,176.5 451.7,175.3 460.0,174.9 468.3,175.3 476.7,176.5 485.0,178.4 493.3,180.9 501.7,183.7 510.0,186.7 518.3,189.7 526.7,192.6 535.0,195.2 543.3,197.5 551.7,199.4 560.0,200.9 568.3,202.1 576.7,203.0 585.0,203.7 593.3,204.1 601.7,204.5 610.0,204.7 618.3,204.7 626.7,204.7 635.0,204.7 643.3,204.7 651.7,204.7 660.0,204.7" fill="none" stroke="#1f2430" stroke-width="2.6"/>
<path d="M60.0,199.9 68.3,199.1 76.7,198.2 85.0,197.2 93.3,196.1 101.7,194.8 110.0,193.5 118.3,192.1 126.7,190.5 135.0,188.9 143.3,187.2 151.7,185.4 160.0,183.5 168.3,181.6 176.7,179.7 185.0,177.7 193.3,175.8 201.7,173.8 210.0,172.0 218.3,170.2 226.7,168.5 235.0,166.9 243.3,165.4 251.7,164.2 260.0,163.1 268.3,162.2 276.7,161.5 285.0,161.1 293.3,160.9 301.7,160.9 310.0,161.2 318.3,161.6 326.7,162.4 335.0,163.3 343.3,164.4 351.7,165.7 360.0,167.2 368.3,168.8 376.7,170.5 385.0,172.3 393.3,174.2 401.7,176.2 410.0,178.1 418.3,180.1 426.7,182.0 435.0,183.9 443.3,185.8 451.7,187.5 460.0,189.2 468.3,190.9 476.7,192.4 485.0,193.8 493.3,195.1 501.7,196.3 510.0,197.4 518.3,198.4 526.7,199.3 535.0,200.1 543.3,200.8 551.7,201.4 560.0,202.0 568.3,202.4 576.7,202.9 585.0,203.2 593.3,203.5 601.7,203.8 610.0,204.0 618.3,204.2 626.7,204.3 635.0,204.5 643.3,204.6 651.7,204.7 660.0,204.7" fill="none" stroke="#e8590c" stroke-width="2.6" stroke-dasharray="7,4"/>
<path d="M60.0,204.7 68.3,204.7 76.7,204.7 85.0,204.7 93.3,204.7 101.7,204.7 110.0,204.6 118.3,204.1 126.7,203.1 135.0,201.3 143.3,198.0 151.7,192.5 160.0,184.0 168.3,172.0 176.7,155.9 185.0,136.4 193.3,114.8 201.7,93.2 210.0,74.6 218.3,61.8 226.7,57.0 235.0,60.9 243.3,73.0 251.7,91.1 260.0,112.5 268.3,134.2 276.7,154.1 285.0,170.5 293.3,183.0 301.7,191.8 310.0,197.5 318.3,201.0 326.7,203.0 335.0,204.1 343.3,204.6 351.7,204.7 360.0,204.7 368.3,204.7 376.7,204.7 385.0,204.7 393.3,204.7 401.7,204.7 410.0,204.7 418.3,204.7 426.7,204.7 435.0,204.7 443.3,204.7 451.7,204.7 460.0,204.7 468.3,204.7 476.7,204.7 485.0,204.7 493.3,204.7 501.7,204.7 510.0,204.7 518.3,204.7 526.7,204.7 535.0,204.7 543.3,204.7 551.7,204.7 560.0,204.7 568.3,204.7 576.7,204.7 585.0,204.7 593.3,204.7 601.7,204.7 610.0,204.7 618.3,204.7 626.7,204.7 635.0,204.7 643.3,204.7 651.7,204.7 660.0,204.7" fill="none" stroke="#2f9e44" stroke-width="2.6"/>
<g font-size="12">
<line x1="395" y1="48" x2="425" y2="48" stroke="#1f2430" stroke-width="2.6"/><text x="432" y="52">teacher p (two modes)</text>
<line x1="395" y1="70" x2="425" y2="70" stroke="#e8590c" stroke-width="2.6" stroke-dasharray="7,4"/><text x="432" y="74">forward fit (moment matching)</text>
<line x1="395" y1="92" x2="425" y2="92" stroke="#2f9e44" stroke-width="2.6"/><text x="432" y="96">reverse fit (mode-seeking)</text>
</g>
<text x="500" y="150" font-size="11" fill="#e8590c">in the void the orange curve is</text>
<text x="500" y="163" font-size="11" fill="#e8590c">18x above the teacher</text>
</svg>

- **Forward fit (closed form)**: $\mathrm{KL}[p\|q]$ for Gaussians is minimised by *moment matching*: $\mu^* = \mathbb E_p[x] = 0.7 \cdot 2 + 0.3 \cdot 9 = 4.1$, $\sigma^{*2} = \mathrm{Var}_p[x] = 0.7(1 + 4) + 0.3(2.25 + 81) - 16.81 = 11.665$, $\sigma^* = 3.42$. The fitted curve has $\mathrm{KL}[p\|q] = 0.502$ and sits in the middle, a point the teacher barely visits; $\mathrm{KL}[q\|p]$ there is 1.120.
- **Reverse fit (numerical)**: the global optimum is $\mathcal N(2.01, 1.02^2)$ with $\mathrm{KL}[q\|p] = 0.3528 \approx \log(1/0.7) = 0.357$ — locking onto the bigger mode costs about $\log$ of the *other* mode's weight. A second, worse local optimum sits near the small mode ($\mathcal N(8.86, 1.69^2)$, $\mathrm{KL}[q\|p] = 1.184$, close to $\log(1/0.3)$): which mode you land in depends on initialisation. This is a stated reason for MiniLLM's SFT initialisation (Section 11).
- Void accounting (our computation): teacher mass in the void strip $[4.5, 6.5]$ is 0.018; the forward fit puts 0.212 there (about 12x); the reverse fit 0.007. At $x = 5.5$ the forward fit density is 18x the teacher's.

> *Interactive widget `kl-fit` is in the HTML version.*

---

## 6. MiniLLM's objective: reverse KLD (slides 15 and 19)

### Q6.1 What exactly is being minimised?
Paper Eq. 1 (slide 15):
$$\theta = \arg\min_\theta \mathcal L(\theta) = \arg\min_\theta \mathrm{KL}[q_\theta\|p] = \arg\min_\theta \Big[-\mathbb E_{x \sim p_x,\; y \sim q_\theta(\cdot \mid x)} \log\frac{p(y \mid x)}{q_\theta(y \mid x)}\Big].\tag{1}$$
Same $p$, $q_\theta$, $x$ as before — the flip is that **$y$ is sampled from the student**, not the teacher. Writing $\log\frac{p}{q} = \log p - \log q$, the minimised objective is the maximisation of $\mathbb E_q \log p(y \mid x) + H(q_\theta(\cdot \mid x))$ (our regrouping of Eq. 1; the entropy term appears explicitly in the paper's inverse-RL view, App. A.1, Eq. 10). In words (our reading): *make your own outputs more likely under the teacher, while staying diverse yourself*. Without the entropy term, pure $\mathbb E_q \log p$ would collapse onto the teacher's single most likely string.
The mode-seeking contrast with SeqHD is stated in the paper's Figure 3 caption: sequence-level KD "forces the student to memorize all samples generated by the teacher" while MiniLLM "improves its generated texts with the teacher model's feedback".

### Q6.2 What does the paper gain by this reversal in practice?
Paper Sec. 2.1: minimising forward KLD concentrates probability on "the zero-probability regions of $p$, corresponding to the generation of low-quality text", while "reverse KLD focuses on $p$'s major modes, which is crucial to ensure the correctness and faithfulness of text generation". The abstract frames it as preventing the student "from overestimating the low-probability regions". Sec. 2.1 also notes the student "avoids learning too many long-tail variants" of the teacher's distribution.

| Slide 19 side by side | SeqKD | MiniLLM |
|---|---|---|
| $y$ comes from | the teacher | the student $q_\theta$ |
| direction | forward KLD | reverse KLD |
| what the teacher's scores are used for | nothing (only its sampled text) | reward for policy gradient |
| student's relation to its training data | memorises teacher outputs | trains on its own mistakes |

---

## 7. Why this needs policy gradient (slides 20-21)

### Q7.1 What does "the expectation is over $q_\theta$" break?
Eq. 1 averages over $y \sim q_\theta$, i.e., over the very distribution being changed. Sampling is a discrete operation with no useful derivative, and changing $\theta$ changes which sequences appear at all — "ordinary backprop can't differentiate through a sampling step directly" (slide 20). The RL framing (paper App. A.1): state = $(x, y_{\lt t})$, action = $y_t \in V$, policy = $q_\theta$, reward = a per-token score. App. A.1 goes further via inverse RL: reading the teacher's logits $f$ as a soft-Q function (soft Bellman, Eq. 8, $\gamma = 1$) implies a reward $r(y_t, \cdot) = f(y_t, \cdot) - \log\sum_{y'} e^{f(y', \cdot)}$ (Eq. 9), whose sum telescopes to $\sum_t \log p(y_t \mid y_{\lt t}, x)$ up to a boundary term (Eqs. 11-16), and maximum-entropy RL with this reward $\approx -\mathrm{KL}[q_\theta\|p]$ (Eqs. 17-20). Standard KD then corresponds to *behaviour cloning* (App. A.1 cites the known weakness of BC against IRL-style training).

### Q7.2 The exact gradient, fully derived (paper Eq. 2 + App. A.2)
Slide 21 deliberately stays qualitative ("the full derivation ... deliberately left qualitative here"); the paper's Appendix A.2 gives it, and here it is in four steps. Write the objective for one $x$ as a sum over sequences, $\mathcal L(\theta) = -\sum_y q_\theta(y \mid x)\log\frac{p(y|x)}{q_\theta(y|x)}$:

1. **Both $\theta$-copies.** $q_\theta$ appears as the weight and inside the log:
$\nabla\mathcal L = -\sum_y \nabla q_\theta \log\frac{p}{q_\theta} - \sum_y q_\theta \nabla \log\frac{p}{q_\theta}.$
2. **Log-derivative trick.** $\nabla q_\theta = q_\theta \nabla\log q_\theta$ and $\nabla \log\frac{p}{q_\theta} = -\nabla\log q_\theta$ because $p$ is fixed:
$\nabla\mathcal L = -\mathbb E_{y \sim q_\theta}\Big[\big(\log\frac{p(y|x)}{q_\theta(y|x)} - 1\big)\nabla\log q_\theta(y \mid x)\Big].$ (The $-1$ has zero expectation over $y$: $\sum_y q_\theta \nabla\log q_\theta = \nabla \sum_y q_\theta = 0$ — a free variance-reducing baseline; our note.)
3. **Chain rule** on $\log\frac{p}{q_\theta} = \sum_{t'} r_{t'}$ and $\nabla\log q_\theta(y|x) = \sum_t \nabla\log q_\theta(y_t \mid y_{\lt t}, x)$.
4. **Causality.** For $t' \lt t$, the reward $r_{t'}$ is fully determined by $y_{\le t'}$, so conditioning on $y_{\lt t}$ makes $\mathbb E[r_{t'} \nabla\log q_\theta(y_t \mid y_{\lt t})] = 0$ (the inner sum telescopes to $\nabla\sum_{y_t} q_\theta = 0$). Only $t' \ge t$ survives — the paper's Eq. 21, justified because "$\log q_\theta(y_t \mid y_{\lt t}, x)$ can only affect tokens at $\ge t$ positions". With $R_t = \sum_{t' = t}^{T} r_{t'}$:

$$\nabla \mathcal L(\theta) = -\mathbb E_{x \sim p_x,\; y \sim q_\theta(\cdot \mid x)} \sum_{t=1}^T (R_t - 1)\, \nabla\log q_\theta(y_t \mid y_{\lt t}, x),\qquad r_{t'} = \log\frac{p(y_{t'} \mid y_{\lt t'}, x)}{q_\theta(y_{t'} \mid y_{\lt t'}, x)}.\tag{2}$$

This is REINFORCE (Williams 1992) with reward-to-go. Gradient *descent* on $\mathcal L$ means: a token is pushed **up** when $R_t \gt 1$ and down when $R_t \lt 1$ (our reading of the sign). Slide 22's summary — "reward = teacher-relative quality of what follows, and the gradient just does ordinary policy-gradient credit assignment" — matches Eqs. 2 and A.2.

**Worked numbers.** A sampled 3-token response has teacher probabilities $p = (0.5, 0.4, 0.9)$ and student probabilities $q = (0.6, 0.2, 0.9)$ on the sampled tokens. Then $r = (-0.1823, 0.6931, 0)$, $R_t = (0.5108, 0.6931, 0)$, so $(R_t - 1) = (-0.4892, -0.3069, -1.0)$: with a single sample *all three* coefficients are negative (the $-1$ dominates) — unbiased only on average, which is one motivation for the variance work in Section 8. Slide 21 calls $R_t$ "how much more the teacher likes the rest of this response, from this point on, than the student itself currently expects" — loosely worded: $R_t$ is the raw log-ratio sum $\sum_{t' \ge t} \log(p/q_\theta)$; no expectation is subtracted (checked against Eq. 2).

**Code check (our 2-step toy, $\lvert V\rvert = 3$, teacher $p_1 = [0.50, 0.30, 0.20]$, $p_2 = [0.70, 0.20, 0.10]$, student logits $[0, 0.3, 0, 0, 0, 0]$):** enumerated Eq. 2 gradient $= (-0.17919, +0.08485, +0.09434, -0.35541, +0.06218, +0.29323)$, matched to finite differences of the reverse KL (initial $\mathrm{KL} = 0.4088$; node test).

> *Interactive widget `ml-pg` is in the HTML version.*

---

## 8. Stabiliser 1: single-step decomposition, "exact next-step quality" (paper Eq. 3, App. A.3)

### Q8.1 Why does plain Eq. 2 misbehave in front?
The paper cites Czarnecki et al. (2019): "the single-step generation quality $r_t$ is critical to the training variance because the error in the front tokens accumulates along the whole sentence". $R_t$ sums $T - t$ noisy log-ratios from one rollout, so the earliest positions carry the largest, noisiest aggregate.

### Q8.2 What is the fix, exactly?
Split $R_t = r_t + R_{t+1}$ and rewrite (paper Eq. 3, App. A.3 Eqs. 23-29):
$$\nabla\mathcal L(\theta) = \underbrace{\mathbb E_{x, y \sim q_\theta}\Big[-\sum_{t=1}^T \nabla\, \mathbb E_{y_t \sim q_\theta(t)}[r_t]\Big]}_{(\nabla\mathcal L)_{\text{Single}}} + \underbrace{\mathbb E_{x, y \sim q_\theta}\Big[-\sum_{t=1}^T R_{t+1} \nabla\log q_\theta(y_t \mid y_{\lt t}, x)\Big]}_{(\nabla\mathcal L)_{\text{Long}}}.$$
The key move (App. A.3, Eqs. 26-27): the single-step term depends only on $y_{\le t}$, so conditional on $y_{\lt t}$ the sampled $y_t$ can be replaced by its **exact** conditional expectation via the tower property:
$$\mathbb E_{y_t \sim q_\theta(t)}\big[(r_t - 1)\nabla\log q_\theta(y_t)\big] = \nabla \mathbb E[r_t] = \nabla\Big(-\mathrm{KL}[q_\theta(t)\,\|\,p(t)]\Big),\qquad q_\theta(t) = q_\theta(\cdot \mid y_{\lt t}, x).$$
Check of the identity on a toy vocabulary ($q = (0.5, 0.3, 0.2)$, $p = (0.6, 0.3, 0.1)$, verified): $\mathbb E_q[r_t] = -0.04747 = -\mathrm{KL}[q\|p]$, and the gradient w.r.t. student logits is $\partial\,\mathrm{KL}/\partial z_i = q_i (f_i - \mathbb E_q f)$ with $f_i = \log(q_i/p_i)$, giving $(-0.11490, -0.01424, +0.12914)$. This is a plain differentiable function of the current softmax — one teacher forward pass yields $p(\cdot \mid y_{\lt t})$ for *all* $V$ entries at once, so the "immediate next-step quality" of slide 22 is computed exactly, not from one noisy rollout. The long part stays Monte-Carlo.

### Q8.3 Why is this *unbiased* but lower variance, and why not do the same to the long part?
Rao-Blackwell-style argument ("our reading", as in guide chapter 14): replacing a random term by its conditional expectation preserves the mean (tower property) and cannot increase variance, since $\mathrm{Var}(\mathbb E[G \mid Y]) = \mathrm{Var}(G) - \mathbb E[\mathrm{Var}(G \mid Y)] \le \mathrm{Var}(G)$. Computed on the 2-step toy (200,000 single-sample draws, node test): the Eq. 2 estimator's total variance over its 12 coordinates is **3.14**; with the single-step part exact it is **0.50** — about **6.3x** less variance, same mean. The long part cannot be made exact: its conditional expectation would require summing over all $\lvert V\rvert^{T-t}$ continuations. In the paper's ablation the effect is a smoother curve and slightly higher scores, not a different destination (Section 17):

| Estimator | mean per-coordinate error vs exact | total variance (12 coordinates) |
|---|---|---:|
| Eq. 2 (plain REINFORCE) | $\approx 0$ (matches enumeration) | 3.14 |
| Eq. 3 (single-step exact) | $\approx 0$ | **0.50** |

---

## 9. Stabiliser 2: teacher-mixed sampling (paper Eqs. 4-5)

### Q9.1 What is reward hacking here?
Paper Sec. 2.2: "we observe reward hacking ... because $q_\theta$ sometimes produces degenerated sentences $y$ that receive high scores from the teacher (e.g., repeated phrases) during sampling, especially for small student models". Pure on-policy training then **reinforces** those outputs. Slide 22's version: "sample from a mix of teacher and student, so training rarely wanders into those degenerate regions" — the paper's Fig. 8 annotation labels exactly this failure (Section 17).

### Q9.2 What is the fix, and what does it cost?
Sample each token from the mixture (Eq. 4, $\alpha = 0.2$ throughout the paper):
$$\tilde p(y_t \mid y_{\lt t}, x) = \alpha\, p(y_t \mid y_{\lt t}, x) + (1 - \alpha)\, q_\theta(y_t \mid y_{\lt t}, x).$$
"Sampling from $\tilde p$ suppresses low-quality generation with the teacher's help and alleviates reward hacking" (Sec. 2.2). Because the gradient is an expectation under $q_\theta$ but samples now come from $\tilde p$, the estimator is corrected with importance weights $w_t = \prod_{t' = 1}^{t} \frac{q_\theta(y_{t'})}{\tilde p(y_{t'})}$ (Eq. 5), the exact unbiased form (the paper cites Precup et al. 2000). Worked micro-example with $\alpha = 0.2$ (verified): step 1 sampled a token with $q = 0.5$, $p = 0.9$: $\tilde p = 0.58$, ratio $0.8621$; step 2: $q = 0.05$, $p = 0.6$: $\tilde p = 0.16$, current-step ratio $0.3125$, but the **exact** step-2 weight is $0.8621 \times 0.3125 = 0.2694$.
The product is the problem: with i.i.d. per-step weights of second moment $m = \mathbb E_{\tilde p}[w^2] \gt 1$, $\mathrm{Var}(\prod_{t' \le t} w) = m^t - 1$ — exponential. On the lesson example (verified; teacher $p = [0.70, 0.20, 0.05, 0.05]$, student $q = [0.10, 0.10, 0.10, 0.70]$, $\alpha = 0.2$): $\tilde p = [0.22, 0.12, 0.09, 0.57]$, $w = [0.4545, 0.8333, 1.1111, 1.2281]$, $m = 1.0996$, giving variance $0.10$ at $t = 1$, $0.61$ at $t = 5$, $5.67$ at $t = 20$, **114** at $t = 50$ — while real responses run to 512 tokens. Note also the identity $\mathbb E_q[f] = \mathbb E_{\tilde p}[w f]$ (checked numerically: both 3.4 for $f = [1,2,3,4]$), which is what the weighting is for.
So the paper "approximately set $w_t \approx \frac{q_\theta(y_t \mid y_{\lt t}, x)}{\tilde p(y_t \mid y_{\lt t}, x)}$" (Eq. 5 with the cited Serban et al. 2017, Levine et al. 2020): a **biased** estimator that ignores the prefix's origin, but bounded. Because $\tilde p \ge (1 - \alpha) q$ wherever $q \gt 0$, the per-step weight satisfies $w_t \le \frac{1}{1 - \alpha} = 1.25$ for $\alpha = 0.2$ (our derivation; the bound holds for every sampled step). This is the off-policy bias-for-variance trade typical of PPO-style methods.

> *Interactive widget `ml-mix` is in the HTML version.*

### Q9.3 How much teacher mixing is right?
Appendix C.4 (Fig. 16): $\alpha = 0.0$ means sampling only from the student; $\alpha = 1.0$ only from the teacher. "$\alpha = 0.2$ is generally suitable across different model families and sizes, and larger models are more robust to the choice of $\alpha$" (chart read from Fig. 16: GPT-2-125M's validation Rouge-L swings between about 22.8 and 27.5 over $\alpha$; LLaMA-7B stays near 34 except at $\alpha = 1$, where all three families drop). At $\alpha = 1$ the training is no longer on-policy: teacher prefixes return (toward SeqHD-style data), losing the exposure-bias benefit, and weights $q_\theta/p$ can be large or tiny either way (our reading).

---

## 10. Stabiliser 3: length normalisation (paper Eq. 6)

### Q10.1 Why does the raw reward-to-go prefer short answers?
Paper Sec. 2.2: "we notice that $R_t$ favors short sentences, which causes the student model to output empty responses". Each $r_{t'}$ is often negative or noisy, and $R_{t+1}$ sums $T - t$ of them: long continuations accumulate more negative total, so ending early looks good even when per-token quality is fine. Worked example (verified): every remaining token has $r = -0.3$: at $T = 5$, $R_2 = 4 \times (-0.3) = -1.2$; at $T = 50$, $R_2 = 49 \times (-0.3) = -14.7$ — twelve times more "stop now" pressure for the same quality.

### Q10.2 What is the fix, and what exactly is the divisor?
The fix (Eq. 6): **average, do not sum**:
$$R^{\text{Norm}}_{t+1} = \frac{1}{T - t - 1}\sum_{t' = t+1}^{T} \log\frac{p(y_{t'} \mid y_{\lt t'}, x)}{q_\theta(y_{t'} \mid y_{\lt t'}, x)}.$$
With the example above, normalising gives $-0.3$ at both $T = 5$ and $T = 50$: the reward now measures *average per-token quality*.
**Normaliser issue (verified independently).** The denominator is printed $T - t - 1$, but the sum $\sum_{t' = t+1}^{T}$ has **$T - t$ terms** — off by one whenever $T \gt t + 1$ (with the printed version the example gives $-0.40$ and $-0.30625$, nearly length-independent but wrong to the same degree). The official code settles the intent: `losses.py::_get_advantages_and_returns` builds the reward-to-go from every position and divides by `lens`, "the faster way" of counting the remaining valid tokens *actually summed* — i.e. a true mean (optionally $\gamma$-discounted, see below). Read Eq. 6 as "divide by the number of summed tokens".

> *Interactive widget `ml-norm` is in the HTML version.*

---

## 11. Putting it together: Eq. 7 and Algorithm 1 (slides 22-23)

### Q11.1 The final gradient
Combining the three stabilisers (paper Eq. 7):
$$\nabla \mathcal L(\theta) = -\mathbb E_{x \sim p_x,\; y \sim \tilde p(\cdot \mid x)}\Bigg[\sum_{t=1}^T w_t\Bigg[\underbrace{\nabla \sum_{y' \in V} q_\theta(y' \mid y_{\lt t}, x)\log\frac{p(y' \mid y_{\lt t}, x)}{q_\theta(y' \mid y_{\lt t}, x)}}_{(\nabla\mathcal L)_{\text{Single}}} + \underbrace{R^{\text{Norm}}_{t+1}\, \frac{\nabla q_\theta(y_t \mid y_{\lt t}, x)}{q_\theta(y_t \mid y_{\lt t}, x)}}_{(\nabla\mathcal L)^{\text{Norm}}_{\text{Long}}}\Bigg]\Bigg].$$
Since $\frac{\nabla q_\theta}{q_\theta} = \nabla \log q_\theta$, the importance-weighted long term is $w_t \nabla \log q_\theta = \nabla\big(q_\theta / \tilde p\big)$ up to constants (our regrouping) — which is why Algorithm 1 writes the long part with the ratio $\rho_t(\theta) = q_\theta(y_t \mid y_{\lt t}, x)/\tilde p(y_t \mid y_{\lt t}, x)$ and adds a **PPO clip** (Schulman et al. 2017): $\nabla \min[\rho_t, \mathrm{clip}(\rho_t, 1 - \epsilon, 1 + \epsilon)]$ with $\epsilon = 0.2$. The clip limits how far one batch of 256 rollouts (reused for 4 inner epochs) can move the policy; the single-step part needs no clip because it is an exact function of the current $q_\theta$ (our reading, consistent with App. A.3's exact term).

### Q11.2 The algorithm and its hyperparameters (slide 23)
The pipeline mirrors RLHF — "The whole on-policy training pipeline is similar to Reinforcement Learning from Human Feedback" (Sec. 2.3), except the "reward model" is the teacher's own token distribution. From paper Algorithm 1 and App. B.1 (all values verified against the paper; code extras verified in the official repo):

| Item | Value | Source |
|---|---|---|
| Phase 1 (SFT init) | fine-tune on $D$ for 3 epochs with the SFT baseline's best lr/batch; keep the checkpoint with the **lowest validation loss** | B.1 |
| Phase 2 gradients | $(\nabla\mathcal L)_{\text{Single}}$ + $(\nabla\mathcal L)^{\text{Norm}}_{\text{Long}}$ (clipped) + $\nabla\mathcal L_{\text{PT}}$ | Algorithm 1 |
| $\mathcal L_{\text{PT}}$ | LM loss on pre-training corpus $D_{\text{PT}}$ (as in InstructGPT's PPO-ptx), preserving canonical-task ability | Sec. 2.3, Table 7 |
| lr / batch / rollouts / PPO epochs / clip / max length / temperature / $\alpha$ | $5 \times 10^{-6}$ / 64 / 256 sentences / 4 epochs / 0.2 / 512 / 1 / 0.2 | B.1 |
| Training length | 5000 steps; final checkpoint picked by **validation Rouge-L** | B.1 |
| $D_{\text{PT}}$ | OpenWebText (GPT-2 family), RoBERTa corpus (OPT, LLaMA) | Sec. 3.1 |
| Hardware | V100 32G; LLaMA-7B from LLaMA-13B "less than 10 hours on 16 GPUs" (the paper prints "ours"; a typo) | B.1 |
| Code-only extras | `gamma` 0.95 discount on reward-to-go, reward-scaling 0.5, kd-ratio 0.5, warmup 100 iters, advantage whitening default on, `--length-norm` flag | arguments.py, train_base_xl.sh, losses.py (checked 11 Dec 2026) |

Why these choices exist: **SFT initialisation** gives the policy a sane starting point for sampling ("Phase 1 ... get a starting point", Algorithm 1) and, per the Gaussian toy, keeps gradient descent out of $p$'s small-mode local optimum; **the $-1$ and the clip** keep updates small; **$\mathcal L_{\text{PT}}$** keeps classification ability nearly unchanged (Table 7: OPT-1.3B classification accuracy 70.2 with vs 65.7 without $\mathcal L_{\text{PT}}$, instruction score 52.8 vs 53.2; LLaMA-7B 78.8 vs 74.3 and 71.2 vs 71.1).

---

## 12. The experiment and the headline results (slides 24-26)

### Q12.1 What exactly was run? (slide 24)
Task: instruction following. Teachers are fine-tuned on $D$; students are distilled from them.

| Part | Paper (Sec. 3.1, B.1) |
|---|---|
| Training data | databricks-dolly-15K, over-length samples filtered, 1K validation + 0.5K test, about 12.5K train |
| Teachers → students | GPT-2-1.5B → GPT-2 120M / 340M / 760M; OPT-13B → OPT 1.3B / 2.7B / 6.7B; LLaMA-13B → LLaMA-7B. GPT-J-6B as an extra teacher for GPT-2-760M, GPT-2-1.5B, GPT-Neo-2.7B (App. C.1) |
| Eval sets | DollyEval (500), SelfInst (252), VicunaEval (80; ChatGPT answers as references), S-NI (9K, 119 tasks; main results on the ground-truth length $\ge 11$ subset), UnNI (10K, same split) |
| Metrics | Rouge-L; GPT-4 feedback (ratio of total model score to total ground-truth score, temperature 0.7, 1-10 each); human Win/Tie/Loss on 50 SelfInst prompts, anonymised |
| Baselines | SFT w/o KD; KD (word-level, distillation loss mixed 0.5 with an LM loss, following LightPAFF); SeqKD (fine-tune on teacher generations) |
| Protocol | test decoding at temperature 1, max length 512, average of 5 generations, seeds [10, 20, 30, 40, 50] |

Two slide-vs-paper notes: the slide says "GPT-2 125M/340M/760M" — the paper's Table 1 and abstract say **120M** (the figure captions say 125M; the paper is internally inconsistent, both numbers refer to the same family); and the slide's "GPT-J 6B / OPT 13B → OPT 1.3B/2.7B/6.7B" conflates two configurations — GPT-J-6B's students are GPT-2-760M, GPT-2-1.5B and GPT-Neo-2.7B, not OPT models (Table 6).

### Q12.2 The full-ish results table (Table 1; slide 26)
Selected rows (values verified against Table 1; \* = student beats teacher; bold = best student of that size):

| Model | Method | Dolly GPT4 | Dolly R-L | SelfInst GPT4 | SelfInst R-L | Vicuna GPT4 | Vicuna R-L | S-NI R-L | UnNI R-L |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-2 1.5B | Teacher | 58.4 | 27.6 | 42.9 | 14.3 | 48.6 | 16.3 | 27.6 | 31.8 |
| GPT-2 120M | SFT w/o KD | 38.6 | 23.3 | 26.3 | 10.0 | 32.8 | 14.7 | 16.3 | 18.5 |
| | KD | 40.3 | 22.8 | 27.8 | 10.8 | 31.9 | 13.4 | 19.7 | 22.0 |
| | SeqKD | 41.2 | 22.7 | 26.2 | 10.1 | 31.0 | 14.3 | 16.4 | 18.8 |
| | **MiniLLM** | **44.7** | **24.6** | **29.2** | **13.2** | **34.1** | **16.9**\* | **25.3** | **26.6** |
| GPT-2 760M | **MiniLLM** | **54.7** | **26.4** | **44.6**\* | **15.9** | **45.7** | **18.3**\* | **29.3**\* | **37.7**\* |
| OPT 13B | Teacher | 70.3 | 29.2 | 56.1 | 18.4 | 58.0 | 17.8 | 30.4 | 36.1 |
| OPT 1.3B | SFT w/o KD | 52.6 | 26.0 | 37.7 | 11.4 | 40.5 | 15.6 | 23.1 | 28.4 |
| | KD | 52.7 | 25.4 | 36.0 | 12.2 | 40.8 | 14.9 | 21.9 | 27.0 |
| | SeqKD | 51.0 | 26.1 | 36.6 | 12.7 | 42.6 | 16.6 | 21.4 | 28.2 |
| | **MiniLLM** | **60.7** | **26.7** | **47.0** | **14.8** | **50.6** | **17.9**\* | **28.6** | **33.4** |
| LLaMA 13B | Teacher | 79.0 | 29.7 | 75.5 | 23.4 | 65.1 | 19.4 | 35.8 | 38.5 |
| LLaMA 7B | SFT w/o KD | 73.0 | 26.3 | 69.2 | 20.8 | 61.6 | 17.5 | 32.4 | 35.8 |
| | KD | 73.7 | 27.4 | 70.5 | 20.2 | 62.7 | 18.4 | 33.7 | 37.9 |
| | SeqKD | 73.6 | 27.5 | 71.5 | 20.8 | 62.6 | 18.1 | 33.7 | 37.6 |
| | **MiniLLM** | **76.4** | **29.0** | **73.1** | **23.2** | **64.1** | **20.7**\* | **35.5** | **40.2**\* |

The paper's three observations (Sec. 3.2): (1) MiniLLM "outperforms the baselines in almost all cases"; (2) on Vicuna, S-NI and UnNI students even exceed the *teacher's* Rouge-L; (3) the gains are consistent "from 120M to 13B". Honest exceptions (our reading of Table 1): at GPT-2-340M, Dolly R-L (25.4 vs SFT's 25.5) and Vicuna GPT-4 (42.6 vs SeqKD's 43.0); at OPT-2.7B, Dolly R-L (27.4 vs SeqKD's 27.5). The OPT-1.3B Dolly GPT-4 jump of $60.7 - 52.7 = 8.0$ points over the best baseline is the paper's headline example. Slide 25 (Fig. 1) shows the same gap over SeqKD for three teachers across student sizes (chart read: about 4-9 GPT-4-score points above SeqKD at every size).

### Q12.3 And the appendix family? (Table 6)
With GPT-J-6B as teacher, "MiniLLM outperforms the baselines in most cases" (App. C.1) — but not always: on GPT-2-760M the best Dolly R-L is KD's 26.7 (MiniLLM 25.8); on GPT-2-1.5B the best Dolly R-L is SFT w/o KD's 27.6 (which even ties the teacher's 27.3; MiniLLM 25.9). MiniLLM still wins the GPT-4-feedback column in all three GPT-J configurations (54.0 / 59.6 / 63.4).

---

## 13. Why students can beat teachers: exposure bias (slide 27)

### Q13.1 What is exposure bias, and how is it measured?
Models trained with teacher forcing only ever condition on **human or teacher prefixes**; at inference they condition on **their own**, so small errors compound (paper Sec. 3.3 with Bengio et al. 2015). MiniLLM samples from itself, so its training prefixes are its inference prefixes (up to the $\alpha = 0.2$ teacher mix). The paper measures the effect with **ExAccErr** (App. B.5, Eqs. 30-32, following Arora et al. 2022):
$$\mathrm{ExAccErr}(l) = \frac{R(l) - l\,\epsilon(l)}{l\,\epsilon(l)} \times 100\%,$$
where $R(l)$ is the accumulated log-ratio when the prefix comes from the **student** ($y_{\lt t} \sim q_\theta$), and $l\,\epsilon(l)$ is the same with the **oracle (teacher)** prefix; the ratio isolates the error "caused only by exposure bias". Erratum note (verified): the paper prints both sums with upper limit $T$ although both are defined "at the time step $l$" and $\epsilon(l)$ carries a $1/l$ prefactor — read the limits as $l$.
Slide 27 says the excess error "stops growing past ~150 tokens, while the baselines keep drifting" — the paper: "the ExAccErrs of the baselines continuously grow during generation, while MiniLLM has a much lower ExAccErr, and the error stops accumulating in long-text generation ($\gt 150$ tokens)" (Fig. 6; chart read of the plot: baselines near 30-40% by length 250, MiniLLM flattening around 20%).

### Q13.2 How does this explain the Rouge-L wins over the teacher?
Paper Sec. 3.2 (a conjecture, marked as such): teacher-forcing fine-tuning "brings training-inference discrepancy to the teacher model, also known as exposure bias", while MiniLLM's policy-optimisation "samples responses from student models during training and thus alleviates exposure bias". Plus mode-seeking: the student does not need to reproduce the teacher's long tail, and Rouge-L rewards precision of overlap (our reading). A related datapoint: short-answer prompts are weak for *all* methods because training responses are long (Section 15) — a train/eval shift none of the students fixed.

---

## 14. Calibration (slide 28)

### Q14.1 What was measured and found?
ECE on zero-shot classification of SST2 and BoolQ with LLaMA-7B (Table 2, lower ECE is better):

| | SST2 ECE | SST2 Acc | BoolQ ECE | BoolQ Acc |
|---|---:|---:|---:|---:|
| Teacher | 0.025 | 93.0 | 0.356 | 74.5 |
| KD | 0.191 | 84.7 | 0.682 | 63.5 |
| SeqKD | 0.243 | 66.5 | 0.681 | 62.8 |
| MiniLLM | **0.099** | **89.7** | **0.502** | **67.8** |

Paper: "KD and SeqKD models are worse calibrated than the teacher model", suspected because forward KLD "pushes high probabilities to void regions"; MiniLLM "focuses on accurately learning the major parts of the target distribution and narrows the ECE scores gap". Interesting tension the slide does not mention (our reading): policy-optimised models are known to calibrate badly (the paper itself cites GPT-4 for this worry in Sec. 3.3's first paragraph), yet here the RL-trained student is the best-calibrated student — the void-region argument is the paper's proposed explanation, not a proven mechanism.

---

## 15. Response length, teacher scaling, and diversity (slides 30-32)

### Q15.1 Teacher scaling (slide 30)
The paper cites Mirzadeh et al. (2020): bigger teachers "does not guarantee the improvement of student models, sometimes even harming". MiniLLM's result (Figs. 5 and 14, GPT-2 and OPT families, 10 samples per prompt at fixed students): "MiniLLM constantly outperforms SeqKD, and the student model performance is positively correlated with the teacher model sizes" (chart read, GPT-2 family: MiniLLM rises from about 35.8 to 37.3 average GPT-4 score as the teacher grows 340M → 1.5B while SeqKD stays flat near 33.4; OPT family similar from 3B to 13B). Reverse KLD keeps extracting signal from a stronger teacher instead of inheriting its blind spots — the mode-seeking objective makes the *teacher's* long tail less binding (our reading of the mechanism).

### Q15.2 Response length (slide 31)
Fig. 7 (and Fig. 15 for UnNI) splits S-NI by ground-truth length $\le 5$, $[6, 10]$, $\ge 11$ and reports Rouge-L against the SFT baseline. Paper: all methods are low for $\le 5$ tokens — partly a train/eval distribution shift ("most responses in our training set are long sentences") and partly because small output spaces let the student "cover most modes", so "reverse KLD and forward KLD have similar performance"; for $\ge 6$ tokens "the teacher distribution contains more modes than the students", and that is where the gap opens (chart read of Fig. 7: at $[11, +\infty)$ MiniLLM's lead over SFT is about +3 Rouge-L vs about +1.4 for KD and SeqKD). This is the empirical version of Q5.1: the direction matters exactly when the student cannot represent $p$.

### Q15.3 Does mode-seeking collapse diversity? (slide 32)
The worry is real — the paper cites Caccia et al. (2020) that reverse-KLD training "is likely to lose modes". The paper answers in three aspects (Sec. 3.3, following Pang & He 2021): (i) multiple *distinct* responses per prompt — argued unnecessary "for those scenarios demanding high truthfulness and reliability", an explicit concession; (ii) linguistic variety — Dist-4 (Table 3, LLaMA family): Dolly 99.0 vs SFT's 99.5 and teacher's 99.3; (iii) coverage of the real data — test NLL 3.95 vs 3.89 (SFT) and 3.55 (teacher). "MiniLLM preserves the distinct 4-gram proportion ... and language modeling loss on the test set." Caveats (our reading): Dist-4 near 99% is close to saturation, so it is a weak discriminator; and aspect (i), the one that matters for brainstorming, is not measured.

---

## 16. Human preference (slide 29)

### Q16.1 What was measured?
Volunteers compared anonymised responses on 50 SelfInst prompts (App. B.3) between MiniLLM and each baseline, LLaMA-7B student vs LLaMA-13B teacher. Paper: "MiniLLM obtains better human preference than all the baselines, performing comparably to the teacher model." Percentages exist only in the Figure 4 bar chart; our pixel measurement of the chart (approximate, *chart read*):

| Compared against | MiniLLM wins | Tie | MiniLLM loses | wins + ties |
|---|---:|---:|---:|---:|
| SFT w/o KD | ~68% | ~13% | ~18% | ~81% |
| KD | ~60% | ~29% | ~10% | ~89% |
| SeqKD | ~58% | ~26% | ~16% | ~84% |
| Teacher | ~36% | ~26% | ~38% | ~62% |

Slide 29's "wins or ties in roughly two-thirds of comparisons" against the teacher is on the optimistic side of the chart: measured, the sum is about 62%, not 67%. All four claims the paper's text makes (beats all baselines, comparable to the teacher) hold in the chart read.

---

## 17. Ablations: does every fix earn its place? (slides 33-34)

### Q17.1 What was ablated, and what dropped? (Table 4)
GPT-2-1.5B → GPT-2-125M distillation; best validation Rouge-L, and the Dolly test score of that checkpoint (values verified against Table 4):

| Variant | Valid. R-L | Dolly R-L | Drop in valid. R-L |
|---|---:|---:|---:|
| MiniLLM (all three fixes) | 27.4 | 24.6 | — |
| w/o Length Norm. | 17.4 | 14.7 | **10.0** |
| w/o Teacher-Mixed | 22.3 | 20.4 | 5.1 |
| w/o Single-Step | 27.0 | 23.7 | 0.4 |

**Corrections to slide 33.** The slide's headline — "Removing teacher-mixed sampling hurts the most (27.4→17.4 validation Rouge-L)" — attributes the wrong fix: $27.4 \to 17.4$ is **w/o Length Norm.**; removing teacher-mixed sampling gives $27.4 \to 22.3$. Both removals are about *stability*, not the endpoint quality: the paper's Fig. 8 (chart read; legend verified from the render) shows four curves, with the full MiniLLM (red) lowest at about 2 reverse-KLD units, w/o Single-Step (green) noisier at 3.5-4, w/o Length Norm. (blue) high and flat at 4-4.5, and w/o Teacher-Mixed (orange) *descending below 2* with the axis annotation "**Reward Hacking**" pointing at it. The paper's text: "Although the reverse KLDs also decrease without these strategies, ... the models quickly learn to generate repeated, short, or meaningless strings" — the objective score going down is not proof of quality going up. Table 8's qualitative cases show it: for the instruction "we * to know", MiniLLM w/o teacher-mixed outputs just "We to know"; in the product-attribute case it copies the input nearly verbatim ("SAMSUNGC 980 Pro SSD ... AP1500K"), while full MiniLLM produces a clean attribute list.

### Q17.2 What does the single-step removal cost?
Only 0.4 validation / 0.9 test Rouge-L — but Fig. 8's green curve is visibly noisier: "the Single-Step Decomposition effectively reduces the variance of the training process, which also results in higher scores" (Sec. 3.4). Consistent with our own measurement (Section 8): same mean, 6.3x less variance. This is the difference between "changes the destination" (length norm, teacher-mixed) and "changes the ride" (single-step): variance fix vs optimum fix (our summary of Table 4 + Fig. 8).

### Q17.3 The $\alpha$ sweep and $\mathcal L_{\text{PT}}$ ablations
$\alpha$: Fig. 16, summarised in Q9.3 ($\alpha = 0.2$ good everywhere; small models picky, $\alpha = 0$ worst for them). $\mathcal L_{\text{PT}}$: Table 7 (in Q11.2) — classification ability (CLS) clearly needs it (70.2 vs 65.7; 78.8 vs 74.3) at essentially no instruction-following cost.

---

## 18. What the authors give up (limitations)

| Limitation | Evidence |
|---|---|
| Needs white-box access: the full teacher token distribution at every sampled step | the method is unusable for API-only teachers (paper frames itself as white-box KD, Sec. 1) |
| Unstable without the three fixes; needs SFT init and a PPO-style clip | Table 4, Fig. 8, Algorithm 1 |
| Reward-hacking behaviour can hide inside a falling objective | Fig. 8 "Reward Hacking" annotation; Table 8 cases |
| Mode-seeking may lose multiple distinct responses per prompt | Sec. 3.3 aspect (i), an explicit concession |
| Weak on very short-answer prompts | Fig. 7: all methods low on $\le 5$-token answers (train/eval shift) |
| Single-step importance weights are biased | paper's own approximation at Eq. 5 |
| Students beat the teacher only on some Rouge-L columns; the explanation is a conjecture | Sec. 3.2 ("We conjecture...") |

---

## Reading list (slide 35)

- Gu, Dong, Wei, Huang — *MiniLLM: Knowledge Distillation of Large Language Models*, ICLR 2024 (arXiv 2306.08543); every figure and table above.
- Official code, data and checkpoints: `github.com/microsoft/LMOps/tree/main/minillm` (verified 11 Dec 2026: `losses.py` normaliser, `arguments.py` defaults, `train_base_xl.sh` flags).
- Hinton, Vinyals, Dean — the original KD (soft targets, temperature).
- Huszar — *How (not) to train your generative model* (mode-covering vs mode-seeking).
- Kim & Rush — *Sequence-Level Knowledge Distillation* (SeqKD).
- Ouyang et al. — InstructGPT / RLHF (the two-phase pipeline MiniLLM mirrors).
- Agarwal et al. — *GKD: on-policy distillation* (arXiv 2306.13649) — student-generated sequences with teacher feedback.

---

## Revision bullets

- Ordinary training: cross-entropy against a one-hot; $-\log q_\theta(y_t) = 0.5108$ at $q = 0.60$. KD swaps in the teacher: $\mathcal L_{\text{KD}} = H(p) + \mathrm{KL}[p\|q_\theta]$; with the slide-6 numbers $0.9048 + 0.0396 = 0.9444$, floor $H(p)$, not 0.
- Chain rule: $\log\frac{p(y|x)}{q_\theta(y|x)} = \sum_t \log\frac{p(y_t|y_{\lt t},x)}{q_\theta(y_t|y_{\lt t},x)}$; $0.1542 + 0.3365 = 0.4906$.
- Word-level KD: data prefixes + full soft target; SeqKD: teacher prefixes + one-hot; both are forward KL and both are teacher-forced.
- Forward KL punishes missing teacher mass (mode-covering; $q = 0.001$ vs $p = 0.30$ costs 1.711); reverse punishes void mass (mode-seeking; $q = 0.20$ vs $p = 0.01$ costs 0.599). Support: $q(y) \gt 0, p(y) = 0 \Rightarrow \mathrm{KL}[q\|p] = \infty$.
- Gaussian toy: forward = moment matching $\mathcal N(4.10, 3.42^2)$ ($\mathrm{KL}[p\|q] = 0.502$, 212 of 1000 void mass vs teacher's 18); reverse locks the big mode $\mathcal N(2.01, 1.02^2)$, $\mathrm{KL}[q\|p] = 0.353 \approx \log(1/0.7)$; worse local optimum $(8.86, 1.69)$, 1.184.
- Eq. 1: $\min_\theta \mathrm{KL}[q_\theta\|p]$, $y \sim q_\theta$; = maximise $\mathbb E_q \log p + H(q)$.
- Eq. 2 by log-derivative trick + causality: $\nabla\mathcal L = -\mathbb E[\sum_t (R_t - 1)\nabla\log q_\theta(y_t)]$; $R_t = \sum_{t' \ge t} \log(p/q_\theta)$; $-1$ is a zero-expectation baseline.
- Single-step: $\mathbb E_{y_t}[r_t] = -\mathrm{KL}[q_\theta(t)\|p(t)]$ computed exactly over $V$; grad w.r.t. logits $q_i(f_i - \mathbb E_q f)$; variance 3.14 → 0.50 (6.3x), mean unchanged.
- Teacher-mixed: $\tilde p = 0.2 p + 0.8 q_\theta$; exact weights $w_t = \prod q/\tilde p$ have variance $m^t - 1$ ($m = 1.0996 \Rightarrow 114$ at $t = 50$); paper uses the per-step weight, bounded by $1/(1-\alpha) = 1.25$ (biased).
- Length norm: mean over remaining tokens, not sum ($-14.7 \to -0.3$); paper prints $T - t - 1$ though the sum has $T - t$ terms; code divides by the summed count.
- Algorithm 1: SFT init (lowest val loss) → on-policy update $(\nabla L)_{\text{Single}} + (\nabla L)^{\text{Norm}}_{\text{Long}}$ (PPO clip 0.2) $+ \nabla L_{\text{PT}}$; lr 5e-6, batch 64, 256 rollouts, 4 PPO epochs, 5000 steps, final checkpoint by validation Rouge-L; code adds $\gamma = 0.95$, reward scaling 0.5, whitening.
- Results: best student in almost all Table 1 cells, 120M→13B; e.g. LLaMA-7B Dolly GPT-4 76.4 vs KD 73.7; OPT-1.3B 60.7 vs best baseline 52.7; exceptions 340M/2.7B Rouge-L cells and some Table 6 Dolly cells.
- Exposure bias: ExAccErr stops growing past ~150 tokens for MiniLLM; the teacher's own teacher-forcing explains Rouge-L wins (conjecture).
- Calibration: ECE 0.099 vs 0.191/0.243 (SST2); diversity: Dist-4 99.0 vs 99.5 (near-saturated metric); length effect: gap opens at $\ge 6$-token ground truth.
- Ablations (Table 4): w/o length norm 27.4→17.4 (biggest), w/o teacher-mixed →22.3, w/o single-step →27.0 but much noisier (Fig. 8: orange = w/o teacher-mixed dives under the "Reward Hacking" annotation).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code says | Status |
|---|---|---|---|
| Ablation attribution (slide 33) | "removing teacher-mixed sampling hurts the most (27.4→17.4)" | Table 4: 17.4/14.7 is w/o **Length Norm.**; w/o Teacher-Mixed is 22.3/20.4 | **slide error (corrected)** |
| Fig. 8 curves | "right plot, orange" shows reverse KLD falling while reward hacking | legend verified from the figure render: orange = w/o Teacher-Mixed, annotated "Reward Hacking", dips below ~2 | confirmed (chart read) |
| Eq. 6 normaliser | slide 22 calls it "normalize ... by how many tokens remain" | paper prints $1/(T - t - 1)$ but sums $T - t$ terms; `losses.py::_get_advantages_and_returns` divides by the number of summed tokens (a mean; optionally $\gamma$-discounted with 0.95) | paper typo; code-verified |
| Slide 21's reward phrasing | $R_t$ = "how much more the teacher likes the rest of this response ... than the student expects" | Eq. 2: $R_t = \sum_{t' \ge t}\log(p/q_\theta)$, no expectation subtracted | slide imprecise (clarified) |
| Student sizes | "GPT-2 125M/340M/760M" | Table 1 and abstract say 120M; Fig. 1/5 captions say 125M | both in the paper; slide matches the captions |
| GPT-J teacher's students | "GPT-J 6B / OPT 13B → OPT 1.3B/2.7B/6.7B" | Table 6: GPT-J-6B → GPT-2-760M, GPT-2-1.5B, GPT-Neo-2.7B; OPT-13B → OPT family | slide conflates two configurations (corrected) |
| Slide-14 toy distributions | forward $q = [0.03, 0.47, 0.47, 0.03]$, reverse $q = [0.80, 0.20, 0, 0]$ | illustrative, not optima of the implied bump family ($\mathrm{KL}[p\|q] = 2.66$; $\mathrm{KL}[q\|p] = 0.99$); computed optima: $[0.25,\dots]$ with 0.50 void mass (KL 0.595) and $\approx[0.98, 0.02, 0, 0]$ (KL 0.692) | slide-only (unverified) for the printed vectors; lesson gives the computed ones |
| Human eval "roughly two-thirds" wins-or-ties vs teacher | slide 29 | Fig. 4 pixel read: ~36% wins + ~26% ties = ~62% | chart read (approximate); slide slightly high |
| "Better calibrated", "ExAccErr stops growing > 150 tokens", "0.2 suitable", "preserves diversity" | slides 28, 27, 30/32 | Table 2 (0.099 vs 0.191/0.243), Sec. 3.3 quote, Fig. 16 + C.4 text, Table 3 | confirmed |
| Table-1 numbers | slides 25-26 | Table 1 verified row by row; exceptions: 340M Dolly/Vicuna cells, 2.7B Dolly R-L | confirmed, exceptions noted |
| KD baseline design | slide 24 "word-level, forward KLD" | B.1: distillation loss mixed 0.5 with the LM loss (LightPAFF-style) | confirmed (detail added) |
| GKD self-study (slide 12) | "works better when the sequence comes from the student" | GKD abstract confirms the self-generated-sequence design and its motivation; the comparative ranking was not re-checked | partly verified |
| Code-only training details | not on slides | $\gamma = 0.95$, reward-scaling 0.5, kd-ratio 0.5, warmup 100, whitening, per-device batch from `arguments.py`/script | code-verified 11 Dec 2026 |
| "10 hours on 16 GPUs" | not on slide | B.1 prints "ours" (typo for hours) | confirmed with typo noted |

Every derived number above was recomputed (Python for grid searches and Monte-Carlo; node test `wtest/dwtest_minillm.js` for the widget math, the exact gradient vs finite differences, the MC variance 3.14 vs 0.50, the weight-growth table 0.10/0.61/5.67/114, and the normaliser values -0.4/-0.30625). Chart-read values (Figs. 4-8, 14-16) are marked as such and carry no test claims.
