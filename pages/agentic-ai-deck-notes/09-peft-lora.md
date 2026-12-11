# Parameter-efficient fine-tuning: LoRA (a question-driven lesson)

Deck: `slides/peft-slides.pdf` (8 slides). Main source: the **LoRA paper** (Hu, Shen, Wallis, Allen-Zhu, Li, Wang, Wang, Chen, Microsoft; arXiv 2106.09685 v2, ICLR 2022; local copy `papers/03_LoRA.pdf`). Second sources, used for the other PEFT families: Houlsby et al. 2019 (adapters, arXiv 1902.00751), Li & Liang 2021 (Prefix-Tuning, arXiv 2101.00190), Lester et al. 2021 (prompt tuning, arXiv 2104.08691), Ben-Zaken et al. 2021 (BitFit, arXiv 2106.10199), Liu et al. 2022 (T-Few / (IA)$^3$, arXiv 2205.05638), Lialin et al. 2023 (the PEFT survey named "start here" on slide 8, arXiv 2303.15647). The verified chapter is `guide/12-lora-peft.md` (math, worked examples, errata).
Rule: the papers decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Explanations that are not in a source are marked *our reading*. Every arithmetic claim below was recomputed in Python (91 checks, see the closing box).
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lessons: [01 BERT and GPT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md). Full chapter with proofs: `guide/12-lora-peft.md`.

---

## 0. The flow of the deck

One problem drives the deck: **a pretrained model should not need a full 350 GB copy for every task.** The deck builds one fix with three ingredients: rank (what "small change" means), a low-rank parallel update (learn B and A, not $\Delta W$), and the arithmetic that shows the fix is safe.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar9" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar9)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">full fine-tuning</text><text x="105" y="100">changes every weight:</text><text x="105" y="118">gradients + Adam state</text><text x="105" y="136">+ a 350 GB copy per task</text>
<text x="325" y="62" font-weight="bold">2. Four families</text><text x="325" y="82">additive, selective,</text><text x="325" y="100">reparameterization,</text><text x="325" y="118">soft-prompt</text><text x="325" y="136">(+ what rank means)</text>
<text x="545" y="62" font-weight="bold">3. LoRA</text><text x="545" y="82">h = W0x + (a/r)BAx</text><text x="545" y="100">B = 0 at step 0,</text><text x="545" y="118">alpha over r scaling,</text><text x="545" y="136">merge with W</text>
<text x="760" y="62" font-weight="bold">4. The evidence</text><text x="760" y="82">256x per matrix,</text><text x="760" y="100">0.124% per model,</text><text x="760" y="118">r = 1 works,</text><text x="760" y="136">rank ablations</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: the change to each weight is small, so describe it with two thin matrices and never touch the rest.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (full fine-tuning cost), 3 (PEFT families), 5 (the LoRA idea), 7 (parameter arithmetic) | full sections with questions |
| EXAMPLE | 4 (rank by row reduction), 6 (numeric merged/separate check) | "try it" numbers inside the KEY sections they support |
| REFERENCE | 1 (title), 8 (reading list) | listed in the reading list at the end |

Three paper-only sections complete what the slides promise but do not contain: merging and serving many tasks (Section 7), the rank and target-matrix experiments that justify rank $r$ (Section 8), and a comparison of all families (Section 9).

### Background box: words you need first

- **Fine-tuning**: continue training a pretrained model on a small labeled dataset for one task.
- **Weight matrix** $W_0$: a block of pretrained numbers, here one dense layer of a Transformer. The subscript 0 marks it frozen.
- **Frozen**: held fixed during training. No gradient is computed for it, and no optimizer state is stored for it.
- **Gradient**: the direction each trainable number should move to reduce the loss. **Adam**: the optimizer used here; for every trainable number it keeps two extra running averages ("moments", called $m$ and $v$).
- **Optimizer state**: the extra numbers Adam stores besides the weights. This, not the gradients themselves, is the memory bottleneck during training.
- **Check point**: the trainable parameters saved to disk after training, needed to switch back to the task later.
- **Rank**: the number of linearly independent rows of a matrix. A rank-$r$ matrix is fully described by $r$ directions.
- **Low-rank**: $r$ much smaller than the matrix size. A $12288 \times 12288$ matrix has rank at most 12288; LoRA uses $r$ between 1 and 64.
- **Latency**: wall-clock time of one model call. Added latency means users wait longer.
- **fp16**: 2 bytes per stored number, the usual inference precision. **Mixed precision**: fp16 weights, fp32 master copy and optimizer state, the usual training setup.
- **VRAM**: GPU memory. **Sequence length**: tokens processed together in one call.
- **Target matrices**: the weight matrices a PEFT method attaches to (here $W_q, W_k, W_v, W_o$, the four attention projections).

---

## 1. Why full fine-tuning cannot scale (slide 2)

### Q1.1 What exactly does full fine-tuning train, and where does its cost go?
The paper (Sec. 5.1): "Fine-Tuning (FT) is a common approach to adaptation ... all model parameters undergo gradient updates." So full FT trains $|\Delta\Phi| = |\Phi_0|$ numbers (Eq. 1 of the paper). Two costs follow, and the paper names both (Sec. 1, opening):

1. **Training memory**: every trainable parameter carries its fp16 weight, fp16 gradient, fp32 master copy and two fp32 Adam moments, i.e. 16 B/parameter in mixed precision ($2+2+4+4+4$).

| Model | Weights | Grads + Adam states (16 B/param) | Total, no activations |
|---|---|---|---|
| 7B | 14 GB | 112 GB | about **112 GB** |
| 13B | 26 GB | 208 GB | about **208 GB** |
| 175B | 350 GB | 2,800 GB | about **3.1 TB** |

(Computed by us; the paper does not print this table. All-fp32 Adam is the same 16 B/param; all-fp16 Adam would be 8 B/param.)

2. **Per-task storage**: "deploying independent instances of fine-tuned models, each with 175B parameters, is prohibitively expensive" (abstract). Each task needs its own 350 GB copy in fp16.

> *Interactive widget `mem-calc` is in the HTML version.*

### Q1.2 What does the paper actually gain with LoRA, and where does the "3x" come from?
The abstract: LoRA can "reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times". Sec. 4.2 gives the numbers behind that: on GPT-3 175B, VRAM during training falls "from 1.2TB to 350GB", and "we reduce that VRAM usage by up to 2/3 ... as we do not need to store the optimizer states for the frozen parameters".
Where does 3x come from? The paper never states its byte accounting (verified twice, see `guide/12-lora-peft.md` erratum E4). One reading that reproduces both numbers: count weights plus the two Adam moments at the same precision. Full training then stores about 3 copies of $N$ numbers (weights, $m$, $v$; gradients and rounding push 1.05 TB up to the paper's 1.2 TB), and LoRA stores 1 (the frozen $W_0$) plus a tiny trainable set. Our own arithmetic: $175\times10^9\times2$ B = 350 GB, and $3\times350\text{ GB}=1.05$ TB. **In an exam, state your accounting explicitly**, because activations and KV cache are excluded from both.

### Q1.3 Why is the full-update formulation the right baseline to fail?
Eq. 1 of the paper maximises the task likelihood over all parameters:
$$\max_{\Phi}\sum_{(x,y)\in\mathcal{Z}}\sum_{t=1}^{|y|}\log P_\Phi(y_t\mid x,y_{\lt t})$$
and Eq. 2 reformulates it with a much smaller parameter set $\Theta$: $\max_\Theta \log P_{\Phi_0+\Delta\Phi(\Theta)}$ with $|\Theta|\ll|\Phi_0|$. The paper prints the ratio it reaches: $|\Theta| = 37.7$M or 4.7M trainable parameters on GPT-3, and Sec. 2 says $|\Theta| = 0.01\%$ of $|\Phi_0|$ ("can be as small as 0.01% of $|\Phi_0|$"). Check: 4,718,592 / 175,255,806,208 $\approx$ 0.0027%, and 18,874,368 / 175B $\approx$ 0.0108%, so the printed "0.01%" fits the $r=4$, $W_q,W_v$ setting.

---

## 2. What is PEFT? Four families and what they cost (slide 3)

### Q2.1 What does "parameter-efficient" mean, and how do the four families differ?
Slide 3: train "under 1%" of the parameters, freeze the rest. (Paper: on GPT-3 it is as small as 0.01%, an order below one percent.) The taxonomy on the slide matches the survey the deck names as the starting point (Lialin et al., Sec. 1: additive, selective, reparameterization; plus soft-prompt methods):

| Family | What is trained | Where it sits | First result to know (paper, number) |
|---|---|---|---|
| Additive | new modules inserted in series | between sub-layers | Adapters (Houlsby 2019): bottleneck "2md + d + m" params per adapter, "0.5-8% of the parameters of the original model" |
| Selective | a subset of existing weights | biases only | BitFit (Ben-Zaken 2021): BERT-large biases are "0.09%" of the model |
| Reparameterization | a compressed update of existing weights | parallel to $W_0$ | **LoRA** (Hu 2021): $r(d+k)$ per matrix, $r \ll \min(d,k)$ |
| Soft-prompt | vectors added to input or activations | in the context, or in every layer's keys and values | Prefix-Tuning (Li & Liang 2021): "0.1% of the parameters"; prompt tuning (Lester 2021): a 5-token prompt for T5-XXL is 20,480 parameters |

The two soft-prompt methods differ (the slide merges them): prefix-tuning adds trainable vectors that become keys and values **at every layer** (Li & Liang, Sec. 4.2, Eq. 3); prompt tuning adds one soft prompt to the **input embedding only** (Lester, Sec. 3).

<svg viewBox="0 0 860 300" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="13">
  <defs><marker id="p1" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>
  <g font-weight="bold">
  <text x="120" y="24" text-anchor="middle">additive (adapter)</text>
  <text x="340" y="24" text-anchor="middle">soft-prompt (prefix)</text>
  <text x="555" y="24" text-anchor="middle">selective (BitFit)</text>
  <text x="760" y="24" text-anchor="middle">reparam. (LoRA)</text>
  </g>
  <g stroke="#333" marker-end="url(#p1)">
    <line x1="115" y1="150" x2="115" y2="172"/><line x1="115" y1="212" x2="115" y2="230"/><line x1="115" y1="256" x2="115" y2="274"/>
    <line x1="245" y1="45" x2="285" y2="45"/>
  </g>
  <rect x="55" y="110" width="120" height="40" rx="6" fill="#f1f3f5" stroke="#495057"/><text x="115" y="135" text-anchor="middle">sub-layer</text>
  <rect x="55" y="172" width="120" height="40" rx="6" fill="#ffe3e3" stroke="#c92a2a"/><text x="115" y="190" text-anchor="middle" font-size="12">down to m, nonlinearity,</text><text x="115" y="204" text-anchor="middle" font-size="12">up to d (+ skip)</text>
  <rect x="55" y="230" width="120" height="26" rx="6" fill="#f1f3f5" stroke="#495057"/><text x="115" y="248" text-anchor="middle">sub-layer</text>
  <rect x="55" y="274" width="120" height="24" rx="6" fill="#ffe3e3" stroke="#c92a2a"/><text x="115" y="291" text-anchor="middle" font-size="12">adapter again</text>
  <text x="115" y="120" text-anchor="middle" font-size="11" fill="#888">[ series: deeper net ]</text>
  <rect x="230" y="28" width="220" height="34" rx="6" fill="#d0ebff" stroke="#1971c2"/><text x="340" y="50" text-anchor="middle" font-size="12">trainable prefix vectors (context)</text>
  <rect x="240" y="110" width="90" height="50" rx="6" fill="#f1f3f5" stroke="#495057"/><text x="285" y="135" text-anchor="middle" font-size="12">layer 1</text>
  <rect x="350" y="110" width="90" height="50" rx="6" fill="#f1f3f5" stroke="#495057"/><text x="395" y="135" text-anchor="middle" font-size="12">layer 2</text>
  <g stroke="#1971c2" marker-end="url(#p1)"><line x1="285" y1="62" x2="285" y2="108"/><line x1="395" y1="62" x2="395" y2="108"/></g>
  <text x="340" y="185" text-anchor="middle" font-size="12" fill="#1971c2">prefix feeds keys/values at every layer</text>
  <text x="340" y="202" text-anchor="middle" font-size="12" fill="#1971c2">(prompt tuning: input only)</text>
  <rect x="480" y="110" width="150" height="120" rx="6" fill="#f1f3f5" stroke="#495057"/>
  <g fill="#e8590c"><circle cx="520" cy="140" r="4"/><circle cx="600" cy="140" r="4"/><circle cx="520" cy="200" r="4"/><circle cx="600" cy="200" r="4"/></g>
  <g fill="#adb5bd"><circle cx="540" cy="140" r="3"/><circle cx="560" cy="140" r="3"/><circle cx="580" cy="140" r="3"/><circle cx="540" cy="170" r="3"/><circle cx="560" cy="170" r="3"/><circle cx="580" cy="170" r="3"/><circle cx="520" cy="170" r="3"/><circle cx="600" cy="170" r="3"/><circle cx="540" cy="200" r="3"/><circle cx="560" cy="200" r="3"/><circle cx="580" cy="200" r="3"/><circle cx="520" cy="230" r="3"/><circle cx="540" cy="230" r="3"/><circle cx="565" cy="222" r="3"/><circle cx="585" cy="228" r="3"/><circle cx="600" cy="228" r="3"/></g>
  <text x="555" y="255" text-anchor="middle" font-size="12" fill="#e8590c">orange dots train (biases),</text>
  <text x="555" y="272" text-anchor="middle" font-size="12" fill="#555">all grey dots frozen</text>
  <rect x="665" y="100" width="110" height="44" rx="6" fill="#f1f3f5" stroke="#495057"/><text x="720" y="122" text-anchor="middle">W0 frozen</text><text x="720" y="137" text-anchor="middle" font-size="11">d x k</text>
  <rect x="665" y="190" width="68" height="30" rx="6" fill="#fff4e0" stroke="#e8590c"/><text x="699" y="209" text-anchor="middle" font-size="12">A (r x k)</text>
  <rect x="737" y="190" width="68" height="30" rx="6" fill="#fff4e0" stroke="#e8590c"/><text x="771" y="209" text-anchor="middle" font-size="12">B (d x r)</text>
  <g stroke="#333" marker-end="url(#p1)"><line x1="699" y1="190" x2="708" y2="146"/><line x1="762" y1="190" x2="750" y2="146"/></g>
  <text x="765" y="250" text-anchor="middle" font-size="12" fill="#e8590c">parallel: merge to</text>
  <text x="765" y="267" text-anchor="middle" font-size="12" fill="#e8590c">W0 + (a/r)BA after training</text>
</svg>

### Q2.2 Did the LoRA authors actually compare all four families? What did they find?
Yes, on GPT-3 175B (Sec. 5.5, Table 4; WikiSQL accuracy / MNLI-m accuracy / SAMSum Rouge):

| Method | Trainable params | WikiSQL | MNLI-m | SAMSum (R1/R2/RL) |
|---|---:|---:|---:|---|
| Fine-Tune | 175,255.8M | 73.8 | 89.5 | 52.0/28.0/44.5 |
| BitFit | 14.2M | 71.3 | 91.0 | 51.3/27.4/43.5 |
| PreEmbed (prefix embeddings) | 3.2M | 63.1 | 88.6 | 48.3/24.2/40.5 |
| PreLayer (prefix layers) | 20.2M | 70.1 | 89.5 | 50.8/27.3/43.5 |
| AdapterH | 7.1M | 71.9 | 89.8 | 53.0/28.9/44.8 |
| AdapterH | 40.1M | 73.2 | 91.5 | 53.2/29.0/45.1 |
| **LoRA** | **4.7M** | 73.4 | **91.7** | **53.8/29.8/45.9** |
| **LoRA** | 37.7M | **74.0** | 91.6 | 53.4/29.2/45.1 |

The paper's own summary: "LoRA performs better than prior approaches, including full fine-tuning", with noise "around +/-0.5%, MNLI-m +/-0.1%, and SAMSum +/-0.2/0.2/0.1". Two more evidence rows complete the picture. On GLUE (Table 2): RoBERTa-base full FT scores 86.4 average with 125.0M parameters, LoRA scores **87.2** with 0.3M; DeBERTa-XXL full FT 91.1 with 1500M, LoRA **91.3** with 4.7M. On E2E NLG (Table 3): GPT-2 medium full FT (354.92M) has BLEU 68.2; LoRA (0.35M) has BLEU **70.4**. So at every scale LoRA matched or beat fine-tuning while training about 0.003-0.011% of the parameters (the abstract's "10,000 times" is the rounded reduction used for checkpoints and parameter counts alike; the model-level arithmetic in Q6.2 gives 4,644x-37,288x depending on $r$, and 9,272x for checkpoints, which the paper rounds).

Two things to read carefully in Table 4:

- PreEmbed at 3.2M is clearly below the others (63.1 on WikiSQL), and Table 15 (App. F.2) shows why prefix methods were abandoned in the GPT-3 study: as parameters grow, PrefixEmbed gets **worse** (63.1 at 3.2M, back to 55.9 at 6.4M: "worse as we increase the number of trainable parameters"). This is the paper's "non-monotonic" observation, confirmed in its Sec. 5.5: "not all methods benefit monotonically from having more trainable parameters".
- AdapterH at 40.1M (73.2/91.5) is genuinely strong, so on quality alone adapters are competitive with LoRA; their disadvantage is latency, not accuracy. See Q2.3.

### Q2.3 When does each family fit? (a first comparison; Section 9 has the full one)
The decisive axes are where the trained parameters *sit*, because that decides inference cost:

| Method | Extra inference cost | Why |
|---|---|---|
| Adapter | a serial extra layer per sub-layer; Table 1: +20.7% (AdapterL) and +30.3% (AdapterH) latency at batch 1, seq 128 | cannot be merged into $W_0$ (nonlinearity inside); see Q4.5 |
| BitFit | none (biases stay in place) | but only 0.09% of params, limited capacity |
| Prefix / prompt | prompt tuning: none of the weights change, but every request carries extra context tokens; prefix: every layer's keys and values are longer | uses sequence length; hard to optimise (Q9.2) |
| LoRA | exactly 0 once merged | $W_0x + \frac{\alpha}{r}BAx = (W_0+\frac{\alpha}{r}BA)x$; same shape, same FLOPs (Sec. 4.1: "we can explicitly compute and store W = W0 + BA and perform inference as usual") |

---

## 3. What is rank, and why should a small change be low-rank? (slide 4)

### Q3.1 How is rank defined and computed? (try the slide's example)
Rank is "the number of linearly independent rows" (slide 4; equivalently of columns). Computation: subtract multiples of one row from another until rows become zero; the count of surviving non-zero rows is the rank. Slide 4's example, verifiable by hand:

$$M=\begin{pmatrix}1 &2\\ 2 &4\\ 3 &6\end{pmatrix}
\xrightarrow[\;R_3\to R_3-3R_1\;]{\;R_2\to R_2-2R_1\;}
\begin{pmatrix}1 &2\\ 0 &0\\ 0 &0\end{pmatrix}\;\Rightarrow\;\operatorname{rank}(M)=1 .$$

$M$ is $3\times2$ with 6 entries, all determined by 5 numbers: $M=\begin{pmatrix}1\\2\\3\end{pmatrix}\begin{pmatrix}1&2\end{pmatrix}$, an outer product. (numpy: its only non-zero singular value is 8.37.) The identity $I_3$ has no redundant row, so $\operatorname{rank}(I_3)=3$: full rank.

### Q3.2 Why is a low-rank update the right model for fine-tuning specifically?
Two pieces of prior evidence the paper cites (Sec. 4.1): Aghajanyan et al. (2020) show pretrained LMs "have a low 'intrinsic dimension' and can still learn efficiently despite a random projection to a smaller subspace", and Li et al. (2018) precede them. On top of that, the paper states its own hypothesis: "the updates to the weights also have a low 'intrinsic rank' during adaptation". Note the asymmetry: $W_0$ itself is full-rank; the *change* is claimed low-rank (also guide ch. 12).
Feel what this means numerically: replacing all of $\Delta W$ with the best rank-$r$ approximation is exactly what the factors $B, A$ can represent. For a $12288\times12288$ GPT-3 projection, rank 4 uses $4\times24576=98{,}304$ numbers instead of $150{,}994{,}944$, i.e. **1536 times fewer**; for the $4096\times4096$ matrices of slide 7, the same factor is 256 for $r=8$.

<svg viewBox="0 0 760 240" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="13">
  <text x="330" y="22" text-anchor="middle" font-weight="bold">How much of a synthetic update lives in two directions?</text>
  <line x1="70" y1="196" x2="520" y2="196" stroke="#333"/>
  <line x1="70" y1="196" x2="70" y2="30" stroke="#333"/>
  <text x="34" y="120" transform="rotate(-90 34 120)" text-anchor="middle">singular value</text>
  <rect x="90" y="32" width="42" height="164" fill="#1971c2"/><text x="111" y="26" text-anchor="middle">5.02</text>
  <rect x="150" y="127" width="42" height="69" fill="#1971c2"/><text x="171" y="121" text-anchor="middle">2.11</text>
  <rect x="210" y="190" width="42" height="6" fill="#adb5bd"/><text x="231" y="184" text-anchor="middle">0.30</text>
  <rect x="270" y="191" width="42" height="5" fill="#adb5bd"/><text x="291" y="185" text-anchor="middle">0.29</text>
  <rect x="330" y="192" width="42" height="4" fill="#adb5bd"/><text x="351" y="186" text-anchor="middle">0.23</text>
  <rect x="390" y="194" width="42" height="2" fill="#adb5bd"/><text x="411" y="188" text-anchor="middle">0.10</text>
  <rect x="450" y="195" width="42" height="1.2" fill="#adb5bd"/><text x="471" y="189" text-anchor="middle">0.04</text>
  <text x="305" y="222" text-anchor="middle">singular value index (an 8 x 8 synthetic Delta W: rank 2 signal + noise)</text>
  <text x="560" y="60">blue: the two signal directions</text>
  <text x="560" y="80">grey: noise floor</text>
  <text x="560" y="115">energy in top 1: 84.3%</text>
  <text x="560" y="135">energy in top 2: 99.2%</text>
  <text x="560" y="155">best rank-2 error: 8.9%</text>
  <text x="560" y="190" font-size="12">our synthetic example, computed in</text>
  <text x="560" y="206" font-size="12">numpy; the paper's evidence is Fig. 3-4</text>
</svg>

**Takeaway:** "low-rank" is a statement about $\Delta W$, not about $W_0$; it says a handful of directions describe the adaptation.

---

## 4. LoRA: the low-rank update (slide 5)

### Q4.1 What is the exact formula, and what do the shapes mean?
The paper (Sec. 4.1, Eq. 3): "For h = W0x, our modified forward pass yields $h = W_0x + \Delta W x = W_0x + BAx$", with a scaling added in the same section: "We then scale $\Delta Wx$ by $\frac{\alpha}{r}$, where $\alpha$ is a constant in $r$". With the slide's row-vector notation:

$$H \;=\; X\Big(W_0 + \frac{\alpha}{r}\,BA\Big)$$

- $W_0\in\mathbb{R}^{d\times d_{\text{out}}}$: frozen pretrained weight ($d$ inputs, $d_{\text{out}}$ outputs).
- $A\in\mathbb{R}^{r\times d_{\text{out}}}$, $B\in\mathbb{R}^{d\times r}$: the only trainable matrices. The paper's column convention calls them $A\in\mathbb{R}^{r\times k}$, $B\in\mathbb{R}^{d\times r}$ with $\operatorname{rank}\,r\ll\min(d,k)$; the slide transposes everything (row inputs), which costs nothing.
- $\frac{\alpha}{r}$: fixed scale (Q4.4).

<svg viewBox="0 0 780 330" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="14">
  <defs><marker id="p2" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#333"/></marker></defs>
  <rect x="20" y="150" width="100" height="40" rx="6" fill="#e7f5ff" stroke="#1971c2"/><text x="70" y="175" text-anchor="middle">x in R^d</text>
  <g stroke="#333" marker-end="url(#p2)"><line x1="120" y1="170" x2="175" y2="80"/><line x1="120" y1="170" x2="175" y2="245"/></g>
  <rect x="175" y="45" width="235" height="76" rx="8" fill="#f1f3f5" stroke="#495057"/>
  <text x="292" y="75" text-anchor="middle" font-weight="bold">W0  (d x d_out)  FROZEN</text>
  <text x="292" y="100" text-anchor="middle" font-size="12">no gradient, no Adam state</text>
  <rect x="175" y="215" width="85" height="66" rx="6" fill="#fff4e0" stroke="#e8590c"/>
  <text x="217" y="243" text-anchor="middle" font-weight="bold">A</text><text x="217" y="262" text-anchor="middle" font-size="12">(r x d_out), random init</text>
  <g stroke="#333" marker-end="url(#p2)"><line x1="260" y1="248" x2="308" y2="248"/></g>
  <text x="284" y="238" text-anchor="middle" font-size="12">Ax (r)</text>
  <rect x="308" y="215" width="102" height="66" rx="6" fill="#fff4e0" stroke="#e8590c"/>
  <text x="359" y="243" text-anchor="middle" font-weight="bold">B</text><text x="359" y="262" text-anchor="middle" font-size="12">(d x r), init all zeros</text>
  <rect x="425" y="222" width="72" height="50" rx="6" fill="#eef4ff" stroke="#3b5bdb"/>
  <text x="461" y="242" text-anchor="middle">x a/r</text><text x="461" y="259" text-anchor="middle" font-size="11">a = alpha (Q4.3)</text>
  <g stroke="#333" marker-end="url(#p2)"><line x1="410" y1="80" x2="545" y2="150"/><line x1="497" y1="272" x2="545" y2="196"/></g>
  <circle cx="556" cy="172" r="17" fill="#ebfbee" stroke="#2f9e44"/><text x="556" y="178" text-anchor="middle" font-weight="bold" font-size="20">+</text>
  <g stroke="#333" marker-end="url(#p2)"><line x1="573" y1="172" x2="630" y2="172"/></g>
  <rect x="630" y="152" width="110" height="40" rx="6" fill="#e7f5ff" stroke="#1971c2"/><text x="685" y="177" text-anchor="middle">h in R^d_out</text>
  <text x="420" y="132" font-size="12" fill="#555">W0 x  (2*d*d_out FLOPs)</text>
  <text x="500" y="305" text-anchor="middle" font-size="13" fill="#2f9e44">after training: W = W0 + (a/r)BA ; same shape as W0, so zero added latency</text>
  <text x="240" y="330" text-anchor="middle" font-size="13" fill="#e8590c">trainable: r(d + d_out) numbers per adapted matrix, r much smaller than min(d, d_out)</text>
</svg>

Why does $BA$ have rank at most $r$? Every column of $BA$ is $B$ times a column of $A$, so all columns lie in the column space of $B$, which is at most $r$-dimensional; hence $\operatorname{rank}(BA)\le\operatorname{rank}(B)\le r$ (our proof; the paper simply says it represents $\Delta W$ with "$W_0+BA$, where $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times k}$, $r\ll\min(d,k)$", Sec. 4.1).

**Computation order matters** (our reading): during training never form $BA$. Compute $Ax$ first (which costs $r\cdot d_{\text{out}}$, then $d\cdot r$): total $r(d+d_{\text{out}})$ FLOPs instead of the $O(d\cdot d_{\text{out}}\cdot r)$ of forming $BA$ first.

> *Interactive widget `lora-rank` is in the HTML version.*

### Q4.2 Why is $B$ initialised to zero and $A$ to small random values?
The slide's claim: "B is initialized to all zeros (and A to small random values), so $\Delta W = 0$ and training starts exactly at the pretrained model." The paper: "We use a random Gaussian initialization for A and zero for B, so $\Delta W = BA$ is zero at the beginning of training" (Sec. 4.1). (In the official code, `loralib` initialises $A$ with kaiming-uniform; the paper's Gaussian and code's kaiming are both "small random" — https://github.com/microsoft/LoRA, file `loralib/layers.py`.)

Why the asymmetry matters: work out the gradients. With $s=\alpha/r$, $u=Ax\in\mathbb{R}^r$, $g=\partial\mathcal{L}/\partial h\in\mathbb{R}^{d}$ (our derivation from $h=W_0x+sBu$):

$$\frac{\partial\mathcal{L}}{\partial B}=s\,g\,u^{\top}=s\,g\,(Ax)^{\top},\qquad
\frac{\partial\mathcal{L}}{\partial A}=s\,(B^{\top}g)\,x^{\top}.$$

At step 0 with random $A$, zero $B$:

- $u=Ax\neq0$ (because $A$ is random), so $\nabla_B = s\,g(Ax)^{\top}\neq0$: **$B$ moves first**.
- $B^{\top}g=0$, so $\nabla_A=0$: **$A$ does not move on step 1**, but once $B\ne0$ it receives gradients.

> *Interactive widget `peft-init` is in the HTML version.*

The three alternatives, all verified in Python (gradient norms at step 0):

| Init choice | $\Delta W$ at step 0 | $\nabla_B$ | $\nabla_A$ | Verdict |
|---|---|---|---|---|
| $B=0$, $A$ random (LoRA) | 0 | $\neq0$ | 0 | starts at the pretrained function and still learns: the paper's choice |
| $A=0$, $B$ random | 0 | 0 | $\neq0$ | mirror image; also works (our reading: convention, not necessity) |
| $A=0$, $B=0$ | 0 | **0 forever** | **0 forever** | $\nabla_B=s\,g(Ax)^{\top}\propto Ax=0$ and $\nabla_A=s(B^{\top}g)x^{\top}\propto B^{\top}g=0$: a saddle point nothing escapes |
| both random | $\neq0$ | $\neq0$ | $\neq0$ | the model starts at $W_0+$noise, so early steps must first undo damage to pretrained features (our reading) |

The "starts exactly at the pretrained model" property is also what makes the method safe to bolt onto any checkpoint: step 0 reproduces the original outputs bit for bit, up to floating-point (our reading).

### Q4.3 What exactly does the scaling factor $\alpha/r$ do?
The paper sets $\alpha$ once and never tunes it: "When optimizing with Adam, tuning α is roughly the same as tuning the learning rate if we scale the initialization appropriately. As a result, we simply set α to the first r we try and do not tune it. This scaling helps to reduce the need to retune hyperparameters when we vary r" (Sec. 4.1).

Two claims are packed in there:

1. **$\alpha$ behaves like a learning rate under Adam** (our reading, consistent with the quote): Adam's update is $\Delta\theta\approx-\eta\cdot\hat m/(\sqrt{\hat v}+\epsilon)$; multiplying the loss gradient by a constant $c$ multiplies $\hat m$ by $c$ and $\sqrt{\hat v}$ by $\sqrt{c^2}=c$, so the *per-entry step is unchanged*. Scaling the LoRA branch by $s$ multiplies $\nabla_B$ and $\nabla_A$ by $s$, so per-entry steps stay about $\eta$; what changes with $s$ is the resulting *function* change $s\cdot\Delta(BA)$, exactly what changing a learning rate does to the function.
2. **The $1/r$ factor** keeps the function change roughly independent of $r$. After an Adam step, every entry of $B$ has moved by about one step $\eta$ (that is what Adam normalises to). The update the model actually feels is $\Delta Wx=\sum_{j=1}^{r}b_j\,(a_j^{\top}x)$, a sum of $r$ rank-1 contributions. If the task's signal aligns them, magnitudes add up like $r$:

| $r$ | $\lVert\Delta Wx\rVert$, no scaling | after dividing by $r$ |
|---:|---:|---:|
| 1 | 1.0 | 1.0 |
| 4 | 4.0 | 1.0 |
| 16 | 16.0 | 1.0 |
| 64 | 64.0 | 1.0 |
| 128 | 128.0 | 1.0 |

(aligned contributions, exact in this toy model). With random signs the sum grows about like $\sqrt r$, so $1/r$ *over*-corrects there; that is the observation behind later work (rsLoRA, Kalajdzievski 2023, proposes $\alpha/\sqrt r$; not in this paper).

> *Interactive widget `peft-scale` is in the HTML version.*

Concrete hyperparameters the paper used (Table 10): RoBERTa-base $r=8$, $\alpha=8$; RoBERTa-large $r=8$, $\alpha=16$; GPT-2 $r=4$, $\alpha=32$; DeBERTa $r=8$, $\alpha=8$ as printed (the official scripts use $r=16$, $\alpha=32$, which reproduces the 4.7M parameter count; see guide erratum E2).

### Q4.4 Which matrices does LoRA attach to ("target matrices")?
In all experiments LoRA is applied to attention projections; the paper lists what it deliberately skips: "We leave the empirical investigation of adapting the MLP layers, LayerNorm layers, and biases to a future work" (Sec. 4.2). Most results use $W_q$ and $W_v$ ("we only apply LoRA to Wq and Wv in most experiments for simplicity", Sec. 5.1). Which choice is best is an empirical question; the paper's answer is Table 5, covered in Q8.2. Trainable-parameter count for the whole model (Sec. 5.1): $|\Theta|=2\times\hat L_{\text{LoRA}}\times d_{\text{model}}\times r$ where $\hat L_{\text{LoRA}}$ is the number of adapted matrices.

### Q4.5 Why can LoRA have zero inference latency when an adapter cannot?
Deployed, LoRA computes and stores $W=W_0+\frac{\alpha}{r}BA$ (Sec. 4.1); the merged matrix has the same $d\times d_{\text{out}}$ shape as $W_0$, so "we can perform inference as usual" with no extra kernel. The identity behind it (our proof): matrix multiplication is associative, so

$$W_0x+\frac{\alpha}{r}B(Ax)=\Big(W_0+\frac{\alpha}{r}BA\Big)x\qquad\text{for all }x .$$

Slide 6 verifies this on numbers (Section 5). An adapter computes $h\mapsto h+W_{\text{up}}\sigma(W_{\text{down}}h)$; the nonlinearity $\sigma$ between the two projections means no single matrix can reproduce it for all $h$, so the adapter must stay a serial extra layer. That serial depth is why Table 1 (GPT-2 medium, Quadro RTX8000, 100-trial average) measures +20.7%/+30.3% added latency for AdapterL/AdapterH at batch 1, sequence 128, dropping to +2.2%/+3.0% at batch 32, sequence 512, where parallelism hides the extra steps. LoRA appears in Table 1's "Fine-Tune/LoRA" row: 0% added latency by construction. The paper's stated limitation is the flip side (Sec. 4.2, covered in Q7.2): once $A,B$ are merged, $W$ serves one task per request, and keeping them unmerged (for mixed-task batches, at the cost of the branch) is the trade the user picks.

> *Interactive widget `peft-latency` is in the HTML version.*

---

## 5. The numeric example: two paths agree (slide 6)

### Q5.1 The slide's exact numbers, checked
Take $d=3$, $d_{\text{out}}=2$, $r=1$, $\alpha=2$, so $\alpha/r=2$ (slide 6). In the paper's column convention, $W_0\in\mathbb{R}^{3\times2}$ (slide 6 prints its transpose as the layout used for row-vector inputs):

$$W_0=\begin{pmatrix}2 &1\\ 0 &1\\ 1 &2\end{pmatrix},\quad
B=\begin{pmatrix}1\\1\\0\end{pmatrix}\in\mathbb{R}^{3\times1},\quad
A=\begin{pmatrix}1 &2\end{pmatrix}\in\mathbb{R}^{1\times2}.$$

The two products you can compute by hand:

$$\Delta W=BA=\begin{pmatrix}1 &2\\ 1 &2\\ 0 &0\end{pmatrix},\qquad
W'=W_0+\frac{\alpha}{r}\Delta W=\begin{pmatrix}4 &5\\ 2 &5\\ 1 &2\end{pmatrix}.$$

Forward, separate path, with $x=[1,1,1]$:

$$xW_0=[3,4],\quad xB=2,\quad (xB)A=[2,4],\quad h=xW_0+\frac{\alpha}{r}(xB)A=[3,4]+2\,[2,4]=[7,12].$$

Forward, merged path: $h=xW'=[4+2+1,\;5+5+2]=[7,12]$, identical. All six slide-6 matrices and the [7, 12] result were recomputed in numpy. The slide says the two agree "exactly", which is true in real arithmetic; in float32 the agreement is to about $10^{-7}$ relative, and 100 merge/unmerge cycles changed the stored $W$ by less than $10^{-6}$ in our float64 check (practising engineers keep a pristine $W_0$ or re-load it; our reading of good practice, not the paper).

### Q5.2 What does the example prove beyond the algebra?
Three things, each worth an exam line:

1. **Merging is safe**: the two computations differ only by the associativity law $B(Ax)=(BA)x$, so merging costs nothing and gains the unmodified latency of the base model.
2. **Rank is inherited by the update**: $W'$ differs from $W_0$ by a rank-1 matrix ($\operatorname{rank}(BA)=1$); a rank-2 change would need more factors.
3. **The task switch is cheap**: add $-\frac{\alpha}{r}BA$ and a task's $+\frac{\alpha}{r}B'A'$ (Sec. 4.1: "we can recover W0 by subtracting BA and then adding a different B'A', a quick operation with very little memory overhead"). Example: switch to $B'=(0,1,1)^{\top}$, $A'=(1,0)$: $W''=W_0+2B'A'=\begin{pmatrix}2&1\\2&1\\3&2\end{pmatrix}$ and $xW''=[7,4]$ (recomputed both ways).

---

## 6. The arithmetic: parameters, memory, speed (slide 7)

### Q6.1 One matrix: 256 times fewer numbers
Slide 7's per-matrix account (verified):

$$d\times d = 4096\times4096 = 16{,}777{,}216 \qquad\text{vs}\qquad r(d+d)=8\times8192 = 65{,}536,$$

a ratio of $16{,}777{,}216/65{,}536=\mathbf{256\times}$. In general $\dfrac{r(d+k)}{dk} = r\big(\frac1d+\frac1k\big)$, so the savings shrink linearly in $r$ and vanish only when $r$ reaches the break-even $r^{\ast}=dk/(d+k)$, which for square $4096\times4096$ is $2048$ (for the $1024\times4096$ matrix of guide problem M1, 819). Everything the deck says about "small $r$" is safe because $r\le64\ll2048$.

### Q6.2 A whole model: 0.124% of the parameters trained
Slide 7, verified: with LoRA on all four attention projections of a 32-layer, $d=4096$ model,

$$32\times4\times65{,}536 = 8{,}388{,}608 \text{ trainable parameters}.$$

Against the model's total, this is 0.124% ("just 0.124% of the full 6.74B-parameter model"). The model size itself: a LLaMA-7B-shaped model has $V\cdot d + 32\cdot(4\cdot d^2 + 3\cdot d\cdot d_{\text{ffn}} + 2d) + d + V\cdot d$ parameters with $V=32{,}000$, $d=4096$, $d_{\text{ffn}}=11{,}008$ (untied embeddings), which our computation puts at 6,738,415,616 = **6.74B** (6,746,804,224 = 6.75B if LLaMA-1's learned positional table of $2048\times4096$ is counted; the share is 0.124% either way).
Sanity checks against the paper's own settings (Sec. 5.1 formula $|\Theta|=2\,\hat L_{\text{LoRA}}\,d_{\text{model}}\,r$, and Table 15): GPT-3, $W_q,W_v$, $r=4$: $2\times192\times12288\times4=18{,}874{,}368$ ("18.8M"); $r=8$: 37,748,736 ("37.7M"); $r=1$: 4,718,592 ("4.7M"). Same formula for RoBERTa-base gives 294,912 ("0.3M", Table 2).
The slide's framing "the same ratio holds at full-model scale" is right: when every adapted matrix is square, the per-matrix ratio $d/(2r)$ is the same everywhere, so the model-level ratio equals the per-matrix one.

### Q6.3 What does training actually store with LoRA?
Add the parts for a 175B model trained in mixed precision (our accounting; the paper states only the endpoints, never its per-byte account - guide erratum E4):

| Component (GPT-3 175B) | Full fine-tuned copy | LoRA (r = 4, $W_q$,$W_v$) |
|---|---:|---:|
| Weights in VRAM | 350 GB fp16 | 350 GB fp16, frozen |
| Gradients (fp16, 2 B/param) | 350 GB | 0 for $W_0$ |
| Adam $m,v$ (fp32, 8 B/param) | 1,400 GB | 0 for $W_0$; 18.87M trainable params: about 0.15 GB |
| fp32 master copy (4 B/param) | 700 GB | 0 for $W_0$; about 0.075 GB |
| Per-task checkpoint | 350 GB | 18.87M params fp16 = **37.7 MB** (paper prints 35 MB = 36.0 MiB) |
| Persistent total | about **2.8 TB** | about **350 GB** |

Under the paper's lighter "weights + two Adam moments" reading (Q1.2), the pair is about 1.05 TB (printed as 1.2 TB) against 350 GB, which is the abstract's "3 times". Checkpoint side: $350\text{ GB}/37.7\text{ MB}\approx9{,}272$, printed as "reduced by roughly 10,000x" (Sec. 4.2), and footnote 4: "350GB + 35MB * 100 ≈ 354GB as opposed to 100 * 350GB ≈ 35TB".

### Q6.4 Is LoRA training faster too?
Yes, but by a bounded amount. Backpropagation per dense layer per token costs $2dk$ forward, $2dk$ input-gradient, $2dk$ weight-gradient. Dropping $W_0$'s weight gradient cuts this from $6dk$ to about $4dk$: an ideal $1.5\times$. Measured in the paper (Sec. 4.2, footnote 5): GPT-3 full FT runs "32.5 tokens/s per V100 GPU" and LoRA "43.1 tokens/s", i.e. $43.1/32.5 = 1.33\times$ ($\approx$ the 25% speedup the paper quotes), the gap to 1.5x coming from attention, optimizer and communication costs that LoRA does not remove. What never shrinks: the **activations** (still needed to backprop through $W_0$ into lower layers) and, with unmerged LoRA, the branch itself.

---

## 7. Merging, switching and serving many tasks (paper: Secs. 4.1-4.2)

### Q7.1 How does a merged model serve 100 tasks without 100 models?
The deployment story of Sec. 4.2: keep one frozen $W_0$ in VRAM; per task load its tiny $\frac{\alpha}{r}BA$; merge or swap on the fly. Unmerge/merge costs $O(d\cdot d_{\text{out}}\cdot r)$ work per adapted matrix and no extra memory beyond the small factors. For GPT-3, $r=4$, $W_q,W_v$: per switch about $2\times12288^2\times4\approx1.2$ GFLOPs total, milliseconds on a GPU (our estimate).

> *Interactive widget `peft-tasks` is in the HTML version.*

### Q7.2 What breaks once you merge? (the paper's own limitation)
Sec. 4.2: "it is not straightforward to batch inputs to different tasks with different A and B in a single forward pass, if one chooses to absorb A and B into W". Merged $W$ serves exactly one task at a request; mixed batches need the *unmerged* form $W_0x+s\,B_{t(i)}A_{t(i)}x$ with a per-sample choice of patch, which adds $2r(d+d_{\text{out}})$ FLOPs per token per matrix. For GPT-3, $r=4$ on $W_q,W_v$: 196,608 FLOPs per token against 603,979,776 for the two adapted matmuls, 0.03% of those matmuls and only about 0.00006% of the model's 350 GFLOPs per token (56 parts per million) - so the unmerged option is viable when latency is not critical, exactly as the paper puts it: "for scenarios where latency is not critical".
This is also where the other families shine: prompt tuning and (IA)$^3$ keep one shared base and support "mixed-task batches during inference" right away (T-Few, Sec. 3; Lester, Fig. 2: "enables mixed-task inference using the original pre-trained model").

---

## 8. Does low rank actually work? (paper-only: Sections 7-8)

### Q8.1 The head question: does quality survive?
Covered by the numbers in Q2.2 (Tables 2, 3, 4): LoRA matches or beats full FT while training 0.003-0.4% of the parameters across GPT-2, DeBERTa-XXL and GPT-3 (0.099% on GPT-2 M, 0.24% on RoBERTa-base, 0.31% on DeBERTa-XXL, 0.0027% on GPT-3), e.g. WikiSQL **74.0** vs 73.8 at 37.7M vs 175,255.8M. The rest of this section answers *why*, with the paper's Sec. 7 analyses.

### Q8.2 Rank versus coverage: which matrices should get the budget? (Table 5)
Same budget, 18M parameters, GPT-3 (Sec. 7.1; "roughly 35MB if stored in FP16"):

| Weight type | $W_q$ | $W_k$ | $W_v$ | $W_o$ | $W_q,W_k$ | $W_q,W_v$ | all four |
|---|---|---|---|---|---|---|---|
| rank $r$ | 8 | 8 | 8 | 8 | 4 | 4 | 2 |
| WikiSQL | 70.4 | 70.0 | 73.0 | 73.2 | 71.4 | **73.7** | **73.7** |
| MNLI | 91.0 | 90.8 | 91.0 | 91.3 | 91.3 | 91.3 | **91.7** |

Reading: putting everything into one matrix type is "significantly lower performance"; spreading the same budget across $W_q,W_v$ (or all four at $r=2$) is better. The paper's stated reason: "even a rank of four captures enough information in $\Delta W$ such that it is preferable to adapt more weight matrices than adapting a single type of weights with a larger rank". Also note $W_v$ (73.0) and $W_o$ (73.2) alone beat $W_q$ alone (70.4) - values and outputs change what information flows; queries change only where attention looks (that last inference is *our reading*, not the paper's words).

### Q8.3 How large must the rank be? (Table 6)
"to our surprise, LoRA already performs competitively with a very small r" (Sec. 7.2):

| WikiSQL | $r=1$ | 2 | 4 | 8 | 64 |
|---|---:|---:|---:|---:|---:|
| $W_q$ | 68.8 | 69.6 | 70.5 | 70.4 | 70.0 |
| $W_q,W_v$ | 73.4 | 73.3 | 73.7 | 73.8 | 73.5 |
| all four | 74.1 | 73.7 | 74.0 | 74.0 | 73.9 |

| MNLI | $r=1$ | 2 | 4 | 8 | 64 |
|---|---:|---:|---:|---:|---:|
| $W_q$ | 90.7 | 90.9 | 91.1 | 90.7 | 90.7 |
| $W_q,W_v$ | 91.3 | 91.4 | 91.3 | 91.6 | 91.4 |
| all four | 91.2 | 91.7 | 91.7 | 91.5 | 91.4 |

Flat from $r=1$ to $r=64$ for $\{W_q,W_v\}$: "This suggests the update matrix $\Delta W$ could have a very small 'intrinsic rank'". Only $W_q$ alone wants a larger $r$. On GPT-2 (App. H.2, Table 18) the sweet spot is "between 4 and 16 depending on the metric" (BLEU peaks 70.38 at $r=4$, validation loss best 1.16 at $r=16$), and the paper keeps the honest caveat: "the relationship between model size and the optimal rank for adaptation is still an open question".

### Q8.4 Why does a rank of 1-4 suffice? The subspace picture (Fig. 3-4)
Compare the learned $A$'s of two runs on the same base model, one at $r=8$, one at $r=64$. Eq. 4 measures how much of one run's top subspace the other contains:
$$\phi(A_{r=8},A_{r=64},i,j)=\frac{\lVert U^{i\top}_{A_{r=8}}\,U^{j}_{A_{r=64}}\rVert^2_F}{\min(i,j)}\in[0,1]$$
Finding (Fig. 3, stated in bold in the paper): "Directions corresponding to the top singular vector overlap significantly" between $A_{r=8}$ and $A_{r=64}$, "while others do not" - the $\Delta W_v$ (and $\Delta W_q$) of the two runs "share a subspace of dimension 1 with normalized similarity > 0.5". So the *same one direction* is found regardless of rank, and the extra 56 directions at $r=64$ hold "mostly random noises accumulated during training". Chance level for such overlaps in a 12,288-dimensional space is near $j/k\le64/12288\approx0.005$, so $\phi>0.5$ is far above chance (*our reading*, computed on random subspaces). Across random seeds at $r=64$ (Fig. 4): "$\Delta W_q$ appears to have a higher 'intrinsic rank' than $\Delta W_v$", matching $W_q$'s appetite for a larger $r$ in Tables 5-6; two random Gaussian matrices share nothing. One naming wrinkle: Eq. 4 uses right-singular-vector matrices $U_\cdot$, while App. G calls them left; the vectors live in the input space either way (see guide ch. 12, Sec. 10).

### Q8.5 What does $\Delta W$ amplify inside $W$? (Table 7)
Project $W_q$ onto the top-$r$ singular directions of $\Delta W_q$, of $W_q$ itself, and of a random matrix (GPT-3, layer 48):

| $\lVert U^{\top}W_qV^{\top}\rVert_F$ | $\Delta W_q$ dirs | $W_q$ dirs | random |
|---|---:|---:|---:|
| $r=4$ | 0.32 | 21.67 | 0.02 |
| $r=64$ | 1.90 | 37.71 | 0.33 |

with $\lVert W_q\rVert_F=61.95$, $\lVert\Delta W_q\rVert_F=6.91$ ($r=4$) and 3.57 ($r=64$). The paper's three conclusions (Sec. 7.3), each tied to one comparison:

1. "$\Delta W$ has a stronger correlation with W compared to a random matrix" (0.32 vs 0.02): it acts on features that exist in $W$.
2. "amplifies directions that are not emphasized in W" (0.32 is under 1.5% of 21.67): they are not $W$'s dominant directions; App. H.3: the overlap with $W$'s top-10% directions "barely exceeds 0.2".
3. "the amplification factor is rather huge: 21.5 ≈ 6.91/0.32 for r = 4" (at $r=64$ it is only $3.57/1.90\approx1.9$, so most extra directions are not much amplified - again pointing to a few useful directions).

Combined reading (Sec. 7.3 closing): adaptation "amplifies the important features for specific downstream tasks that were learned but not emphasized in the general pre-training model".

### Q8.6 Where does the low-rank bet fail?
The paper flags it in footnote 6: "if the downstream task were in a different language than the one used for pre-training, retraining the entire model (similar to LoRA with r = d_model) could certainly outperform LoRA with a small r". The other stated limits (Sec. 4.2, Sec. 8): merged LoRA cannot batch mixed tasks (Q7.2); matrix choice is heuristic ("We mostly depend on heuristics to select the weight matrices", Sec. 8); the model-size optimum rank is open (H.2). A practical summary from the deck's perspective: LoRA is the family to reach for when the task stays *near* what pretraining already knows - a change of style or emphasis, which is exactly what "amplifying existing directions" describes.

---

## 9. When does each PEFT method fit? (a comparison built from each method's own paper)

| Constraint | Reach for | Number / quote from the source paper |
|---|---|---|
| Strictest parameter budget, small models | BitFit, bias-only | BERT-large biases are 0.09% of params; with small-to-medium data "competitive with (and sometimes better than) fine-tuning" (BitFit abstract) |
| Quality on every tested model, mature tooling | Adapters | bottleneck "2md + d + m" per adapter, 0.5-8% of params (Houlsby); but +20.7%/+30.3% latency at batch 1 (LoRA Table 1) |
| Generation, low data | Prefix-tuning | 0.1% of params; "outperforms fine-tuning in low-data regimes by 2.9 BLEU on average" (Li & Liang); needs the MLP reparametrisation because "directly updating the P_theta parameters leads to unstable optimization" |
| Very large models, huge fleets | Prompt tuning | "as models exceed billions of parameters" it matches model tuning (Lester); a 5-token prompt on T5-XXL is 20,480 params, a "reduction of over five orders of magnitude" per task |
| Mixed-task batches, no hyperparameter tuning | (IA)$^3$ | learned vectors rescale keys, values and FFN activations ($l\odot x$, with vectors $l_k,l_v,l_{\text{ff}}$, T-Few Sec. 3); "over 1,000x fewer FLOPs during inference than few-shot ICL with GPT-3", 30 minutes on one A100 |
| Zero added latency, swappable tasks, near-pretraining task | LoRA | "neither introduces inference latency nor reduces input sequence length" (Sec. 8); VRAM "from 1.2TB to 350GB"; checkpoints "roughly 10,000x" smaller |

How the families trade off as the trainable budget grows (Sec. 4.1): "as we increase the number of trainable parameters, training LoRA roughly converges to training the original model, while adapter-based methods converges to an MLP and prefix-based methods to a model that cannot take long input sequences".

### Reading list (slide 8; all entries verified to exist with these topics)

- Lialin, Deshpande, Rueckert, "Scaling Down to Scale Up: A Guide to Parameter-Efficient Fine-Tuning", arXiv 2303.15647 (2023) - the taxonomy used on slide 3; 50+ methods, head-to-head experiments up to 11B.
- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", arXiv 2106.09685 (2021), ICLR 2022 - this lesson's main source.
- Houlsby et al., "Parameter-Efficient Transfer Learning for NLP", arXiv 1902.00751 (2019).
- Zaken, Ravfogel, Goldberg, "BitFit: Simple Parameter-efficient Fine-tuning for Transformer-based Masked Language-models", arXiv 2106.10199 (2021).
- Li & Liang, "Prefix-Tuning: Optimizing Continuous Prompts for Generation", arXiv 2101.00190 (2021).
- Lester, Al-Rfou, Constant, "The Power of Scale for Parameter-Efficient Prompt Tuning", arXiv 2104.08691 (2021).
- Cited inside the papers, good follow-ups: Aghajanyan et al. 2020 (intrinsic dimension), Lin et al. 2020 (AdapterL), Ruckle et al. 2020 (AdapterDrop).
- Slide 8 announces "QLoRA, DoRA, and AdaLoRA" for the next lecture (slide-only promise; not covered here).

---

## Revision bullets

- Full FT trains $|\Phi_0|$ numbers: 16 B/param in mixed precision (weights, grads, fp32 master, Adam $m$ and $v$); 175B $\to$ about 3 TB, plus a 350 GB stored copy per task. LoRA paper endpoints: VRAM "1.2TB to 350GB", "3 times", checkpoints "roughly 10,000x", 100 tasks "354GB" vs "35TB".
- PEFT = train a small $\Theta$, freeze the rest; the paper's GPT-3 setting is 4.7M-37.7M trainable (0.003-0.022%). Four families: additive (adapters, serial), selective (BitFit, biases 0.09%), reparameterization (LoRA, parallel), soft-prompt (prefix per layer / prompt at input).
- Rank: count of independent rows; slide example $\operatorname{rank}([1\,2;\,2\,4;\,3\,6])=1$; a rank-$r$ matrix is $r$ directions. The bet: $\Delta W$ has low "intrinsic rank" even though $W_0$ is full rank.
- LoRA: $h=W_0x+\frac{\alpha}{r}BAx$; $W_0\in\mathbb{R}^{d\times d_{\text{out}}}$ frozen, $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times d_{\text{out}}}$ trainable; $\operatorname{rank}(BA)\le r$.
- Init: $B=0$, $A$ random $\Rightarrow$ $\Delta W=0$ at step 0 (start at the pretrained model); $\nabla_B=s\,g(Ax)^{\top}\neq0$ (B moves first), $\nabla_A=s(B^{\top}g)x^{\top}=0$ until $B\neq0$. Both-zero is a stuck saddle; both-random starts at $W_0+$noise.
- $\alpha/r$: "tuning α is roughly the same as tuning the learning rate"; set "α to the first r we try and do not tune it". The $1/r$ cancels the linear growth of $|\Delta Wx|$ with $r$ under aligned updates (random-sign growth is about $\sqrt r$, later rsLoRA uses $1/\sqrt r$).
- Per matrix: $r(d+k)$ vs $dk$; $4096^2$ at $r=8$: 65,536 vs 16,777,216 = 256x; break-even $r^{\ast}=dk/(d+k)$ (2048 for $4096^2$). Model level: $32\times4\times65{,}536=8{,}388{,}608=0.124\%$ of 6.74B.
- Merged $W=W_0+\frac{\alpha}{r}BA$: zero latency because $W_0x+sB(Ax)=(W_0+sBA)x$; slide example: $[3,4]+2\,[2,4]=[7,12]=xW'$. Adapters cannot merge (nonlinearity), so Table 1: +20.7%/+30.3% latency at batch 1, seq 128; +2.2%/+3.0% at batch 32, seq 512.
- Targets: attention $W_q,W_v$ in most runs; MLP/LayerNorm/bias "left ... to a future work". Same budget spreads better: Table 5, $W_q,W_v$ at $r=4$: 73.7/91.3; all four at $r=2$: 73.7/**91.7**.
- Rank ablation (Table 6): flat $r=1$ to 64 for $\{W_q,W_v\}$ (73.4...73.5 WikiSQL); GPT-2 optimum "between 4 and 16"; optimum-vs-size "an open question".
- Subspace: top direction of $A_{r=8}$ and $A_{r=64}$ overlaps ($\phi\gt0.5$); extra directions "mostly random noises"; seeds agree more on $\Delta W_q$ (higher intrinsic rank).
- Amplification (Table 7): $\lVert\Delta W_q\rVert_F/\lVert U^{\top}W_qV^{\top}\rVert_F=6.91/0.32\approx21.5$ at $r=4$; 3.57/1.90 $\approx1.9$ at $r=64$: $\Delta W$ "amplifies directions ... not emphasized in W".
- Failure case (footnote 6): a genuinely new domain, e.g. a different language from pretraining, may need $r\to d_{\text{model}}$ or full FT.
- Memory the LoRA branch does not remove: activations for backprop through $W_0$; KV cache; and merged models cannot batch mixed tasks (unmerged: $2r(d+d_{\text{out}})$ FLOPs/token extra: 0.03% of the adapted matmuls, 0.00006% of the model at $r=4$).
- Training speed: 32.5 vs 43.1 tokens/s per V100 = 1.33x, against an ideal 1.5x ($6dk\to4dk$ FLOPs).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / source says | Status |
|---|---|---|---|
| Slide 2, full FT baseline | "updates every weight matrix" | FT: "all model parameters undergo gradient updates" (Sec. 5.1) | confirmed |
| Slide 3, "under 1%" | typical PEFT fraction | paper's GPT-3 setting is 4.7M-37.7M of 175B = 0.003-0.022%; "as small as 0.01%" (Sec. 2) | clarified (slide rounds up) |
| Slide 3, four families | additive / selective / reparameterization / soft-prompt | Lialin et al. taxonomy (Sec. 1) + LoRA Sec. 5.1 baseline definitions | confirmed |
| Slide 4, rank example | $\operatorname{rank}(M)=1$, $\operatorname{rank}(I_3)=3$ | recomputed; singular values 8.37 and 0 | confirmed |
| Slide 5, $H=X(W_0+\frac{\alpha}{r}BA)$, shapes | $B\in\mathbb{R}^{d\times r}$, $A\in\mathbb{R}^{r\times d_{\text{out}}}$ | Sec. 4.1 Eq. 3 with scaling "scale $\Delta Wx$ by $\alpha/r$"; paper writes column vectors, slide rows | confirmed (notation transposed) |
| Slide 5, $B$ zeros / $A$ random | as stated | "random Gaussian initialization for A and zero for B" (Sec. 4.1); official code uses kaiming-uniform for $A$ (loralib, GitHub) | confirmed (paper + code) |
| Slide 6, all matrices and $h=[7,12]$ | as printed | recomputed in numpy; guide ch. 12 Sec. 8 agrees | confirmed |
| Slide 7, 16,777,216 vs 65,536, 256x | as printed | same values | confirmed |
| Slide 7, 8,388,608 = 0.124% of 6.74B | as printed | LLaMA-7B arithmetic: 6,738,415,616 total (6,746,804,224 with the positional table); share 0.124% | confirmed (two readings of the total, same share) |
| Slide 7, "same ratio holds at full-model scale" | ratio preserved | true for square matrices; model ratio $=d/(2r)$ per matrix | confirmed (square case) |
| Slide 8, reading list | 6 papers + "QLoRA, DoRA, AdaLoRA next lecture" | all 6 verified on arXiv; QLoRA/DoRA/AdaLoRA not covered anywhere in this deck | confirmed for the list; next-lecture promise *slide-only (unverified)* |
| "$\alpha$ behaves like tuning a learning rate" | slide 5 | the paper makes the claim under Adam but gives no derivation; our Adam-normalisation argument is labelled *our reading* | paper claim confirmed; derivation ours |
| Adapter latency +20.7%/+30.3% | not on slides | LoRA Table 1, GPT-2 medium, Quadro RTX8000 | confirmed (from paper) |
| Non-monotonic prefix scaling | not on slides | Table 15: PrefixEmbed 63.1 at 3.2M, 55.9 at 6.4M | confirmed (from paper) |
| BitFit 0.09%; prefix 0.1%; prompt 20,480 params; (IA)$^3$ rescaling | not on slides | BitFit Sec. 2; Li & Liang abstract; Lester Fig. 2; T-Few Sec. 3 (Eq. for $l_k\odot K$) | confirmed (from papers) |
| GPT-3 LoRA "4.7M"/"18.8M"/"37.7M" params | not on slide 7 (paper only) | Sec. 5.1 formula $2\,\hat L\,d_{\text{model}}r$ with $\hat L=192$: 4,718,592 / 18,874,368 / 37,748,736 | confirmed |
| "0.09%" BERT-large bias share | - | BitFit text has 0.09%; the paper's GLUE table lists BitFit rows as 0.08% (different model variant) | confirmed (use 0.09% for BERT-large) |

Every number above was recomputed in Python (rank, merge identity, parameter and memory arithmetic, latency percentages, aligned/random growth, gradient checks, subspace similarity toy); 91 automated checks pass in `/private/tmp/.../peft_calc/verify.py`, and the widget math has its own node test.
