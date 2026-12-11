# Transformers: attention is all you need (a question-driven lesson)

Deck: `slides/transformers-slides.html` (20 slides, an HTML slide deck, not a PDF). Main sources: the **research paper** (Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin, *Attention Is All You Need*, arXiv:1706.03762, v7 of 2 Aug 2023; extracted page by page with page numbers below), the **authors' reference code** (tensor2tensor, verified in `guide/10-transformer.md` errata), and the full derivations in `guide/10-transformer.md`.
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*. Our own explanations that appear in no source are marked **(our reading)**.
The boxes with sliders and buttons are interactive (open the HTML version).
Important framing: the deck teaches the **decoder-only** Transformer (GPT/LLaMA style: pre-norm, GELU, RMSNorm, RoPE); the 2017 paper builds an **encoder-decoder** (post-norm, ReLU, sinusoidal positions). This lesson covers both and keeps the differences in one table at the end.
Previous lessons: [01 BERT/GPT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [12 decoding and sampling](12-decoding-sampling.md). This lesson is number 20; the guide chapter is `guide/10-transformer.md`.

---

## 0. The flow of the deck

The deck answers one question: **how does a stack of attention blocks turn tokens into a prediction of the next token, and why is every piece shaped the way it is?** The paper answers a second question behind it: **why drop recurrence entirely, and what does the choice buy in training time and in quality?**

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar20" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar20)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The problem</text><text x="105" y="82">RNNs are sequential;</text><text x="105" y="100">attention was bolted on;</text><text x="105" y="118">drop recurrence entirely</text>
<text x="325" y="62" font-weight="bold">2. One lookup</text><text x="325" y="82">Q, K, V projections</text><text x="325" y="100">softmax(QK/sqrt dk) V</text><text x="325" y="118">scale, mask, one head</text>
<text x="545" y="62" font-weight="bold">3. The block</text><text x="545" y="82">h parallel heads</text><text x="545" y="100">position, FFN, residuals,</text><text x="545" y="118">LayerNorm; stack x L</text>
<text x="760" y="62" font-weight="bold">4. Train and judge</text><text x="760" y="82">Adam + warmup schedule</text><text x="760" y="100">dropout, label smoothing</text><text x="760" y="118">BLEU 28.4 and ablations</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: a parallel lookup, assembled into a block, stacked to depth, trained with a tuned recipe.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (definition), 3 (objective), 4 (embeddings), 5 (residual stream), 6 (position), 7 (Q, K, V), 8 (attention), 9 (causal mask), 13 (multi-head), 14 (normalization), 15 (FFN), 16 (complete block), 19 (unembedding) | full sections with questions |
| EXAMPLE | 10 (mask picture), 11-12 (worked 3-token example) | "try it" blocks inside Sections 7-8 |
| COMPARE | 17 (one block), 18 (stack x L) | one table inside Section 11 |
| REFERENCE | 1 (title), 20 (reading list) | listed at the end |

The paper sections the deck does not touch get their own sections here: motivation and complexity (Sec. 1, 2, 4, Table 1), sinusoidal position (Sec. 3.5), the training recipe (Sec. 5), and results with ablations (Sec. 6, Tables 2-4).

### Background box: words you need first

- **Token**: one unit of text the model reads, such as a word piece. **BPE** (byte-pair encoding) builds such pieces from a training corpus, so no out-of-vocabulary words exist.
- **Embedding**: a learned vector for a token. The matrix $W_E$ has one row per token.
- **Logit**: a raw output score, one per vocabulary item, before any normalization. **Softmax** turns logits into probabilities: exponentiate, then divide by the total, so entries are non-negative and sum to 1.
- **Cross-entropy loss**: $-\log p(\text{correct token})$. Minimising it is maximising the probability the model puts on the true next token.
- **Perplexity (PPL)**: $\exp$ of the average loss. A PPL of 5 is like the model being unsure among about 5 equally good choices. The paper measures PPL **per word piece** (Table 3 note).
- **Residual connection**: $x \leftarrow x + F(x)$. Each sub-layer **adds** an update instead of replacing the vector.
- **LayerNorm**: rescale one token's vector to zero mean and unit variance over its $d$ features, then apply a learned scale $\gamma$ and shift $\beta$.
- **Head**: one attention run in its own narrow subspace. Many heads run in parallel.
- **Causal mask**: the rule that position $i$ may only read positions $j \le i$. It keeps the model from seeing the future.
- **Parameter**: an entry of a weight matrix, learned during training. **FLOP**: one floating-point operation (add, multiply, ...).
- **BLEU**: a translation score between 0 and 100 built from overlap with reference translations. Higher is better. It is the standard WMT14 metric.
- **Beam search**: at generation time keep the $b$ best partial translations, not just one.
- **Dropout**: randomly zero activations during training (rate $P_{drop}$) to prevent over-fitting. **Label smoothing**: train against a softened target distribution instead of a one-hot.
- **KV cache**: stored keys and values of past tokens, so generating one new token does not recompute the whole prefix.

---

## 1. Why build this at all: the sequential bottleneck (paper Sec. 1, 2, 4)

The deck opens with a definition and never motivates it; the paper spends Sec. 1-2 and Sec. 4 on the motivation, so we start there.

### Q1.1 What is wrong with the models that came before?

Recurrent models compute $h_t$ from $h_{t-1}$ and the input at $t$. The paper: this is an "inherently sequential nature [that] precludes parallelization within training examples" (Sec. 1). You cannot start token 100's update before token 99's. On a GPU, which does thousands of independent multiply-adds at once, that dependency chain wastes the hardware. Attention already existed, but "in all but a few cases... in conjunction with a recurrent network" (Sec. 1). The abstract's promise: a model "dispensing with recurrence and convolutions entirely".

### Q1.2 What exactly does self-attention replace, and what does it cost?

A self-attention layer maps the whole sequence to a new sequence with one set of big matrix multiplies: every position talks to every position at once. The paper demands three things of a sequence layer (Sec. 4):

1. total computational complexity per layer;
2. how much can run in parallel (minimum number of **sequential** operations);
3. **path length**: how many steps a signal needs to travel between two positions. Shorter paths make long-range dependencies easier to learn.

| Layer type | Complexity per layer | Sequential ops | Max path length | paper Table 1 |
|---|---|---|---|---|
| Self-attention | $O(n^2 \cdot d)$ | $O(1)$ | $O(1)$ | row 1 |
| Recurrent | $O(n \cdot d^2)$ | $O(n)$ | $O(n)$ | row 2 |
| Convolutional | $O(k \cdot n \cdot d^2)$ | $O(1)$ | $O(\log_k n)$ | row 3 |
| Self-attention (restricted to window $r$) | $O(r \cdot n \cdot d)$ | $O(1)$ | $O(n/r)$ | row 4 |

Where the attention entries come from (**our reading**, spelled out from the shapes): $QK^\top$ is an $(n \times d)(d \times n)$ product, $n^2 d$ multiply-adds, and $AV$ is another $n^2 d$. No row of the output depends on another row, so the layer is $O(1)$ sequential, and any position reaches any other in one hop ($O(1)$ path). An RNN walks a $d$-vector through a $d \times d$ matrix $n$ times, in order, so its cost is $O(nd^2)$ and its path length $O(n)$. The Table 1 attention entry counts only the attention core; the four projections $Q, K, V, O$ add $O(n d^2)$ point-wise cost.

<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="13">
<defs><marker id="a20b" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>
<text x="150" y="22" text-anchor="middle" font-weight="bold">Three ways to move a signal from token 1 to token n</text>
<text x="330" y="70">RNN:</text>
<g fill="#ffc9c9" stroke="#c92a2a"><circle cx="400" cy="65" r="11"/><circle cx="450" cy="65" r="11"/><circle cx="500" cy="65" r="11"/><circle cx="550" cy="65" r="11"/><circle cx="600" cy="65" r="11"/><circle cx="650" cy="65" r="11"/></g>
<g stroke="#333" marker-end="url(#a20b)"><line x1="411" y1="65" x2="438" y2="65"/><line x1="461" y1="65" x2="488" y2="65"/><line x1="511" y1="65" x2="538" y2="65"/><line x1="561" y1="65" x2="588" y2="65"/><line x1="611" y1="65" x2="638" y2="65"/></g>
<text x="680" y="70">O(n) steps</text>
<text x="330" y="150">CNN (dilated):</text>
<g fill="#ffec99" stroke="#f08c00"><circle cx="440" cy="175" r="9"/><circle cx="480" cy="175" r="9"/><circle cx="520" cy="175" r="9"/><circle cx="560" cy="175" r="9"/><circle cx="600" cy="175" r="9"/><circle cx="640" cy="175" r="9"/><circle cx="460" cy="140" r="9"/><circle cx="540" cy="140" r="9"/><circle cx="620" cy="140" r="9"/><circle cx="580" cy="108" r="9"/></g>
<g stroke="#333"><line x1="440" y1="166" x2="459" y2="149"/><line x1="480" y1="166" x2="539" y2="149"/><line x1="520" y1="166" x2="539" y2="149"/><line x1="560" y1="166" x2="601" y2="149"/><line x1="600" y1="166" x2="621" y2="149"/><line x1="640" y1="166" x2="621" y2="149"/><line x1="460" y1="131" x2="572" y2="116"/><line x1="620" y1="131" x2="584" y2="116"/></g>
<text x="680" y="150">O(log n) steps</text>
<text x="330" y="245">Self-attention:</text>
<g fill="#b2f2bb" stroke="#2b8a3e"><circle cx="440" cy="260" r="9"/><circle cx="490" cy="260" r="9"/><circle cx="540" cy="260" r="9"/><circle cx="590" cy="260" r="9"/><circle cx="640" cy="260" r="9"/></g>
<path d="M440,251 Q540,195 640,251" fill="none" stroke="#2b8a3e" stroke-width="2" marker-end="url(#a20b)"/>
<text x="680" y="250">O(1) steps</text>
<text x="150" y="290" text-anchor="middle" font-size="12" fill="#666">attention pays with O(n^2) compute inside a layer; it wins when n &lt; d (paper Sec. 4)</text>
</svg>

### Q1.3 Self-attention is $O(n^2)$ in sequence length. An RNN is $O(n d^2)$. When does each win?

Compare the complexity entries: $n^2 d \lt n d^2$ exactly when $n \lt d$. The paper says self-attention is faster "when the sequence length $n$ is smaller than the representation dimensionality $d$, which is most often the case with sentence representations" (Sec. 4). Computed for $d = 512$ (recomputed in Python):

| $n$ | attention $n^2 d$ | recurrent $n d^2$ | ratio |
|---:|---:|---:|---:|
| 25 | $3.2 \times 10^5$ | $6.6 \times 10^6$ | 20.5x cheaper |
| 50 | $1.28 \times 10^6$ | $1.31 \times 10^7$ | 10.2x cheaper |
| 512 | $1.34 \times 10^8$ | $1.34 \times 10^8$ | equal |
| 4096 | $8.6 \times 10^9$ | $1.07 \times 10^9$ | 8x dearer |

Word-piece machine translation of one sentence has $n$ in the tens, so attention wins on cost **and** is $O(1)$ sequential. Two more details from Sec. 4: a plain convolutional layer is more expensive than a recurrent one "by a factor of $k$", and a **separable** convolution costs $O(k \cdot n \cdot d + n d^2)$, which even at $k = n$ only equals self-attention plus a point-wise FFN, "the approach we take in our model". The paper also names the price of averaging attention over many positions: "reduced effective resolution", which multi-head attention counteracts (Sec. 2, Sec. 3.2.2). ByteNet and ConvS2S had already parallelised, but needed $O(\log n)$ or $O(n)$ steps to relate distant positions; the Transformer reduces this "to a constant number of operations".

**Takeaway:** attention is not cheaper by magic; it is cheaper in the $n \lt d$ regime that sentence tasks occupy, and it is fully parallel.

### Q1.4 Decoder-only (the deck) or encoder-decoder (the paper)? Who uses attention how?

The deck's one-sentence definition (slide 2) is a **decoder-only** model: a stack of blocks, attention moves data between token positions, MLPs process within a position, everything writes additively into a shared residual stream, and a causal mask forbids reading the future. The 2017 model is an **encoder-decoder**: the encoder reads the source sentence with unmasked self-attention; the decoder reads already-generated output tokens with **masked** self-attention and also looks at the encoder output. Paper Sec. 3.2.3 lists the three uses, which one table can hold:

| Where | Q from | K, V from | Mask |
|---|---|---|---|
| encoder self-attention | previous encoder layer | previous encoder layer | none (only padding) |
| decoder self-attention | previous decoder layer | previous decoder layer | causal |
| encoder-decoder (cross) attention | previous decoder layer | **encoder output** $z$ | none |

Cross-attention is not square: $Q \in \mathbb{R}^{m \times d_k}$ (target length $m$) against $K, V \in \mathbb{R}^{n \times d_k}$ (source length $n$), so $A \in \mathbb{R}^{m \times n}$. A GPT-style model needs only the middle row of the table; the paper needed all three. Both are "the Transformer"; the deck's framing is the modern default for language models, and this is a **confirmed difference** (see the final table).

<svg viewBox="0 0 780 380" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="12.5">
<defs><marker id="a20c" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker></defs>
<text x="200" y="22" text-anchor="middle" font-weight="bold">Deck slide 5: decoder-only, pre-norm</text>
<text x="200" y="40" text-anchor="middle" fill="#666">x &lt;- x + Attn(norm(x)), then x &lt;- x + FFN(norm(x))</text>
<g fill="#d0ebff" stroke="#1c7ed6"><rect x="60" y="300" width="280" height="34" rx="5"/></g><text x="200" y="322" text-anchor="middle">embedding + position  (n x d)</text>
<line x1="200" y1="300" x2="200" y2="282" stroke="#333" marker-end="url(#a20c)"/>
<g fill="#e7f5ff" stroke="#4dabf7"><rect x="60" y="244" width="280" height="38" rx="5"/></g><text x="200" y="268" text-anchor="middle">norm -&gt; causal MHA</text><text x="352" y="268" fill="#1c7ed6">moves data between lanes</text>
<line x1="410" y1="263" x2="440" y2="263" stroke="#4dabf7"/><text x="446" y="267" fill="#333">+ add</text>
<line x1="200" y1="244" x2="200" y2="226" stroke="#333" marker-end="url(#a20c)"/>
<g fill="#e5dbff" stroke="#7048e8"><rect x="60" y="188" width="280" height="38" rx="5"/></g><text x="200" y="212" text-anchor="middle">norm -&gt; FFN (d to 4d to d)</text><text x="352" y="212" fill="#7048e8">processes within a lane</text>
<line x1="410" y1="207" x2="440" y2="207" stroke="#7048e8"/><text x="446" y="211" fill="#333">+ add</text>
<line x1="200" y1="188" x2="200" y2="170" stroke="#333" marker-end="url(#a20c)"/>
<line x1="60" y1="263" x2="40" y2="263" stroke="#4dabf7"/><line x1="60" y1="207" x2="40" y2="207" stroke="#7048e8"/>
<text x="38" y="240" fill="#666" text-anchor="end" transform="rotate(-90 38 240)">residual stream x L</text>
<g fill="#f1f3f5" stroke="#555"><rect x="60" y="132" width="280" height="34" rx="5"/></g><text x="200" y="154" text-anchor="middle">... repeated L times ...</text>
<line x1="200" y1="132" x2="200" y2="114" stroke="#333" marker-end="url(#a20c)"/>
<g fill="#fff3bf" stroke="#f08c00"><rect x="60" y="80" width="280" height="34" rx="5"/></g><text x="200" y="102" text-anchor="middle">final norm -&gt; unembed W_U -&gt; logits</text>
<line x1="200" y1="80" x2="200" y2="62" stroke="#333" marker-end="url(#a20c)"/>
<text x="200" y="52" text-anchor="middle" fill="#c92a2a">softmax row t predicts x_t+1 (train), or sample z_n (generate)</text>
<line x1="470" y1="30" x2="470" y2="370" stroke="#ccc"/>
<!-- paper side -->
<text x="620" y="22" text-anchor="middle" font-weight="bold">Paper Figure 1: encoder-decoder, post-norm</text>
<text x="620" y="40" text-anchor="middle" fill="#666">x &lt;- LayerNorm(x + Attn(x)); three attention uses</text>
<g fill="#d0ebff" stroke="#1c7ed6"><rect x="500" y="300" width="120" height="34" rx="5"/></g><text x="560" y="322" text-anchor="middle">enc MHA</text>
<g fill="#ebfbee" stroke="#2f9e44"><rect x="640" y="300" width="120" height="34" rx="5"/></g><text x="700" y="316" text-anchor="middle">dec masked MHA</text><text x="700" y="330" text-anchor="middle" font-size="10">Q dec, K,V dec</text>
<line x1="560" y1="300" x2="560" y2="282" stroke="#333" marker-end="url(#a20c)"/>
<line x1="700" y1="300" x2="700" y2="282" stroke="#333" marker-end="url(#a20c)"/>
<g fill="#e7f5ff" stroke="#1c7ed6"><rect x="500" y="244" width="120" height="38" rx="5"/></g><text x="560" y="264" text-anchor="middle">AddNorm</text>
<g fill="#d3f9d8" stroke="#2b8a3e"><rect x="640" y="244" width="120" height="38" rx="5"/></g><text x="700" y="259" text-anchor="middle">AddNorm</text><text x="700" y="276" text-anchor="middle" font-size="10">then cross-attn:</text>
<path d="M560,244 L560,222 L660,222" fill="none" stroke="#2b8a3e" stroke-width="1.5" marker-end="url(#a20c)"/>
<text x="618" y="216" text-anchor="middle" fill="#2b8a3e" font-size="10">encoder z = K, V</text>
<g fill="#f1f3f5" stroke="#555"><rect x="500" y="184" width="240" height="34" rx="5"/></g><text x="620" y="206" text-anchor="middle">dec FFN (ReLU), AddNorm</text>
<line x1="620" y1="184" x2="620" y2="166" stroke="#333" marker-end="url(#a20c)"/>
<text x="620" y="158" text-anchor="middle" fill="#666">N = 6 encoder layers and N = 6 decoder layers</text>
<text x="620" y="140" text-anchor="middle" fill="#666">d_model = 512 everywhere so adds type-check</text>
<text x="620" y="392" text-anchor="middle" fill="#333" font-size="11">Q/K/V roles identical; the uses of attention differ (table above)</text>
</svg>

---

## 2. The objective: guess the next token (slide 3)

### Q2.1 What is the model trained to do, and why a product?

Predict the next token from the prefix. Slide 3 writes the probability model

$$P_\theta(x_1,\dots,x_n)=\prod_{t=1}^{n}P_\theta(x_t\mid x_{\lt t})$$

This is the **chain rule** of probability: any joint distribution over a sequence factorises into a first token, then a second conditioned on the first, and so on. So predicting conditionals *is* modelling the whole sequence distribution, and a model trained this way can both score texts and generate one token at a time (the paper Sec. 3 calls this property "auto-regressive").

### Q2.2 What is the loss exactly?

$$\mathcal{L}=-\frac1n\sum_{t=1}^{n}\log\operatorname{softmax}(z_t)_{x_{t+1}}$$

(the deck writes the index as $x_t$ because its input and target are one shifted-by-one sequence; see Section 11). Each row $t$ of the model's output is a full distribution over the $|V|$ vocabulary items; the loss picks out the probability it assigned to the true next token and takes the negative log. Minimising $\mathcal{L}$ = maximising the likelihood of the data. The paper does not spell the formula out; the objective is implied by its softmax head and confirmed in the tensor2tensor code, which trains with a (smoothed) cross-entropy ("we trained... by maximizing" the likelihood is the standard reading; the smoothing variant is in Sec. 5.4 of this lesson). Perplexity is $\exp(\mathcal L\cdot n / n')$ per token: a per-wordpiece PPL of 4.92 (Table 3, base) means an average loss of $\ln 4.92 = 1.59$ nats per word piece (computed).

### Q2.3 How can one forward pass train all positions?

Because the causal mask (Section 8) makes every row $t$ of the output depend only on $x_{1..t}$, the loss at every $t$ can be computed **in parallel in one pass**: the input sequence is fed in full (teacher forcing), and the target is the input shifted one left. The paper: the decoder input "embeddings are offset by one position" (Sec. 3.1), so prediction of $y_i$ "can depend only on the known outputs at positions less than $i$" — which is equivalent to the left-to-right generation it performs at test time.

---

## 3. Tokens become vectors (slide 4)

### Q3.1 What happens between text and the matrix $X$?

Text is tokenised (self-study: BPE), each token gets an id, the id selects a row of the learned matrix $W_E \in \mathbb{R}^{|V|\times d}$, and stacking rows gives $X \in \mathbb{R}^{n\times d}$. Paper values (Sec. 3.4, 5.1): $d = d_{model} = 512$; the EN-DE vocabulary is a shared source-target BPE of "about 37000 tokens"; EN-FR used a 32000 word-piece vocabulary. The embedding matrix is shared between both embeddings and the pre-softmax projection (weight tying, after Press and Wolf, and confirmed in tensor2tensor's `shared_embedding_and_softmax_weights` setting, `guide/10` errata E2).

### Q3.2 Where do the numbers in $W_E$ come from?

Slide 4 says it plainly: $W_E$ "is not trained separately. It starts as random numbers and is learned end-to-end" by backpropagating the same next-token loss. **(our reading)** An embedding row is just a $d$-entry lookup table row whose gradient only flows when its token appears, so it is trained *by* the loss, exactly like the projections.

### Q3.3 One detail the deck leaves out: the $\sqrt{d_{model}}$ factor

Paper Sec. 3.4: "In the embedding layers, we multiply those weights by $\sqrt{d_{model}}$" — so the embedding vector that enters the residual stream is $\sqrt{512} \approx 22.6$ times the raw table row. The deck omits this; the reason is not given in the paper. A common interpretation (labelled so in `guide/10`): the sinusoidal positional encodings live in $[-1,1]$ with norm exactly $\sqrt{d/2} = 16$ (computed, Section 5), so scaled-up embeddings keep the position from dominating early in training. The authors' tensor2tensor applies exactly this factor (`guide/10` errata E3).

---

## 4. The residual stream (slides 5, 17, 18)

### Q4.1 What does "residual stream" mean, and why add instead of replace?

Slide 5 writes, per token and per whole matrix:

$$x \leftarrow x + \operatorname{Attn}(\operatorname{norm}(x)),\qquad x \leftarrow x + \operatorname{MLP}(\operatorname{norm}(x))$$

Every sub-layer reads a normalised copy of the stream and **adds** its contribution back. Unrolled over $L$ blocks, the final vector is the embedding **plus the sum of all $2L$ sub-layer writes** (plus the final norm in the deck's pipeline). Unrolling $x_{l+1} = x_l + F_l(\operatorname{norm}(x_l))$ gives $x_L = x_0 + \sum_l F_l(\cdot)$, so each write is a small read-modify-add on shared "lanes" — one lane per token, $d$ wide. The gradient sees an identity term at every step: $\partial(x+F(x))/\partial x = I + \partial F/\partial x$, so gradients reach the embedding without passing through $2L$ nonlinear maps. This is why residuals matter in deep stacks (the residual idea itself is He et al., 2015, cited as [11] in the paper).

The "residual stream" term and the "lanes" picture are modern interpretability vocabulary, not the paper's: they come from Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021, transformers-circuits.pub/2021/framework/index.html). The paper instead says only that outputs have width $d_{model}=512$ "to facilitate these residual connections" (Sec. 3.1) — the adds type-check.

### Q4.2 The deck's equation and the paper's equation differ. How?

| | Deck (slides 5, 16) | Paper Sec. 3.1 |
|---|---|---|
| Sub-layer | $x \leftarrow x + F(\operatorname{norm}(x))$ (**pre-norm**) | $x \leftarrow \operatorname{LayerNorm}\big(x + \operatorname{Dropout}(F(x))\big)$ (**post-norm**) |
| Identity path | unbroken from input to output | every add is followed by a LayerNorm |
| Dropout placement | not shown | on each sub-layer output, before the add |

In the pre-norm form the residual stream is a clean running sum. In the post-norm form each sub-layer's sum is re-normalised, so the stream is only conceptually an accumulation. Which is better is *not* settled in this paper: pre-norm's reputation for training stability comes from later work (GPT-2 onward; labelled **(our reading)** per `guide/10`). This is a confirmed deck-vs-paper difference; see the last table.

### Q4.3 What does each half of the block do? (slides 17-18)

One line: "Attention moves information *between* lanes (token positions). MLPs process information *within* a lane" (slide 5's card, and the visual slide 17). Attention is the only operation that lets token 3 read token 7; the MLP is per-token. Slides 17-18 repeat this as a picture (one block, then stacked $L$ times); they add no new mathematics, so they are COMPARE slides — the one-line answer is the table above.

---

## 5. Position must be injected (slide 6; paper Sec. 3.5)

### Q5.1 Why does attention need position at all?

Self-attention is a weighted sum over a *set*: permuting the input permutes the output exactly (**permutation-equivariant**). The paper: "Since our model contains no recurrence and no convolution... we must inject some information about the relative or absolute position" (Sec. 3.5). One-line proof (**our reading**, verified numerically, error 0.0): let $P$ be a permutation matrix; then

$$\operatorname{softmax}\big((PQ)(PK)^\top\big)PV = P\,\operatorname{softmax}(QK^\top)\,P^\top PV = P\cdot\operatorname{Attention}(Q,K,V)$$

because the row-wise softmax commutes with permuting rows and columns and $P^\top P = I$. Without position, "dog bites man" and "man bites dog" are indistinguishable bags of tokens. Slide 6 adds $X \leftarrow X + P$ with $P \in \mathbb{R}^{n \times d}$.

### Q5.2 What encoding does the paper add, and why sines and cosines?

(The deck defers this to self-study; the paper's Sec. 3.5 is a core result, so it belongs here.)

$$PE_{(pos,2i)}=\sin\!\Big(\frac{pos}{10000^{2i/d_{model}}}\Big),\qquad PE_{(pos,2i+1)}=\cos\!\Big(\frac{pos}{10000^{2i/d_{model}}}\Big)$$

Each pair of dimensions $(2i, 2i+1)$ is a point rotating on a unit circle, one full turn per wavelength $2\pi/10000^{2i/d}$. The wavelengths form a geometric progression from $2\pi \approx 6.28$ (fast pair, $i=0$) to $60{,}611$ for the last pair $i=255$ when $d = 512$ (computed; $\omega_{255} = 1/9651.6$). Tiny example, $d=4$: $PE_1 = (0.8415, 0.5403, 0.0100, 1.0000)$, $PE_2 = (0.9093, -0.4161, 0.0200, 0.9998)$ (computed): the fast pair swings, the slow pair barely moves, like clock hands. The vector norm is exactly $\sqrt{d/2}$ for every position (computed: $16$ for $d=512$), which is why the paper scales embeddings up by $\sqrt{d_{model}} = 22.6$ (Section 3.3).

> *Interactive widget `tr-pe` is in the HTML version.*

### Q5.3 What superpower do sinusoids have that a lookup table does not?

Relative offsets act as **linear maps**. For any fixed offset $k$ there is a fixed matrix $R_k$ (a diagonal stack of $2\times2$ rotations, depending on $k$ alone) with $PE_{pos+k} = R_k\,PE_{pos}$; this is just the angle-addition formula applied per frequency pair:

$$\begin{bmatrix}\sin((pos+k)\omega)\\ \cos((pos+k)\omega)\end{bmatrix} = \begin{bmatrix}\cos k\omega & \sin k\omega\\ -\sin k\omega & \cos k\omega\end{bmatrix} \begin{bmatrix}\sin(pos\,\omega)\\ \cos(pos\,\omega)\end{bmatrix}$$

Verified numerically: $\max|PE_{12} - R_7\,PE_5| = 8.9\times10^{-16}$ for $d = 512$ (machine precision). Consequence: $PE_{pos}\cdot PE_{pos+k} = \sum_i \cos(k\,\omega_i)$ depends only on the offset $k$, not on $pos$ (computed for $d=512$: 256.0 for $k=0$, 249.1 for $k=1$, 211.7 for $k=3$, 131.1 for $k=50$, identical at $pos = 0, 10, 100$; the dot product decays smoothly as $k$ grows, so **nearby positions look similar**). So "attend to the token $k$ places back" is learnable with the same weights at every absolute position. The widget above shows both facts; click it.

Why the model benefits: a head computing $(PE_p W^Q)\cdot(PE_{p'} W^K)$ evaluates a bilinear form in the two position vectors; because shifts are linear, the projections can express offset-dependent behaviour **(our reading)**. RoPE (deck's self-study note; Su et al. 2021, in slide 20's reading list) takes this further by *rotating* the query and key instead of adding PE: $q_m^\top R_m^\top R_n k_n = q_m^\top R_{n-m} k_n$, making dependence on $n - m$ direct.

### Q5.4 Did the paper prove sinusoids beat learned embeddings?

No, and it says so. Table 3 row (E): learned positional embeddings score PPL 4.92, BLEU 25.7 against sinusoids' 4.92 / 25.8 — "nearly identical results". Sinusoids were kept because they "may allow the model to extrapolate" to lengths longer than training — a hypothesis; the paper runs **no extrapolation experiment**. Exam point: the choice is near-free in quality, and the extrapolation claim is unproven in this paper (it was later tested by others; see `guide/10`).

---

## 6. Query, key, value (slide 7)

### Q6.1 What do the three projections compute?

$$Q = XW_Q,\qquad K = XW_K,\qquad V = XW_V$$

with $W_Q, W_K \in \mathbb{R}^{d\times d_k}$, $W_V \in \mathbb{R}^{d\times d_v}$ (slide 7). Each token produces three vectors. The paper's metaphor, Sec. 3.2: attention "maps a query and a set of key-value pairs to an output", and the slide's tiles:

| Vector | Role | Slide's words (slide 7) |
|---|---|---|
| $q_i$ | what token $i$ is **looking for** | "Query... looking for" |
| $k_j$ | what token $j$ **advertises** | "Key... advertises" |
| $v_j$ | what token $j$ **hands over** if attended to | "Value... hands over" |

**(our reading)** of the mechanics: match each query against every key (dot product), softmax into weights, and collect the matching weighted average of values. The metaphor comes from retrieval systems: a lookup table where the entry contents and the "addresses" are both learned.

> *Interactive widget `attention` is in the HTML version.*

### Q6.2 Why dot products, and not an MLP comparing $q$ and $k$?

Two families existed: **additive attention** (Bahdanau-style: a small feed-forward network scores $q, k$) and **dot-product (multiplicative) attention**. The paper picks the dot product: "dot-product attention is much faster and more space-efficient in practice, since it can be implemented using highly optimized matrix multiplication code" (Sec. 3.2.1). At small $d_k$ they performed similarly; at large $d_k$, unscaled dot products lost to additive attention (Britz et al. 2017, cited [3]) — which is the next section's problem.

---

## 7. Scaled dot-product attention — and why $1/\sqrt{d_k}$ (slides 8, 11, 12)

### Q7.1 The equation, one piece at a time

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

Paper Eq. 1. Three steps (slide 8):

1. **Scores** $S = QK^\top/\sqrt{d_k}$, shape $n \times n$: $S_{ij} = q_i\cdot k_j/\sqrt{d_k}$ says how well query $i$ matches key $j$.
2. **Weights** $A = \operatorname{softmax}(S)$ row-wise: every row sums to 1 (a probability distribution over which key to read from).
3. **Output** $O = AV$, shape $n \times d_v$: row $i$ is the convex combination $\sum_j A_{ij}v_j$.

The paper uses it "on a set of queries simultaneously, packed together into a matrix" (Sec. 3.2.1) — implementation convenience, not deep theory.

### Q7.2 Why divide by $\sqrt{d_k}$?

Paper footnote 4: assume $q, k$ have $d_k$ entries, i.i.d., mean 0, variance 1. Then $q\cdot k = \sum_i q_i k_i$ has mean 0 and **variance $d_k$** (per-term variance 1, independent terms add). Standard deviations grow as $\sqrt{d_k}$, so for $d_k = 512$ a raw dot product has std $\sqrt{512} \approx 22.6$, and one score can dwarf the others. Large-magnitude inputs push the softmax "into regions where it has extremely small gradients" (Sec. 3.2.1). Dividing by $\sqrt{d_k}$ restores variance 1 at **every** width, so the softmax always operates at a healthy temperature.

What "saturated" costs, computed (4000 random queries over 64 keys, unit-variance entries; recomputed for this lesson):

| $d_k$ | raw score std (unscaled → scaled) | mean max weight (unscaled → scaled) | keys effectively attended (unscaled → scaled) |
|---:|---:|---:|---:|
| 3 | 1.73 → 1.00 | 0.22 → 0.10 | 27 of 64 → 43 of 64 |
| 64 | 8.00 → 1.00 | 0.79 → 0.11 | 2.0 of 64 → 40 of 64 |
| 512 | 22.6 → 1.00 | 0.93 → 0.11 | 1.3 of 64 → 40 of 64 |

Without scaling, attention at $d_k = 512$ behaves like an almost hard **max**: 1.25 effective keys of 64 ("effective" = $\exp$ of the row's entropy). The softmax Jacobian is $\operatorname{diag}(p) - pp^\top$; it vanishes as $p$ approaches either a one-hot (attention frozen on today's winner) or exactly uniform (attention numb). The paper's $1/\sqrt{d_k}$ holds both extremes away (**our reading** for the Jacobian framing; the variance claim and the softmax-gradient suspicion are the paper's own).

> *Interactive widget `tr-saturation` is in the HTML version.*

Two boundary checks (**our reading**): dividing by $d_k$ instead would give variance $1/d_k \to 0$, i.e. a permanently near-uniform, unfocused softmax; $\sqrt{d_k}$ is the power that keeps variance $\Theta(1)$ for any width. And temperature view: $\operatorname{softmax}(z/T)$ with the raw spread $\sqrt{d_k}$ acts like $T = 1/\sqrt{d_k} \to 0$ as width grows. The paper's empirical cross-check: unscaled dot-product attention loses to additive attention at large $d_k$, but matches it at small $d_k$ (Britz et al., cited [3]).

### Q7.3 Worked example: 3 tokens, every number recomputed (slides 11-12)

The deck's toy: $n=3$, $d=3$, single head, so $d_k = d_v = d = 3$.

$$X=\begin{bmatrix}1&0&1\\0&1&1\\1&1&0\end{bmatrix},\quad
W_Q=\begin{bmatrix}1&0&0\\0&1&0\\1&1&1\end{bmatrix},\quad
W_K=\begin{bmatrix}1&1&0\\1&0&1\\0&1&1\end{bmatrix},\quad
W_V=\begin{bmatrix}1&0&0\\0&1&0\\1&-1&1\end{bmatrix}$$

**Projections** (row of $X$ times column of $W$, e.g. $Q_{11} = 1{\cdot}1 + 0{\cdot}0 + 1{\cdot}1 = 2$, exactly as slide 11 works one entry):

$$Q=\begin{bmatrix}2&1&1\\1&2&1\\1&1&0\end{bmatrix},\quad
K=\begin{bmatrix}1&2&1\\1&1&2\\2&1&1\end{bmatrix},\quad
V=\begin{bmatrix}2&-1&1\\1&0&1\\1&1&0\end{bmatrix}$$

**Scores and scaling.** $QK^\top = \begin{bmatrix}5&5&6\\6&5&5\\3&2&3\end{bmatrix}$ (recomputed: $[2,1,1]{\cdot}[1,2,1] = 5$, $[2,1,1]{\cdot}[2,1,1] = 6$, ...), and $1/\sqrt3 \approx 0.5774$ times that:

$$\frac{QK^\top}{\sqrt{3}}=\begin{bmatrix}2.8868&2.8868&3.4641\\3.4641&2.8868&2.8868\\1.7321&1.1547&1.7321\end{bmatrix}$$

**Softmax without the mask** (encoder-style), computed: row weights $\begin{bmatrix}0.2645&0.2645&0.4711\\0.4711&0.2645&0.2645\\0.3904&0.2192&0.3904\end{bmatrix}$. **With the causal mask** (decoder-style; Section 8), computed:

$$A=\operatorname{softmax}(S+M)=\begin{bmatrix}1.0000&0&0\\0.6405&0.3595&0\\0.3904&0.2192&0.3904\end{bmatrix},\qquad
O = AV=\begin{bmatrix}2.0000&-1.0000&1.0000\\1.6405&-0.6405&1.0000\\1.3904&0.0000&0.6096\end{bmatrix}$$

Every number agrees with slides 11-12 (the slide rounds $0.6096$ to $0.610$). Three remarks the slides make and we can now verify:

- Row 3's weights are identical with and without the mask, because the last token is allowed to see everyone anyway.
- Row 3, column 2 of $O$ is **exactly 0** — not a rounding accident (computed): the second column of $V$ is $(-1, 0, 1)^\top$, and weights $r=0.3904, s=0.2192, r=0.3904$ give $-r + 0 + r = 0$.
- $O$ has $X$'s shape $3\times3$, so with one head and $d_v = d$ it can be added straight into the residual stream, no output projection (slide 12's note; the multi-head case needs $W_O$, Section 9).

> *Interactive widget `tr-worked` is in the HTML version.*

**The no-scaling comparison on the same toy** (this is Q7.2 felt on small numbers, computed): unscaled row 1 is $\operatorname{softmax}(5,5,6) = (0.2119, 0.2119, 0.5761)$ — more peaked than the scaled $(0.2645, 0.2645, 0.4711)$; unscaled row 3 is $(0.4223, 0.1554, 0.4223)$ vs scaled $(0.3904, 0.2192, 0.3904)$. Mild at $d_k = 3$, drastic at $d_k = 64$ (table above).

---

## 8. The causal mask (slides 9, 10)

### Q8.1 What does the mask do, mechanically?

$$M_{ij}=\begin{cases}0 & j\le i\\ -\infty & j\gt i\end{cases},\qquad A=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)$$

(slide 9; paper Sec. 3.2.3: mask "all values in the input of the softmax which correspond to illegal connections"). Since $e^{-\infty} = 0$, blocked entries become exactly zero and the row re-normalises over the allowed columns. Allowed count: $n(n+1)/2$ of $n^2$ (6 of 9 for $n=3$; computed). Slide 10 draws the lower triangle; its printed numbers, $1/(i+1)$ per row, are the softmax weights *if all allowed scores were equal* — an illustration convention. *slide-only (unverified)*: the deck's caption does not say so, but trained weights are never uniform (deck slide 10 note; **our reading** of its own caption: "rows = queries, columns = keys").

### Q8.2 Why $-\infty$ *before* the softmax, and not zeros *after*?

Zeros after the softmax give row $(0.4711, 0.2645, 0)$ for toy row 2 — summing to $0.7355$, not 1 (**our fix** of the deck's brevity; the deck states only the $-\infty$ mechanism). Worse, the **future still leaked in twice**: it was in the softmax's denominator, and gradients would flow to it. Adding $-\infty$ before instead removes future keys from numerator and denominator at once, and the row re-normalises correctly: toy row 2 becomes $(0.6405, 0.3595, 0) = \operatorname{softmax}(3.4641, 2.8868)$ (computed). In practice a very large negative number such as $-10^9$ is used, because $-\infty$ can create NaNs at padding rows (**our reading**; tensor2tensor masks by adding very negative values).

> *Interactive widget `tr-mask` is in the HTML version.*

### Q8.3 Mask plus shift: how do the two make training parallel?

The paper needs two cooperating pieces and names both (Sec. 3.1): the mask ("prevent positions from attending to subsequent positions") and the shifted input ("the output embeddings are offset by one position"). Together: prediction at position $i$ depends only on $y_1..y_{i-1}$ and, for the encoder-decoder model, the source. During training the decoder ingests the whole target prefix and every position's loss is computed at once — teacher forcing. At generation there is no future to hide; the mask simply matches the one-token-at-a-time decoding loop.

---

## 9. Multi-head attention, and what one head cannot do (slide 13)

### Q9.1 Why $h$ heads instead of one?

Paper Sec. 3.2.2: instead of one attention over $d_{model}$-wide keys and values, project $h$ times with different learned matrices and run attention in parallel. Motivation: heads can look at "different representation subspaces at different positions", and — the punchline — "With a single attention head, averaging inhibits this." A single softmax row is one probability distribution; a head that wants to attend for syntax *and* for coreference must blur them into one convex combination. Each head has its **own probability budget**. On the deck's toy: token 3's single row $(0.39, 0.22, 0.39)$ has to encode every reason it attends; with 2 heads it could put $0.9$ on one reason and $0.9$ on another, in different subspaces (**our reading**).

$$\operatorname{MHA}(X)=\operatorname{Concat}(\text{head}_1,\dots,\text{head}_h)\,W_O,\qquad \text{head}_i=\operatorname{Attention}(XW_Q^{(i)}, XW_K^{(i)}, XW_V^{(i)})$$

with per-head $W^{Q}_i, W^{K}_i \in \mathbb{R}^{d\times d_k}$, $W^{V}_i \in \mathbb{R}^{d\times d_v}$ and $W^O \in \mathbb{R}^{hd_v\times d}$ (paper). The paper uses $h=8$, $d_k = d_v = d_{model}/h = 64$. Slide 13's pipeline: reshape $n\times d \to h \times n \times d_k$, attend per head, concat back to $n \times d$, then $W_O$ mixes information **across heads** — before $W_O$ the head outputs never interact.

### Q9.2 The parameter arithmetic, and why it must be checked against $h$

Per attention block, weights: $W_Q, W_K$ cost $2\,d\,(h\,d_k)$, $W_V$ costs $d\,(h\,d_v)$, $W_O$ costs $(h\,d_v)\,d$; with $h\,d_k = h\,d_v = d$: weights $= 4d^2$ (base: $1{,}048{,}576$), biases $4d = 2048$, total $4d^2+4d = 1{,}050{,}624$ (computed). Crucially this is **independent of $h$** as long as $hd_k = d$: splitting into more heads costs nothing extra in parameters or compute — the score matmuls sum to $h \cdot n^2 d_k = n^2 d$, exactly one full-width head's cost. Paper's words (Sec. 3.2.2): "the total computational cost is similar to that of single-head attention with full dimensionality".

> *Interactive widget `tr-count` is in the HTML version.*

### Q9.3 Does more heads help? The ablations say: only up to a point

Table 3 rows (A) and (B) vary $h$ and $d_k$ at **constant compute** on newstest2013 (EN-DE dev; PPL per wordpiece; base row: PPL 4.92, BLEU 25.8, 65M params):

| Setting | PPL | BLEU | Reading |
|---|---:|---:|---|
| $h=1$ ($d_k = d_v = 512$) | 5.29 | 24.9 | single head is "0.9 BLEU worse than the best setting" (Sec. 6.2): one budget is too few |
| $h=4$ ($d_k=128$) | 5.00 | 25.5 | still below base |
| $h=16$ ($d_k=32$) | 4.91 | 25.8 | ties base |
| $h=32$ ($d_k=16$) | 5.01 | 25.4 | "quality also drops off with too many heads" (Sec. 6.2) |
| $d_k=16$ only ($h=8$) | 5.16 | 25.1 | shrinking the *key* size hurts: "determining compatibility is not easy" (Sec. 6.2) |
| $d_k=32$ only ($h=8$) | 5.01 | 25.4 | partial recovery |

The U-shape has a mechanical story (**our reading**): too few heads means blurred averaging (Sec. 2's "reduced effective resolution"); too many heads means each head matches queries to keys in a $d_k = 512/32 = 16$-dimensional space, and the ablation row (B) shows independently that matching quality suffers there. The sweet spot is a middle $h$.

### Q9.4 Why did the worked example skip $W_O$?

Slide 13's note: single head, $d_v = d$, so concatenation is a no-op and $W_O \in \mathbb{R}^{d\times d}$ would be a second full-width mixing after $W_V$ — redundant for the toy (**our reading** of the slide's own words; it is simply not part of the toy's minimal computation). In the real base model every *enc-dec* attention block has all four matrices: 18 attention blocks (6 encoder self, 6 decoder self, 6 cross) and 12 FFNs make one "layer pair" of the encoder-decoder.

---

## 10. Inside the block, part 2: normalization and the FFN (slides 14, 15)

### Q10.1 What exactly does LayerNorm normalise?

$$\operatorname{LN}(x)=\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$$

(slide 14; the paper cites Ba et al. 2016). $\mu$ and $\sigma^2$ are computed across the $d$ features of **one token**, not across the batch — slide 14 says so and it matters: with variable-length sequences and padded batches, batch statistics would be meaningless (**our reading**). $\gamma, \beta \in \mathbb{R}^d$ are learned, so the layer keeps a stable activation scale without fixing the target scale. RMSNorm (the deck's variant card; LLaMA-family default) skips mean-centring: $\operatorname{RMSNorm}(x) = \gamma \odot x / \sqrt{\tfrac1d\sum_i x_i^2 + \epsilon}$ — "essentially the same operation", one subtraction fewer, cheaper than full LN (RMSNorm source: Zhang and Sennrich 2019, not in the paper). LN parameters: $2d = 1024$ per layer (computed), tiny next to $1.05$M per attention block.

### Q10.2 The FFN: what, how big, and why at all?

$$\operatorname{FFN}(x) = W_2\,\phi(W_1x+b_1)+b_2,\qquad \text{typically } d_{ff} = 4d$$

(slide 15; paper Eq. 2 with ReLU: $\max(0, xW_1+b_1)W_2 + b_2$, $d_{ff} = 2048$ for $d = 512$, exactly $4d$; the big model: $4096$ for $d=1024$.) "Applied to each position separately and identically... two convolutions with kernel size 1" (Sec. 3.3). Activation: the paper uses **ReLU**; the deck uses GELU, $\phi(z) = z\,\Phi(z)$ with $\Phi$ the standard normal CDF, which damps negative inputs smoothly instead of zeroing them sharply (GELU: Hendrycks and Gimpel 2016; GPT-2/BERT default — a confirmed deck-vs-paper difference). The deck's GELU graph is plotted correctly (checked the curve shape and the dip below zero just left of 0).

Three reasons the FFN exists (**our reading**, each with a source):

1. **Nonlinearity per token.** With fixed weights, attention output is $A V = A X W_V$ — linear in $X$ except through the softmax that builds $A$; stacking attention-only layers composes averages. The FFN is the only per-token nonlinear step in the block.
2. **Most of the parameters.** FFN $= 2 d\,d_{ff} + d_{ff} + d = 2{,}099{,}712$ computed — **twice** the attention block's $1{,}050{,}624$; in an encoder layer the FFN alone is $66.6\%$ of $3{,}152{,}384$ (computed; in a decoder layer it is $50\%$ of $4{,}204{,}032$ because of the two attention blocks). The deck's "appears to store much of what it 'knows'" is a later hypothesis (Geva et al. 2021, "Transformer Feed-Forward Layers Are Key-Value Memories", arXiv:2012.14913), not a paper claim — labelled as such in `guide/10` errata E6.
3. **It matters empirically.** Table 3 (C): $d_{ff} = 1024 \to 2048 \to 4096$ gives BLEU $25.4 \to 25.8 \to 26.2$; the $4096$ row is the best single-change BLEU in the whole table other than big, at $90$M params (computed $88.3$M).

---

## 11. The whole model, its shapes and its size (slides 16, 17, 18)

### Q11.1 The pipeline, end to end (slide 16)

| # | Operation | Shape out |
|---|---|---|
| 1 | token ids for $x_1..x_n$ | $n$ |
| 2 | embedding lookup $W_E$ | $n\times d$ |
| 3 | $\times L$: norm $\to$ causal MHA $\to$ residual add | $n\times d$ |
| 4 | $\times L$: norm $\to$ FFN $\to$ residual add | $n\times d$ |
| 5 | final norm, then unembed $W_U$ | $n\times |V|$ |
| 6 | cross-entropy vs. the shifted target | scalar |

Inside step 3, tensors reshape $n{\times}d \to h{\times}n{\times}d_k$ so the $QK^\top$ matmul batches all heads at once, then merge back before $W_O$ (slide 16's footnote). The target is "input shifted one position to the left": row $t$ was built from $x_{1..t}$, so it trains against $x_{t+1}$ (Section 2). Slides 17-18 say the same thing as two pictures: one block, then $L$ copies over one residual stream. All sub-layer widths are $d$ so every add type-checks (paper Sec. 3.1's $d_{model} = 512$ convention).

### Q11.2 How big is this thing, counted from the shapes?

Parameter counting per block of the GPT-style (decoder-only) architecture, conventions of `guide/10`:

$$\underbrace{4d^2 + 4d}_{W_Q,W_K,W_V,W_O + \text{biases}} + \underbrace{8d^2 + 5d}_{\text{FFN, } d_{ff}=4d} + \underbrace{4d}_{\text{two LN}} \approx 12d^2 \text{ per block}$$

- The paper's **encoder layer** computes to exactly $3{,}152{,}384 = 12d^2 + 13d$ at $d=512$ with $d_{ff}=2048$ (computed) — the same number as one GPT-style block, because the formulas coincide.
- The paper's **decoder layer** (two attention blocks + FFN) is $4{,}204{,}032$ (computed).
- Paper **base model**: $6$ encoder + $6$ decoder layers $= 44{,}138{,}496$, plus the shared $37{,}000\times512 = 18{,}944{,}000$ embedding, total $63{,}082{,}496 \approx 63.1$M vs the paper's **65M** (computed; the ~$2$M gap tracks the unknown exact vocabulary size, `guide/10` errata E5). The embedding is $30\%$ of this small model.
- Paper **big model**: $6+6$ layers at $d = 1024$, $d_{ff} = 4096$, $h=16$, embedding $37{,}000\times1024$: computed $214.2$M vs the paper's **213M** (computed; near-exact).
- GPT-2 small ($L=12$, $d=768$, $|V|=50257$, $n_{ctx}=1024$): $124{,}439{,}808 \approx 124$M (computed), blocks-only $85.0$M, embeddings $31\%$.

### Q11.3 The cost side: FLOPs per token, to train, and to serve

Forward FLOPs per token $\approx 2 \times$ (non-embedding parameters) $+\; 2\,L\,n_{ctx}\,d$ for the attention scores at full context (the $2$ converts multiply-adds to FLOPs; conventions from `guide/10`). GPT-2 small: $2 \times 85.05\text{M} + 2\cdot12\cdot1024\cdot768 \approx 189$M FLOPs per token (computed). Training adds the backward pass: $\approx 6\,N\,D$ FLOPs total for $N$ parameters and $D$ tokens ($2$ forward $+ 4$ backward): $6 \times 1.244\times10^8 \times 10^{10} = 7.47\times10^{18}$ for 10B tokens, about $20.7$ h at a sustained $10^{14}$ FLOPs (computed; the paper's own hardware-time estimate of $3.3\times10^{18}$ for its 12-hour base run sits in the same range, Section 13).

The generator loop is where the **KV cache** earns its name. Slide 19: after picking a token, "the whole model runs again to produce the next one". Naively, step $t$ recomputes everything: total $\approx \sum_t 2N\,t \approx N\,T^2$ (quadratic). Caching each layer's keys and values for all past tokens makes every step cost $\approx 2N$ (linear) at the price of memory: bytes per token $= 2 \times L \times n_{kv} \times d_{head} \times \text{bytes/value}$ (the leading $2$ is K and V). Computed examples: the 2017 decoder stack ($L=6$, $d=512$, fp32): $12{,}288$ B $\approx 12$ KiB per token; LLaMA-2-7B-shaped ($L=32$, 32 heads of $128$, fp16): $524{,}288$ B $= 0.5$ MiB per token, $2.0$ GiB at a 4096-token context, $16$ GiB at batch 8 — more than the model's own fp16 weights ($14$ GB, computed). This is the arithmetic behind the `mem-calc` widget:

> *Interactive widget `mem-calc` is in the HTML version.*

### Q11.4 Unembedding: from vectors back to vocabulary (slide 19)

$$Z = \operatorname{norm}(H)\,W_U,\qquad W_U \in \mathbb{R}^{d\times|V|},\ Z \in \mathbb{R}^{n\times|V|}$$

$W_U$ is the "mirror image" of $W_E$ (slide 19's words): a row lookup in reverse. Paper detail the slide does not show: the two are the **same matrix** — "we share the same weight matrix between the two embedding layers and the pre-softmax linear transformation" (Sec. 3.4; a confirmed deck-vs-paper difference). In the tied view, $z_t = \operatorname{norm}(h_t)W_E^\top$ scores each vocabulary token by resemblance to its embedding. From logits to a token (slide 19): at training, all $n$ rows compete against the shifted targets at once; at generation, only the last row $z_n$ matters — greedy argmax, or sampling from $\operatorname{softmax}(z_n)$. The mechanics of reshaping that distribution (temperature, top-k, top-p) are lesson 12's subject; the `softmax-temp` widget previews it here:

> *Interactive widget `softmax-temp` is in the HTML version.*

---

## 12. The paper's training recipe (paper Sec. 5; absent from the deck)

### Q12.1 What data, what hardware?

WMT 2014 EN-DE: about 4.5M sentence pairs, shared 37k BPE vocabulary; EN-FR: 36M sentences, 32k word-pieces (Sec. 5.1). Batches were "grouped by approximate sequence length" with about 25000 source + 25000 target tokens each. Hardware (Sec. 5.2): one machine, **8 NVIDIA P100 GPUs**. Base: 0.4 s/step, 100,000 steps = **12 hours**. Big: 1.0 s/step, 300,000 steps = **3.5 days**.

### Q12.2 The optimizer equation — how does it behave?

Adam ($\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon = 10^{-9}$) with paper Eq. 3:

$$\text{lrate} = d_{model}^{-0.5}\cdot\min\!\big(\text{step}^{-0.5},\ \text{step}\cdot\text{warmup}^{-1.5}\big),\qquad \text{warmup} = 4000$$

Two regimes, with the changeover exactly at $\text{step} = \text{warmup}$ (**our reading** of the min): for $\text{step} \lt w$ the second term is smaller, so LR rises **linearly**; afterwards the first term wins and LR falls as $1/\sqrt{\text{step}}$. Peak $= (d_{model}\cdot w)^{-0.5} = (512\times4000)^{-0.5} = 6.99\times10^{-4}$ (computed). Computed values (reproduced from Eq. 3):

| step | 1 | 100 | 1,000 | 4,000 | 8,000 | 16,000 | 100,000 | 300,000 |
|---|---|---|---|---|---|---|---|---|
| lrate | $1.75\times10^{-7}$ | $1.75\times10^{-5}$ | $1.75\times10^{-4}$ | $\mathbf{6.99\times10^{-4}}$ | $4.94\times10^{-4}$ | $3.49\times10^{-4}$ | $1.40\times10^{-4}$ | $8.07\times10^{-5}$ |

Doubling the step past the peak divides the LR by $\sqrt2$ ($6.99 \to 4.94 \to 3.49$, computed). Widening the model scales the whole curve down by $d_{model}^{-0.5}$: the big model's peak is $(1024\times4000)^{-0.5} = 4.94\times10^{-4}$; doubling warmup to 8000 also divides the peak by $\sqrt2$ (computed). Why warm up at all? The paper never says. Standard account (later literature; **our reading**): the first Adam steps run on unreliable second-moment estimates at a freshly initialised deep post-norm stack, so a large early LR can derail it — hence the ramp.

> *Interactive widget `lr-schedule` is in the HTML version.*

### Q12.3 The two regularizers, and where they act

- **Residual dropout** $P_{drop}$: applied "to the output of each sub-layer, before it is added to the sub-layer input and normalized", and also "to the sums of the embeddings and the positional encodings" (Sec. 5.4). Base: $0.1$; big on EN-DE: $0.3$; big on EN-FR: $0.1$ (Sec. 6.1). In the deck's pre-norm notation, dropout sits between $F$ and the residual add — precisely where the paper puts it.
- **Label smoothing** $\epsilon_{ls} = 0.1$ (Szegedy et al. 2016): the one-hot target becomes a softened distribution. The paper states the value, not the formula; the authors' tensor2tensor code uses $1-\epsilon$ on the true token and $\epsilon/(K-1)$ on each other token ($K = |V|$; `guide/10` errata E4). Paper's own summary: "This hurts perplexity, as the model learns to be more unsure, but improves accuracy and BLEU score."

Why softer targets trade PPL for BLEU (**our reading**, numbers computed): cross-entropy against a smoothed target is minimised at finite logits, not at $+\infty$ on the true token. For $K = 37{,}000$, $\epsilon = 0.1$: optimal top-vs-rest logit gap $= \ln(0.9/2.70\times10^{-6}) = 12.7$, finite; the model can never put more than about $0.9$ on the right token, so even perfect predictions cost at least $-\ln 0.9 = 0.105$ nats — measurably worse perplexity. But downstream, what matters is the **ranking** that beam search reads, and calibrated, less peaked distributions rank better; Table 3 (D) confirms: no smoothing gives PPL $4.67$ (better) and BLEU $25.3$ (worse) than the base $4.92 / 25.8$. Turn smoothing off when a calibrated distribution is the product (language-modelling PPL, distillation, free-form sampling — pointers to guide chapters 14, 15; `guide/10`).

Also in the recipe, not in the deck: **checkpoint averaging** (average the last 5 checkpoints for base, last 20 for big; written at 10-minute intervals), and inference setup (Sec. 6.1): beam search, beam size 4, length penalty $\alpha = 0.6$, max output length = input length + 50.

---

## 13. Results: the BLEU table, the ablations, the generalization test (paper Sec. 6)

### Q13.1 What was won, and by how much? (Table 2, newstest2014)

| Model | EN-DE BLEU | EN-FR BLEU | Train cost (FLOPs) |
|---|---:|---:|---|
| ByteNet | 23.75 | | |
| GNMT + RL | 24.6 | 39.92 | $2.3\times10^{19}$ |
| ConvS2S | 25.16 | 40.46 | $9.6\times10^{18}$ |
| MoE | 26.03 | 40.56 | $2.0\times10^{19}$ |
| GNMT + RL Ensemble | 26.30 | 41.16 | $1.8\times10^{20}$ |
| ConvS2S Ensemble | 26.36 | 41.29 | $7.7\times10^{19}$ |
| **Transformer (base)** | **27.3** | 38.1 | $\mathbf{3.3\times10^{18}}$ |
| **Transformer (big)** | **28.4** | **41.8** | $2.3\times10^{19}$ |

Reading it the way the paper claims (all arithmetic recomputed):

- **EN-DE**: big beats the best previous result *including ensembles* ($26.36$) by more than 2 BLEU — exactly $28.4 - 26.36 = 2.04$. Even **base** ($27.3$) surpasses "all previously published models and ensembles" at $3.3\times10^{18}$ FLOPs, $0.34\times$ ConvS2S's single-model cost (computed $3.3/9.6$).
- **EN-FR**: big sets the single-model state of the art at $41.8$, over $1.34$ BLEU above ConvS2S's $40.46$, at less than 1/4 of the previous best single model's cost (computed: $2.3\times10^{19}/1.5\times10^{20} = 0.153$ vs ConvS2S, $/1.2\times10^{20} = 0.19$ vs MoE).
- **Known erratum, verified in our copy**: the paper's abstract and Table 2 print **41.8**, but Sec. 6.1 still says "41.0" — a leftover from the first version. Use 41.8 (latest arXiv v7 abstract and Table 2; `guide/10` errata E1; confirmed in our extracted PDF: abstract 41.8 vs Sec. 6.1 "41.0").
- The cost figures are a **hardware estimate**, not an operation count (Sec. 6.1 text + footnote 5): training time $\times$ GPUs $\times$ sustained TFLOPS, with $9.5$ TFLOPS for a P100. Check: $8 \times 12\,\text{h} \times 3600 \times 9.5\times10^{12} = 3.28\times10^{18}$ (base) and $8\times3.5\text{ d}\times86400\times9.5\times10^{12} = 2.30\times10^{19}$ (big) — both match Table 2 (computed).

### Q13.2 Every ablation, and what each was run to prove (Table 3, newstest2013 dev, no checkpoint averaging)

Base row: PPL 4.92, BLEU 25.8, 65M params, 100K steps.

| Row | Change | PPL | BLEU | params | What it proves |
|---|---|---:|---:|---:|---|
| (A) | $h=1$, $d_k{=}512$ | 5.29 | 24.9 | 65 | multi-head matters at **equal compute** (Sec. 6.2) |
| (A) | $h=4$ | 5.00 | 25.5 | | still worse than base |
| (A) | $h=16$, $d_k{=}32$ | 4.91 | 25.8 | | ties base |
| (A) | $h=32$, $d_k{=}16$ | 5.01 | 25.4 | | too many heads hurt: each head's matching subspace is narrow |
| (B) | $d_k{=}16$ (only) | 5.16 | 25.1 | 58 | narrow keys hurt compatibility; params drop $-7$M; a fancier compatibility function might help (Sec. 6.2) |
| (B) | $d_k{=}32$ | 5.01 | 25.4 | 60 | partial recovery |
| (C) | $N=2$ | 6.11 | 23.7 | 36 | shallow is bad |
| (C) | $N=4$ | 5.19 | 25.3 | 50 | |
| (C) | $N=8$ | 4.88 | 25.5 | 80 | diminishing returns: best PPL of the (C) depth rows, no BLEU gain over base on dev |
| (C) | $d_{model}{=}256$ | 5.75 | 24.5 | 28 | narrow model clearly worse |
| (C) | $d_{model}{=}1024$ | 4.66 | 26.0 | 168 | wider is better |
| (C) | $d_{ff}{=}1024$ | 5.12 | 25.4 | 53 | smaller FFN worse |
| (C) | $d_{ff}{=}4096$ | 4.75 | 26.2 | 90 | bigger FFN: best single-change BLEU (26.2) |
| (D) | $P_{drop}{=}0.0$ | 5.77 | 24.6 | | "dropout is very helpful in avoiding over-fitting" (Sec. 6.2); removing it costs 1.2 BLEU |
| (D) | $P_{drop}{=}0.2$ | 4.95 | 25.5 | | slightly worse than 0.1 |
| (D) | $\epsilon_{ls}{=}0.0$ | 4.67 | 25.3 | | better PPL, worse BLEU (Section 12.3) |
| (D) | $\epsilon_{ls}{=}0.2$ | 5.47 | 25.7 | | more smoothing: PPL worse, BLEU about base |
| (E) | learned positions | 4.92 | 25.7 | | "nearly identical results"; sinusoids kept for the extrapolation hypothesis |
| big | $d{=}1024$, $d_{ff}{=}4096$, $h{=}16$, 300K steps | 4.33 | 26.4 | 213 | scale + longer training; 0.3 dropout for EN-DE |

Parameter-column checks (recomputed from the shape formulas of Section 11):

- Row (B), $d_k \to 16$ with $d_v = 64$ held: per block, $W_Q, W_K$ shrink by $2\,d\,(h\,d_k - h\,d_k') = 2\cdot512\cdot384 = 393{,}216$ weights plus $2h(d_k - d_k') = 768$ biases $= 393{,}984$; over all $18$ attention blocks that is $7.09$M, exactly the paper's $65 \to 58$ drop (computed). $d_k = 32$: per block $262{,}656$, total $4.73$M, paper's $65 \to 60$ (computed, matches at 1M resolution).
- Row (A) keeps $h\,d_k = h\,d_v = d$, so every (A) row has the **same** parameters as base — which is what makes the BLEU drop of $h=1$ meaningful (compute, not capacity, was removed).
- Absolute totals for the other (C) rows reproduce within $1$-$8$M: our N=2 $33.7$M vs 36, N=4 $48.4$M vs 50, N=8 $77.8$M vs 80, $d_{ff}{=}4096$ $88.3$M vs 90, $d{=}1024$ $163.9$M vs 168, $d{=}256$ $20.5$M vs 28 — the residual gaps are larger than the vocabulary offset can explain ($d{=}256$: $7.5$M), so treat the paper's absolute columns as approximate; the **row-to-row differences** we can reproduce match (see the final table).

### Q13.3 Does it generalize beyond translation? (Sec. 6.3, Table 4)

English constituency parsing on WSJ Penn Treebank with a 4-layer, $d_{model} = 1024$ Transformer: **91.3 F1** with only the 40K-sentence WSJ training set (more than the BerkeleyParser's 90.4, and the paper stresses RNN seq2seq parsers "have not been able to attain state-of-the-art results in small-data regimes"), **92.7 F1** semi-supervised with about 17M extra sentences — better than every listed prior model except the generative RNN Grammar at 93.3 (Table 4). Minimal re-tuning: beam 21, $\alpha = 0.3$, same architecture as the EN-DE base (Sec. 6.3). The abstract's claim "the Transformer generalizes well to other tasks" stands on this table.

### Q13.4 What did the authors leave open?

From the paper's own text: quadratic cost in $n$ (their proposed fix: restricted self-attention over a window $r$, path $O(n/r)$; "we plan to investigate this approach further", Sec. 4); "reduced effective resolution due to averaging", mitigated by multi-head (Sec. 2); the hint that dot-product compatibility "may be" too simple (Sec. 6.2); generation still sequential ("Making generation less sequential is another research goal", Sec. 7); and modalities beyond text (images, audio, video — Sec. 7). The appendices (Figs. 3-5) show one side benefit: attention "could yield more interpretable models"; layer-5 heads track a long-distance dependency ("completing the phrase 'making...more difficult'", Fig. 3) and anaphora on "its" with "very sharp" attention (Fig. 4), evidence that "individual attention heads clearly learn to perform different tasks".

---

## Revision bullets

- The problem: recurrence forces $O(n)$ sequential steps and $O(n)$ path length; ByteNet/ConvS2S parallelise but need $O(\log n)$ or $O(n)$ hops between distant positions; attention connects all pairs in one layer at $O(n^2 d)$ cost, best when $n \lt d$ (computed crossover: equal at $n = 512$ for $d = 512$).
- Loss: chain rule $P(x) = \prod_t P(x_t \mid x_{\lt t})$; cross-entropy; all positions trained in parallel by the causal mask + shifted input; PPL per wordpiece (base 4.92 = 1.59 nats).
- $Q, K, V$: three learned projections; lookup metaphor (looking for / advertises / hands over); dot product chosen for speed over additive attention.
- $1/\sqrt{d_k}$: $\operatorname{Var}(q\cdot k) = d_k$ (footnote 4); scaling keeps score variance (hence softmax temperature) width-independent; unscaled at $d_k = 512$ attends to 1.3 of 64 keys effectively vs 40 scaled (computed).
- Worked toy ($n=3$): every slide number re-verified; row 3 weights identical with and without the mask; $O_{32} = 0$ exactly because $V$'s column is $(-1,0,1)$.
- Mask: $M_{ij} = -\infty$ for $j \gt i$ **before** softmax (exact renormalisation; zeroing after leaks the future through the denominator); $n(n+1)/2$ allowed entries.
- Multi-head: own probability budget per head; $4d^2 + 4d$ params and single-head-equivalent cost at $hd_k = d$, independent of $h$; $h = 1$ costs 0.9 BLEU, $h = 32$ over-shoots into narrow $d_k = 16$ (Table 3 A/B).
- Block parts: LayerNorm per token across features ($2d$ params); FFN $d_{ff} = 4d$ with two-thirds of encoder-layer parameters; paper post-LN ReLU vs deck pre-LN GELU (differences table).
- Decoder-only pipeline: embed $\to L \times$ (MHA, FFN) $\to$ final norm $\to$ unembed $\to$ softmax; GPT block $\approx 12d^2$ params; forward $\approx 2N + 2Ln_{ctx}d$ FLOPs/token; training $\approx 6ND$; KV cache bytes/token $= 2L\,n_{kv}\,d_{head}\times$bytes.
- Paper recipe: Adam(0.9, 0.98), Eq. 3 warmup-4000 then $1/\sqrt{\text{step}}$; peak $(d\,w)^{-0.5} = 6.99\times10^{-4}$; dropout 0.1; label smoothing 0.1 (worse PPL 4.67 vs 4.92, better BLEU 25.3 vs 25.8 without — smoothing wins for translation, costs calibration); checkpoint averaging; beam 4, $\alpha = 0.6$.
- Results: EN-DE 28.4 big / 27.3 base (beats ensembles by 2.04); EN-FR 41.8 (Sec. 6.1's "41.0" is a v7 leftover); costs $3.3\times10^{18}$ / $2.3\times10^{19}$ FLOPs (hardware estimate: time x GPUs x 9.5 TFLOPS); parsing 91.3 / 92.7 F1, small-data win; every Table 3 row's story is in Section 13.2.

## Checks and differences (kept at the end on purpose)

| Item | Deck says | Paper / code says | Status |
|---|---|---|---|
| Architecture | decoder-only (slides 2, 5) | encoder-decoder, three attention uses (Sec. 3, 3.2.3) | confirmed difference; both are Transformers |
| Residual layout | $x \leftarrow x + F(\operatorname{norm}(x))$ (slide 5) | $x \leftarrow \operatorname{LayerNorm}(x + \operatorname{Dropout}(F(x)))$ (Sec. 3.1) | confirmed difference (pre-LN vs post-LN) |
| FFN activation | GELU (slide 15) | ReLU, Eq. 2 (Sec. 3.3) | confirmed difference (modern default) |
| Attention / MHA / LN / mask equations | slides 8, 9, 13, 14 | Eq. 1, Sec. 3.2.2, Sec. 3.2.3, Ba et al. | confirmed identical |
| $d_{ff} = 4d$ "typically" | slide 15 | base $2048 = 4{\cdot}512$, big $4096 = 4{\cdot}1024$ (Sec. 3.3) | confirmed |
| Embedding scale | missing on slide 4 | multiply by $\sqrt{d_{model}}$ (Sec. 3.4) | slide incomplete (paper-supported) |
| Weight tying | $W_E$ and $W_U$ drawn as separate (slides 4, 19) | same matrix shared (Sec. 3.4) | slide incomplete |
| Positional encoding | $X + P$; RoPE self-study (slide 6) | sinusoids, relative-offset linearity, learned-equal ablation (Sec. 3.5, Table 3 E) | slide abbreviated; full math in Section 5 |
| Mask picture weights $1/(i+1)$ | slide 10 shows uniform-looking weights | real weights depend on scores | slide illustration only *slide-only (unverified)* |
| Worked example numbers | slides 11-12 | recomputed here, all agree within rounding ($0.6096 \to 0.610$) | confirmed |
| Label smoothing formula | not on slides | $\epsilon_{ls} = 0.1$ (Sec. 5.4); exact $1-\epsilon$, $\epsilon/(K-1)$ target from tensor2tensor | confirmed via code |
| Warmup reason | absent | Eq. 3 given, reason never stated | paper is silent; "later literature" framing |
| Params: base / big | absent | 65M / 213M (Table 3); computed 63.1M / 214.2M | near-matched; ~2M vocab gap unresolved |
| Ablation param drop (B) | absent | paper $-7$M ($65 \to 58$); computed $-7.09$M | confirmed |
| Ablation absolute params, (C) rows | absent | computed totals differ by up to $7.5$M ($d{=}256$: ours 20.5M vs paper 28M) | could not verify fully; row differences do match |
| BLEU | absent from the deck | 28.4 / 27.3 / 41.8 (abstract, Table 2); Sec. 6.1 prints 41.0 | confirmed, with the paper's own internal inconsistency noted |
| EN-FR cost claim | absent | "less than 1/4" (Sec. 6.1); computed 0.153-0.23 | confirmed |
| "Residual stream" term | slides 5, 17, 18 | not in the paper; from Elhage et al. 2021 | confirmed (modern naming) |
| FFN "stores knowledge" | slide 15's intuition card | not in the paper; Geva et al. 2021 | later-source claim, labelled |

Every number above was recomputed in Python (`Var(q\cdot k)` simulations, the 3-token example, softmax-with/without-mask, the LR table, FLOPs, all parameter counts, PE identities, mask counts); the widget math is additionally covered by a node test that clicks every control.

**Reading list (deck slide 20, all links checked in the deck HTML):** Vaswani et al. ([arXiv:1706.03762](https://arxiv.org/abs/1706.03762)); The Annotated Transformer (Harvard NLP); The Illustrated Transformer (Jay Alammar); Karpathy's "Let's build GPT" video and [nanoGPT](https://github.com/karpathy/nanoGPT); Phuong and Hutter, *Formal Algorithms for Transformers* (arXiv:2207.09238); Su et al., *RoFormer* (arXiv:2104.09864). Added by this lesson: the residual-stream framing (transformers-circuits.pub/2021/framework/index.html) and the guide chapter `guide/10-transformer.md`.
