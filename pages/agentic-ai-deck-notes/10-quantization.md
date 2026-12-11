# Model quantization: fewer bits, same model (a question-driven lesson)

Deck: `slides/model-quantization_quantization-slides.pdf` (56 slides).
**There is no single research paper for this deck.** The slides are a survey: they follow Maarten Grootendorst's *A Visual Guide to Quantization* (blog, 22 Jul 2024, `web/quantization.html`) and each method is its own paper: GPTQ (Frantar et al., arXiv:2210.17323, ICLR 2023), LLM.int8() (Dettmers et al., arXiv:2208.07339, NeurIPS 2022), QLoRA (Dettmers et al., arXiv:2305.14314, NeurIPS 2023), BitNet (Wang et al., arXiv:2310.11453) and BitNet b1.58 (Ma et al., arXiv:2402.17764). The GGUF numbers come from the llama.cpp source. All were re-checked against the extracted paper texts and against `guide/13-quantization.md` (which carries an errata table with verified URLs). Where a statement exists only on a slide or in a class run, it is marked.
Rule: the papers decide what is true. The slides decide only the order of study. The blog is the assigned reading, but the deck's own "VERIFIED" labels on class experiments are not verification - that word is reserved for paper-checked numbers.
Previous lessons: [01 BERT](01-bert-gpt-and-von.md), [02 Reasoning Gym](02-reasoning-gym.md), [03 ART-E](03-art-e-email-agent.md).

---

## 0. The flow of the deck

One question drives it: **a model is just a very long list of numbers - how few bits can each number carry before the model stops behaving like itself?** The deck walks from the bit layout of floats, through the two linear quantization maps, into the failure mode (outliers), then into escape routes: finer granularity, error-compensating rounding (GPTQ), quantized grids matched to the weight distribution (NF4, GGUF), and finally retraining with the quantizer in the loop (QAT, BitNet).

<svg viewBox="0 0 860 330" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar10" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="20" width="190" height="100" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="20" width="190" height="100" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="20" width="190" height="100" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="20" width="180" height="100" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar10)"><path d="M200,70 L228,70"/><path d="M420,70 L448,70"/><path d="M640,70 L668,70"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="42" font-weight="bold">1. Memory</text><text x="105" y="62">bits/8 x params</text><text x="105" y="80">70B: 280 GB at FP32</text><text x="105" y="98">range vs precision</text><text x="105" y="112">(exponent, mantissa)</text>
<text x="325" y="42" font-weight="bold">2. The maps</text><text x="325" y="62">symmetric: q = round(sx)</text><text x="325" y="80">asymmetric: + z</text><text x="325" y="98">error = at most 1/(2s)</text><text x="325" y="112">one scale sets everyone's step</text>
<text x="545" y="42" font-weight="bold">3. It breaks</text><text x="545" y="62">one outlier -> alpha huge</text><text x="545" y="80">clip, percentile, MSE, KL</text><text x="545" y="98">per-channel / per-block</text><text x="545" y="112">calibrate on data</text>
<text x="760" y="42" font-weight="bold">4. Activation plumbing</text><text x="760" y="62">dynamic vs static</text><text x="760" y="80">dequant can't be skipped</text><text x="760" y="98">17.3 vs 69.2 MB read</text><text x="760" y="112">into one matmul</text>
</g>
<g stroke="#c2255c" fill="#ffe3e3"><rect x="10" y="160" width="190" height="110" rx="10"/></g>
<g stroke="#874fcf" fill="#f3e8ff"><rect x="230" y="160" width="190" height="110" rx="10"/></g>
<g stroke="#0b7285" fill="#e3fafc"><rect x="450" y="160" width="190" height="110" rx="10"/></g>
<g stroke="#495057" fill="#e9ecef"><rect x="670" y="160" width="180" height="110" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar10)"><path d="M105,122 L105,158"/><path d="M200,215 L228,215"/><path d="M420,215 L448,215"/><path d="M640,215 L668,215"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="182" font-weight="bold">5. 4-bit maps</text><text x="105" y="202">GPTQ: Hessian error</text><text x="105" y="220">feedback, shared H^-1</text><text x="105" y="238">GGUF: scales inside scales</text><text x="105" y="256">NF4: normal quantiles,</text><text x="105" y="266">QLoRA: double quant</text>
<text x="325" y="182" font-weight="bold">6. Train with rounding</text><text x="325" y="202">QAT: fake quant,</text><text x="325" y="220">wide minima</text><text x="325" y="238">BitNet: 1-bit weights,</text><text x="325" y="256">b1.58: ternary, add-only</text><text x="325" y="266">matmul; matches FP16 at 3B</text>
<text x="545" y="182" font-weight="bold">7. What it buys</text><text x="545" y="202">GPTQ 3.25-4.5x token</text><text x="545" y="220">latency (OPT-175B)</text><text x="545" y="238">b1.58 70B: 4.1x faster,</text><text x="545" y="256">7.16x less memory</text><text x="545" y="266">LLM.int8: no loss, ~1.2-1.8x</text>
<text x="760" y="182" font-weight="bold">8. Limits</text><text x="760" y="202">below 4 bits, PTQ</text><text x="760" y="220">degrades fast</text><text x="760" y="238">INT8 kernels can be</text><text x="760" y="256">slower than FP16</text><text x="760" y="274">(0.14x at small sizes)</text>
</g>
<text x="430" y="305" text-anchor="middle" fill="#666">Idea chain: count bytes first, then learn the two grids, then fight outliers, then buy accuracy back with smarter rounding or training.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (memory), 3-10 (float formats), 13, 15-17, 20 (map, BF16, INT8, symmetric, asymmetric), 24, 26-27 (outlier, calibration, percentile), 29, 32-33 (dynamic, dequant, static), 34-35, 37, 39 (GPTQ idea, Hessian, formula, column pass), 41-42 (GGUF blocks, quantized scales), 44-46 (QAT, fake quant, minima), 48-52 (BitNet layers), 54-55 (b1.58) | full sections with questions |
| EXAMPLE | 4 (decode pi), 6 (max bit by bit), 8 (pi in two formats), 9 (overflow/underflow), 12 (70B), 14 (photo palette), 18-19 (symmetric round trip), 21-22 (z derivations, round trip), 25 (clip to [-5,5]), 28 (MSE search), 30-31 (byte trace), 36, 38, 40 (GPTQ toy rows), 43 (GGUF accounting), 47 (wide vs narrow), 50, 53 (BitNet pipeline) | "try it" blocks inside the KEY sections |
| COMPARE | 10 (range vs precision), 23 (symmetric vs asymmetric), 33 (static), 40 (does GPTQ help), 47 (PTQ vs QAT) | one table each |
| REFERENCE | 1 (title), 56 (reading list) | listed at the end |

### Background box: words you need first

- **Weight** and **activation**: a model stores learned numbers (*weights*) and intermediate numbers flowing through it on a given input (*activations*). Both are the targets here.
- **dtype**: how a number is stored: its bits and their meaning. FP32 uses 32 bits, FP16 16, INT8 8.
- **Floating point** splits bits into *sign*, *exponent* and *mantissa*. The exponent sets the **range** (how far from 0), the mantissa sets the **precision** (how tightly values are spaced).
- **INT8**: a plain 8-bit integer, no exponent. Its "grid" is just 256 evenly spaced codes; a real-valued **scale** (and an integer **zero-point**) decide which real numbers the codes stand for.
- **Quantization**: mapping values onto a coarser grid of codes. **Quantization error**: the gap between a value and its snap-point. **Dequantization**: mapping codes back to real numbers.
- **Outlier**: a value far larger than typical ones. One outlier can set the scale for a whole tensor.
- **Calibration**: choosing the range (clip points) for quantization, using statistics of real data.
- **Granularity**: how many values share one scale: per tensor, per row (channel), or per block of 32-256 weights.
- **Hessian $H$** here means the matrix $XX^\top$: which weight-space directions the layer's real inputs actually use.
- **PTQ** (post-training quantization): quantize a finished model, no retraining. **QAT** (quantization-aware training): train with the quantizer in the loop.
- **Perplexity**: an error rate for language modeling; lower is better; it is very sensitive, so papers watch it closely.
- **KV cache**: stored attention keys and values for context tokens; grows with sequence length (guide M5).
- **Bandwidth**: bytes per second the memory system delivers; decode-step speed is usually limited by it.

---

## 1. The memory problem: bytes $=\frac{\text{bits}}{8}\times$ parameters (slides 2, 11-12)

### Q1.1 How much memory does a model really need?
Every parameter is one number, and every number costs its bit-width, nothing more and nothing less:

$$
\text{memory (bytes)} = \frac{n_\text{bits}}{8}\times n_\text{params}.
$$

For a 70-billion-parameter model (slides 11-12; recomputed):

| dtype | bits | GB |
|---|---|---|
| FP32 | 32 | 280 |
| FP16/BF16 | 16 | 140 |
| INT8 | 8 | 70 |
| INT4/NF4-class | 4 | 35 |

Halving the bit-width exactly halves the memory, because the model is a list: 70B numbers at 4 bytes is 280 GB, which no single consumer GPU holds. (The blog opens with this same arithmetic.)

### Q1.2 Is weights the whole memory bill?
No. Two more items matter (our reading, consistent with `mem-calc` widget and guide M5):

- **KV cache** during generation: for a Llama-2-7B-shaped model (32 layers, $d=4096$, 32 KV heads of 128), each token costs $2\cdot 32\cdot 4096\cdot 2\,\text{B} = 0.5$ MiB. At 4096 context that is 2 GiB at batch 1 and 16 GiB at batch 8 - at large batch the cache, not the weights, dominates.
- **Training state**: gradients, Adam moments and an FP32 master copy need about 16 bytes per parameter - which is exactly why QLoRA (Section 12) freezes the base model.

### Q1.3 Why does bandwidth, not arithmetic, limit small-batch decoding?
Per token, a decode step must read every weight once. Time per token is at least bytes/bandwidth; the flops are trivial in comparison. A 7B model at INT4 weighs 3.5 GB: on 1 TB/s of HBM that is 3.5 ms per token, a ceiling of about 285 tokens/s; at FP16, 14 GB gives about 71 tokens/s. Fewer bits therefore buy latency directly. GPTQ's kernel experiments measured exactly this (Section 10.5): batch-1 generation per-token latency fell 3.25x on A100 and 4.53x on A6000 when the OPT-175B weights were 3-bit instead of FP16.

<details markdown="1"><summary>Try it: the memory arithmetic with a KV cache</summary>

The guide's `mem-calc` widget computes weights, training state and KV cache for any parameter count and layout.

> *Interactive widget `mem-calc` is in the HTML version.*

Set weights to INT4 (0.5 B) and watch the total stay dominated by the KV cache at batch 8.
</details>

---

## 2. Floats: where the bits go (slides 3-10, 15)

### Q2.1 How is a floating-point number built?
A format with $e$ exponent bits and $m$ mantissa bits stores a sign bit $S$, an unsigned exponent field $E$ and mantissa bits $F_1\ldots F_m$ (IEEE-754; slide 3):

$$
\text{value} = (-1)^S \times 2^{E-\text{bias}} \times \Big(1+\sum_{k=1}^{m} F_k\,2^{-k}\Big),\qquad \text{bias} = 2^{e-1}-1 .
$$

The leading 1 is *implicit* - it is never stored, which buys one extra significant bit. The bias is a fixed offset that lets an unsigned field reach negative powers of two.

<svg viewBox="0 0 760 360" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="13">
<text x="12" y="24" font-size="15" font-weight="bold">Bit layouts (1 cell = 1 bit, 20 px per bit)</text>
<text x="12" y="66">FP32</text>
<rect x="70" y="46" width="20" height="26" fill="#ffd6d6" stroke="#444"/><rect x="90" y="46" width="160" height="26" fill="#cfe3ff" stroke="#444"/><rect x="250" y="46" width="460" height="26" fill="#d9f2d0" stroke="#444"/>
<text x="74" y="64">S</text><text x="130" y="64">exponent 8</text><text x="420" y="64">mantissa 23</text>
<text x="70" y="90" font-size="12">bias 127; max 3.40e38; min normal 1.18e-38; gap at 1 = 2^-23 (about 7 digits)</text>
<text x="12" y="130">FP16</text>
<rect x="70" y="110" width="20" height="26" fill="#ffd6d6" stroke="#444"/><rect x="90" y="110" width="100" height="26" fill="#cfe3ff" stroke="#444"/><rect x="190" y="110" width="200" height="26" fill="#d9f2d0" stroke="#444"/>
<text x="74" y="128">S</text><text x="105" y="128">exp 5</text><text x="240" y="128">mantissa 10</text>
<text x="70" y="154" font-size="12">bias 15; max 65504; min normal 6.10e-5; gap at 1 = 2^-10 (about 3 digits)</text>
<text x="12" y="194">BF16</text>
<rect x="70" y="174" width="20" height="26" fill="#ffd6d6" stroke="#444"/><rect x="90" y="174" width="160" height="26" fill="#cfe3ff" stroke="#444"/><rect x="250" y="174" width="140" height="26" fill="#d9f2d0" stroke="#444"/>
<text x="74" y="192">S</text><text x="128" y="192">exp 8</text><text x="285" y="192">mant 7</text>
<text x="70" y="218" font-size="12">bias 127; max 3.39e38 (FP32 range); gap at 1 = 2^-7 (about 2 digits); = the top 16 bits of an FP32</text>
<text x="12" y="258">INT8</text>
<rect x="70" y="238" width="160" height="26" fill="#fff0c2" stroke="#444"/>
<text x="90" y="256">8-bit two's complement</text>
<text x="70" y="282" font-size="12">256 codes, [-128, 127]; no exponent field; the scale s supplies the "decimal point"</text>
<text x="12" y="322" font-size="12">Exponent bits buy range; mantissa bits buy precision. INT4 (task context): 16 codes on [1+8+7]-style reasoning - actually just 16 integers on [-8, 7].</text>
</svg>

### Q2.2 What are the max and min of a format, exactly? (slides 5-6)
The all-ones exponent field is reserved for $\pm\infty$/NaN and all-zeros for zero/subnormals, so the largest usable exponent field is $2^e-2$ (stored value $2^e-2$, decoded exponent $2^{2^e-2-\text{bias}}$-scale) and the largest mantissa fraction is $1.11\ldots1_2 = 2-2^{-m}$:

$$
\max = (2-2^{-m})\,2^{(2^e-2)-\text{bias}},\qquad \min_{\text{normal}} = 2^{1-\text{bias}},\qquad \min_{\text{subnormal}} = 2^{1-\text{bias}-m}.
$$

Recomputed and matching the slide table:

| Format (S/E/M) | bias | max | min normal | min subnormal | gap at 1 |
|---|---|---|---|---|---|
| FP32 (1/8/23) | 127 | $3.4028\times10^{38}$ | $1.1755\times10^{-38}$ | $1.40\times10^{-45}$ | $1.19\times10^{-7}$ |
| FP16 (1/5/10) | 15 | $65504$ | $6.1035\times10^{-5}$ | $5.9605\times10^{-8}$ | $9.77\times10^{-4}$ |
| BF16 (1/8/7) | 127 | $3.3895\times10^{38}$ | $1.1755\times10^{-38}$ | $9.184\times10^{-41}$ | $7.81\times10^{-3}$ |

FP16's max is exactly the bit pattern `0 11110 1111111111` decoded: $2^{30-15}\times(1+1023/1024) = 65504$ (slide 6). One larger pattern is `0 11111 ...` = $\infty$, which is why 65504 is the ceiling.

### Q2.3 What are subnormals? (slide 7)
When the exponent field is all zeros the formula changes: the implicit 1 is dropped and the exponent freezes at its smallest normal value, $\text{value} = (-1)^S\,2^{1-\text{bias}}\,F$. This is **gradual underflow**: the last steps before zero shrink by mantissa steps instead of vanishing. For FP16 (recomputed): `0 00000 1000000000` is $2^{-14}\cdot 0.5 = 3.0518\times10^{-5}$, the last subnormal is $2^{-24} = 5.96\times10^{-8}$, and the smallest normal is $2^{-14} = 6.1035\times10^{-5}$. Subnormals are *not* "everything below 1": 0.5, 0.1 and 0.001 are all ordinary normals in FP16 (slide 7's corrective note).

### Q2.4 Why do BF16 and FP16 both have 16 bits but only BF16 is the default training dtype? (slide 15)
Because range failures are fatal and precision losses are not. BF16 keeps FP32's 8 exponent bits (range to $3.39\times10^{38}$) and cuts the mantissa to 7 (about 2-3 decimal digits). FP16 has 5 exponent bits, so its max is 65504 and its min normal is $6.1\times10^{-5}$. Training produces activations larger than 65504 (slide 9's 75505 casts to $+\infty$) and gradients smaller than $5.96\times10^{-8}$ (slide 9's $1.8\times10^{-42}$ underflows to exactly 0 in FP16 but survives in FP32 as a subnormal). A zero gradient stops learning; a roughly-rounded one does not. The blog states the same reason for BF16 as the deep-learning default.

### Q2.5 What does "dynamic range vs precision" mean? (slides 8, 10)
Two separable properties (slide 10): **dynamic range** is the interval of representable magnitudes, dominated by the exponent field; **precision** is the spacing of neighbours, set by the mantissa. The rounding of $\pi$ (slides 4, 8; recomputed): stored as `0 10000 1001001000`, FP16 gives $2^{1}\times(1+0.5703125) = 3.140625$, an error of $9.68\times10^{-4}$; FP32's 23 mantissa bits give $3.1415927410$, error $8.7\times10^{-8}$. BF16 happens to give the same $3.140625$ for $\pi$ (verified recomputation), but for 1/3 the two 16-bit formats differ: FP16 $0.333252$, BF16 $0.332031$ in nearest-rounding comparison (both computed).

**Gap behaviour.** Between $2^p$ and $2^{p+1}$ the gap is $2^{p-m}$: at 1000 it is 0.5 in FP16 (so 1000.3 rounds to 1000.5), at 2048 it is 2 (where 2049 ties between 2048 and 2050 and round-to-nearest-even keeps **2048**), and near 60000 it is 32 (all recomputed).

> *Interactive widget `q-float` is in the HTML version.*

**Try it (slides 4, 6, 9):** click the presets. $\pi$ shows the slide's field-by-field decode; 75505 overflows FP16 to $+\infty$ but fits FP32; $1.8\times10^{-42}$ underflows FP16 to zero and lands as an FP32 subnormal ($1.8007\times10^{-42}$).

---

## 3. What quantization is (slides 13-14, 16)

### Q3.1 What exactly does "quantize" do?
Slide 13: each original value is mapped onto the nearest point of a coarser grid, trading precision for a smaller representation. The gap between a value and its snap-point is the quantization error; in aggregate across billions of weights the model's behaviour barely moves. Slide 14's image analogy makes the same point: repainting a photo with 8 colours keeps the cookies cookies and loses fine gradation (an EXAMPLE, no numbers to verify).

### Q3.2 What grid does INT8 give us? (slide 16)
Exactly 256 evenly spaced two's-complement integers, $[-128, 127]$. There is no exponent and no mantissa - no built-in decimal point. The quantization *scheme* (the scale $s$, and optionally the zero-point $z$) decides where that decimal point sits. With $b = 8$ the largest useful magnitude code is $L = 2^{b-1}-1 = 127$.

### Q3.3 What is the error bound of one rounding step?
Rounding a value already scaled to codes loses at most half a code:

$$
|x-\hat x| \le \tfrac12\cdot\frac{1}{s} = \frac{\alpha}{2(2^{b-1}-1)} .
$$

So the worst error grows linearly with the data max $\alpha$ - the single line that explains the outlier problem of Part 3. (This bound is derived in the guide's Section 2; the slides show it only implicitly.)

---

## 4. Symmetric (absmax) quantization (slides 17-19)

### Q4.1 How do we derive the scale $s$?
We want a *linear* map with no offset so that 0 maps to 0, and we want the extreme value $\pm\alpha$ to land exactly on the extreme codes $\pm L$. With $s$ in codes per unit (slides 17; blog):

$$
s = \frac{2^{b-1}-1}{\alpha} = \frac{127}{\alpha},\qquad x_q = \text{round}(s\,x),\qquad \hat x = \frac{x_q}{s}.
$$

Symmetric uses the *restricted* range $[-127, 127]$, giving up code $-128$ so that $\pm\alpha$ land on equal-magnitude codes - slide 23 calls this out: two's-complement INT8 has 256 codes with no separate $+128$; symmetric trades that code for mirror symmetry ($-89$ is readable as "minus the magnitude of 89") and keeps 0 exactly at code 0.

### Q4.2 What does a full round trip look like? (slides 18-19)
The deck's toy vector $x = [5.47, 3.08, -7.59, 0, -1.95, -4.57, 10.8]$ with $\alpha = 10.8$, $s = 127/10.8 = 11.7593$ (each row recomputed; matches the slides):

| $x$ | $s\,x$ | code | dequant $\hat x$ | error |
|---|---|---|---|---|
| 5.47 | 64.32 | 64 | 5.4425 | 0.0275 |
| 3.08 | 36.22 | 36 | 3.0614 | 0.0186 |
| -7.59 | -89.25 | -89 | -7.5685 | 0.0215 |
| 0 | 0 | 0 | 0.0000 | 0.0000 |
| -1.95 | -22.93 | -23 | -1.9559 | 0.0059 |
| -4.57 | -53.74 | -54 | -4.5921 | 0.0221 |
| 10.8 | 127.00 | 127 | 10.8000 | 0.0000 |

Max error 0.0275 (the slide's "about 0.03"), below the bound $1/(2s) = 0.0425$; MSE $2.98\times10^{-4}$; step $1/s = 0.0850$. Two values that differed by less than a step, like the blog's 3.02 and 3.08, both round to 36 and become indistinguishable after dequantization - that is the loss. A value that happens to sit on the grid (10.8) comes back with zero error.

### Q4.3 When is symmetric the right choice?
When the data is roughly zero-centred and you will *compute* with the integers. In one integer dot product $s_xs_w y = \sum_k q^x_k q^w_k$ only if both zero-points are 0 - with offsets, three correction terms appear (Section 5). Weights are near symmetric, so weights are quantized symmetrically in practice; the blog and LLM.int8() both make this pairing explicit.

> *Interactive widget `quant` is in the HTML version.*

The guide's `quant` widget runs this same toy - switch scheme to zero-point and add an outlier to see both ideas of Sections 4-6 at once.

---

## 5. Asymmetric (zero-point) quantization (slides 20-23)

### Q5.1 Why does symmetric waste codes, and what fixes it?
Data that is not centred on zero (say activations in $[0, 3.1]$) never uses the codes below $-\alpha$-bound. Asymmetric quantization maps the *actual* range $[\beta, \alpha]$ onto the full integer range $[-2^{b-1}, 2^{b-1}-1]$ and slides the origin with an integer **zero-point** $z$ (slides 20-23; blog). Two steps (the slides call it "scale first, then slide"):

*Step 1, the width.* The interval has $\alpha-\beta$ of width and must fill $2^b-1$ gaps:

$$
s = \frac{2^b-1}{\alpha-\beta} = \frac{255}{\alpha-\beta}.
$$

*Step 2, the slide.* Demand $\beta\mapsto -2^{b-1}$ before rounding, so

$$
z = \text{round}(-s\beta) - 2^{b-1},\qquad x_q = \text{clamp}\big(\text{round}(sx+z),\,-2^{b-1},\,2^{b-1}-1\big),\qquad \hat x = \frac{x_q-z}{s}.
$$

Then $\alpha$ lands on the ceiling automatically (up to the rounding of $z$), and setting $x=0$ gives $x_q = z$: real zero is stored as the integer $z$ - hence the name zero-point.

### Q5.2 The deck's two $z$ derivations (slide 21), recomputed

| data | $s$ | $z$ | $\beta$ becomes | $\alpha$ becomes | note |
|---|---|---|---|---|---|
| $[-2, 6]$ (mixed) | $31.875$ | $-64$ | $-127.75\to$ code $-128$ | $127.25$ | $z$ is a valid code and is used (real 0 never occurs) |
| $[10, 20]$ (all positive) | $25.5$ | $-383$ | $-128.00\to$ code $-128$ | $127.00$ | $z = -383$ is far outside $[-128,127]$ and that is fine |

The slide's point stands: $z$ does **not** have to be a member of the grid. It only has to make the formula land right. (In practice $z$ is stored in a wider integer type.)

### Q5.3 The full asymmetric round trip on the toy (slide 22), recomputed
$\beta = -7.59$, $\alpha = 10.8$, $s = 255/18.39 = 13.8662$, $-s\beta = 105.245$, so $z = 105-128 = -23$:

| $x$ | $sx+z$ | code | dequant | error |
|---|---|---|---|---|
| 5.47 | 52.85 | 53 | 5.4809 | 0.0109 |
| 3.08 | 19.71 | 20 | 3.1011 | 0.0211 |
| -7.59 | -128.24 | -128 (clamped) | -7.5724 | 0.0176 |
| 0 | -23.00 | -23 (is $z$) | 0.0000 | 0.0000 |
| -1.95 | -50.04 | -50 | -1.9472 | 0.0028 |
| -4.57 | -86.37 | -86 | -4.5434 | 0.0266 |
| 10.8 | 126.76 | 127 | 10.8176 | 0.0176 |

Step $1/s = 0.0721$ against 0.0850 for symmetric (about 18% finer), no codes wasted; the max error here is 0.0266 (the slide's "0.027"). Rounding $z$ from $-23.245$ to $-23$ shifted the grid, so $-7.59$'s scaled value sits 0.245 codes past the last code and must be **clamped**: clamping is mandatory in real implementations, and it is the cost that appears at low bits (the guide's exercise M2 shows a case where rounding $z$ actually makes asymmetric worse than symmetric).

### Q5.4 What happens inside an integer matmul when zero-points are not 0?
Write $x_k = (q^x_k - z_x)/s_x$, $w_k = (q^w_k - z_w)/s_w$. Then

$$
s_x s_w\, y = \underbrace{\sum_k q^x_k q^w_k}_{\text{INT8}\times\text{INT8}\to\text{INT32}} \;-\; z_w\sum_k q^x_k \;-\; z_x\sum_k q^w_k \;+\; n\,z_x z_w .
$$

(The identity verified on fixed integer vectors: both sides $-43505$.) The $z_x\sum q^w$ term is input-dependent and costs work on every call, so weights keep $z_w = 0$ (symmetric) while activations may keep an offset. That is the real answer to slide 23's "why symmetric here and asymmetric there".

| | symmetric (absmax) | asymmetric (zero-point) |
|---|---|---|
| codes used | $[-127, 127]$, gives up $-128$ | all $256$ |
| real 0 stored as | code 0 exactly | code $z$ (any offset) |
| integer matmul | clean, no cross terms | 3 correction terms |
| best for | weights, centred data | skewed activations (e.g. post-ReLU $[0,3.1]$: step halves $0.0244\to0.0122$) |

---

## 6. The outlier problem (slides 24-25)

### Q6.1 How can one value destroy a whole tensor's precision?
The scale $s = L/\alpha$ is set by the single largest magnitude. The deck's example: one value of 256 among values under 1 (guide Section 4's $[0.42, -0.73, 0.15, 0.88, -0.31, 256]$, recomputed). Absmax gives $s = 127/256 = 0.496$, so every ordinary value has $|sx| \lt 0.5$ and rounds to code 0 - five of six values collapse to exactly 0, MSE on the normal values 0.3205. Nothing is "wrong" numerically: the grid simply chose a step of 2.02 because the outlier asked for it.

### Q6.2 What does clipping trade? (slide 25)
Clip the range to $[-5, 5]$ before computing $\alpha$: $s = 127/5 = 25.4$, and the same vector quantizes to codes $[11, -19, 4, 22, -8, 127]$ - the ordinary values get distinct codes (their MSE drops from 0.3205 to $1.54\times10^{-4}$, a $2000\times$ improvement) while the outlier saturates at 5 with error 251. Whether that trade is worth it depends on whether the outlier carries signal - which is the whole subject of LLM.int8() (Section 8) and calibration (Section 7).

---

## 7. Calibration: choosing the clip (slides 26-28)

### Q7.1 Where does the range come from, for weights and for activations?
Slide 26: weights are fixed after training, so one offline measurement suffices. Activations change per input, so you must either measure live (dynamic, Section 9) or fix a range offline from a calibration set (static). For choosing the clip the blog lists three options: a percentile, an MSE search, and a KL-divergence search - slide 27/28 cover the first two.

### Q7.2 Why search for the clip instead of taking the min/max? (slide 27)
A single outlier forces a huge $\alpha$ and wastes resolution on the bulk (Section 6). A percentile clip accepts a bounded error on rare extremes in exchange for a much finer grid on everything else. A simple model shows why the right clip exists at all (guide P-series; the $\Delta^2/12$ term is proved in Section 16 of the guide):

$$
\text{MSE}(c) \approx \underbrace{\mathbb E\big[(|x|-c)^2\,\mathbb 1 [|x| \gt c]\big]}_{\text{tail: falls in }c} \;+\; \underbrace{\frac{c^2}{12L^2}}_{\text{rounding: rises in }c}.
$$

For Laplace(0,1) data the stationarity condition $2e^{-c} = c/(6L^2)$ gives (computed) $c^\star = 4.81$ at INT4 - the 99.2th percentile of $|x|$ - and $c^\star = 9.88$ at INT8, beyond the sample max, so at 8 bits you would not clip: the search "barely helps" (slide 28's phrasing).

### Q7.3 What does an actual MSE search look like? (slide 28)
Try candidate clips $c$, quantize-dequantize the calibration data under each, keep the best MSE. Slide 28's class experiment (INT4 on "5,000 heavier-tailed values": best clip 50% of max, MSE 0.055 vs 0.156 full range, a 65% cut) has no published source - *slide-only (unverified)*. Our own deterministic run of the same shape (Laplace sample, $n=1500$, seed-fixed; the widget below reproduces it): best clip at 70% of the sample max (which sits near the same absolute value, since the max itself shrinks with $n$), MSE cut 33%; across four sample seeds the cut is always above 30%; at INT8 the best candidate is the full range (cut $\approx$ 0%). The qualitative conclusion - the fewer bits, the more calibration matters - agrees between the slide and the model-based derivation.

### Q7.4 What is KL calibration? (slide 28)
The same search with a different loss, used by TensorRT-style pipelines: histogram the original values as a reference distribution $P$, simulate quantizing under each candidate clip to get $Q_c$, and keep the $c$ minimising $D_{KL}(P\,\|\,Q_c)$. The blog names it; the slides' formula matches; no numbers are claimed on the slide.

> *Interactive widget `q-clip` is in the HTML version.*

---

## 8. Finer granularity, and what LLM.int8() does about outliers

The deck's GGUF slides (41-42) assume "one scale per block" from Part 2 - the deck never names the granularity ladder explicitly (it is our gap to fill; the blog's Parts 2-3 do):

- **Per-tensor**: one $(s, z)$ for everything. Cheapest; one outlier rules all.
- **Per-channel** (per output row of $W$): a scale per row - and this is *free* in a matmul, because with $W\in\mathbb R^{d_\text{out}\times d_\text{in}}$ quantized row-wise and $X$ row-wise (per token), the scale factors out of the integer sum: $Y_{ij} = \frac{1}{s_x s_j}\sum_k q^x_{ik}q^w_{jk}$. A scale per *input* channel $k$ would sit inside the sum and break pure-integer accumulation (guide Section 5; LLM.int8() Section 3.1 calls the row-for-$X$/column-for-$W$ pair **vector-wise** quantization).
- **Per-block / group**: one scale per contiguous group of $B$ weights (64 or 256). This is what GPTQ groupings, GGUF and NF4 all use, including QLoRA's g128/g256 group runs.

Why not always use $B = 1$? Each scale costs bits: $16/B$ or $32/B$ extra bits per weight (recomputed: block 64 with FP32 scales costs $+0.5$ bits/weight). Block size is the knob between outlier confinement and scale overhead - and "quantize the scales themselves" (GGUF, Section 11; QLoRA double quantization, Section 12) attacks exactly that overhead.

### Q8.1 Why do activations need their own treatment at scale?
LLM.int8() (arXiv:2208.07339) measured it (Section 2 / Figure 3-4): large features with "magnitudes up to 20x larger than in other dimensions" appear from small scales and spread; "At around 6.7B parameters, a phase shift occurs, and all transformer layers and 75% of all sequence dimensions are affected". These outliers are concentrated: "150,000 outliers occur per sequence, but they are concentrated in only 6 feature dimensions". Zeroing them is catastrophic: "decreases top-1 attention softmax probability mass by more than 20% and degrades validation perplexity by 600-1000%" despite being "about 0.1% of all input features". This is the same story as Section 6, but the outlier is the *signal* - clipping it is wrong.

### Q8.2 What is mixed-precision decomposition?
Keep the few outlier feature dimensions $O$ in 16-bit and everything else in 8-bit (paper Section 3.2, Eq. 8):

$$
C^{f16} \approx \sum_{h\in O} X_h^{\,f16} W_h^{\,f16} \;+\; S^{f16}\cdot\!\!\!\sum_{h\notin O} X_h^{\,i8} W_h^{\,i8},
$$

combined with Eq. (7)'s vector-wise quantization $C^{f16} \approx \frac{1}{c_x\otimes c_w}\,C^{i32}$. The threshold: "we find that $\alpha = 6.0$ is sufficient to reduce transformer performance degradation close to zero" (Section 3.2), and $|O| \le 7$ up to 13B, so the decomposition costs about 0.1% extra memory. Result (paper abstract): inference of OPT-175B/BLOOM-176B "without any performance degradation"; for BLOOM-176B a 1.96x memory reduction.

### Q8.3 Is INT8 then simply faster?
No - and the paper says so carefully. Table 5 (raw matmul, FP16 baseline $=$ 1.0x): Int8 without quantization overhead reaches 2.13x at 13B and 2.29x at 175B, but *with* quantization/dequantization and decomposition the end-to-end layer speed is 1.22x at 13B, 1.81x at 175B - and *slower* below 6.7B (0.86x at 6.7B, 0.14x at the small sizes). End-to-end BLOOM-176B runs "slightly slower but close to the millisecond latency per token" (Appendix D). Integer kernels pay off only when the matmul is big enough to saturate the GPU; memory savings are the robust win. This directly answers the quality/speed question the deck leaves open.

---

## 9. Activations: dynamic vs static, and why dequantizing is mandatory (slides 29-33)

### Q9.1 What exactly does dynamic quantization do? (slides 29-30)
Compute $\alpha, \beta \Rightarrow s, z$ freshly from each layer's activations, on every forward pass, and discard the measurement (slide 29's corrective note). No calibration data, and the range always matches the real input - at the cost of computing $s, z$ live for every layer, every call. The blog: dynamic "tends to be a bit more accurate... however, it might increase compute time".

### Q9.2 What does static quantization trade? (slide 33)
Run a small calibration set offline, record activation ranges, freeze $s, z$: then inference is as cheap as weight quantization, no per-layer statistics. The catch is representativeness - activations outside the frozen range are clipped every time. (The blog: static "is less accurate but is faster".)

| | dynamic | static |
|---|---|---|
| $s,z$ computed | per layer, per call | once, offline |
| calibration data | none | a representative set |
| runtime cost | a reduction + scale per layer | none; scales fold into kernels |
| robustness | always fits the input | only as good as the calibration set |

### Q9.3 What is actually saved in one matmul? (slide 31)
The slide's trace, recomputed: $X\in\mathbb R^{128\times 4096}$ is 2.10 MB in FP32 and 0.52 MB in INT8; $W\in\mathbb R^{4096\times 4096}$ is 67.11 MB in FP32 and stored 16.78 MB permanently. The bytes read into the matmul are $0.52+16.78 = 17.30$ MB instead of $69.21$ MB - a **75% cut** for this one layer. $X^\text{FP32}$ is gone before the matmul starts; $Y^\text{FP32}$ is born dequantized after it.

### Q9.4 Why can't we skip dequantizing and just requantize? (slide 32)
Two reasons, both on the slide:
1. The raw accumulator $Y^\text{int32}$ carries this layer's joint scale $s_xs_w$, so it is not in a comparable unit. Anything between two matmuls - GELU, softmax, LayerNorm, a residual add - needs real values; nonlinearities are why the scale must be undone. The slide's example: $Y = 12614/4032.25 = 3.128$ (verified).
2. The next layer's *dynamic* quantization must measure $\alpha = \max|Y|$ in real units; $\max|Y^\text{int32}| = 12614$ is useless for that without the division.

So the quantize-dequantize-requantize loop is the honest cost of composing quantized matmuls - and it is the 1.22x-vs-2.29x gap in LLM.int8()'s Table 5.

---

## 10. GPTQ: round better, not harder (slides 34-40)

### Q10.1 What problem does GPTQ solve that rounding alone cannot?
Round-to-nearest optimises each weight in isolation: it implicitly assumes the Hessian is the identity. GPTQ optimises what the layer *computes* (slide 35; paper Eq. 1):

$$
\operatorname{argmin}_{\hat W}\ \|WX - \hat W X\|_2^2 = \sum_{\text{rows }r}\ (w_r-\hat w_r)^\top \underbrace{(XX^\top)}_{H}\,(w_r-\hat w_r),
$$

with $X \in \mathbb R^{d_\text{in}\times n}$ the calibration inputs ($d_\text{in}$ features, $n$ samples). $H$ "comes entirely from calibration activations, never from the weight values themselves" and is identical for every output row, so $H^{-1}$ is computed once per layer (slide 35 makes exactly this point). In practice $H+\lambda I$ is damped for numerical stability.

### Q10.2 Where does the compensation formula come from? (slide 37)
This is the Optimal Brain Quantization/OBS argument (paper Section 3, Eq. 2-3). Quantize weight $q$; its error is $e = w_q - \hat w_q$. Now update the row by $\delta$ with $\delta_q = e$ (weight $q$ must land exactly on $\hat w_q$), minimising the loss increase. Minimise $\tfrac12\delta^\top H\delta$ subject to $\mathbf e_q^\top\delta = e$; the Lagrange solution is

$$
\delta = \frac{e}{[H^{-1}]_{qq}}\,H^{-1}_{:,q},\qquad
\Delta\text{loss} = \frac{e^2}{2\,[H^{-1}]_{qq}} .
$$

Checks: $\delta_q = e$ by construction; a *small* $[H^{-1}]_{qq}$ means a *large* loss increase - this is the sense in which inverse-Hessian diagonals measure weight importance; other weights move by $e\,[H^{-1}]_{jq}/[H^{-1}]_{qq}$, in proportion to how correlated input $j$ is with input $q$. After fixing a column, $H^{-1}$ is updated in place by the rank-1 rule (paper Eq. 3): $H^{-1}\!\to\!(H^{-1} - H^{-1}_{:,q}H^{-1}_{q,:}/[H^{-1}]_{qq})^{-q}$.

### Q10.3 The slide's 3-weight toy: what to trust? (slides 36-38)
Row $w = [0.42, 0.30, 0.50]$ on the grid $\text{round}(14w)/14$; quantize $w_1$: $0.42\to0.4286$, $e = -0.0086$. With the slide's $[H^{-1}]_{11} = 0.1268$ and $[H^{-1}]_{21} = -0.0504$, the update gives (recomputed) $w_2 \leftarrow 0.30 - (-0.00857)(-0.0504/0.1268) = 0.2966$ - matching slide 37 to 4 decimals. The slides do not give the full $3\times3$ inverse, so the rest of the trace (rows-after-steps, the final $[0.4286, 0.2857, 0.5000]$) is *slide-only detail*; we can confirm the *conclusion* with a reconstruction: an equal-correlation calibration set (ratio $[H^{-1}]_{21}/[H^{-1}]_{11} = -0.3974$, i.e. correlation 0.66, 17 samples, rescaled to the slide's diagonal) reproduces a final row equal to naive rounding - in a 3-weight row the compensations are smaller than half a step, as the slide says ("too small to push a neighbor across a rounding boundary").

### Q10.4 Where the point actually shows: a worked 2-weight example
(Our construction, computed; the guide's Section 7 uses the same numbers.) Inputs $X$ with two strongly correlated features give $H = \begin{bmatrix}3.66&3.62\\3.62&3.62\end{bmatrix}$, $H^{-1} = \begin{bmatrix}25&-25\\-25&25.28\end{bmatrix}$; grid step 0.25; $w = [0.37, 0.10]$.

- Naive: $\hat w = [0.25, 0]$, $e = [0.12, 0.10]$, output error $e^\top He = 0.1758$.
- GPTQ: $\hat w_1 = 0.25$, $e_1 = 0.12$; $w_2 \leftarrow 0.10 - 0.12\cdot(-25/25) = 0.22$, which rounds to $\hat w_2 = 0.25$; total error $e = [0.12, -0.15]$ and $e^\top He = 0.00383$ - **46x lower**, while the squared weight error *rose* from 0.0244 to 0.0369.

The compensation pushed $w_2$ across a rounding boundary on purpose: $0.22$ is far from $0.10$ but its *rounding* helps. In the 2x2 case $[H^{-1}]_{21}/[H^{-1}]_{11} = -H_{12}/H_{22}$, exactly the least-squares best move of $w_2$.

> *Interactive widget `q-gptq` is in the HTML version.*

### Q10.5 Does this help at scale, and what does GPTQ cost? (slides 39-40)
The speed trick (slide 39; paper Section 4, "Arbitrary Order Insight"): since every row shares $H$ and $H^{-1}$ and the elimination order, GPTQ fixes one column order for the whole layer and processes columns with one precomputed (Cholesky-factorised) inverse, instead of OBQ's per-row $O(d_\text{col}^3)$ elimination - the paper credits this with "more than three orders of magnitude computational speedup" and quantizes OPT-175B "in approximately four GPU hours" (Section 1: contribution). Arbitrary fixed order loses almost nothing: OBQ's greedy order has "improvement over quantizing the weights in arbitrary order ... generally small" (Section 4).

Results (paper Table 3, WikiText2 perplexity, recomputed copy):

| OPT | 125M | 1.3B | 13B | 66B | 175B |
|---|---|---|---|---|---|
| FP16 | 27.65 | 14.63 | 10.13 | 9.34 | 8.34 |
| RTN 4-bit | 37.28 | 48.17 | 11.32 | 110 | 10.54 |
| GPTQ 4-bit | 31.12 | 15.47 | 10.31 | 9.55 | **8.37** |
| RTN 3-bit | 1300 | 13000 | 3400 | 6100 | 7300 |
| GPTQ 3-bit | 53.85 | 20.97 | 11.61 | 14.16 | **8.68** |

"GPTQ loses only 0.03 perplexity at 4-bit on the 175B model, while RTN drops 2.2 points" (Section 5). Slide 40's class experiment (151.4 vs 71.8 output error at 64 weights, a "52.6%" cut, with weight MSE 0.00067 vs 0.00137) is again a random class run - *slide-only (unverified)*; our independent 64-weight simulation (correlation 0.8, INT4 grid) reproduces the *pattern* more strongly: output error 134 $\to$ 5.5 (96% cut) while weight MSE rose $7.8\times10^{-4}\to9.3\times10^{-4}$; the widget above shows the monotone dependence on input correlation.

Practical payoff: batch-1 generation is bandwidth-bound, so 3-bit OPT-175B runs at 71 ms/token on one A100 vs 230 ms FP16-on-5-GPUs (3.24x), and 130 vs 589 ms on two A6000s (4.53x) with special dequantizing matvec kernels (Table 6); the 3-bit model + 9 GB of KV cache fits in 80 GB. GPTQ needs calibration data; it is the only 4-bit method here that uses activation statistics.

<svg viewBox="0 0 760 250" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="12.5">
<defs><marker id="ag10" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#3b5bdb"/></marker><marker id="ar10b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#c2255c"/></marker></defs>
<rect x="10" y="30" width="150" height="60" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="22" y="55">calibration inputs X</text><text x="22" y="72" font-size="11">n samples per layer</text>
<rect x="10" y="140" width="150" height="60" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/><text x="18" y="165">weights W (one row</text><text x="18" y="182" font-size="11">at a time later: columns)</text>
<rect x="220" y="85" width="180" height="60" rx="8" fill="#eef2ff" stroke="#3b5bdb"/><text x="235" y="110">H = XX' + lambda I</text><text x="235" y="127" font-size="11">H^-1 once per layer (Cholesky)</text>
<rect x="470" y="20" width="270" height="95" rx="8" fill="#fff" stroke="#888"/><text x="482" y="42" font-weight="bold">per column q (all rows at once)</text><text x="482" y="62">1. quantize column: what = round(s*w_q)/s</text><text x="482" y="79">2. e = w_q - what; delta = (e/[H^-1]_qq) H^-1_(:,q)</text><text x="482" y="96" font-size="11">3. update the not-yet-quantized weights; drop q</text>
<rect x="470" y="140" width="270" height="80" rx="8" fill="#fff" stroke="#888"/><text x="482" y="162" font-weight="bold">why it wins</text><text x="482" y="180">error is spent where H is small:</text><text x="482" y="197">directions the real activations see</text><text x="482" y="214">barely (weight error may grow)</text>
<g stroke="#3b5bdb" marker-end="url(#ag10)"><path d="M160,60 L218,90"/><path d="M160,170 L218,130"/><path d="M400,110 L468,70"/></g>
<g stroke="#c2255c" marker-end="url(#ar10b)"><path d="M400,110 C460,150 440,175 468,180"/></g>
<text x="200" y="215" font-size="12" fill="#666">same H^-1, same column order for every row: O(max{d_row d_col^2, d_col^3}) instead of d_row*d_col^3 (paper Sec. 4)</text>
</svg>

---

## 11. GGUF k-quants: scales inside scales (slides 41-43)

### Q11.1 What is a k-quant block layout?
Weights are grouped into **super-blocks** (say 256 weights), each split into **sub-blocks** (say 8 x 32): every sub-block gets its own absmax-style scale (stored in few bits, e.g. 6), and the super-block carries one or two FP16 constants (slides 41-42). Slide 42's extra step - "each sub-block's scale is itself quantized, using the super-block's own scale" - is the same double-level idea QLoRA would later use for its block constants (Section 12.2).

### Q11.2 What does one level really cost in bits? (slide 43)
The headline "4-bit" hides the scale overhead. Layouts from llama.cpp's `ggml-common.h` (guide errata E2), recomputed:

| type | layout | bits/weight |
|---|---|---|
| Q4_K | $256\times4$ + 8 sub-blocks x (6-bit scale + 6-bit min) + two FP16 | $(1024+96+32)/256 = \mathbf{4.5}$ |
| Q6_K | $256\times6$ + 16 x 8-bit scales + one FP16 | $1680/256 = \mathbf{6.5625}$ |
| Q2_K | $256\times2$ + 16 x (4-bit scale + 4-bit min) + two FP16 | $672/256 = \mathbf{2.625}$ |
| Q4_0 (legacy) | $32\times4$ + one FP16 | $144/32 = \mathbf{4.5}$ |

So slide 43's "Q4_K's 4-bit weights end up costing 4.5 bits/weight" is exactly right. The blog's framing completes it: GPTQ targets full-GPU inference, while GGUF's reason to exist is offloading layers to CPU when VRAM is short; the layouts change frequently.

---

## 12. NF4 and QLoRA: a grid that matches the weights (QLoRA paper, arXiv:2305.14314)

The deck only gestures at this (slide 42's "the same double-quantization idea QLoRA uses"), but QLoRA is the practical payoff of this whole deck, so it gets a full section.

### Q12.1 What is NF4 and why normal quantiles?
Pretrained weights are roughly normal and zero-centred (the paper checks this with Shapiro-Wilk tests, Appendix F). Divide each *block of 64* by its absmax: values land in $[-1, 1]$. A uniform 16-level grid spends 2 of its 16 levels on the near-empty tails. NF4 instead places its levels at **quantiles of the standard normal**, so each level carries roughly equal probability mass; the paper calls this "information-theoretically optimal for zero-centered normally distributed data" (Section 4). For an exact zero, it uses an asymmetric construction: 8 positive quantiles, 7 negative, and a padded 0 (the bitsandbytes generator, verified):

$$
v_i = \Phi^{-1}(p_i),\quad p_i \text{ on } \text{linspace}(0.9677083,\ 0.5,\ 9)[:-1] \text{ for the positive side},
$$

then everything is normalised by the max level. The paper's Appendix E constant list is reproduced by that generator to $10^{-7}$ (recomputed):

$$
\text{NF4} = \{-1, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0, 0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1\}.
$$

> *Interactive widget `q-nfq` is in the HTML version.*

On pooled Gaussian blocks of 64 (absmax-normalised; recomputed, 12,800 weights): mean squared error NF4 0.0084 vs uniform-16-level 0.0100 in the weights' own units - about 16% lower (the guide's own computed comparison reports 0.0084 vs 0.0115; same direction). A block round trip: $[0.12, -0.40, 0.05, 0.80, -0.21, 0.33, -0.02, 0.60]$ divided by 0.8 maps to indices $[9, 2, 8, 15, 4, 12, 7, 14]$ and back to $[0.1287, -0.4201, 0.0637, 0.8, -0.2276, 0.3526, 0, 0.5784]$, max error 0.0226 (recomputed; matches the guide).

### Q12.2 What is double quantization?
Storing one FP32 absmax per 64 weights costs $32/64 = 0.5$ bits/weight. QLoRA quantizes those constants: 8-bit Float constants with one FP32 second-level constant per 256 blocks:

$$
\frac{32}{64} = 0.5 \quad\to\quad \frac{8}{64} + \frac{32}{64\cdot256} = 0.127 \ \text{bits/weight},
$$

"a reduction of 0.373 bits per parameter" - "approximately 3 GB for a 65B model" (paper Section 4 "Double Quantization" and abstract; recomputed $0.373\times65\,\text{B}/8 = 3.03$ GB, and the 65B NF4+DQ base weighs $65\times(4.127)/8 = 33.5$ GB).

### Q12.3 What does QLoRA training actually look like?
One linear layer (paper Eq. 5):

$$
Y^{BF16} = X^{BF16}\,\text{doubleDequant}(c_1^{FP32}, c_2^{k\text{-bit}}, W^{NF4}) + X^{BF16} L_1 L_2 .
$$

- The frozen base is stored NF4 and dequantized to BF16 on the fly; gradients flow through it to the adapters only ($\partial E/\partial L_i$; no gradient for $W$ is stored).
- $L_1, L_2$ are ordinary BF16 LoRA adapters.
- **Paged optimizers** evict optimizer states to CPU RAM when the GPU runs out (NVIDIA unified memory), for "error-free GPU processing" (Section 4).

The headline: fine-tuning a 65B model drops "from $\gt$780GB of GPU memory to $\lt$48GB" (abstract), and the trained Guanaco-65B uses 41 GB at inference. Quality: "QLORA with NF4 replicates both 16-bit full finetuning and 16-bit LoRA finetuning performance" and "NF4 is superior to FP4" (Section 4 summary; Table 3).

Limitation: QLoRA is a *fine-tuning* trick - it saves training memory, not inference latency; the NF4 base is dequantized per matmul in BF16. (Our reading; the paper does not claim faster inference, and GPTQ's integer kernels are the tool for that.)

---

## 13. QAT: let training see the rounding (slides 44-47)

### Q13.1 What is fake quantization? (slide 45)
Every layer does quantize-then-dequantize: $\tilde w = \text{dequant}(\text{quant}(w))$. The forward pass sees exactly the rounding it would see at low-bit inference; the backward pass flows in FP32. Slide 44 adds that the quantization parameters $(s, \alpha, \beta, z)$ can be *learned* during training - standard QAT practice (learnable quantization parameters), though not verified against a primary source in this pass - *unverified*.

### Q13.2 Why does the gradient survive round()? (our gap: the slides never say)
The true derivative of $\text{round}$ is 0 almost everywhere, which would freeze training. The standard fix is the **straight-through estimator** (guide P3): copy the gradient through as if the quantizer were the identity inside the clip range,

$$
\frac{\partial L}{\partial w} := \frac{\partial L}{\partial \tilde w}\cdot \mathbb 1 [|w| \le \alpha].
$$

It is not merely a hack: under stochastic rounding $\mathbb E[Q(w)] = w$ exactly, so the STE gradient differs from the gradient of the expected quantized loss by only $O(\Delta)$; outside the clip range the derivative correctly becomes 0 (guide P3, with the proof).

### Q13.3 Why "wide minima"? (slides 46-47)
At a minimum the loss under rounding is $L(w+\delta) \approx L(w) + \tfrac12\delta^\top \nabla^2 L\,\delta$: a curvature penalty. A narrow minimum (large Hessian eigenvalues) pays heavily; a wide one barely. PTQ has no control over which minimum it meets, so it can land in a narrow one; QAT trains the expected quantized loss and therefore *prefers* wide basins (blog; guide P4). Slide 47's framing - "steered away from narrow minima... and into wide ones" - is this argument. Note the same quadratic form, with $H = XX^\top$, is what GPTQ minimises: GPTQ is the post-hoc single-layer version of the same idea.

---

## 14. BitNet: 1-bit and 1.58-bit weights, trained from scratch (slides 48-55)

### Q14.1 What replaces a Linear layer? (slides 48-50)
The **BitLinear** layer (paper arXiv:2310.11453, Section 2.1, Eq. 1-12). Weights are binarised around their mean, activations absmax-quantized to 8-bit, and the product is rescaled back:

$$
\tilde W = \text{Sign}(W-\alpha),\quad \alpha = \frac{1}{nm}\sum_{ij} W_{ij};\qquad
\tilde x = \text{Quant}(x) \text{ with absmax } \gamma = \|x\|_\infty, \ Q_b = 2^{b-1};
$$

$$
y = \tilde W\,\tilde x \times \frac{\beta\gamma}{Q_b},\qquad \beta = \frac{1}{nm}\|W\|_1 .
$$

(The slides reuse the letters: their $\alpha$ in slide 51 is exactly the paper's mean $\alpha$, while in slides 52-53 their $\alpha$/$\beta$ carry the activation scale, which the paper calls $\gamma$; the paper's weight scale is $\beta$ = mean $|W|$. The formulas themselves match Eq. 11.) Two details the slides include and the paper owns: a LayerNorm ("SubLN") runs *before* activation quantization, which keeps the output variance $\approx 1$ after binarisation (paper Eq. 10's variance argument; slide 50's pipeline); and quantization is per-tensor during training, **per token at inference** (Section 2.1, "for both stability and efficiency"). Activations are 8-bit on purpose: "activations vary per input and carry more information" (slide 49's claim is the paper's design choice, not a theorem).

### Q14.2 Why is the mean-centring needed before Sign? (slide 51)
Sign collapses everything to $\pm1$; if the weights have a non-zero mean $\alpha$, centring first ensures "roughly half the weights land on each side of 0" (slide 51's rationale; the paper cites [LOP+22] for it) so the $\pm1$ grid is actually used and $\beta = \text{mean}|W|$ rescales.

### Q14.3 What does BitNet b1.58 add? (slides 54-55)
Three levels, $\{-1, 0, 1\}$, i.e. $\log_2 3 \approx 1.58$ bits - slide 54's "+0.58 bit buys 0" is arithmetic, and the payoff is structural: with $w_k \in \{-1, 0, 1\}$ every term $w_k x_k$ is $+x_k$, $-x_k$, or skipped, so the matmul needs **no multiply** - only an INT8 add/subtract/skip tree. Weights quantize by **absmean** (paper Eq. 1-3):

$$
\tilde W = \text{RoundClip}\Big(\frac{W}{\gamma+\epsilon},\ -1,\ 1\Big),\qquad \gamma = \frac{1}{nm}\sum_{ij}|W_{ij}|.
$$

Dividing by the *mean* (not the max) pushes most weights toward 0, so "most values round to 0 and only the largest round to $\pm1$" (slide 55) - the quantizer also sparsifies. Slide 52's activation formula (with the min-subtraction for pre-ReLU tensors, $\text{Clip}((x-\eta)Q_b/\gamma, \epsilon, Q_b-\epsilon)$) matches the paper's Eq. 6.

### Q14.4 What did BitNet b1.58 actually achieve?
All numbers from arXiv:2402.17764, trained from scratch on RedPajama (100B tokens), measured with FasterTransformer and a 2-bit Ladder kernel:

| claim | number | where |
|---|---|---|
| matches FP16 LLaMA from 3B size | perplexity + zero-shot (ARC, HellaSwag, ...) | Table 1-2: "starts to match full precision LLaMA LLM at 3B model size" |
| 3B latency | 2.71x faster | Section "Memory and Latency" |
| 3B memory | 3.55x less GPU memory | same |
| 70B latency | 4.10x faster, 7.16x less memory | Figure 2 |
| 70B throughput | 333 $\to$ 2977 tokens/s (8.9x); batch 16 $\to$ 176 (11x) | Table 3 |
| matmul energy | 71.4x less, 7nm; INT8 adds instead of FP16 mul-add | Figure 3 energy model |

BitNet 1.0's own paper shows a FP16-like power-loss scaling curve (its Figure 3) - but the blog's honest caveat stands: the crossover with FP16 baselines happens only for large models (the blog says "$\gt$30B parameters" for 1-bit; b1.58 moved it down to 3B). Both BitNets are QAT: they must be *trained* quantized from scratch; you cannot post-train into them.

---

## 15. Quality, speed and limits: which method for which job

All methods in one frame (paper-sourced numbers; our runs marked):

| method | type | needs calibration? | what it optimises | quality evidence | speed evidence | hard limit |
|---|---|---|---|---|---|---|
| Naive RTN | PTQ | no | nothing (nearest code) | OPT-175B 4-bit: 10.54 vs 8.34 FP16 (GPTQ Table 3) | free | collapses at 3-4 bits |
| GPTQ | PTQ | yes ($H = XX^\top$) | layer output error $e^\top He$ | OPT-175B 4-bit 8.37 (-0.03 vs FP16); 3-bit 8.68 | 3.24x/4.53x matvec latency at 3-bit | needs calibration data; no training |
| LLM.int8() | PTQ | per-row/col stats | outlier preservation | "without any performance degradation" (abstract) | 1.22x @ 13B, 1.81x @ 175B; *slower* below ~6.7B | 16-bit fraction kept; INT8 kernel saturation |
| GGUF k-quant | PTQ | optional | memory footprint w/ block scales | community-standard (llama.cpp) | CPU offload possible | layouts shift; 4.5 bpw not 4.0 |
| NF4 + DQ (QLoRA) | PTQ (storage) | no (data type only) | weight distribution match | 65B fine-tune quality = 16-bit LoRA (Table 3) | dequant per matmul (no inference speedup - our reading) | a fine-tuning tool, not a serving kernel |
| QAT (fake quant) | training | data in training | wide minima; learns $s,z$ | lower loss at same bits (blog) | same as PTQ output | needs a training run |
| BitNet / b1.58 | training | no (weights trained in) | 1-bit/1.58-bit weights | matches FP16 from 3B (b1.58 Table 1) | 70B: 4.1x faster, 7.16x less memory, 8.9x throughput | cannot post-train into it |

Cross-cutting limits, each tied to a source:
- **Below 4 bits, plain PTQ degrades** - RTN at 3-bit collapses ($7.3\times10^3$ on OPT-175B); only error-compensating methods survive (GPTQ Table 3). The blog explicitly advises against going below 4 bits with its PTQ methods.
- **Static calibration is only as good as its data** (Section 9): unrepresentative data clips real activations.
- **INT8 is not automatically faster** - LLM.int8() Table 5 shows 0.14x-0.86x slowdowns at small model sizes; the integer win needs large, saturated matmuls.
- **The KV cache is a separate battle**: it grows with sequence length and batch (0.5 MiB/token here), so post-quantizing weights alone does not bound serving costs (our reading; `mem-calc` widget).
- **Round-off noise is physics**: $\Delta^2/12$ per value (uniform error, guide P1); +1 bit = 6.02 dB; 8 $\to$ 4 bits is about 256x more noise power - which is why smart rounding (GPTQ), fitted grids (NF4) and QAT exist at all.
- **"VERIFIED" labels on slide class runs are not verification**: the 65% clip-search cut (slide 28), the 52.6% GPTQ output cut at 64 weights (slide 40), and the Q4_K 4.5 accounting are treated as: 4.5 confirmed (llama.cpp source); 0.055/151.4/71.8 *slide-only (unverified)*, with our own runs agreeing in direction.

---

## Revision bullets

- Memory $=\frac{\text{bits}}{8}\times$ params: 70B = 280/140/70/35 GB (FP32/FP16/INT8/INT4); KV cache $\approx$ 0.5 MiB/token for a 7B-shaped model; decode per-token time $\ge$ bytes/bandwidth.
- Float: $(-1)^S 2^{E-\text{bias}}(1+F/2^m)$, bias $= 2^{e-1}-1$; max $=(2-2^{-m})2^{2^e-2-\text{bias}}$; FP16 max 65504; subnormals under $E=0$; BF16 = FP32 range, 7 mantissa bits - the training default.
- Range is exponent-dominated; precision is mantissa-dominated. FP16's gap at 1 is $2^{-10}$, at 2048 it is 2 (2049 rounds to 2048, ties-to-even).
- Symmetric: $s = 127/\alpha$, $q = \text{round}(sx)$, error $\le 1/(2s)$; toy: max error 0.0275, MSE $2.98\times10^{-4}$.
- Asymmetric: $s = 255/(\alpha-\beta)$, $z = \text{round}(-s\beta)-128$; toy: step 0.0721 (18% finer), MSE $2.72\times10^{-4}$; $z = -383$ is legal; integer matmul gains 3 cross terms, so weights stay symmetric.
- Outlier of 256 collapses the bulk to code 0 (MSE 0.32); clipping to 5 fixes the bulk ($1.5\times10^{-4}$) and pays error 251 on the outlier - wrong trade when the outlier is signal (LLM.int8()).
- Calibration: clip search trades tail error against $c^2/12L^2$; Laplace INT4 optimum $c^\star = 4.81$ (99.2th pct); at INT8 no clip wins; KL is the same search, different loss.
- LLM.int8(): outliers are 0.1% of features, $\ge$ 6 in magnitude, systematic past 6.7B; keep $|O| \le 7$ columns FP16; vector-wise scaling; no degradation at up to 175B; 1.22x-1.81x layer speed only at large sizes.
- GPTQ: minimise $\|WX-\hat WX\|^2$ with $H = XX^\top+\lambda I$; $\delta = \frac{e}{[H^{-1}]_{qq}}H^{-1}_{:,q}$; shared inverse, one fixed column order, Cholesky; 175B in ~4 GPU hours; 4-bit OPT-175B 8.37 vs 8.34; 3.24x token latency at 3-bit.
- GGUF: Q4_K = 4.5 bpw, Q6_K = 6.5625, Q2_K = 2.625; scales quantized inside super-blocks; CPU offload story.
- NF4: 16 normal-quantile levels (offset 0.9677083 construction verified vs Appendix E); $\approx$16% lower MSE than uniform 16 levels on Gaussian blocks; double quant: 0.5 $\to$ 0.127 bits (3 GB on 65B); QLoRA = NF4 + BF16 LoRA + paged optimizers; 65B on a 48 GB GPU.
- QAT: fake quant + STE (exact gradient of the expected quantizer under stochastic rounding); trains into wide minima; $s,z$ learnable.
- BitNet: BitLinear, Sign$(w-\text{mean})$, 8-bit absmax activations, SubLN, per-token scales at inference; b1.58: ternary absmean $\text{RoundClip}(W/\gamma)$, add-only matmul; matches FP16 from 3B; 70B: 4.1x faster, 7.16x less memory, 8.9x throughput, 71.4x less matmul energy.
- Limits: PTQ below 4 bits degrades; static ranges need representative data; INT8 kernels can be slower than FP16 at small sizes; KV cache unbound by weight quantization.

## Checks and differences (slide vs sources)

| Item | Slide says | Source says | Status |
|---|---|---|---|
| 70B memory 280/140/70 GB | slides 11-12 | $P\cdot b/8$ recomputed; same table (blog) | confirmed |
| FP16/BF16 min-max table | slide 5 | recomputed; identical values | confirmed |
| FP16 max via bit pattern | slide 6 | $2^{15}(1+1023/1024) = 65504$ | confirmed |
| Subnormal arithmetic | slide 7 | $3.0518\times10^{-5}$, $5.9605\times10^{-8}$, floor below smallest normal | confirmed |
| 75505 $\to\infty$; $1.8\times10^{-42}\to 0$ in FP16 | slide 9 | recomputed; FP32 keeps it as subnormal $1.801\times10^{-42}$ | confirmed |
| $\pi$ decode 3.140625, error $\approx0.00097$ | slide 4 | recomputed $9.68\times10^{-4}$ | confirmed |
| Toy round trips (sym + asym), incl. $z=-23$, clamp at $-128$ | slides 18-22 | recomputed identically (minor display rounding on the slide: $s\cdot 5.47 = 64.32$, the slide prints 64.33) | confirmed (one display slip) |
| "INT8 spans $[-127,127]$" (slide 23 text garbled) | slide 23 | INT8 is $[-128,127]$; symmetric *chooses* the restricted $[-127,127]$ | corrected (slide wording) |
| Class MSE-search table (0.055 best, 65% cut) | slide 28 | no published source; our run: cut 33% at INT4, ~0% at INT8 (4 seeds) | slide-only (unverified); direction reproduced |
| GPTQ toy $[H^{-1}]_{11} = 0.1268$, $[H^{-1}]_{21} = -0.0504$, $w_2\to0.2966$ | slide 37 | step-1 arithmetic recomputed and matching; underlying $X$ not given; full 3-step trace not reproducible | step-1 confirmed; rest slide-only (unverified) |
| GPTQ class run 151.4 vs 71.8 (52.6%) | slide 40 | no published source; our 64-weight sim: 134 $\to$ 5.5 output error, weight MSE up $7.8\to9.3\times10^{-4}$ | slide-only (unverified); pattern confirmed by our run |
| GPTQ 175B: 4 GPU hours, Table 3 perplexities, Table 6 latencies | not on deck (ours) | arXiv:2210.17323 Sections 1/5, Tables 3/6 | confirmed (paper) |
| LLM.int8(): $\alpha = 6.0$, 6.7B phase shift, 6 dimensions, Table 5 speeds | reading list only | arXiv:2208.07339 Sections 2-3, Table 5 | confirmed (paper) |
| Q4_K = 4.5 bits/weight | slide 43 | llama.cpp `ggml-common.h` block layouts | confirmed |
| QLoRA double quant 0.5 $\to$ 0.127, ~3 GB/65B | slide 42 (a phrase) | arXiv:2305.14314 "Double Quantization" + abstract | confirmed (paper) |
| NF4 level constants | deck silent | Appendix E list; bitsandbytes generator reproduces to $10^{-7}$ | confirmed (paper + source) |
| QAT learns $s, \alpha, \beta, z$ | slide 44 | standard QAT practice; no primary-source check in this pass | unverified |
| BitNet/b1.58 formulas | slides 51-55 | arXiv:2310.11453 Eq. 1-12 (the slides repurpose the letters $\alpha$/$\beta$; the paper uses $\beta$ = weight scale, $\gamma$ = activation scale), arXiv:2402.17764 Eq. 1-3 | confirmed (paper) |
| b1.58 results (3B match, 70B speed/memory/throughput) | not on deck; reading list | arXiv:2402.17764 Table 1-3, Figure 2-3 | confirmed (paper) |
| BitNet gap closes "only for large models" ($\gt$30B for 1-bit) | deck silent | blog claim; b1.58 moves crossover to 3B | confirmed (blog + paper) |
| NF4 inference slower than integer kernels | our reading | no class source; consistent with QLoRA storing NF4 and GPTQ providing dedicated kernels | our reading (unverified) |

Every number above was recomputed in Python and re-checked in the node test (`wtest/dwtest_quant.js`), which also simulates every control of the four lesson widgets; the build renders all formulas with zero KaTeX errors.
