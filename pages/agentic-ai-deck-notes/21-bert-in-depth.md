# BERT in depth: pre-train once, fine-tune for any task (a question-driven lesson)

Deck: `slides/bert-and-jev_bert-in-depth.pdf` (26 slides). Main sources: the **BERT paper** (Devlin et al. 2018, arXiv 1810.04805 v2, NAACL 2019), the **official code and checkpoints** (github.com/google-research/bert; the released `bert-base-uncased` config on Hugging Face), the verified chapter `guide/11-bert.md`, and — for the modern part — the **SWAG paper** (Zellers et al. 2018), the **Ettin paper** (Weller et al. 2025, arXiv 2507.11412), the ModernBERT announcement blog (Hugging Face, 19 Dec 2024) and **mmBERT** (arXiv 2509.06888). Every modern claim was re-checked on the source on 11 Dec 2026.
Rule: the paper decides what is true. The slides decide only the order of study. A number found only in the slides (or a blog) is marked *slide-only (unverified)* or *blog (dated)*.
This lesson stands alone: it does not rely on, but does not repeat, lesson [01 BERT/GPT/Von](01-bert-gpt-and-von.md), which follows the same paper through the decision-model path (fixed menus, shared scorers, Von). Where the two lessons overlap materially, this lesson points to 01 and spends its space on what this deck adds: the data pipeline, the training recipes, the null-answer trick, the feature-based ablations, the size ablation and the modern lineage. Full derivations: `guide/11-bert.md`.

---

## 0. The flow of the deck

One question drives the deck: **what is the cheapest way to get one model to do many language jobs?** BERT's answer: one round of expensive pre-training on raw text, many cheap rounds of fine-tuning.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar21" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar21)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The bet</text><text x="105" y="82">pre-train ONCE on</text><text x="105" y="100">raw text (no labels)</text><text x="105" y="118">fine-tune everywhere</text>
<text x="325" y="62" font-weight="bold">2. The model</text><text x="325" y="82">encoder reads both ways</text><text x="325" y="100">token + segment + position</text><text x="325" y="118">MLM hides the answer</text>
<text x="545" y="62" font-weight="bold">3. The practice</text><text x="545" y="82">masked LM (15%)</text><text x="545" y="100">next sentence (50%)</text><text x="545" y="118">3.3B words, 1M steps</text>
<text x="760" y="62" font-weight="bold">4. Use and check</text><text x="760" y="82">4 heads, 11 tasks</text><text x="760" y="100">ablations: what matters</text><text x="760" y="118">then &amp; now (Ettin)</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: one bidirectional model, two labelling-free tasks, small task heads, then the ablation says bidirectionality is the big one.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2-3 (the bet, cost), 4 (architecture), 5 (bidirectional), 6 (input), 7 (data), 8 (example construction), 9 (MLM), 10 (NSP), 11 (pre-training recipe), 12 (fine-tuning recipe), 13 (four patterns), 15-16-17-18-19 (heads and benchmarks), 20 (ablation), 21 (vs GPT), 22 and 24 (modern) | full sections with questions |
| EXAMPLE (toy numbers) | inside 6, 8, 9, 10, 16, 17, 18, 19 | "try it" blocks inside the matching section |
| COMPARE (restates) | 25 (summary) | the limitations list at the end |
| REFERENCE | 1 (title), 14 (GLUE task list), 23 (usage), 26 (reading list) | answered or listed at the end |

### Background box: words you need first

- **Pre-training**: training a model on raw text with a task it can mark itself. **Fine-tuning**: then training the same model on a small labelled task.
- **Encoder**: a model that returns one vector per input token. It lets each token read every other token. A **decoder** (GPT) lets a token read only earlier tokens.
- **Embedding**: a learned list of numbers that stands for one item. A table has one row per item.
- **Self-attention**: a token builds its new vector as a weighted average of the other tokens' vectors; the weights come from a softmax of similarity scores.
- **WordPiece**: a learned sub-word vocabulary. Rare words split into pieces; a `##` prefix means "this piece continues the previous one" (`playing` → `play` + `##ing`).
- **Masked LM (MLM)**: hide some input tokens at random, then let the model recover them. It is the Cloze test, the fill-in-the-blank task (Taylor, 1953).
- **NSP**: next sentence prediction. One yes/no question: "did B really follow A?"
- **[CLS]**: a special first token whose final vector summarises the input. **[SEP]**: a special separator token.
- **Fine-tuning head**: a small extra layer that turns the model's vectors into the answer a task needs.
- **Benchmark**: a fixed set of tasks with score rules used for fair comparison. **Ablation**: re-train with one part removed to measure that part's value.

---

## 1. The bet: pre-train once, fine-tune everywhere (slides 2-3)

### Q1.1 Why pre-train at all?
The paper's introduction (Sec. 1) names two ways people had been using pre-trained representations, and both were limited by the *training objective*, not just the data: "There are two existing strategies for applying pre-trained language representations to downstream tasks: feature-based and fine-tuning." ELMo used features, OpenAI GPT used fine-tuning; both pre-trained a **unidirectional** language model. BERT's claim is that the objective itself was the bottleneck: "current techniques restrict the power of the pre-trained representations" (Sec. 1). So the paper's contribution is a *pairing*: a bidirectional encoder + an objective that can train it (MLM), + a cheap way to reuse it (fine-tune).

### Q1.2 What is the difference between fine-tuning and feature-based use?
The paper (Sec. 1) defines them by what stays frozen:

- **Feature-based** (ELMo): the pre-trained model is frozen; its output vectors are *additional features* fed into a task-specific architecture.
- **Fine-tuning** (GPT, BERT): "introduces minimal task-specific parameters" and trains **all** pre-trained parameters on the labels.

The trade-offs are spelt out in Sec. 5.3: fine-tuning usually wins on accuracy (Section 14 here); features win when a task needs an architecture an encoder cannot express, or when you want to pre-compute expensive vectors once and run many cheap experiments on top (Sec. 5.3).

### Q1.3 What did "two steps, one model" cost in 2018? (slide 3)

| Line | Value | Paper source |
|---|---|---|
| Pre-training data | unlabeled text only | Sec. 3.1 |
| Pre-training tasks | MLM + NSP | Sec. 3.1 |
| Pre-training cost | 4 days; 16 TPU chips (base), 64 (large) | Appendix A.2 |
| Fine-tuning cost | at most 1 hour, one Cloud TPU | Sec. 3.2 |
| New weights | one small output layer (a few thousand numbers) | Fig. 1, Sec. 4 |
| Frequency | once ever / once per task | Sec. 3 |

The asymmetry is the point. Pre-training ran 1M steps on 3.3B words (Sec. A.2); fine-tuning runs 2-4 epochs over a task that is often 10,000 times smaller. Footnote 7 is concrete: the SQuAD model "can be trained in around 30 minutes on a single Cloud TPU" (footnote 7, Devlin et al.). A **TPU chip** is one tensor-processing unit; a full board holds 4, and BERT-base used 4 boards at once.

**Why is this structure still used?** Because the expensive part is task-independent and the cheap part absorbs task variation. Every fine-tuned BERT in 2018 started "from the exact same pre-trained model" (Sec. 3.2). This is the template the rest of the course uses (LoRA later makes it cheaper still).

---

## 2. The architecture: copy GPT, then change one thing (slide 4)

### Q2.1 What are $L$, $H$, $A$?
Sec. 3: BERT is "a multi-layer bidirectional Transformer encoder". $L$ = layers (repeated blocks), $H$ = hidden size (numbers per token vector), $A$ = attention heads. Footnote 3 fixes the feed-forward width at $4H$. Slide 4's table matches the paper exactly: base $L=12, H=768, A=12$; large $L=24, H=1024, A=16$.

### Q2.2 Why is BERT-base the same size as GPT?
Not an accident. Sec. 3: "BERT-base was chosen to have the same model size as OpenAI GPT for comparison purposes." The paper wants a controlled comparison, so it reuses GPT's width and depth and changes only what it argues about: the attention mask and the pre-training tasks. Appendix A.4 calls this out: "many of the design decisions in BERT were intentionally made to make it as close to GPT as possible".

### Q2.3 Where do 110M and 340M come from? (recompute)
Count every learned number, as lesson 01 does. One block has $4(H^2{+}H)$ for attention projections, $8H^2{+}5H$ for the feed-forward, and $4H$ for two LayerNorms: $12H^2+13H$ per block. Embeddings are $V\!\cdot\!H$ for tokens (WordPiece, $V$ = 30,522 rows in the released check-point; the paper text says "30,000", a round number), $512H$ for positions, $2H$ for segments, plus an embedding LayerNorm; the released code adds a tanh pooler on $C$.

- base ($L=12,H=768$): embeddings $23{,}837{,}184$ + blocks $85{,}054{,}464$ + pooler $590{,}592$ = **109,482,240** ≈ 110M (computed).
- large ($L=24,H=1024$): embeddings $31{,}782{,}912$ + blocks $302{,}309{,}376$ + pooler $1{,}049{,}600$ = **335,141,888** ≈ 340M (computed; the paper's 340M is its own round figure).

The released `config.json` of `bert-base-uncased` confirms the shape: `vocab_size 30522, hidden_size 768, num_hidden_layers 12, num_attention_heads 12, intermediate_size 3072, max_position_embeddings 512, type_vocab_size 2` (verified on Hugging Face, 11 Dec 2026). Note the embedding share falls from 21.8% (base) to 9.5% (large), which is why the shortcut $12LH^2$ is fine for large models only.

> *Interactive widget `param-count` is in the HTML version.*

### Q2.4 What does one block do? (slide 4's flow)
Each block, in the original post-LN encoder order: self-attention over all tokens → add own vector and normalise → feed-forward $H \to 4H \to H$ with **GELU** (not ReLU; Appendix A.2 says this follows OpenAI GPT) → add and normalise again. Attention has **no causal mask**: the softmax at each row runs over all $n$ positions. GELU: $\text{GELU}(z) = z \cdot \Phi(z)$, where $\Phi(z)$ is the normal CDF; it is a smoother cousin of ReLU. (Lesson 01 derives the parameter count per block; `guide/10-transformer.md` derives the block itself.)

---

## 3. The key idea: read both ways (slide 5)

### Q3.1 Why was a left-to-right model a problem in the first place?
Sec. 1 gives the failure modes: unidirectionality is "sub-optimal for sentence-level tasks, and could be very harmful ... for token-level tasks such as question answering, where it is crucial to incorporate context from both directions". Concrete version: to decide whether "Google" *starts* the answer, you want to know what follows it. A decoder's vector for token $i$ has never seen token $i{+}1$.

### Q3.2 Why can't you just let the model see everything and train "predict each token"?
Because the answer ends up in the input. Sec. 3.1: "bidirectional conditioning would allow each word to indirectly 'see itself', and the model could trivially predict the target word in a multi-layered context." The leak needs no special architecture: token $i$'s own embedding sits in the residual stream, so any layer can learn to copy it out, and other positions can route it through attention in two steps. The trained probabilities would approach 1 for every token without using context. **MLM is the fix:** remove the token, then ask for the original (Sec. 3.1). The removal makes the objective a prediction *from context only*. Lesson 01 proves the leak formally with the residual path; `guide/11-bert.md` §A.

### Q3.3 But two one-directional models stitched together can see both sides too. Why is that worse? (slide 5, Figure 3)
The paper's answer has three parts (Sec. 5.1, arguing against ELMo's concatenation):

1. **Cost**: "this is twice as expensive as a single bidirectional model" — two full models instead of one.
2. **QA intuition**: "the RTL model would not be able to condition the answer on the question" — a right-to-left model reading the passage backwards meets the question only at the far right.
3. **Depth**: it "is strictly less powerful than a deep bidirectional model". In the concatenation, the layer-$\ell$ state of the left half is a function of tokens $\le i$ only, and of the right half only of tokens $\ge i$. The two readings meet only at the end, by concatenation. In a bidirectional encoder, layer 2 composes features that layer 1 already mixed from both sides. That is what Figure 3 draws: BERT's arrows meet at every layer; ELMo's meet at the output; GPT's never meet.

> *Interactive widget `bert-gpt-mask` is in the HTML version.*

### Q3.4 What exactly does "bidirectional" and "causal" mean in table form?
Row = the token that reads; cell = allowed to read that column.

| Model | Attention rule | What the training target can be |
|---|---|---|
| Encoder (BERT) | every token reads every token | nothing, unless you hide it: MLM removes the token first |
| Decoder (GPT) | token $i$ reads tokens $\le i$ only | the *next* token $t_{i+1}$ (never inside its input) |

BERT paper footnote 4 gives the terminology: the bidirectional form "is often referred to as a Transformer encoder", the left-context-only form "a Transformer decoder since it can be used for text generation".

---

## 4. The input: three tables, one sum (slide 6)

### Q4.1 What goes into the model for one input?
Paper Sec. 3 and Figure 2. For token $i$:

$$x_i = E^{\text{tok}}[t_i] + E^{\text{seg}}[s_i] + E^{\text{pos}}[i]$$

with three learned tables: token embeddings $E^{\text{tok}}\in\mathbb{R}^{30522\times 768}$, segment embeddings $E^{\text{seg}}\in\mathbb{R}^{2\times 768}$ (A or B), position embeddings $E^{\text{pos}}\in\mathbb{R}^{512\times 768}$. The paper says the input "is constructed by summing" the three; the released code then applies LayerNorm and dropout (checked in `modeling.py`; guide Errata E2). Adding, not concatenating, keeps the width at $H$ — our note: concatenation would triple the width going into the first layer; the model can still tease the three parts apart because each lives in its own learned table.

### Q4.2 Why are there two sentence markers AND two segment vectors?
Sec. 3: "We differentiate the sentences in two ways. First, we separate them with a special token ([SEP]). Second, we add a learned embedding to every token indicating whether it belongs to sentence A or sentence B." `[SEP]` gives a *where does A end* marker that attention can focus on; the segment vector gives every token a direct "which side am I on" signal, without needing to hunt for `[SEP]`. Attention is otherwise symmetric in the positions it sees apart from position numbers, so the A/B bit is cheap insurance ($2H$ parameters). Slide 6's example is the paper's own Figure 2: 11 tokens, `[CLS] my dog is cute [SEP] he likes play ##ing [SEP]`, segments `A A A A A A B B B B B`, positions 0-10.

### Q4.3 What is a "sentence" here — and what is a "sequence"?
Careful reading of Sec. 3: "Throughout this work, a 'sentence' can be an arbitrary span of contiguous text, rather than an actual linguistic sentence. A 'sequence' refers to the input token sequence to BERT". So sentence A or B is a *span* (often a long chunk of a document, see slide 8), and a sequence is the whole packed input, at most 512 tokens. For single-text tasks the pair is still packed as "a degenerate text-∅ pair" (Sec. 3.2): `[CLS] text [SEP]`, with an empty B side.

### Q4.4 What do [CLS], [SEP] and ##ing each do for the model?
- `[CLS]`: its final vector $C\in\mathbb{R}^H$ is "the aggregate sequence representation for classification tasks" (Sec. 3). NSP trains it during pre-training (Section 8).
- `[SEP]`: marks the end of the A span and the end of the input.
- `##ing`: a continuation piece. WordPiece keeps common words whole (`my`, `dog`) and splits rare words into pieces it knows.
- Vocabulary size check: the paper text says "30,000 token vocabulary" (Sec. 3); the released checkpoints' `config.json` says `vocab_size: 30522` (verified). The 30,000 is the paper's round number; 30,522 is the real table size used for parameter counts.

> *Interactive widget `input-packer` is in the HTML version.*
> *Interactive widget `embedding-sum` is in the HTML version.*

---

## 5. Pre-training data: where the labels come from (slide 7)

### Q5.1 What data, exactly?
Sec. 3.1: "we use the BooksCorpus (800M words) ... and English Wikipedia (2,500M words). For Wikipedia we extract only the text passages and ignore lists, tables, and headers." Total: $800+2500 = 3{,}300$M words = 3.3B (as the paper counts elsewhere). Slide 7's table matches the paper line for line.

### Q5.2 Why does document order matter here?
The paper says this point is "critical": "It is critical to use a document-level corpus rather than a shuffled sentence-level corpus such as the Billion Word Benchmark ... in order to extract long contiguous sequences" (Sec. 3.1). Two tasks need consecutive text: the MLM context window is only meaningful with real running text, and NSP needs *a real next span* half the time. The Billion Word corpus is 30 million shuffled sentences, so a "next sentence" drawn from it is almost never the true next one — the negative class would be indistinguishable from the positive one. Slide 7's note ("Next-sentence prediction needs long runs of real, consecutive text") is the paper's reason compressed.

### Q5.3 Why does "no human labels" work at all?
Because both pre-training tasks are *self-supervised*: the corpus itself supplies the targets.
- MLM: the target for a hidden position is the token that was there (Sec. 3.1, "predict the original vocabulary id").
- NSP: the target is whether B came right after A in the document (Sec. 3.1, "labeled as IsNext").
No annotation project was needed; scaling data just means more books and more Wikipedia. That is what makes "pre-train once" affordable with 3.3B words in 2018.

---

## 6. Building one training example (slide 8)

A pre-training "example" is constructed by code before the model ever sees it. Appendix A.2 gives the exact generator:

<svg viewBox="0 0 860 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar21b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="15" y="30" width="190" height="70" rx="8"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="255" y="15" width="200" height="100" rx="8"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="505" y="15" width="180" height="100" rx="8"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="15" y="180" width="330" height="100" rx="8"/></g>
<g stroke="#c2255c" fill="#ffe3e3"><rect x="395" y="180" width="290" height="100" rx="8"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar21b)"><path d="M205,65 L253,65"/><path d="M455,65 L503,65"/><path d="M595,115 L595,155 L340,155 L340,178"/><path d="M595,115 L595,155 L670,155 L670,178"/></g>
<g text-anchor="middle" fill="#222">
<text x="110" y="55" font-weight="bold">1. Document</text><text x="110" y="76">long, real, ordered text</text><text x="355" y="40" font-weight="bold">2. Two spans A, B</text><text x="355" y="62">B = true next span (50%)</text><text x="355" y="82">B = random span (50%)</text><text x="355" y="102">combined length at most 512</text><text x="595" y="40" font-weight="bold">3. WordPiece input</text><text x="595" y="62">[CLS] A # [SEP] B # [SEP]</text><text x="595" y="82">segment A, then B</text><text x="595" y="102">positions 0, 1, 2, ...</text>
<text x="180" y="205" font-weight="bold">4a. Pick 15% of positions</text><text x="180" y="226">of each becomes [MASK]</text><text x="180" y="246">of each becomes random token</text><text x="180" y="266">of each stays unchanged</text><text x="540" y="205" font-weight="bold">4b. Targets</text><text x="540" y="226">MLM: the original token id</text><text x="540" y="246">NSP: IsNext or NotNext</text><text x="540" y="266">both labels come from the generator</text>
</g>
<text x="430" y="296" text-anchor="middle" fill="#666">One corpus pass builds both tasks' inputs and labels at once; nothing is annotated by hand.</text>
</svg>

### Q6.1 What are the steps? (Appendix A.2)
Step by step from the paper: "To generate each training input sequence, we sample two spans of text from the corpus"; "The first sentence receives the A embedding and the second receives the B embedding"; "50% of the time B is the actual next sentence that follows A and 50% of the time it is a random sentence"; "They are sampled such that the combined length is ≤ 512 tokens"; "The LM masking is applied after WordPiece tokenization with a uniform masking rate of 15%".

### Q6.2 Where does the slide's toy come from? (Appendix A.1)
The paper's NSP examples are exactly the slide's:

- `Input = [CLS] the man went to [MASK] store [SEP] he bought a gallon [MASK] milk [SEP]`, `Label = IsNext`
- `Input = [CLS] the man [MASK] to the store [SEP] penguin [MASK] are flight ##less birds [SEP]`, `Label = NotNext`

Two details worth noticing. First, "sentence" A is a whole span that happens to contain a [MASK] (masking is applied *after* packing, uniformly, "no special consideration given to partial word pieces" — A.2). Second, the NotNext span B ("penguin [MASK] are flight ##less birds") is drawn from somewhere else entirely, so it is unrelated in content, which is exactly the signal the 2-way head learns to read at `[CLS]`.

### Q6.3 What does 512 tokens buy, and why is it a hard cap?
The cap comes from the position table ($512$ rows) and from attention cost, which grows with the square of length (Section 9). The two spans share the 512 budget, so real corpora need truncation; the A.2 wording ("at most 512") is exactly the slide's claim.

---

## 7. Task 1: the masked language model (slide 9)

### Q7.1 What is masked, exactly, and with what probabilities?
Sec. 3.1, "In all of our experiments, we mask 15% of all WordPiece tokens in each sequence at random." For each *chosen* position, one of three replacements is drawn independently (Sec. 3.1 and A.1):

| Chosen position becomes | Chance | The paper's own example |
|---|---|---|
| `[MASK]` | 80% | `my dog is hairy` → `my dog is [MASK]` |
| a random token | 10% | → `my dog is apple` |
| the **unchanged** word | 10% | → `my dog is hairy` |

The model always predicts the original token (`hairy`) with cross-entropy loss over the vocabulary, but only at chosen positions: "we only predict the masked words rather than reconstructing the entire input" (Sec. 3.1, contrasting with denoising auto-encoders).

### Q7.2 How often is each thing happening, per position? (recompute)
Multiply the 15% selection rate through the 80/10/10 split:

| Event at one position | Probability |
|---|---|
| shows `[MASK]` (a training target) | $0.15 \times 0.8 = 0.12$ |
| shows a random token (corrupted) | $0.15 \times 0.1 = 0.015$ — the paper's "1.5% of all tokens" |
| chosen, unchanged (still a target) | $0.015$ |
| untouched | $0.85$ |

So a 128-token sequence has on average $19.2$ targets: about $15.4$ `[MASK]`, $1.9$ random, $1.9$ kept; a 512-token sequence has $76.8$ targets. Per pre-training batch of 128,000 tokens that is about $19{,}200$ predictions, against $128{,}000$ for a next-word model — the "only 15% give a gradient" cost (Appendix C.1). Expected count per sequence: $0.15 n$; per batch: $0.15 \times 131{,}072 = 19{,}660.8$.

### Q7.3 Why the weird 80/10/10 instead of always `[MASK]`?
Two reasons, both in the paper.

1. **The mismatch.** "a downside is that we are creating a mismatch between pre-training and fine-tuning, since the [MASK] token does not appear during fine-tuning" (Sec. 3.1). Downstream text has no `[MASK]` and no corrupted tokens; a model that only ever *scored* `MASK` positions would have no training pressure to build good vectors at ordinary tokens.
2. **The every-position job.** Appendix A.1: "the Transformer encoder does not know which words it will be asked to predict or which have been replaced by random words, so it is forced to keep a distributional contextual representation of every input token."

The arithmetic of reason 1: a visible (non-`[MASK]`) token is un-corrupted with probability $0.85/0.88$, so the chance that a *visible* token is actually a lie is $0.015/0.88 = 0.017$, about 1 in 59. A visible token is *usually* itself — but not always — so copying the visible token is nearly right yet not reliable; the model must check the word against its context at every position. `guide/11-bert.md` §B derives the Bayes-optimal posterior for a scored visible token, which is exactly A.1's "distributional contextual representation" made precise.

> *Interactive widget `mlm-mask` is in the HTML version.*
> *Interactive widget `mlm-8010` is in the HTML version.*

### Q7.4 Does the paper's own ablation support 80/10/10?
Appendix C.2, Table 8 (dev sets; MNLI fine-tuned; NER both fine-tuned and feature-based):

| MASK / SAME / RND | MNLI | NER fine-tune | NER feature-based |
|---|---:|---:|---:|
| 80/10/10 (BERT's default) | 84.2 | 95.4 | 94.9 |
| 100/0/0 (always `[MASK]`) | 84.3 | 94.9 | **94.0** |
| 80/0/20 | 84.1 | 95.2 | 94.6 |
| 80/20/0 | 84.4 | 95.2 | 94.7 |
| 0/20/80 | 83.7 | 94.8 | 94.6 |
| 0/0/100 (random only) | **83.6** | 94.9 | 94.6 |

How to read it honestly: fine-tuning "is surprisingly robust to different masking strategies" (C.2) — MNLI stays inside an 0.8-point band. The mismatch shows where fine-tuning *cannot* repair it: with 100% `[MASK]`, frozen feature-based NER falls from 94.9 to 94.0. And all-random is the clearly worse pre-training: MNLI 83.6. So 80/10/10 is a robust compromise, not a dramatic measured win.

### Q7.5 What does the MLM head look like?
Paper Sec. 3.1: the hidden vector at chosen positions goes "into an output softmax over the vocabulary, as in a standard LM". The released code adds one small transform: a dense layer with GELU and a LayerNorm, then logits from a matrix **tied to the input token embeddings** (`run_pretraining.py`, `get_masked_lm_output`; guide Errata E3). So the score of word $v$ at position $i$ is a dot product with the contextual vector, one row per word: the same "fixed menu" shape lesson 01 discusses for all vocabulary heads. The loss is the mean over chosen positions only — unchosen labels are not scored:

$$\mathcal{L}_{\text{MLM}} = -\frac{1}{|\mathcal{M}|}\sum_{i\in\mathcal{M}} \log p_\theta\big(t_i \mid \tilde{\mathbf t}\big)$$

where $\tilde{\mathbf t}$ is the corrupted input and $\mathcal{M}$ the chosen positions. Note the conditioning: the target is recovered *from the corrupted sequence around it*, which is what forces both-side context.

---

## 8. Task 2: next sentence prediction (slide 10)

### Q8.1 Why does BERT need pairs at all?
Sec. 3.1: "Many important downstream tasks such as Question Answering (QA) and Natural Language Inference (NLI) are based on understanding the relationship between two sentences, which is not directly captured by language modeling." A fill-in-the-blank exercise never asks "does this passage answer this question?" NSP is the cheap pair task: "a binarized next sentence prediction task that can be trivially generated from any monolingual corpus" (Sec. 3.1).

### Q8.2 What is the exact task?
50% of examples have B as true next span (IsNext), 50% a random span (NotNext). The `[CLS]` vector $C$ goes through a 2-way classifier: $p = \mathrm{softmax}(W_{\text{NSP}}\,C)$ with $W_{\text{NSP}}\in\mathbb{R}^{2\times H}$. Because the classes are balanced, chance is 50%; the final model reaches "97%-98% accuracy on NSP" (footnote 5). Slide 10's "C → 2-class softmax" matches the paper; the slide's claim that QA and NLI need sentence relations is Sec. 3.1's own motivation.

### Q8.3 What does C gain from this — and lose?
The gain is measurable (Section 15's ablation): removing NSP costs most on QNLI (−3.5, from 88.4 to 84.9), and the paper says removing it "hurts performance significantly on QNLI, MNLI, and SQuAD 1.1" (Sec. 5.1). The caution is footnote 6, and it matters for later uses like sentence-embeddings: "C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP." Pre-training also relates $C$ to objectives like skip-thoughts and quick-thoughts — the paper cites Jernite et al. (2017) and Logeswaran and Lee (2018) as related, with BERT's difference being that *all* parameters transfer, "not just the sentence embedding" (Sec. 3.1).

### Q8.4 What happened to NSP afterwards (one paragraph, since slide 24 asks)?
- **RoBERTa** (Liu et al. 2019, Sec. 4.2): removing NSP "matches or slightly improves downstream task performance" (cited per the paper's own summary in `guide/11-bert.md` Errata E7).
- **ALBERT** (Lan et al. 2019) argues NSP is easy because "topic prediction" alone can pass it; its replacement is sentence-order prediction.
- **ModernBERT** (2024) drops NSP entirely, calling the overhead unjustified (as verified for `guide/11-bert.md` E8).

So: the *pair packing* (`[CLS] A [SEP] B [SEP]`) is still universal; the *NSP label* is mostly retired. BERT's own Table 5 shows why it helped *this* paper: pre-cleaning of task structure (QNLI) was closest to NSP's shape.

---

## 9. The pre-training recipe (slide 11)

### Q9.1 The exact settings (Appendix A.2, restated as a table)

| Setting | Value |
|---|---|
| Loss | the mean masked-LM likelihood **plus** the mean NSP likelihood ("the training loss is the sum of the mean masked LM likelihood and the mean next sentence prediction likelihood", A.2) |
| Batch | 256 sequences; the paper calls this 128,000 tokens per batch (the exact product $256\times512$ = 131,072; the paper prints 128,000) |
| Steps | 1,000,000 |
| Sequence length | 128 tokens for 90% of the steps, then 512 for the last 10% |
| Optimiser | Adam, learning rate $10^{-4}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, weight decay 0.01 (L2) |
| Schedule | "learning rate warmup over the first 10,000 steps, and linear decay" |
| Regularisation | dropout 0.1 on all layers; GELU activations |
| Hardware | base: 4 Cloud TPUs (16 chips); large: 16 (64 chips); 4 days each |

### Q9.2 Why train short first, long later?
A.2: "Longer sequences are disproportionately expensive because attention is quadratic to the sequence length. To speed up pretraining ..., we pre-train the model with sequence length of 128 for 90% of the steps. Then, we train the rest 10% of the steps of sequence of 512 to learn the positional embeddings." Two effects, both computable:

- The **attention pairwise** term scales as $n^2$: 512² / 128² = **16x** the attention work per sequence.
- The **whole layer** cost (attention + projections + FFN, roughly $2n^2H + 12nH^2$ multiplies per layer for width $H$) grows by $4.32\times$ between length 128 and 512 for BERT-base (computed). So a 512-token batch costs about 4.3 batches of 128 of the same size.

Why not only 128-length steps, then? A.2 says the second phase exists "to learn the positional embeddings": positions 128-511 never appear in short batches, so they would stay random. Slide 11's wording "128 tokens for 90% of steps, then 512" is exactly this rule (the official repo README's suggested pre-training plan is 90,000 steps at 128 and 10,000 at 512, same 90/10 shape; guide Errata E5).

> *Interactive widget `bd-epochs` is in the HTML version.*

### Q9.3 Is "about 40 epochs" real? (an honest recomputation)
The paper's arithmetic is a *nominal* one, and it is worth checking: 1M steps × 131,072 tokens = $1.31\times10^{11}$ tokens; over 3.3B words that is 39.7 "epochs" — the paper's "approximately 40" (A.2). But the schedule only spends 10% of steps at 512: with 256 sequences per batch at both lengths, actual tokens are $10^6 \times (0.9\times32768 + 0.1\times131072) = 4.26\times 10^{10}$, i.e. about **12.9** word-equivalent passes (computed), and WordPiece tokens outnumber words roughly like a fifth again. So the *scheduling* claim to remember is: pre-training did about 13 word-passes, not 40. The paper's figure counts a hypothetical all-512 schedule. This is guide Errata E5's wording issue; the slide inherited the paper's phrase, so slide 11's "(about 40 epochs)" stands as the paper's own (nominal) claim.

### Q9.4 What about GPT's recipe at the same time? (a bridge to slide 21)
Appendix A.4: "GPT was trained for 1M steps with a batch size of 32,000 words; BERT was trained for 1M steps with a batch size of 128,000 words." A recomputation: $10^6 \times 32{,}000 = 3.2\times10^{10}$ words, over GPT's 800M-word BooksCorpus that is exactly 40 word-epochs. BERT's *nominal* figure is also about 40. Two designs converge on ~40 passes; BERT's corpus is 4.125x larger and its batch 4x larger, so it does the same number of passes over 4x more data per pass. That coincidence is another argument that the GPT-vs-BERT comparison on slide 21 is as controlled as the authors could make it.

---

## 10. The fine-tuning recipe (slide 12)

### Q10.1 What is fixed, what is searched?
Appendix A.3: "most model hyperparameters are the same as in pre-training"; dropout stays 0.1. The searched grid: batch size {16, 32}, learning rate {"5e-5, 3e-5, 2e-5"}, epochs {2, 3, 4} — $2\times3\times3 = 18$ combinations per task (Slide 12 lists exactly these; §4.1's GLUE experiments additionally allowed $4\times10^{-5}$).

### Q10.2 What did each benchmark actually use? (from §§4.1-4.4)

| Task | Batch | Epochs | Learning rate | Cost |
|---|---|---|---|---|
| GLUE (all 8) | 32 | 3 | chosen per task on dev | ≤ 1 hour, 1 Cloud TPU |
| SQuAD v1.1 | 32 | 3 | $5\times10^{-5}$ | ~30 minutes, 1 TPU (footnote 7) |
| SQuAD 2.0 | 48 | 2 | $5\times10^{-5}$ | (Table 3) |
| SWAG | 16 | 3 | $2\times10^{-5}$ | (Table 4) |

Large models were "sometimes unstable on small datasets" (Sec. 4.1), so for GLUE BERT-large ran several random restarts and kept the best dev model. Also worth knowing from footnote 14: only single-task results are reported; "substantial improvements on RTE from multi-task training with MNLI" were observed — the recipe is cheap exactly because you can afford the search.

### Q10.3 Why does fine-tuning work with so few steps?
Two mechanisms. First, the pre-trained weights already encode language; only the direction of a few vectors $C$ and $T_i$ needs to tilt. Second, the task head is tiny: MNLI adds $K\times H + K = 3 \times 768 + 3 = 2{,}307$ numbers on top of 109.5M (computed), a share of $2.1\times10^{-5}$. The authors' own explanation for the small-data case is in Sec. 5.2 (Section 15): with so few random extra parameters, tiny datasets still benefit from the pre-learned representation.

---

## 11. Four heads, one benchmark suite (slides 13-15)

### Q11.1 What are the four patterns? (Figure 4)
Sec. 3.2: "the token representations are fed into an output layer for token-level tasks, such as sequence tagging or question answering, and the [CLS] representation is fed into an output layer for classification". The paper's Figure 4 shows (a) sentence pair → class, (b) single sentence → class, (c) question → answer span, (d) sentence → per-token tags. The rule lesson 01 states holds here: a head reads $C$ when the answer is one label for the whole input, and reads $T_i$'s when the answer is inside the input.

> *Interactive widget `four-patterns` is in the HTML version.*

### Q11.2 What does the classification head add? (slide 15)
Sec. 4.1: the only new parameters are $W \in \mathbb{R}^{K \times H}$ with "log(softmax(CW^T))" as the loss, i.e.

$$p = \mathrm{softmax}(C\,W^{\mathsf{T}}) \in \mathbb{R}^{K},\qquad \mathcal{L} = -\log p_{y}$$

For MNLI, $K=3$: $3\times768 = 2{,}304$ weights plus 3 biases. Toy from the lesson-01 slide, recomputed: $C=[0.9,-0.6,0.3]$ with rows negative $[1,-1,0]$ and positive $[-1,1,0]$ gives logits $[1.5,-1.5]$, so softmax yields $[0.953,\,0.047]$ (computed). Slide 15's formula `p = softmax(C Wᵀ)` is Sec. 4.1 verbatim.

### Q11.3 What is GLUE, and what do "8 tasks" mean? (slide 14)
GLUE (Wang et al., 2018a) gathers 9 datasets; BERT excludes WNLI, so slide 14's "8 understanding tasks" is the paper's Table 1 minus the broken one. Appendix B.1 defines each task; the paper's Table 1 caption notes WNLI is dropped to be fair to GPT, since "every trained system that's been submitted to GLUE has performed worse than the 65.1 baseline accuracy of predicting the majority class" (footnote 15/§4.1). Per-task metrics differ: Table 1 reports F1 for QQP and MRPC, Spearman correlation for STS-B, accuracy otherwise; STS-B is a 1-to-5 regression head (the head itself is not described in the paper; implementations use one output with squared error; guide Errata E4).

| Pair | Task, metric, size |
|---|---|
| MNLI | entailment, accuracy, 392k examples |
| QQP | duplicate question, F1, 363k |
| QNLI | question/sentence answerable, accuracy, 108k |
| SST-2 | sentiment, accuracy, 67k |
| CoLA | grammatical, Matthews, 8.5k |
| STS-B | similarity 1-5, Spearman, 5.7k |
| MRPC | paraphrase, F1, 3.5k |
| RTE | entailment, accuracy, 2.5k |

### Q11.4 What did BERT score, and which number is "the" GLUE score? (slide 15 vs slide 21)
Both slide numbers are real, and they measure different averages. Table 1 (test, evaluation server) reports means over 9 columns *excluding* WNLI, and its caption says the column is "slightly different than the official GLUE score, since we exclude the problematic WNLI set":

| System | Table 1 average (test, no WNLI) | Official GLUE leaderboard |
|---|---:|---:|
| OpenAI GPT | 75.1 | 72.8 |
| BERT-base | 79.6 | (not on slide) |
| BERT-large | 82.1 | 80.5 |

Recomputing the Table-1 means from the nine entries gives 75.13 (GPT), 79.60 (base) and 82.08 ≈ 82.1 (large) — matching the table (computed). The official "GLUE score" of the GLUE paper counts each of 9 tasks equally and, for multi-metric tasks, averages the metrics (e.g. MRPC uses the accuracy/F1 mean), which is why it lands slightly below Table 1's single-metric average (the exact server arithmetic is not published in the BERT paper; the qualitative difference is from the Table 1 caption and the GLUE paper's scoring protocol). The paper's headline in the abstract — "pushing the GLUE score to 80.5%" — is this leaderboard number; slide 21's "BERT 80.5 vs GPT 72.8" quotes §4.1. And the paper notes BERT-large beats BERT-base "especially those with very little training data" (Sec. 4.1), with $4.5\%$/$7.0\%$ average improvements over the prior state of the art.

---

## 12. SQuAD: find the span, or admit there is none (slides 16-17)

### Q12.1 What is the SQuAD v1.1 task? (slide 16)
One question plus one passage (from Wikipedia); the answer is a text span *inside* the passage. 100k crowd-sourced pairs (Sec. 4.2). Scoring uses **exact match** (EM) and token-overlap **F1**.

### Q12.2 How is the head built, and what does the model output?
Paper Sec. 4.2: the question gets the A segment, the passage the B segment, both in one packed input. The only new weights are two vectors $S, E \in \mathbb{R}^H$:

$$P^{\text{start}}_i = \frac{e^{S\cdot T_i}}{\sum_j e^{S\cdot T_j}},\qquad P^{\text{end}}_j = \frac{e^{E\cdot T_j}}{\sum_k e^{E\cdot T_k}}$$

Prediction is "the maximum scoring span where $j \ge i$" with $\text{score}(i,j) = S\cdot T_i + E\cdot T_j$; training is the sum of the log-likelihoods of the gold start and end positions (Sec. 4.2). Two derivations worth doing once:

- **Why the raw-dot span score picks the same span as the softmaxes.** $\log P^{\text{start}}_i + \log P^{\text{end}}_j = S\cdot T_i + E\cdot T_j - \log Z_S - \log Z_E$. The two $Z$ terms are constant over $(i,j)$, so the argmax is the same: the span score equals $\log(P^{\text{start}}_i P^{\text{end}}_j)$, the span's probability up to independence (our derivation, matching guide §7b).
- **Why $j \ge i$:** it is applied only at decoding; the two softmaxes do not know about each other.

### Q12.3 Try the numbers (the toy the slide uses)
Passage tokens `BERT released Google in 2018 .` With toy start logits $[0.30, 0.05, 2.00, 0.45, 1.10, 0.15]$ and end logits $[0.40, 0.00, 0.90, -0.10, 1.75, 0.45]$ (computed): $P^{\text{start}} = [0.087, 0.068, 0.476, 0.101, 0.194, 0.075]$, $P^{\text{end}} = [0.113, 0.076, 0.187, 0.069, 0.437, 0.119]$. The best legal span is $(2,4)$ = "Google in 2018" with score $2.00 + 1.75 = 3.75$. If the gold span were just "Google" $(2,2)$, the loss would be $-\ln 0.476 - \ln 0.187 = 2.421$.

> *Interactive widget `bd-span` is in the HTML version.*

### Q12.4 What were the results, and why TriviaQA?
Table 2 (test, single model, BERT-large): 85.1 EM / 91.8 F1; with an ensemble of 7 models, 87.4/93.2 — "+1.5 F1" over the top leaderboard system in ensembling, "+1.3 F1 as a single system" (Sec. 4.2); single dev F1 90.9 (slide 16's number; Table 2). Because leaderboard entries could train on extra public data, BERT used "modest data augmentation ... by first fine-tuning on TriviaQA" (Sec. 4.2) — and only lost 0.1-0.4 F1 without it.

### Q12.5 What is SQuAD 2.0's whole trick? (slide 17)
SQuAD 2.0 adds unanswerable questions: the answer may not exist in the passage. BERT's mechanism (Sec. 4.3) is remarkably small: "We treat questions that do not have an answer as having an answer span with start and end at the [CLS] token", extend both softmaxes to cover position 0, and decide by comparing

$$s_{\text{null}} = S\cdot C + E\cdot C \qquad\text{against}\qquad \hat{s}_{i,j} = \max_{j\ge i}\, S\cdot T_i + E\cdot T_j$$

"predict a non-null answer when $\hat s_{i,j} > s_{\text{null}} + \tau$, where the threshold $\tau$ is selected on the dev set to maximize F1" (Sec. 4.3). So "no answer" is not a third class — it is just another candidate span, scored with the *same* two vectors. $\tau$ slides the operating point: a large $\tau$ makes the model abstain more. In the widget's example, the best span scores 3.75 and $s_{\text{null}} = 2.15$, so any $\tau < 1.60$ yields an answer (computed); the unanswerable preset reverses it. Results: test 80.0 EM / **83.1 F1**, "+5.1 F1 improvement over the previous best system" (Sec. 4.3, Table 3; also the abstract's SQuAD v2.0 delta). Fine-tuning used batch 48, 2 epochs, $5\times10^{-5}$, no TriviaQA (Sec. 4.3).

---

## 13. SWAG: one shared scorer over four readings (slide 18)

### Q13.1 What is the task, and how is it scored?
SWAG (Zellers et al., 2018) has 113k multiple-choice examples: pick the most plausible ending of a situation from 4 options. Paper Sec. 4.4: "we construct four input sequences, each containing the concatenation of the given sentence (sentence A) and a possible continuation (sentence B). The only task-specific parameters introduced is a vector whose dot product with the [CLS] token representation C denotes a score for each choice":

$$s_k = v \cdot C_k,\qquad p = \mathrm{softmax}(s_1, \dots, s_K)$$

The slide's formula `s_k = v · C_k` is literal. One shared vector $v\in\mathbb{R}^H$ means the number of options $K$ is not baked into the weights — lesson 01 develops the consequences (any $K$, $K$ passes). Toy recomputed: $v = [1, 0.5, -1]$ ending vectors $[0.1,0.2,0.6], [0.3,0.4,0.5], [0.2,-0.2,0.4], [0.9,0.6,0.1]$ give scores $[-0.4, 0.0, -0.3, 1.1]$, softmax $[0.124, 0.185, 0.137, 0.555]$, top = ending (d) "keys".

### Q13.2 What were the numbers? (Table 4)
Recompute the deltas: BERT-large 86.3 test vs GPT 78.0 → **+8.3** (the paper's §4.4 says 8.3); vs the authors' ESIM+ELMo baseline 59.2 → +27.1, "BERTLARGE outperforms the authors' baseline ESIM+ELMo system by +27.1% and OpenAI GPT by 8.3%" (Sec. 4.4). Human (5 annotations) 88.0; expert human 85.0. Fine-tuning: 3 epochs, $2\times10^{-5}$, batch 16.

### Q13.3 What stays the same as any classification head, and what changes?

| Property | GLUE head | SWAG head |
|---|---|---|
| Weights | $K\times H$, one row per class | one $H$-vector, shared |
| Passes per example | 1 | $K$ (4 inputs) |
| Can $K$ change after training? | no | yes |

---

## 14. NER and the feature-based answer (slide 19)

### Q14.1 How is tagging done?
Paper Sec. 5.3 (CoNLL-2003 NER): case-preserving WordPiece, maximal document context as A-side input; the label for a word is learned at "the representation of the first sub-token" (so `Love ##lace` tags through `Love`); "we formulate this as a tagging task but do not use a CRF layer" — each token's vector goes straight to $\text{label}_i = \mathrm{softmax}(W T_i)$ trained by per-token cross-entropy. A CRF (conditional random field) would add transitions between adjacent labels; BERT shows the transformer's contextual vectors alone suffice.

### Q14.2 Fine-tuned vs feature-based: what does the paper measure? (Table 7, dev F1)
Both are BERT-base for the frozen rows; the frozen variant feeds a randomly initialised "two-layer 768-dimensional BiLSTM before the classification layer" (Sec. 5.3):

| What BERT is used as | Dev F1 |
|---|---:|
| fine-tuned, BERT-large | 96.6 |
| fine-tuned, BERT-base | 96.4 |
| feature: embeddings only | 91.0 |
| feature: last hidden only | 94.9 |
| feature: second-to-last | 95.6 |
| feature: weighted sum of last 4 | 95.9 |
| **feature: concat of last 4** | **96.1** |
| feature: weighted sum of all 12 | 95.5 |

Recomputed gaps to fine-tuned base: embeddings −5.4, last −1.5, second-to-last −0.8, concat-4 −**0.3**, weighted all-12 −0.9. Slide 19's phrase "only 0.3 below fine-tuning" is the paper's own comparison, "which is only 0.3 F1 behind fine-tuning the entire model" (Sec. 5.3). The lesson: information lives across the top layers, not only the last one; and freezing BERT costs very little here. The two advantages of doing it frozen are the paper's (Sec. 5.3): tasks that need an architecture an encoder cannot express, and computing features once for many cheap experiments.

> *Interactive widget `bd-layers` is in the HTML version.*

---

## 15. The ablations: what actually made the difference (slide 20)

### Q15.1 The ladder of Table 5 (BERT-base, dev)
The paper changes one thing at a time, holding "exactly the same pre-training data, fine-tuning scheme, and hyperparameters" (Sec. 5.1):

| Variant | MNLI | QNLI | MRPC | SST-2 | SQuAD F1 |
|---|---:|---:|---:|---:|---:|
| BERT-base (MLM + NSP) | 84.4 | 88.4 | 86.7 | 92.7 | 88.5 |
| No NSP (MLM only) | 83.9 | 84.9 | 86.5 | 92.6 | 87.9 |
| LTR & No NSP (≈ GPT recipe) | 82.1 | 84.3 | 77.5 | 92.1 | 77.8 |
| + BiLSTM on top of LTR | 82.1 | 84.1 | 75.7 | 91.6 | 84.9 |

Recomputed step deltas (computed in the lesson's test): removing NSP costs QNLI −3.5, and "removing NSP hurts performance significantly on QNLI, MNLI, and SQuAD 1.1" (Sec. 5.1) with small effects elsewhere. Switching MLM → LTR (on top of No NSP) costs SQuAD −10.1 F1 and MRPC −9.0. Slide 20's "−10.7 F1 on SQuAD" compares LTR with the *full* model: $88.5 - 77.8 = 10.7$ (both subtractions check out).

<svg viewBox="0 0 860 210" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar21c" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="20" y="40" width="190" height="100" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="340" y="40" width="180" height="100" rx="10"/></g>
<g stroke="#c2255c" fill="#ffe3e3"><rect x="650" y="40" width="180" height="100" rx="10"/></g>
<rect x="290" y="120" width="230" height="56" rx="8" fill="#f1f3f5" stroke="#555"/>
<g stroke="#555" fill="none" marker-end="url(#ar21c)"><path d="M210,90 L270,90 L270,148 L288,148"/><path d="M520,148 L560,148 L560,90 L648,90"/></g>
<g text-anchor="middle" fill="#222">
<text x="115" y="70" font-weight="bold">BERT-base</text><text x="115" y="92">MLM + NSP</text><text x="115" y="112">SQuAD F1 88.5</text>
<text x="430" y="70" font-weight="bold">No NSP</text><text x="430" y="92">MLM only</text><text x="430" y="112">SQuAD F1 87.9</text>
<text x="740" y="70" font-weight="bold">LTR &amp; No NSP</text><text x="740" y="92">GPT-style</text><text x="740" y="112">SQuAD F1 77.8</text>
<text x="405" y="142" font-weight="bold">+ random BiLSTM</text><text x="405" y="162">patch on top of LTR</text><text x="405" y="178" font-size="12">SQuAD 84.9, GLUE gets worse</text>
</g>
<text x="322" y="60" text-anchor="end" fill="#666">remove NSP</text><text x="640" y="60" text-anchor="start" fill="#666">MLM to LTR</text>
<text x="430" y="205" text-anchor="middle" fill="#666">Table 5: the ladder. The big drop is the second arrow: right context is hard to add after pre-training.</text>
</svg>

### Q15.2 Why is the LTR drop so big on SQuAD but not SST-2?
Two different job shapes. SQuAD decides *for each passage token* whether it starts or ends the answer; a left-only vector at token $i$ has not seen $i{+}1$. MRPC (−9.0) compares two sentences; a left-only reader's A-side tokens never saw B, so cross-sentence comparison only happens deep in B's tail. SST-2 (−0.5) is one sentence's sentiment, which the final state learns anyway regardless of direction. The paper's own reading (Sec. 5.1) makes the same distinction: "For SQuAD it is intuitively clear that a LTR model will perform poorly at token predictions, since the token-level hidden states have no right-side context."

### Q15.3 What does the BiLSTM row prove?
It is the good-faith patch: a randomly initialised, bidirectional LSTM on top of the LTR model ("In order to make a good faith attempt at strengthening the LTR system, we added a randomly initialized BiLSTM on top", Sec. 5.1). It recovers SQuAD from 77.8 to 84.9 (+7.1, computed) — a big chunk — but stays 3.0 below the same-data MLM model (87.9) and *hurts* the GLUE tasks (MRPC 77.5 → 75.7). The paper's conclusion: adding right context late and shallow is worth much less than having it in every layer, and a bolt-on is not bidirectional pre-training.

### Q15.4 Does size help, even on tiny tasks? (Table 6, §5.2)
The paper varies $L, H, A$ and reports the mean of 5 random restarts plus the masked-LM perplexity:

| $L$ | $H$ | $A$ | MLM ppl | MNLI | MRPC | SST-2 |
|---|---|---|---:|---:|---:|---:|
| 3 | 768 | 12 | 5.84 | 77.9 | 79.8 | 88.4 |
| 6 | 768 | 12 | 4.68 | 81.9 | 84.8 | 91.3 |
| 12 | 768 | 12 | 3.99 | 84.4 | 86.7 | 92.9 |
| 24 | 1024 | 16 | 3.23 | 86.6 | 87.8 | 93.7 |

(6/768/3-heads also exists: MNLI 80.6.) The striking claim is about MRPC, which has only ~3.6k examples: "larger models lead to a strict accuracy improvement across all four datasets, even for MRPC" (Sec. 5.2). The authors' hypothesis: with a small number of randomly initialised extra parameters, "the task-specific models can benefit from the larger, more expressive pre-trained representations even when downstream task data is very small" — earlier feature-based studies had shown diminishing returns of width/depth; fine-tuning the whole model changed that. **Perplexity** here is $e^{\text{mean cross-entropy}}$ of the masked prediction; lower is better (5.84 → 3.23 down the table).

### Q15.5 Does pre-training need a million steps? (Appendix C.1, Figure 5)
Two questions the appendix answers directly: (1) "Does BERT really need such a large amount of pre-training ...?" — "Yes, BERT-base achieves almost 1.0% additional accuracy on MNLI when trained on 1M steps compared to 500k steps" (C.1). (2) Since MLM only predicts 15% of tokens per batch, is it slower to converge? "The MLM model does converge slightly slower than the LTR model. However, in terms of absolute accuracy the MLM model begins to outperform the LTR model almost immediately" (C.1, Figure 5).

> *Interactive widget `bd-ablation` is in the HTML version.*

---

## 16. BERT vs OpenAI GPT 2018 (slide 21)

### Q16.1 The five differences (Appendix A.4, restated)
"the two methods could be minimally compared" — so the remaining differences are the paper's own list:

| Item | BERT | GPT (2018) |
|---|---|---|
| Attention | bidirectional self-attention | left-context only |
| Pre-training tasks | MLM + NSP | next-word |
| Data | BooksCorpus (800M) + Wikipedia (2,500M) | BooksCorpus (800M) only |
| `[CLS]`/`[SEP]`/segments | learned during pre-training | added only at fine-tuning |
| Batch | 1M steps × 128,000 words | 1M steps × 32,000 words |
| Fine-tuning lr | task-specific, chosen on dev | fixed $5\times10^{-5}$ always |

Slide 21 matches the paper on every row, including the data row — GPT "is trained on the BooksCorpus (800M words)" (A.4); and the batch row is A.4's own numbers. The `[CLS]` row is a quietly important one: GPT cannot *pre-train* a sentence-pair summary because its objective never produces one.

### Q16.2 What does the paper claim the wins are attributable to?
A.4: "The core argument of this work is that the bi-directionality and the two pre-training tasks presented in Section 3.1 account for the majority of the empirical improvements" — with §5.1's ablations as the evidence (Section 15 here). So the slide's comparison table plus the ablation story is the paper's full causal claim: same-ish corpora, same-ish compute, different objective → large gains.

### Q16.3 Which GLUE numbers is the slide quoting?
"80.5" and "72.8" are the official leaderboard numbers (§4.1): "On the official GLUE leaderboard, BERT-large obtains a score of 80.5, compared to OpenAI GPT, which obtains 72.8 as of the date of writing." The Table 1 test average (82.1 / 75.1) is the *different* average explained in Section 11.4. Slide 15 and slide 21 therefore quote different metrics, and neither is wrong.

---

## 17. BERT today: the lineage (slides 22-24)

### Q17.1 The Ettin claim, verified (slide 22)
Ettin (Weller et al., 2025; arXiv 2507.11412) trains paired encoders and decoders of the same sizes (17M, 32M, 68M, 150M, 400M, 1B) on "up to 2 trillion tokens" with the same data and recipe. Verified sentences (paper page, 11 Dec 2026): "a 150M encoder scoring 89.2 compared to the 400M decoder's 88.2" on MNLI (Sec. 4.2); the abstract adds "a 400M encoder outperforms a 1B decoder on MNLI"; decoders excel at generative tasks and the lead "widens as model size increases"; and "adapting a decoder model to encoder tasks (and vice versa) through continued training is subpar". The paper also claims to be "beating ModernBERT as an encoder and Llama 3.2 and SmolLM2 as decoders" with an "open-data" suite. So slide 22's three bullets check out against the paper: encoders win classification/retrieval at equal data; decoders win generation with a widening lead; conversion does not catch up.

### Q17.2 How much is BERT used, really? (slide 23)
The ModernBERT blog (Hugging Face, 19 Dec 2024; *blog, dated*): BERT is "currently the second most downloaded model on the HuggingFace hub, with more than 68 million monthly downloads", and "encoder-only models add up to over a billion downloads per month, nearly three times more than decoder-only models with their 397 million monthly downloads". Use cases named: "retrieval (such as for RAG), classification (such as content moderation), and entity extraction (such as for privacy and regulatory compliance)" (blog). The slide's two extra items — "safety classifiers beside LLMs" and "decision models (Von)" — are the lecture's extensions (lesson 01's arc), *slide-only (unverified)* as blog items (they are the lecture author's view of encoder roles).

### Q17.3 The lineage table, checked (slide 24)

| Model | Year | Change | Verified |
|---|---|---|---|
| BERT | 2018 | MLM + NSP, 512 tokens | this lesson (paper) |
| RoBERTa | 2019 | drop NSP, more data, much larger batches, longer training | RoBERTa paper Sec. 4.2 summary in guide E7; widely documented |
| ModernBERT | 2024 | RoPE-style positions, 8,192-token context, 2T tokens with code, 30% masking, no NSP | ModernBERT paper + blog (verified for guide/chapter) |
| mmBERT | 2025 | multilingual: "pretrained on 3T tokens of multilingual text in over 1800 languages" | mmBERT abstract (verified, 11 Dec 2026) |
| Ettin | 2025 | open data; "beating ModernBERT as an encoder" | Ettin page (verified, 11 Dec 2026) |

The pattern to carry away: **the input format survived, the NSP objective did not, the masking rate went up, the context length grew with positional machinery, and encoders remain the classification/retrieval workhorse.**

---

## 18. Limitations, stated in the paper (slide 25 as summary)

1. **The `[MASK]` mismatch**: pre-training and fine-tuning see different inputs; the 80/10/10 mix mitigates but does not remove it (Sec. 3.1, Table 8 for feature-based settings).
2. **Sparse gradients**: MLM only predicts 15% of tokens per batch, "which suggests that more pre-training steps may be required for the model to converge" (A.1; C.1).
3. **Instability for large models on small datasets**, needing random restarts with dev selection (Sec. 4.1).
4. **C is not ready for reuse**: "not a meaningful sentence representation without fine-tuning" (footnote 6).
5. **512-token cap**, with quadratic attention cost beyond (A.2).
6. **Single-task only**: the reported results do not use multi-task fine-tuning, though the authors saw gains (footnote 14).
7. NSP itself was later retired (RoBERTa, ALBERT, ModernBERT), so its 0.5-3.5-point contributions carry a caveat for anyone copying the recipe today (our reading of §5.1 plus the follow-ups).

**What stays true (the slide's summary, checked):** one encoder, both directions; MLM+NSP on 3.3B words, labels free; tiny heads; bidirectionality is the biggest single gain (SQuAD −10.7 F1 if it is lost); encoders still own classify/retrieve/extract workloads today (Ettin and the download statistics both say so).

---

## Revision bullets

- BERT = bidirectional encoder + MLM + NSP + fine-tuning with one tiny head; base $12\times768\times12$, large $24\times1024\times16$, 109.48M / 335.14M parameters (recounted).
- MLM: pick 15% of WordPiece positions; 80/10/10; per-position probabilities 0.12 / 0.015 / 0.015; $P(\text{visible is corrupted}) = 0.015/0.88 \approx 0.017$; loss only on the chosen 15%.
- 100% `[MASK]` costs 0.9 F1 on frozen NER but nothing on MNLI (Table 8); all-random is the worst pre-training choice (83.6 MNLI).
- NSP: 50/50 IsNext; 2-way head on $C$; model reaches 97-98%; helps QNLI most (−3.5 without it); C is not a sentence embedding (footnote 6); later work dropped the objective.
- Recipe: 256 sequences, 1M steps, 128 tokens for 90% of steps then 512, Adam $10^{-4}$ with 10k warmup and linear decay, dropout 0.1, 4 days on 16/64 TPU chips. "≈ 40 epochs" is nominal (all-512): the real schedule moves about 13 word-passes (recomputed).
- Fine-tuning: batch 16/32, lr $\{5,3,2\}\times10^{-5}$, 2-4 epochs, at most 1 hour; $2\times3\times3 = 18$ search combos.
- Heads: $p=\mathrm{softmax}(CW^{\mathsf{T}})$ with $KH+K$ new parameters (2,307 for MNLI); SQuAD adds $S,E \in \mathbb{R}^H$ and picks $\arg\max_{j\ge i} S\cdot T_i + E\cdot T_j$; SQuAD 2.0 adds $s_{\text{null}} = S\cdot C + E\cdot C$ and threshold $\tau$ on dev; SWAG uses one shared $v$ over $C_k$; NER tags the first sub-token, no CRF.
- Scores: GLUE test averages 75.1 / 79.6 / 82.1 (GPT / base / large), leaderboard 72.8 vs 80.5 (different average, both real); SQuAD v1.1 90.9 dev F1 single, 93.2 test ensemble; SQuAD 2.0 83.1 test F1; SWAG 86.3 (+8.3 over GPT); NER concat-last-4 features 96.1 vs 96.4 fine-tuned.
- Ablations: no-NSP costs up to −3.5 (QNLI), LTR costs −10.1 SQuAD vs no-NSP (−10.7 vs full BiLSTM-style model); BiLSTM patch recovers only part (+7.1) and hurts GLUE; size helps even on 3.6k-example MRPC (Table 6); 500k → 1M steps ≈ +1.0 MNLI (C.1).
- Today: Ettin (150M encoder 89.2 MNLI vs 400M decoder 88.2; 400M enc > 1B dec; conversion subpar); BERT 68M+/month, 2nd on HF (blog, Dec 2024); encoders >1B/month vs 397M decoders; RoBERTa → ModernBERT → mmBERT → Ettin line.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / source says | Status |
|---|---|---|---|
| Base/large specs | 12/768/12 = 110M; 24/1024/16 = 340M | Sec. 3: same numbers; recounted 109,482,240 / 335,141,888 | confirmed (rounded totals) |
| Vocabulary | (implicit 30,522 widgets) | paper text "30,000"; `config.json` `vocab_size: 30522` (checked 11 Dec 2026) | checkpoint value confirmed; paper rounds |
| Pre-training batch | "256 sequences (128,000 tokens)" | A.2 prints 128,000; exact $256\times512 = 131{,}072$ | confirmed with rounding note |
| "about 40 epochs" | slide 11 | A.2's own figure; the 90/10 schedule gives ≈ 12.9 word-passes (recomputed); batch size in the 128-phase not stated (guide E5) | paper's nominal claim; slide inherits |
| 90/10 length schedule | slide 11 | A.2 confirmed; README echoes 90k/10k steps | confirmed |
| TPU chips and days | 16/64 chips, 4 days | A.2: 4 / 16 Cloud TPUs, 4 days | confirmed |
| Fine-tuning lr list | 5e-5, 3e-5, 2e-5 | A.3 exactly; §4.1 GLUE also allowed 4e-5 | confirmed (GLUE grid wider) |
| GLUE averages | 75.1 / 79.6 / 82.1 | Table 1 test; means recomputed (75.13 / 79.60 / 82.08) | confirmed |
| Leaderboard 80.5 vs 72.8 | slides 21 | §4.1 leaderboard; different average from Table 1 (WNLI excluded; per-task metric averaging per the GLUE paper) | both real, different metric |
| SQuAD "only S, E" | slide 16 | Sec. 4.2: "only a start vector and an end vector" | confirmed |
| 90.9 F1 (dev, single) | slide 16 | Table 2 BERT-large single dev | confirmed |
| SQuAD 2.0 +5.1 | slide 17 | Table 3 and abstract | confirmed |
| SWAG 86.3 / 78.0 / 88.0 | slide 18 | Table 4 | confirmed |
| NER 96.1, 0.3 below | slide 19 | Table 7 (concat last four 96.1 vs 96.4 fine-tuned base) | confirmed |
| Ablation numbers, −10.7 | slide 20 | Table 5 recomputed (88.5−77.8) | confirmed |
| BERT vs GPT rows | slide 21 | A.4 list confirmed row by row | confirmed |
| 150M > 400M decoder on MNLI | slide 22 | Ettin p. (arXiv 2507.11412): 89.2 vs 88.2 | confirmed |
| 68M / 2nd / >1B vs 397M | slide 23 | HF ModernBERT blog, 19 Dec 2024 | confirmed (*blog, dated*) |
| Safety classifiers, Von | slide 23 | not in the blog or paper | *slide-only (unverified)* |
| mmBERT 1,800+ languages, 3T tokens | slide 24 | mmBERT abstract (checked 11 Dec 2026) | confirmed |
| Ettin "beats ModernBERT", open data | slide 24 | Ettin page: "beating ModernBERT as an encoder"; "open-source all artifacts" | confirmed |
| Toy examples (slides 8, 9, 10, 16, 17, 18, 19) | written for lecture | structure matches A.1, Fig. 2, Fig. 4 and §4; numbers recomputed in the test | confirmed as illustrations |

Every derived number in this lesson (parameters, MLM percentages, token counts, epochs, Table 1 means, head sizes, ablation deltas, Table 7 gaps, span toy, leaderboard gap) was recomputed in Python and re-verified in `wtest/dwtest_bertindepth.js`. The SQuAD toy vectors reuse the verified guide example; the leaderboard-vs-Table-1 reconciliation beyond the two documented differences could not be verified (GLUE server arithmetic is not published in the paper).
