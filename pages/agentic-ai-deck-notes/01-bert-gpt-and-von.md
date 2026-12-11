# From BERT to Jev-like models: a question-driven lesson

Deck: `slides/bert-and-jev_bert-gpt-and-von.pdf` (33 slides). Main sources: the **BERT paper** (Devlin et al. 2018, arXiv 1810.04805), the **GPT-2 paper** (Radford et al. 2019), the **SWAG paper** (Zellers et al. 2018), the **ModernBERT paper** (Warner et al. 2024), the **RoFormer/RoPE paper** (Su et al.), and, where those papers are silent, the papers and pages named at the point of use.
Rule: the papers decide what is true. The slides only decide the order of study. A number found only in the slides is marked *slide-only (unverified)*.
How to use this page: read the flow map, then read each section. Each section starts with the questions a first-time reader asks, and answers them from the paper. The boxes with sliders and buttons are interactive (open the HTML version).

---

## 0. The flow of the deck

The deck has one goal: **a small model that picks one answer from a list of options written inside the request** (a "typed decision"), instead of writing free text.
It gets there in four steps.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. Predict a word</text><text x="105" y="82">BERT fills a blank</text><text x="105" y="100">GPT writes the next word</text><text x="105" y="118">menu = whole vocabulary</text>
<text x="325" y="62" font-weight="bold">2. Pick a class</text><text x="325" y="82">BERT classifier head</text><text x="325" y="100">one weight row per label</text><text x="325" y="118">menu = fixed labels</text>
<text x="545" y="62" font-weight="bold">3. Pick an option</text><text x="545" y="82">BERT multiple choice (SWAG)</text><text x="545" y="100">one shared scoring vector</text><text x="545" y="118">cost = K encoder passes</text>
<text x="760" y="62" font-weight="bold">4. Von</text><text x="760" y="82">all options in one input</text><text x="760" y="100">block mask + position reset</text><text x="760" y="118">cost = about 1 pass</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Each step fixes the limit of the step before it: fixed menu, then K passes, then the context cannot adapt per option.</text>
</svg>

**What each slide is for** (so you know where to spend time):

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2-3 (attention direction, architecture), 4 (input), 5 (masked words), 6 (sentence pairs), 7 (next token), 10-11 (heads), 15 (classify), 17-18 (typed decision), 19-20 (SWAG, BERT multiple choice), 22 (cost), 23-26 (Von design), 29-30 (question types, training) | full sections with questions |
| EXAMPLE (toy numbers) | 8, 12, 13, 16, 21, 27 | "Try it" blocks inside the matching section |
| COMPARE (restates) | 9, 14, 28, 31, 32 | one table each |
| REFERENCE | 1 (title), 33 (reading list) | reading list at the end |

### Background box: words you need first

- **Token**: a small piece of text (a word, part of a word, or punctuation) that the model treats as one unit.
- **Vector / embedding**: a list of numbers that stands for something. An **embedding table** is a grid of learned numbers with one row per item (for example one row per token). "Embedding a token" means looking up its row.
- **Parameters**: the learned numbers inside the model (all the tables and matrices).
- **Pre-training**: first training on a huge amount of plain text with a simple self-made task (no human labels). **Fine-tuning**: then training the same model a little more on one small labelled task.
- **Downstream task**: the real job you care about after pre-training, such as "is this review positive?" or "answer this question". "Downstream" means "later in the pipeline".
- **Head**: a small extra layer on top of the model that turns its vectors into the answer a task needs.
- **Logit**: a raw score for one candidate. **Softmax** turns a list of logits into probabilities that add to 1: $p_j = e^{z_j}/\sum_k e^{z_k}$.
- **Ablation**: an experiment that removes or changes one part of a method to see how much that part matters.

---

## 1. What is inside BERT-base and GPT-2 small? (slides 2-3)

The slide table lists "layers 12, hidden size 768, heads 12" and stops. Here is what those words mean.

### Q1.1 What does the model look like from the outside?
It takes a list of tokens and returns **one vector per token**. Each vector has $H$ numbers ($H=768$ here). Inside, the same block is repeated $L$ times (12 times).

<svg viewBox="0 0 760 300" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<g text-anchor="middle">
<rect x="40" y="250" width="200" height="34" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="140" y="272">tokens (ids)</text>
<rect x="40" y="200" width="200" height="34" rx="6" fill="#fff4e0" stroke="#e8890c"/><text x="140" y="222">token + segment + position</text>
<rect x="40" y="40" width="200" height="140" rx="8" fill="#f1f3f5" stroke="#555"/><text x="140" y="60" font-weight="bold">Block x L (12)</text>
<rect x="55" y="70" width="170" height="26" rx="5" fill="#e6f7ea" stroke="#2b8a3e"/><text x="140" y="88">self-attention (A=12 heads)</text>
<rect x="55" y="100" width="170" height="22" rx="5" fill="#fff" stroke="#999"/><text x="140" y="116">add and normalise</text>
<rect x="55" y="126" width="170" height="26" rx="5" fill="#e6f7ea" stroke="#2b8a3e"/><text x="140" y="144">feed-forward (H to 4H to H)</text>
<rect x="55" y="156" width="170" height="20" rx="5" fill="#fff" stroke="#999"/><text x="140" y="170">add and normalise</text>
<rect x="40" y="6" width="200" height="26" rx="6" fill="#f3e8ff" stroke="#7048e8"/><text x="140" y="24">one vector per token (H=768)</text>
</g>
<g stroke="#555" fill="none"><path d="M140,250 L140,236"/><path d="M140,200 L140,182"/><path d="M140,40 L140,34"/></g>
<g font-size="13" fill="#222">
<text x="300" y="60" font-weight="bold">BERT-base: encoder, reads both ways</text>
<text x="300" y="80">L=12, H=768, A=12, feed-forward 4H=3072</text>
<text x="300" y="100">normalise AFTER each sub-layer ("post-LN")</text>
<text x="300" y="120">vocabulary: WordPiece, 30,000 (paper); checkpoint 30,522</text>
<text x="300" y="150" font-weight="bold">GPT-2 small: decoder, reads left only</text>
<text x="300" y="170">L=12, H=768 (paper Table 2); 12 heads</text>
<text x="300" y="190">normalise BEFORE each sub-layer ("pre-LN"), plus one final LayerNorm</text>
<text x="300" y="210">vocabulary: byte-level BPE, 50,257; context 1,024</text>
<text x="300" y="240" fill="#666">Same shape of block; the differences sit in the mask, the input and the normalisation.</text>
</g>
</svg>

Paper sources:

- BERT, Sec. 3 "Model Architecture": "multi-layer bidirectional Transformer encoder". It defines $L$ = layers, $H$ = hidden size, $A$ = heads. BERT-base is $L=12, H=768, A=12$, 110M parameters. Footnote 3: the feed-forward size is always $4H$ (3,072 for $H=768$).
- BERT, Sec. 3: "BERT-base was chosen to have the same model size as OpenAI GPT for comparison purposes." This is why the slide compares it with a GPT model.
- GPT-2, Table 2: the smallest model has 12 layers and $d_{model}=768$.

### Q1.2 What do the three numbers mean?

- **$L$ (layers)**: how many times the block repeats. Each repeat lets every token refine its vector using the other tokens. More layers means deeper reasoning.
- **$H$ (hidden size)**: how many numbers describe one token at every layer.
- **$A$ (heads)**: **self-attention** is the step where each token reads from the others: it compares itself to every allowed token, turns the scores into weights with softmax, and takes a weighted mix of their vectors. One **head** is one such comparison. $A=12$ heads run side by side, each on a slice of width $H/A=64$, so different heads can track different relations (for example "which noun does this verb belong to").

### Q1.3 Where do 110M and 124M parameters come from?
Count the learned numbers. For one Transformer block (width $H$, feed-forward $4H$):

| Part | Count |
|---|---|
| attention: four $H\times H$ matrices (query, key, value, output) plus biases | $4H^2+4H$ |
| feed-forward: $H\to 4H$ and $4H\to H$, plus biases | $8H^2+5H$ |
| two LayerNorms (scale and shift each) | $4H$ |
| **one block** | $12H^2+13H$ |

For $H=768$ one block has $7{,}087{,}872$ parameters, so 12 blocks have $85{,}054{,}464$.
Then add the tables that sit outside the blocks:

- **BERT-base:** token table $30522\times768=23{,}440{,}896$, position table $512\times768$, segment table $2\times768$, embedding LayerNorm, and a pooler ($H^2+H$). Total **109,482,240** (about 110M, the paper's round number).
- **GPT-2 small:** token table $50257\times768=38{,}597{,}376$, position table $1024\times768$, final LayerNorm. Total **124,439,808** (about 124M).

The blocks are identical in size. The 14M difference comes almost only from the larger vocabulary (50,257 against 30,522). So "same size" in the slide means the same blocks, not the same total.
The GPT-2 paper's Table 2 calls the small model "117M". The released model has 124M, which is what the count above gives. The slide uses the released number. (Slide-only vs paper: the paper's 117M is an earlier count, kept in the paper's table.)

> *Interactive widget `param-count` is in the HTML version.*

### Q1.4 What is the difference between an encoder and a decoder? (slide 2)
Self-attention needs a rule about **who may read whom**. That rule is the **attention mask**, a grid of 1 (allowed) and 0 (blocked).

- **Encoder (BERT):** every token may read every token. Bidirectional.
- **Decoder (GPT):** a token may read only itself and earlier tokens. Causal.
BERT paper, footnote 4: the bidirectional version "is often referred to as a Transformer encoder", the left-context-only version "a Transformer decoder since it can be used for text generation".

> *Interactive widget `bert-gpt-mask` is in the HTML version.*

**Why must GPT block the future?** GPT is trained to predict the next token. If "cat" could read "sat" it would copy the answer and learn nothing. The BERT paper states the same problem for bidirectional models (Sec. 3.1): "bidirectional conditioning would allow each word to indirectly see itself". BERT solves it differently: it hides the target in the input (Section 3 below).

### Q1.5 The slide says "only the mask differs". Is that true?
No. It is a teaching simplification. Differences stated in the papers:

| Item | BERT | GPT-2 | Source |
|---|---|---|---|
| Attention | both directions | left only | BERT Sec. 3 fn. 4 |
| LayerNorm | after each sub-layer (original Transformer) | moved to the input of each sub-block, plus one extra at the end | GPT-2 Sec. 2.3 |
| Vocabulary | WordPiece, 30,000 in the paper (30,522 in the checkpoint) | byte-level BPE, 50,257 | BERT Sec. 3; GPT-2 Sec. 2.2-2.3 |
| Context length | 512 | 1,024 | GPT-2 Sec. 2.3 (BERT: guide chapter 11) |
| Segment embedding | yes (A or B) | no | BERT Sec. 3 |
| Training data | BooksCorpus 800M words + Wikipedia 2,500M words | WebText: slightly over 8M documents, 40 GB (Reddit links with at least 3 karma; Wikipedia removed) | BERT Sec. 3.1; GPT-2 Sec. 2.1 |

**Takeaway:** same block, different mask, different input rules, different training task. Reading direction decides what the model is good at: BERT builds vectors for understanding, GPT writes text.

---

## 2. How does BERT read its input? (slide 4)

The slide shows $x_i=\text{token\_emb}+\text{segment\_emb}+\text{position\_emb}$. Three questions come first.

### Q2.1 What is a token here? What is WordPiece? What is `##ing`?
Words are too many to give each its own row (new and rare words would be unknown). Letters are too few (sequences get very long). **WordPiece** splits text into **subword pieces** from a vocabulary learned from data. Common words stay whole; rare words split into known pieces. A `##` prefix means "this piece continues the previous piece": `playing` becomes `play` + `##ing`.
BERT uses "WordPiece embeddings (Wu et al., 2016) with a 30,000 token vocabulary" (Sec. 3). The WordPiece source (Wu et al. 2016, Sec. 4.1) says subword units handle rare words and give "a good balance" between characters and words. (The released checkpoint has 30,522 entries because it adds special tokens and extras; the slide uses 30,522.)

### Q2.2 What is a token embedding?
A model needs numbers. The **token embedding table** has one row of $H$ numbers for every vocabulary entry. "Look up the token" means "copy its row". The rows start random and are **learned** during training, so tokens used in similar ways end up with similar rows.

### Q2.3 Why do we also need a position embedding?
Self-attention treats its inputs as an unordered set: it only compares vectors, so "dog bites man" and "man bites dog" would look the same. A **position embedding** adds a learned row for "slot 0, slot 1, ..." so the model knows the order. BERT has one row per slot, up to 512 slots (released model).

### Q2.4 Why do we also need a segment embedding?
BERT inputs can hold **two** pieces of text (sentence A and sentence B). Paper Sec. 3: "We differentiate the sentences in two ways. First, we separate them with a special token ([SEP]). Second, we add a learned embedding to every token indicating whether it belongs to sentence A or sentence B." So there are two segment rows (A and B), added to every token of that sentence.

### Q2.5 Why add the three vectors instead of joining them?
The paper only says: "its input representation is constructed by summing the corresponding token, segment, and position embeddings" (Sec. 3, Fig. 2). Our explanation (not from the paper): adding keeps the width at $H$, so every later layer keeps the same size. Joining the vectors end to end would make them 3 times wider. The model can still separate the three parts because each part is learned in its own table.

### Q2.6 What are `[CLS]` and `[SEP]`?

- `[CLS]` (classification): always the **first** token. Its final vector $C\in\mathbb{R}^H$ is "the aggregate sequence representation for classification tasks" (Sec. 3). Because it sits in every sequence and attends to all tokens, the model can learn to gather a summary of the whole input there.
- `[SEP]` (separator): marks the end of sentence A, and the end of the whole input.
- Notation: $E$ = input embedding; $C$ = final vector at `[CLS]`; $T_i$ = final vector of token $i$ (Fig. 1).

> *Interactive widget `input-packer` is in the HTML version.*
> *Interactive widget `embedding-sum` is in the HTML version.*

**Takeaway:** the input vector answers three questions at once: *which token*, *which sentence*, *which slot*.

---

## 3. Pre-training task 1: filling in masked words (slide 5, with toy slides 8 and 12)

### Q3.1 Why mask words? Why not just predict the next word like GPT?
A left-to-right model sees only half the sentence. BERT wants vectors that use **both** sides ("a deep bidirectional model is strictly more powerful", Sec. 3.1). But if every token may read every token, the target word is visible, and the model "could trivially predict the target word". The fix: **hide some input tokens and predict them**. The paper calls it a masked LM (MLM) and notes it is also called a **Cloze task** (Taylor 1953), the "fill in the blank" test: *She put the ___ in the oven* gives *cake*, using words on both sides.

### Q3.2 How exactly does the corruption work? Why 15%?

- The data generator picks **15% of the token positions** at random as targets (Sec. 3.1).
- For each chosen position it does one of three things: **80%** replace with `[MASK]`, **10%** replace with a random token, **10%** leave unchanged.
- The final vector $T_i$ at that position predicts the **original** token with a cross-entropy loss over the whole vocabulary. Only chosen positions count: "we only predict the masked words rather than reconstructing the entire input".
- The paper gives no reason for 15%. ModernBERT's paper (Sec. 2.2) states "the original rate of 15 percent has since been shown to be sub-optimal" (citing Wettig et al. 2023) and uses **30%**.

Software note: libraries store "ignore this position" as the label `-100`. It is a code, not a token, a reward or a probability.

> *Interactive widget `mlm-mask` is in the HTML version.*

### Q3.3 What is a "downstream task", and what is the mismatch?
After pre-training, the model is fine-tuned on a real **downstream task**, such as sentiment, question answering or tagging. Those inputs are normal text. They **never contain `[MASK]`**. The paper says (Sec. 3.1): "a downside is that we are creating a mismatch between pre-training and fine-tuning, since the [MASK] token does not appear during fine-tuning." If the model only ever saw `[MASK]` while learning, it could learn habits that only work at `[MASK]` positions.

### Q3.4 Why 80/10/10? What do the random and unchanged cases do?
They reduce the mismatch.

- **10% random token:** at a chosen position the model sees a real-looking but **wrong** word. So it cannot trust any visible word; it must check each one against its context. That trains a good vector at every position, not only at `[MASK]`.
- **10% unchanged:** at a chosen position the model sees the **correct** word and still has to predict it. So seeing a normal word does not mean "nothing to do"; it also keeps the vector close to the real word's meaning.
- Cost: only 1.5% of all tokens are randomly replaced (10% of 15%), which "does not seem to harm the model's language understanding capability" (Appendix A.1).

With the mix 80/10/10, a visible word is wrong with probability $0.015/0.88\approx 1.7\%$ (each position is a visible-wrong word 1.5% of the time, and visible at all $1-0.12=88\%$ of the time).

> *Interactive widget `mlm-8010` is in the HTML version.*

### Q3.5 What does the paper's ablation (Appendix C.2, Table 8) show?
It trains with different mixes (MASK / SAME / RND) and reports dev results for MNLI (fine-tuned) and NER (fine-tuned, and feature-based, where BERT is frozen and its vectors are fed to another model).

| MASK | SAME | RND | MNLI | NER fine-tune | NER feature-based |
|---:|---:|---:|---:|---:|---:|
| 80% | 10% | 10% | 84.2 | 95.4 | 94.9 |
| 100% | 0% | 0% | 84.3 | 94.9 | 94.0 |
| 80% | 0% | 20% | 84.1 | 95.2 | 94.6 |
| 80% | 20% | 0% | 84.4 | 95.2 | 94.7 |
| 0% | 20% | 80% | 83.7 | 94.8 | 94.6 |
| 0% | 0% | 100% | 83.6 | 94.9 | 94.6 |

How to read it honestly:

- The authors say fine-tuning is "surprisingly robust to different masking strategies". The MNLI numbers differ by under one point; even all-`[MASK]` scores 84.3.
- The mismatch **does** show where the model cannot adapt: with 100% `[MASK]`, feature-based NER falls from 94.9 to 94.0.
- "Using only the RND strategy performs much worse than our strategy as well": MNLI 83.6.
- So 80/10/10 is a safe compromise, not a large measured win. (An earlier version of this note said the ablation "supports" the mix more strongly than the table shows. This is the corrected reading.)

### Q3.6 Try the toy numbers (slide 12)
Take the contextual vector at `[MASK]`: $h'=[0.2,\,1.0,\,0.8]$. A 4-word toy vocabulary has embedding rows: the $[1,0,0]$, cute $[0,1,0]$, hairy $[0,1,1]$, apple $[1,0,1]$. The score of a word is the dot product of its row with $h'$.

| Word | Score | Probability |
|---|---:|---:|
| the | 0.2 | 0.096 |
| cute | 1.0 | 0.214 |
| hairy | 1.8 | 0.476 |
| apple | 1.0 | 0.214 |

If the true word is hairy the loss is $-\ln 0.476=0.742$. Training lowers this loss by changing the weights. Real vectors have 768 numbers, and their coordinates have no names like "hairiness".

**Takeaway:** MLM hides targets so the model can read both sides; 80/10/10 keeps the model from only learning at `[MASK]`; the loss counts only the chosen 15%.

---

## 4. Pre-training task 2: does B follow A? (slide 6)

### Q4.1 Why does BERT use two sentences at all?
Paper Sec. 3.1: "Many important downstream tasks such as Question Answering (QA) and Natural Language Inference (NLI) are based on understanding the relationship between two sentences, which is not directly captured by language modeling." In QA the input is a question and a passage; in NLI it is a premise and a hypothesis. A model that only practised single-sentence blanks never practised **relating two texts**.
A "sentence" here can be any span of text, not a real sentence (Sec. 3).

### Q4.2 Why put both in one input with `[SEP]` and segment embeddings, instead of reading them separately?
Earlier systems encoded each text alone and then compared them with a separate cross-attention step. BERT's Sec. 3.2: it "uses the self-attention mechanism to unify these two stages, as encoding a concatenated text pair with self-attention effectively includes bidirectional cross attention between two sentences."
In plain words: when A and B sit in one sequence, every token of A can read every token of B (and the reverse) in every layer. `[SEP]` and the A/B segment vectors tell the model where one text ends, so it can still tell them apart.
The same layout is reused in fine-tuning: pairs in paraphrasing, hypothesis-premise pairs in entailment, question-passage pairs in QA, and "a degenerate text-∅ pair" for single-text tasks (Sec. 3.2).

### Q4.3 How are the training examples made, and where is the answer read?
Sec. 3.1: for each example, "50% of the time B is the actual next sentence that follows A (labeled as IsNext), and 50% of the time it is a random sentence from the corpus (labeled as NotNext)." The vector $C$ at `[CLS]` goes to a 2-way classifier. The labels cost nothing: any text corpus can supply both kinds. The paper reports the final model reaches 97-98% on this task (footnote 5).
Two cautions from the paper: NSP **classifies** a given pair; it does not write the next sentence. And "C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP" (footnote 6).

> *Interactive widget `input-packer` is in the HTML version.*

### Q4.4 Did it help?
Sec. 5.1, Table 5 (BERT-base, dev set), removing NSP:

| Variant | MNLI | QNLI | MRPC | SST-2 | SQuAD F1 |
|---|---:|---:|---:|---:|---:|
| BERT-base | 84.4 | 88.4 | 86.7 | 92.7 | 88.5 |
| No NSP | 83.9 | 84.9 | 86.5 | 92.6 | 87.9 |
| Left-to-right, no NSP | 82.1 | 84.3 | 77.5 | 92.1 | 77.8 |

The authors conclude that removing NSP "hurts performance significantly on QNLI, MNLI, and SQuAD 1.1" (QNLI drops 3.5 points). The last row also supports the bidirectional idea: a left-to-right model drops 10 points on SQuAD.

### Q4.5 Is NSP still used? (a later view)

- **RoBERTa** (Liu et al. 2019, Sec. 4.2): "removing the NSP loss matches or slightly improves downstream task performance". It also notes BERT may have "only removed the loss term while still retaining the segment-pair input format".
- **ALBERT** (Lan et al. 2019, Sec. 3.1): NSP "conflates topic prediction and coherence prediction in a single task"; topic prediction is easier. Its fix is Sentence Order Prediction (two consecutive segments, with the order swapped for negatives).
- **ModernBERT** (Sec. 2.2): "We remove the Next-Sentence Prediction objective which introduces noticeable overhead for no performance improvement."
**Takeaway:** the idea of **packing two texts into one input with `[SEP]`** is lasting; the NSP training task is not.

---

## 5. The GPT side: only what is new (slides 7, 9, 13, 14)

### Q5.1 What exactly is GPT trained to do?
GPT-2 Sec. 2 writes language modelling as a product of conditional probabilities:
$$p(x)=\prod_{i=1}^{n}p(s_i\mid s_1,\dots,s_{i-1})$$
(the paper prints the index as $s_n$ inside the product; $s_i$ is the intended form). Each next token is predicted from everything before it, so the mask must block the future. The paper says this form "allows for tractable sampling from and estimation of $p(x)$".

### Q5.2 Why is training parallel but writing one token at a time?
Training text is known, so all positions can be computed at once, each behind the causal mask: input "The cat sat on the" has targets "cat sat on the mat" (labels = inputs shifted left by one).
Generation has no known future. The model must choose a token, append it, and run again. Implementations store earlier attention keys and values (a **KV cache**) so they do not recompute the whole prefix every time. (The KV cache is a standard implementation technique; it is not described in the papers used here.)

### Q5.3 Try the numbers (slide 13)
Rows of $E$: Paris $[1,0,0]$, London $[0,1,0]$, "." $[0,0,1]$, end $[-1,-1,0]$. At each step the logits are $E\,g_t$.

| Step | $g_t$ | Logits (Paris, London, ".", end) | Choice |
|---|---|---|---|
| 1 | [1.2, 0.3, -0.5] | 1.2, 0.3, -0.5, -1.5 | Paris (0.604) |
| 2 | [-0.4, -0.2, 1.4] | -0.4, -0.2, 1.4, 0.6 | "." (0.551) |
| 3 | [-0.9, -0.8, 0.1] | -0.9, -0.8, 0.1, 1.7 | end (0.736) |

Picking the highest probability each time is **greedy decoding**. (Sampling methods are in guide chapter 15.) BERT, in contrast, fills all `[MASK]` positions in one pass, independently of each other.

**Takeaway:** same decoder block, but the objective forces left-to-right reading and one-token-at-a-time generation.

---

## 6. The last layer: heads, logits and fixed menus (slides 10, 11, 15, 16)

### Q6.1 What is a "head", and what do the slide equations mean?
The Transformer outputs a vector per token. A **head** converts those vectors into what a task needs.

| Head | Equation | Meaning |
|---|---|---|
| BERT masked LM | logits $=E h'+b$ | score every vocabulary word at a `[MASK]` position |
| BERT classifier | $p=\text{softmax}(WC)$ | one score per class from the `[CLS]` vector |
| BERT multiple choice | $s_k=v\cdot C_k$ | one score per option |
| GPT-2 | logits$_t=E\cdot\text{LN}_f(h_t)$ | score every vocabulary word for the next token |

Here $h'=\text{LayerNorm}(\text{GELU}(W_th+b_t))$ is one extra small layer before the vocabulary scores (BERT Sec. 3.1 shows the output as "a standard LM" softmax over the vocabulary). $E$ is the token embedding table.

### Q6.2 What are "tied embeddings"? Why is it "a fixed menu"?
The same table $E$ that **looks up** a token's vector at the input is reused to **score** tokens at the output: the score of word $v$ is the dot product $z_v=e_v\cdot h$ of its row with the contextual vector. This sharing is called **weight tying** (introduced by Press and Wolf 2017; the slide states BERT and GPT-2 both do it).
The menu is fixed because there is exactly one row per vocabulary word: you can only choose among the words the table already has. At inference the table does not change; only $h$ does.

### Q6.3 What are the BERT fine-tuning patterns, and why does each read what it reads?
Paper Sec. 3.2 and Fig. 4: "the token representations are fed into an output layer for token-level tasks, such as sequence tagging or question answering, and the [CLS] representation is fed into an output layer for classification". That gives the four patterns of Fig. 4, plus the multiple-choice case of Sec. 4.4 (Section 7 below).

> *Interactive widget `four-patterns` is in the HTML version.*

| Pattern | Task | What the head reads |
|---|---|---|
| A. sentence pair | entailment, paraphrase | $C$ |
| B. single sentence | sentiment | $C$ |
| C. question and passage | span answer (SQuAD) | each passage vector $T_i$ (start and end scores) |
| D. single sentence | tagging (NER) | each $T_i$ |

**Rule to remember:** one label for the whole input means use $C$; one label per token (or a span) means use the vectors $T_i$.
Fine-tuning updates **all** parameters, with "minimal difference between the pre-trained architecture and the final downstream architecture" (Sec. 3). Fine-tuning is cheap: at most one hour on a single Cloud TPU for the paper's results (Sec. 3.2).

### Q6.4 How do BERT and GPT each classify a review? (slides 15-16)

- **BERT:** `[CLS] review [SEP]`, take $C$, then $p=\text{softmax}(WC)$ with one row of $W$ per class, trained on labelled reviews.
- **GPT:** write a prompt ("Review: ... Sentiment:") and compare the logits of the words "positive" and "negative". No new head is needed, but prompt wording and multi-token answers matter.
Toy: $C=[0.9,-0.6,0.3]$, $W$ rows negative $[1,-1,0]$ and positive $[-1,1,0]$. Negative score $=0.9+0.6=1.5$, positive $=-1.5$, so softmax gives **0.953 / 0.047**.
Why a fixed menu? The label set is baked into the rows of $W$. Typing a new class name does not create a trained row. This is the problem that Section 7 addresses.

---

## 7. Choosing among options: SWAG and BERT multiple choice (slides 17-22)

### Q7.1 What is a "typed decision", and why do we want one? (slides 17-18)
A request contains a state, a question and a list of options. The answer must be **one of the options**, with probabilities. Example: options billing / shipping / technical give 0.786 / 0.039 / 0.175. "No text" means no free text is generated. Agents often need such small, safe choices (pick a team, a tool, a category). BERT and GPT choose from a menu fixed at training time; a "Jev-like" model chooses from a menu **written in the request**.

### Q7.2 What is SWAG? (slide 19)
SWAG (Zellers et al. 2018) is a test of commonsense about what happens next. It has **113k multiple-choice questions** (73k train, 20k validation, 20k test) built from pairs of consecutive video captions (ActivityNet Captions and the LSMDC movie descriptions). The second caption is split into a noun and verb phrase; each question has one human-verified gold ending and 3 distractors.
The wrong endings are generated by a language model and filtered with **Adversarial Filtering**: classifiers hunt for patterns that give away the wrong answers, and the dataset is rebuilt to remove them, so a model cannot win by style alone. Humans score about 88% (the paper's abstract).
Example (slide): *On stage, a woman takes a seat at the piano. She ...* with the correct ending "nervously sets her fingers on the keys."

| System | SWAG test accuracy | Source |
|---|---:|---|
| OpenAI GPT (the 2018 model, not GPT-2) | 78.0% | BERT Table 4 |
| BERT-large | 86.3% | BERT Table 4 |
| Human, 5 annotations | 88.0% | BERT Table 4, from the SWAG paper |
| Human, expert | 85.0% | BERT Table 4 |

### Q7.3 How does BERT score the endings, and why can $K$ change? (slides 20-21)
Build one input per ending $k$: `[CLS] context [SEP] ending_k [SEP]`. Run BERT, take $C_k$, and score it with **one shared vector $v$**:
$$s_k=v\cdot C_k,\qquad p=\text{softmax}(s_1,\dots,s_K)$$
Paper Sec. 4.4: "The only task-specific parameters introduced is a vector". Because $v$ does not depend on which ending it scores, the number of options $K$ can be 4 or 10. (A classifier head cannot do this: it has one row per fixed label.)
Toy: $v=[1,0.5,-1]$.

| Ending | $C_k$ | Score $v\cdot C_k$ | Probability |
|---|---|---:|---:|
| bench | [0.1, 0.2, 0.6] | -0.4 | 0.124 |
| smiles | [0.3, 0.4, 0.5] | 0.0 | 0.185 |
| crowd | [0.2, -0.2, 0.4] | -0.3 | 0.137 |
| keys | [0.9, 0.6, 0.1] | 1.1 | 0.555 |

### Q7.4 What is the cost? Why can the context not be shared? (slide 22)
The context is repeated in every input, so $K$ inputs mean $K$ passes. Worse, BERT is bidirectional: in input $k$ the context tokens **read the ending**. The vector of "piano" differs next to "bench" and next to "keys". So the context cannot be computed once and reused.
Token count for a 500-token context and 10 options of 5 tokens: BERT $10\times(500+5)=5{,}050$; Von $500+10\times(5+1)=560$. Ratio about 9.0. This counts tokens only; it is not a measured speed-up.

> *Interactive widget `mc-cost` is in the HTML version.*

**Takeaway:** a shared scoring vector gives any $K$, but pays $K$ encoder passes. Von's job is to keep "any $K$" and remove the repeated context.

---

## 8. Von: all options in one pass (slides 23-31)

Source status: the deck describes Von (a public decision model built on ModernBERT-large). The design below follows the slides; **Von's own numbers could not be checked** (see the box at the end). The background technology is checked against the ModernBERT and RoPE papers.

### Q8.1 What is ModernBERT, and why is it the backbone? (slide 23)
A **backbone** is the main network; the head sits on top. ModernBERT (Warner et al. 2024) is a newer encoder. From its paper: rotary position embeddings (RoPE) instead of absolute ones; GeGLU activations; pre-normalisation; no bias terms in most layers; layers that alternate between global attention (every third layer) and a local 128-token window; native 8,192-token context; vocabulary 50,368; **149M** (base) and **395M** (large) parameters; trained on **2 trillion tokens**; masking rate **30%**; no next-sentence prediction. Von uses the large one (395M).

### Q8.2 What is RoPE, and why does it matter for Von? (slide 25)
Old BERT adds a learned vector per slot (Section 2). **RoPE** (RoFormer paper) instead "encodes the absolute position with a rotation matrix" and puts "explicit relative position dependency in self-attention". In plain words: the attention score between two tokens depends on how **far apart** they are, and the paper shows the dependency decays as distance grows. So if an option sits farther from the context, the model can treat it differently, just because of its slot.

### Q8.3 What are Von's three changes?

1. **Pack all options in one input (slide 23).** `context [SEP] [MASK] billing [MASK] shipping [MASK] technical`. The vector at each `[MASK]` is read out as the score carrier for the option after it. This `[MASK]` is an **option marker**, not the BERT fill-in-the-blank task. The slide says the marker was chosen because it learned to gather context during pre-training.
2. **A block attention mask (slide 24).** The context reads only the context. Each option block reads the context and itself. Options never read each other. *Why it matters:* if the context could read options, option A would change the context and the changed context would change option B. Then the context could not be computed once. The price: the context cannot adapt to each option (the "piano" example).
3. **Reset position IDs (slide 25).** Every option block starts at the same position number, so an option does not score differently because it came third. With RoPE, distance would otherwise change scores.

> *Interactive widget `von-mask` is in the HTML version.*

Qualification: order invariance covers **permutations of the same options**. Adding or removing an option still changes everyone's probability, because the softmax divides by the sum over all options.
Slide-only (unverified): "shuffling flipped 49.5% of answers in v1.1, 0 in v1.2".

### Q8.4 How does Von turn markers into probabilities? (slides 26-27)
A small shared network (the same one for every marker) maps each marker vector $h_k$ (1024 numbers) to one score: LayerNorm, linear 1024 to 512, GELU, LayerNorm, linear 512 to 1. Then $p=\text{softmax}(z/T)$ with temperature $T$.
Toy: scorer vector $w_2=[1,-0.5,0.5]$.

| Option | $u_k$ | Score | Probability |
|---|---|---:|---:|
| billing | [1.5, -0.6, 0.4] | 2.0 | 0.786 |
| shipping | [-0.7, 0.6, 0.0] | -1.0 | 0.039 |
| technical | [0.3, 0.2, 0.6] | 0.5 | 0.175 |

Temperature never changes the ranking; it only sharpens ($T<1$) or flattens ($T>1$) the probabilities. With scores 2.0, -1.0, 0.5: $T=0.5$ gives 0.950 / 0.002 / 0.047; $T=2$ gives 0.590 / 0.132 / 0.279.

### Q8.5 What are the three question types? (slide 29)

- **Choice:** options listed; answer is the top option.
- **Bool:** two options, "Yes, the condition holds" and "No, it is false"; $P(\text{true})=p(\text{Yes})$.
- **Score:** levels 0, 1, 2 with probabilities 0.1, 0.3, 0.6 give the expected value $0(0.1)+1(0.3)+2(0.6)=1.5$ (assumes equal spacing between levels; the most likely level is 2).

### Q8.6 How is it trained, and what is calibration? (slide 30)
One sample = state, question, options, and `label: 0` (the index of the correct option, not a reward). The loss (slide) is $L=\text{CE}+0.5\,\text{Brier}$:

- Cross-entropy: $-\ln 0.786=0.241$.
- Brier: the squared error of the whole probability vector against $(1,0,0)$: $(0.786-1)^2+0.039^2+0.175^2=0.078$.
- $L=0.241+0.5(0.078)=0.280$.
This is supervised learning, not reinforcement learning. **Calibration** asks whether confidence matches reality: of predictions made with about 80% confidence, about 80% should be right. Accuracy asks only whether the top pick is right. A fitted temperature $T$ can improve calibration without changing the winner.

### Q8.7 What does Von gain and give up? (slide 31)

| Gain | Limit |
|---|---|
| context read once: 5,050 to 560 tokens | context cannot adapt to each option |
| any $K$, no retraining | options compete only through the softmax |
| answer is always one of the options | still one pass for every new question, and cost grows with $K$ |
| order of the same options does not matter | a valid answer can still be a wrong answer |

Slide-only (unverified): hard-item accuracy 0.373 (Von) vs 0.741 (Jev), "self-reported". **Von is not Jev:** the deck states that Jev's architecture is unpublished, so a similar interface proves nothing about internals.

---

## 9. Close: the four steps and what to remember (slides 28, 32, 33)

| Head | Weights | Passes | Classes |
|---|---|---|---|
| BERT masked LM | 1 row per token | 1 | fixed ($V$) |
| GPT LM | 1 row per token | 1 per new token | fixed ($V$) |
| BERT classifier | 1 row per class | 1 | fixed ($K$) |
| BERT multiple choice | 1 shared vector | $K$ | any $K$ |
| Von | 1 shared scorer | 1 | any $K$ |

**Why it matters for an agent:** an agent often needs small, structured decisions between larger actions (pick the team, the error type, the allowed tool, test a policy). A decision model gives that cheaply and safely; a generative model writes plans. It still needs evaluation on your own inputs.
**Reading list (slide 33):** BERT, GPT-2, SWAG and ModernBERT papers; The Illustrated BERT (Alammar); the Von repo and model card (not reachable when this note was written).

### Revision bullets

- BERT-base: $L=12,H=768,A=12$, feed-forward $4H$; one block $=12H^2+13H$ parameters; total 109.5M. GPT-2 small: same blocks, vocabulary 50,257, total 124.4M.
- Encoder = both directions; decoder = causal mask. The mask must hide the answer; BERT hides it in the input instead.
- Input vector = token + segment + position embedding (summed). `[CLS]` first (its $C$ summarises), `[SEP]` separates.
- MLM: 15% chosen; 80% `[MASK]`, 10% random, 10% same; loss only on chosen; masking mix is robust (Table 8) but matters for feature-based use.
- NSP: 50% IsNext, 50% NotNext, read at `[CLS]`; helps QNLI/MNLI/SQuAD in Table 5; later dropped (RoBERTa, ALBERT, ModernBERT).
- Heads: $C$ for whole-input labels, $T_i$ for per-token or span labels. Fixed menu = one weight row per label.
- Multiple choice: $s_k=v\cdot C_k$, shared $v$, any $K$, but $K$ passes and the context cannot be shared.
- Von: option markers + block mask + position reset + shared scorer. Order invariance for the same options only.
- Loss $\text{CE}+0.5\,\text{Brier}$; temperature changes confidence not ranking; Bool and Score reduce to the same softmax.
- 5,050 vs 560 counts tokens, not time.

### Q&A log (from the earlier chat)

- *Closed or "cloze" task?* A fill-in-the-blank test; BERT's MLM is a cloze task.
- *Is BERT two models?* No. One Transformer where every position reads every position (the earlier ELMo joined two one-way models).
- *Which pattern for which task?* See the table in Section 6.3.

---

## Checks and differences (kept at the end on purpose)

| Item | Slide | Paper / source | Status |
|---|---|---|---|
| BERT vocabulary | 30,522 | paper: 30,000 WordPiece; HF default 30,522 | slide matches the released checkpoint |
| GPT-2 small size | 124M | paper Table 2: 117M; released model 124,439,808 (our count) | slide matches the release |
| 15%, 80/10/10, SWAG 113k and scores, BERT-base 110M | as stated | BERT Sec. 3.1, Table 4, Sec. 3 | confirmed |
| WebText | 8M pages, 40 GB | GPT-2 Sec. 2.1: slightly over 8M documents, 40 GB | confirmed (slide says "pages", paper says "documents") |
| ModernBERT: 30% masking, NSP dropped, 395M, 2T tokens | as stated | ModernBERT Sec. 2.2 and abstract | confirmed |
| Masking mix ablation | "ModernBERT masks 30%" only | BERT Table 8 shows robustness, not a clear win | corrected reading (earlier note overstated) |
| Von: 49.5%/0 shuffle result, 0.373 vs 0.741, 290k items, CE + 0.5 Brier, 1024-512-1 head, archived status | as stated | no public model card or repo could be reached | *slide-only (unverified)* |
| Slide 14 "one pass per token" for GPT | as stated | simplification: KV cache avoids recomputing the prefix | qualification |

Every toy number in this lesson was recomputed in Python and matches the slides. Parameter counts were recomputed by the widget code and match 109,482,240 (BERT-base), 335,141,888 (BERT-large) and 124,439,808 (GPT-2 small).
