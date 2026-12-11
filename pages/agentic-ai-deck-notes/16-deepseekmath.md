# DeepSeekMath: mine 120B math tokens from the web, then run RL without a critic (a question-driven lesson)

Deck: `slides/deepseekmath_deepseekmath-slides.pdf` (23 slides). Main sources: the **DeepSeekMath paper** (Shao et al., arXiv 2402.03300 v3, 27 Apr 2024), the **official repository** `deepseek-ai/DeepSeek-Math` (evaluation scripts and the Hugging Face model cards; re-checked 11 Dec 2026) and the verified chapter `guide/31-deepseekmath.md` (with errata E1-E7). The DeepSeek-R1 sequel is `guide/32-deepseek-r1.md` and guide chapter 30 covers the RL background.
Rule: the paper and the code decide what is true. The slides decide only the order of study. Numbers found only in the slides are marked *slide-only (unverified)*; our own explanations are marked "our reading".
The boxes with sliders and buttons are interactive (open the HTML version).
Previous lesson: [13-indicxtreme](13-indicxtreme.md).

---

## 0. The flow of the deck

One gap drives the deck: **open models trail GPT-4 badly on competition mathematics, and "a bigger model" is not the whole answer.** DeepSeekMath attacks the gap on two fronts: a meticulously mined web corpus, and an RL algorithm that drops PPO's costliest component.

<svg viewBox="0 0 860 210" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="ar16" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="8" y="38" width="158" height="104" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="180" y="38" width="170" height="104" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="364" y="38" width="150" height="104" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="528" y="38" width="150" height="104" rx="10"/></g>
<g stroke="#c92a2a" fill="#ffe9e9"><rect x="692" y="38" width="160" height="104" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar16)"><path d="M166,90 L178,90"/><path d="M350,90 L362,90"/><path d="M514,90 L526,90"/><path d="M678,90 L690,90"/></g>
<g text-anchor="middle" fill="#222">
<text x="87" y="58" font-weight="bold">1. The gap</text><text x="87" y="76">open models far behind</text><text x="87" y="92">GPT-4 on MATH</text><text x="87" y="108">bets: web data,</text><text x="87" y="124">cheaper RL</text>
<text x="265" y="58" font-weight="bold">2. Mine the corpus</text><text x="265" y="76">seed OpenWebMath</text><text x="265" y="92">fastText recall loop,</text><text x="265" y="108">domain discovery</text><text x="265" y="124">4 rounds, 120.2B tokens</text>
<text x="439" y="58" font-weight="bold">3. Prove + scale</text><text x="439" y="76">1.3B corpus checks;</text><text x="439" y="92">7B base beats</text><text x="439" y="108">Minerva 540B;</text><text x="439" y="124">code first, arXiv no</text>
<text x="603" y="58" font-weight="bold">4. Tune</text><text x="603" y="76">SFT 776K examples;</text><text x="603" y="92">GRPO: group mean</text><text x="603" y="108">as baseline, KL</text><text x="603" y="124">moved into the loss</text>
<text x="772" y="58" font-weight="bold">5. Understand</text><text x="772" y="76">one gradient formula</text><text x="772" y="92">for 5 methods;</text><text x="772" y="108">Maj@K up, Pass@K</text><text x="772" y="124">flat; open threads</text>
</g>
<text x="430" y="175" text-anchor="middle" fill="#666">Idea chain: mine better data, prove it in controlled runs, tune with a cheaper RL algorithm, then explain what the RL actually changed.</text>
<text x="430" y="196" text-anchor="middle" fill="#888">Unverified-by-paper claims are marked; every number was recomputed (see the last table).</text>
</svg>

**What each slide is for:**

| # | Slides | Role | How this lesson treats them |
|---|---|---|---|
| KEY | 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 21, 22 | new ideas, equations, ablations | full sections with questions (Sections 1-11) |
| COMPARE | 17, 18 | restate Fig. 5 through two different contrasts | one comparison each, inside Section 8 |
| EXAMPLE | (none) | the deck carries no toy-number slide of its own | "try it" blocks are built in this lesson from paper numbers |
| REFERENCE | 1 (title), 2 (headline numbers), 23 (reading list) | data and links | Section 1 (with the Table-5 anchors), the reading list and the closing checks |

Slide numbers 2, 6, 7, 8, 20, 21 carry every headline benchmark value; all are re-checked in the closing table.

### Background box: words you need first

- **Common Crawl**: a public copy of billions of web pages. The pipeline here starts from 40 billion pages after deduplication.
- **Continual (continued) pre-training**: keep training a pre-trained model on new text with the same loss, instead of starting from scratch.
- **Token, vocabulary**: models read text as *tokens* (word pieces). Corpus sizes in the paper use DeepSeek's tokenizer with a 100K-token vocabulary, so sizes in "billions of tokens" depend on that choice (Table 1 footnote).
- **fastText**: a small linear text classifier over word n-gram vectors; cheap enough to score billions of pages.
- **Recall**: the share of true positives a classifier finds. A classifier trained once on a narrow seed has low recall on fresh styles of math pages.
- **Domain, URL path**: pages sharing one base URL (e.g. `mathoverflow.net`); annotators mark whole URL patterns (e.g. `mathoverflow.net/questions`).
- **Decontamination**: removing test-set content from training data; here by exact 10-gram matches (shorter-but-3-gram text by exact match).
- **SFT (supervised fine-tuning)**: train on (question, written solution) pairs. **Instruction tuning** is SFT on instruction-style pairs.
- **CoT / PoT / tool-integrated reasoning**: solution styles - plain step-by-step prose; prose plus a Python program whose output is the answer; prose interleaved with executed code.
- **Policy, rollout**: the language model in RL, and one answer it samples.
- **PPO**: the standard LLM RL algorithm; it trains the policy plus a **value model** ("critic") that predicts expected reward at each token, and subtracts a **KL penalty** from a frozen **reference policy**.
- **Baseline, advantage**: the gradient is scaled by reward minus baseline; a baseline that does not depend on the sampled answer keeps the gradient unbiased. The advantage is that difference (normalised).
- **Reward model**: a learned scorer of answers. PPO/GRPO use one; R1 later uses only rules.
- **GRPO**: Group Relative Policy Optimization. Sample a group of $G$ answers per question; each answer's advantage is its reward compared with the group's mean and standard deviation.
- **In-domain vs out-of-domain (OOD)**: RL trains on GSM8K/MATH questions only, so every other benchmark is out-of-domain for RL.
- **Maj@K, Pass@K**: over $K$ samples per question - did the majority vote return the correct answer / was any sample correct (Section 10).

---

## 1. The promise (slides 2-3)

### Q1.1 What exactly does DeepSeekMath achieve, and against whom?
From the paper abstract: DeepSeekMath 7B "achieved an impressive score of 51.7% on the competition-level MATH benchmark without relying on external toolkits and voting techniques, approaching the performance level of Gemini-Ultra and GPT-4". With 64-sample self-consistency it reaches **60.9%** on MATH (abstract). Table 5 gives the anchors, all Top-1 chain-of-thought: GPT-4 52.9%, Gemini Ultra 53.2%, DeepSeekMath-RL **51.7%** - so "approaching", not beating. Two protocol notes the slides skip: (i) Table 5's two grey cells (Gemini Ultra 94.4% and Gemini Pro 86.5% on GSM8K) are **majority votes over 32 candidates**, while the DeepSeekMath numbers are plain Top-1 (caption; guide errata E4); (ii) the model card instructs a fixed CoT prompt ending "put your final answer within \boxed{}" (repo `evaluation/README.md`) - the same template the paper's evaluation used.

### Q1.2 What are the two claimed ingredients?
Slide 3 lists them in build order, matching paper Sec. 1.1:

| Ingredient | Paper wording | Verified size |
|---|---|---|
| DeepSeekMath Corpus | "a large-scale high-quality pre-training corpus comprising 120B math tokens" extracted from Common Crawl with a fastText-based classifier | 120.2B tokens in 35.5M pages after 4 iterations (Sec. 2.1; Table 1) |
| GRPO | "a variant of Proximal Policy Optimization (PPO), that enhances mathematical reasoning abilities while concurrently optimizing the memory usage of PPO"; "GRPO foregoes the critic model, instead estimating the baseline from group scores" (Sec. 1) | $G=64$ samples per question, KL coefficient 0.04 (Sec. 4.2) |

The corpus is 120.2/51.9 = **2.32x** Proof-Pile-2, the largest public math corpus the paper compares against; 8.84x OpenWebMath and about 7x Minerva's math web pages (17.5B by Minerva's own table; guide errata E2) - the slide's "2.3x larger than any prior public corpus" is right for the corpora listed in Table 1.

### Q1.3 What is the "unifying lens" the deck promises?
Sec. 1.1: "We provide a unified paradigm to understand different methods, such as RFT, DPO, PPO, and GRPO ... find that all these methods are conceptualized as either direct or simplified RL techniques." Equation 5 (Sec. 5.2.1) writes every method's gradient with two blanks: the **data source** and the **gradient coefficient** (Section 8 below).

### Q1.4 Where does DeepSeekMath-Base come from?
"DeepSeekMath-Base is initialized with DeepSeek-Coder-Base-v1.5 7B, as we notice that starting from a code training model is a better choice compared to a general LLM" (Sec. 1). The controlled evidence is a 1.3B experiment (Table 6, Section 4); the 7B choice itself is not ablated in the paper - worth remembering when the slides call it "a deliberate choice".

---

## 2. Mining 120B math tokens: the iterative pipeline (slides 4-5)

The pipeline is Figure 2 of the paper, run four times. Each pass widens the seed, retrains the classifier, and recalls more.

<svg viewBox="0 0 860 300" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif" font-size="12.5">
<defs><marker id="m16a" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<rect x="14" y="24" width="180" height="78" rx="8" fill="#e7ecff" stroke="#3b5bdb"/>
<text x="104" y="46" text-anchor="middle" font-weight="bold">Seed corpus</text>
<text x="104" y="64" text-anchor="middle">iter 1: OpenWebMath</text>
<text x="104" y="80" text-anchor="middle">500K positives + 500K</text>
<text x="104" y="96" text-anchor="middle">random CC negatives</text>
<rect x="266" y="14" width="200" height="56" rx="8" fill="#fff4e0" stroke="#e8890c"/>
<text x="366" y="36" text-anchor="middle" font-weight="bold">1. Train fastText</text>
<text x="366" y="56" text-anchor="middle">dim 256, lr 0.1, 3-grams, 3 epochs</text>
<rect x="266" y="96" width="200" height="66" rx="8" fill="#fff4e0" stroke="#e8890c"/>
<text x="366" y="118" text-anchor="middle" font-weight="bold">2. Recall from Common Crawl</text>
<text x="366" y="136" text-anchor="middle">score 40B deduplicated pages,</text>
<text x="366" y="152" text-anchor="middle">keep top-ranked tokens</text>
<rect x="540" y="96" width="200" height="66" rx="8" fill="#fff4e0" stroke="#e8890c"/>
<text x="640" y="118" text-anchor="middle" font-weight="bold">3. Discover domains</text>
<text x="640" y="136" text-anchor="middle">domain = same base URL;</text>
<text x="640" y="152" text-anchor="middle">math-related if over 10% recalled</text>
<rect x="540" y="200" width="200" height="66" rx="8" fill="#fff4e0" stroke="#e8890c"/>
<text x="640" y="222" text-anchor="middle" font-weight="bold">4. Annotate URL paths</text>
<text x="640" y="240" text-anchor="middle">humans mark math patterns,</text>
<text x="640" y="256" text-anchor="middle">e.g. mathoverflow.net/questions</text>
<rect x="266" y="200" width="200" height="66" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="366" y="222" text-anchor="middle" font-weight="bold">Seed grows</text>
<text x="366" y="240" text-anchor="middle">uncollected pages of matching</text>
<text x="366" y="256" text-anchor="middle">URL patterns join the seed</text>
<rect x="14" y="112" width="180" height="78" rx="8" fill="#e6f7ea" stroke="#2b8a3e"/>
<text x="104" y="136" text-anchor="middle" font-weight="bold">DeepSeekMath Corpus</text>
<text x="104" y="154" text-anchor="middle">after 4 iterations:</text>
<text x="104" y="170" text-anchor="middle">35.5M pages, 120B tokens</text>
<text x="104" y="186" text-anchor="middle">(stop: 98% overlap)</text>
<g stroke="#444" stroke-width="1.6" fill="none" marker-end="url(#m16a)">
<path d="M194,50 L264,42"/><path d="M366,72 L366,94"/><path d="M466,129 L538,129"/><path d="M640,164 L640,198"/><path d="M538,233 L468,233"/><path d="M266,233 L204,160"/>
</g>
<text x="222" y="36" text-anchor="middle" fill="#555">train</text>
<text x="352" y="86" text-anchor="middle" fill="#555">classify</text>
<text x="503" y="122" fill="#555">recall rates</text>
<text x="748" y="240" fill="#555">unmarked paths of the same domain are very</text>
<text x="748" y="256" fill="#555">likely math too: one domain-level</text>
<text x="748" y="272" fill="#555">judgment replaces millions of page-level ones</text>
<text x="640" y="288" text-anchor="middle" fill="#555">loop runs 4 times; then decontaminate</text>
</svg>

### Q2.1 What are the four stages of one iteration?
Paper Sec. 2.1:

1. **Train a fastText classifier** on the seed. Iteration 1 seed: OpenWebMath, "randomly select 500,000 data points ... as positive training examples and another 500,000 web pages from Common Crawl as negative ones". Config (verified): vector dimension 256, learning rate 0.1, max word n-gram 3, min word count 3, 3 epochs.
2. **Recall** math pages from deduplicated Common Crawl - URL plus near-deduplication leaves "40B HTML web pages". Pages are ranked by classifier score; only top-ranking pages are kept.
3. **Discover domains**: Common Crawl is split into "disjoint domains; a domain is defined as web pages sharing the same base URL". A domain whose collected share exceeds 10% is math-related (the example is `mathoverflow.net`).
4. **Annotate URL paths**: humans mark the math URL patterns inside those domains; uncollected pages matching them are "added to the seed corpus", which retrains a better classifier for the next round.

### Q2.2 Why does the classifier need human-annotated URL paths at all?
Because one pass on one seed misses whole styles of math writing. The paper: after iteration 1 "numerous mathematical web pages remain uncollected, mainly because the fastText model is trained on a set of positive examples that lacks sufficient diversity" (Sec. 2.1). Domain discovery fixes diversity cheaply: if over 10% of a site's pages already look mathematical in the style the classifier knows, the rest of that site very likely is math too, and URL patterns ("e.g., mathoverflow.net/questions") let a handful of human judgments rescue millions of pages at once. Our reading: the 10% cut trades false positives (weird low-overlap domains) for coverage, and the annotation step, not the classifier, is what grows the seed.

### Q2.3 Why stop after 4 iterations?
Iteration growth is self-decreasing: each classifier recalls mostly what its seed already covers. "In the fourth iteration, we notice that nearly 98% of the data has already been collected in the third iteration, so we decide to cease data collection" (Sec. 2.1) - the recall frontier stopped moving. Final: "After four iterations ... 35.5M mathematical web pages, totaling 120B tokens".

Try the loop yourself - the widget's six "styles" show why the domain rule, not a higher classifier threshold, drives the jump between iterations 2 and 3, and why styles without a URL pattern stay uncollected. (A toy, not a reproduction.)

> *Interactive widget `dsm-pipeline` is in the HTML version.*

### Q2.4 How did they choose how much to keep?
"The volume of data preserved is assessed through pre-training experiments on the top 40B, 80B, 120B, and 160B tokens. In the first iteration, we choose to keep the top 40B tokens" (Sec. 2.1). So the *amount kept per round is itself tuned by training runs*, not fixed by hand - a small hyper-parameter sweep over a data filter.

### Q2.5 How is benchmark contamination avoided?
Pages are dropped if "any text segment containing a 10-gram string that matches exactly with any sub-string from the evaluation benchmarks"; benchmark texts shorter than 10 grams but at least 3 grams are removed by exact match (Sec. 2.1). The named benchmarks: GSM8K, MATH, CMATH, AGIEval. This matters for every later number: corpus quality claims are not contaminated test leakage.

### Q2.6 What does the pipeline prove about Common Crawl?
Abstract: "we harness the significant potential of publicly available web data through a meticulously engineered data selection pipeline." Sec. 1.1: the corpus shows "compelling evidence that the publicly accessible Common Crawl data contains valuable information for mathematical purposes". The contribution is the loop, not a new dataset licence - the authors say the method "is also applicable to other domains, such as coding".

**Corpus arithmetic (recomputed).** Size ratios: 120.2/13.6 = **8.84x** OpenWebMath ("9 times", abstract), 120.2/51.9 = **2.32x** Proof-Pile-2, 120.2/8.9 = **13.5x** MathPile. Average page: 120B/35.5M = **3,380 tokens** (3,386 with the Table-1 size 120.2B).

---

## 3. Does the corpus actually work? The quality experiments (slides 6-8)

### Q3.1 What is the controlled comparison on slide 6?
Same model (DeepSeek-LLM 1.3B), same budget: "We separately train a model on each mathematical corpus for 150B tokens" (Sec. 2.2.1). Training recipe: AdamW ($\beta_1=0.9$, $\beta_2=0.95$, weight decay 0.1), 2,000 warmup steps, peak learning rate 5.3e-4 with a multi-step schedule (31.6% of peak after 80% of training, 10% after 90%), 4M-token batches, 4K context. Evaluation: few-shot chain-of-thought. Table 1 (every DeepSeekMath-row cell cross-checked against the paper extraction):

| corpus | size | GSM8K | MATH | OCW | SAT | MMLU-STEM | CMATH | Gaokao-Cloze | Gaokao-QA |
|---|---|---|---|---|---|---|---|---|---|
| no math training | - | 2.9 | 3.0 | 2.9 | 15.6 | 19.5 | 12.3 | 0.8 | 17.9 |
| MathPile | 8.9B | 2.7 | 3.3 | 2.2 | 12.5 | 15.7 | 1.2 | 0.0 | 2.8 |
| OpenWebMath | 13.6B | 11.5 | 8.9 | 3.7 | 31.3 | 29.6 | 16.8 | 0.0 | 14.2 |
| Proof-Pile-2 | 51.9B | 14.3 | 11.2 | 3.7 | 43.8 | 29.2 | 19.9 | 5.1 | 11.7 |
| **DeepSeekMath** | **120.2B** | **23.8** | **13.6** | **4.8** | **56.3** | **33.1** | **41.5** | **5.9** | **23.6** |

The DeepSeekMath Corpus wins all eight columns - the slide's "wins on every single benchmark" is exactly right. Corpus sizes are tokenizer-dependent: "calculated using our tokenizer with a vocabulary size of 100K" (Table 1 footnote).

### Q3.2 What do the Chinese columns prove?
That English-only math corpora can even hurt: MathPile takes CMATH from 12.3 to **1.2** and Gaokao-QA from 17.9 to 2.8. The paper: existing corpora, "primarily English-centric, show limited improvement and may even hinder performance in Chinese mathematical reasoning" (Sec. 2.2.2). Slide 6 says Proof-Pile-2 "barely helps at all" - that overstates it: Proof-Pile-2 adds +7.6 points on CMATH (12.3 to 19.9) and +4.3 on Gaokao-Cloze, though it does *lose* 6.2 on Gaokao-QA. The correct statement is the paper's own: limited improvement, or a hindrance, per column.

### Q3.3 Why does scale give a "better curve", not just "the same curve, further"?
Each 150B-token run crosses small corpora many times (computed): MathPile 150/8.9 = **16.85 passes**, OpenWebMath **11.03**, Proof-Pile-2 **2.89**, DeepSeekMath Corpus **1.25**. The paper: "the baseline corpora are much smaller, and have already been repeated multiple rounds during training, with the resulting model performance quickly reaching a plateau" (Sec. 2.2.2). And the repetition is not the whole story: Figure 3 shows the DeepSeekMath model already above Proof-Pile-2's curve at 50B tokens - before seeing one full Proof-Pile-2 epoch - "indicating the average quality of DeepSeekMath Corpus is higher" (Sec. 2.2.2). So slide 7 is the repetition half; the quality half is the 50B-token point.

> *Interactive widget `dsm-epochs` is in the HTML version.*

### Q3.4 What is the 7B recipe?
Sec. 2.3: initialized with DeepSeek-Coder-Base-v1.5 7B, "trained for 500B tokens. The distribution of the data is as follows: 56% is from the DeepSeekMath Corpus, 4% from AlgebraicStack, 10% from arXiv, 20% is Github code, and the remaining 10% is natural language data from Common Crawl in both English and Chinese." Recomputed: 280B / 20B / 50B / 100B / 50B, i.e. about **2.33 epochs** of the 120.2B-token corpus. Same optimizer settings as Q3.1 but peak learning rate 4.2e-4 and 10M-token batches.

### Q3.5 What did DeepSeekMath-Base 7B score?
Table 2 (CoT prompting). The slide's "beats every open baseline on all 8 benchmarks" is confirmed - Mistral 7B, Llemma 7B/34B all trail on every column - and "outperforms Minerva 540B" needs its real shape, **77 times larger**, built on PaLM:

| model | size | GSM8K | MATH | OCW | SAT | MMLU-STEM | CMATH | Cloze | QA |
|---|---|---|---|---|---|---|---|---|---|
| Minerva (closed) | 540B | 58.8 | 33.6 | 17.6 | - | 63.9 | - | - | - |
| Mistral 7B | 7B | 40.3 | 14.3 | 9.2 | 71.9 | 51.1 | 44.9 | 5.1 | 23.4 |
| Llemma 34B | 34B | 54.0 | 25.3 | 10.3 | 71.9 | 52.9 | 56.1 | 11.9 | 26.2 |
| **DeepSeekMath-Base** | 7B | **64.2** | **36.2** | 15.4 | **84.4** | 56.5 | **71.7** | **20.3** | **35.3** |

DeepSeekMath-Base beats Minerva 540B on GSM8K (+5.4) and MATH (+2.6) but *not* on OCW (15.4 vs 17.6) or MMLU-STEM (56.5 vs 63.9) - the two columns where Minerva has values. With tools (Table 3): GSM8K+Python 66.9, MATH+Python 31.4, both above Llemma 34B (64.6, 26.3); informal-to-formal Isabelle proving: miniF2F-valid 25.8, test 24.6 (also above Llemma's 21.0/21.3). General ability (Table 4): MMLU 42.9 to **54.9** and BBH 42.9 to **59.5** against the pre-decay Coder checkpoint ($\dagger$) it started from - so math training *improved* general understanding and reasoning - while code stayed flat (HumanEval 40.2 to 40.9; MBPP 52.6 to 52.6).

---

## 4. Two ablations: code helps, arXiv does not (slides 9-10)

### Q4.1 What does the code-vs-general experiment prove?
Setup (Sec. 5.1.1): DeepSeek-LLM 1.3B. Two-stage: stage 1 = 400B tokens of either **code** (a control is 400B **general** tokens, "an attempt to investigate the advantages of code tokens over general tokens"), stage 2 = 150B math. One-stage: 150B math alone, or the mixture. Table 6:

| setting | GSM8K | MATH | CMATH | GSM8K+Py | MATH+Py |
|---|---|---|---|---|---|
| no continual training | 2.9 | 3.0 | 12.3 | 2.7 | 2.3 |
| general 400B then math 150B | 19.1 | 14.4 | 37.2 | 14.3 | 6.7 |
| code 400B (stage 1 only) | 5.9 | 3.6 | 19.9 | 12.4 | 10.0 |
| **code 400B then math 150B** | **21.9** | **15.3** | **39.7** | 17.4 | 9.4 |
| math 150B only | 20.5 | 13.1 | 37.6 | 11.4 | 6.5 |
| code 400B + math 150B mixed | 17.6 | 12.1 | 36.3 | **19.7** | **13.5** |

The general-400B row is the true control: same tokens, same schedule, no code. Code-first beats it on all five columns (computed deltas: +2.8, +0.9, +2.5, +3.1, +2.7). Paper: "code training improves models' ability to do mathematical reasoning both with and without tool use" (Sec. 5.1.1); and this "offers a partial answer to the long-standing question: does code training improve reasoning abilities? ... at least for mathematical reasoning" (Sec. 1.1). Slide 9's numbers (21.9 vs 19.1; 17.4 vs 14.3) match - but note the experiment is at **1.3B**; the 7B starting choice itself is not ablated (our reading: the paper transfers the 1.3B finding).

Mixing has a split result: best with tools (19.7/13.5) but worse without them (17.6 vs 21.9); the authors "conjecture that DeepSeek-LLM 1.3B, due to its limited scale, lacks the capacity to fully assimilate both code and mathematical data simultaneously" (Sec. 5.1.1). And two-stage training **forgets code**: HumanEval 25.0 to 12.2, MBPP 40.0 to 17.0 (Table 7), while mixing preserves it (29.3, 39.4) - which justifies the 7B mixture keeping 20% code (our reading of the design link).

### Q4.2 What does the arXiv experiment prove?
Sec. 5.1.2: "arXiv papers seem ineffective in improving mathematical reasoning." Two models x two corpora, each trained alone: DeepSeek-LLM 1.3B for 150B tokens, DeepSeek-Coder-Base-v1.5 7B for 40B tokens, on MathPile (8.9B, over 85% arXiv) and ArXiv-RedPajama (28.0B, LaTeX cleaned). Table 8 (7B rows are the sharpest, deltas computed):

| model | corpus | GSM8K | MATH | MMLU-STEM | miniF2F-test |
|---|---|---|---|---|---|
| Coder 7B | no math training | 29.0 | 12.5 | 38.1 | 21.7 |
| Coder 7B | MathPile | 23.6 | 11.5 | 35.8 | 16.4 |
| Coder 7B | ArXiv-RedPajama | 28.1 | 11.1 | 35.2 | 11.9 |

No improvement, mostly deterioration; the 1.3B rows agree (GSM8K 2.9 vs 2.7 vs 3.3 - noise). The paper is careful about scope (Sec. 5.1.2 lists three untested things): tasks beyond those benchmarks (e.g. informalisation), arXiv **combined with other data**, and larger model scales. Slide 10 reports the flagged limits - good slide fidelity.

One tension worth naming (our reading): Sec. 2.3 still puts 10% arXiv into the 7B mixture, and Table 7 shows math training after code *improves* BBH/MMLU, so "ineffective as a standalone continued-pretraining corpus" and "possibly useful inside a mixture / for other abilities" are both consistent with the tables - the paper does not reconcile them explicitly.

---

## 5. Supervised fine-tuning (no slide; between slides 10 and 11)

### Q5.1 What data is the model tuned on?
"776K" examples (Sec. 3.1) in two languages and three formats: CoT, PoT, tool-integrated reasoning. English: GSM8K and MATH annotated with tool-integrated solutions, "a subset of MathInstruct" and the Lila-OOD training set. Chinese: "K-12 mathematical problems spanning 76 sub-topics", in CoT and tool-integrated format.

### Q5.2 How is it trained, and how big is it really?
"Training examples are randomly concatenated until reaching a maximum context length of 4K tokens. We train the model for 500 steps with a batch size of 256 and a constant learning rate of 5e-5" (Sec. 3.2). Upper bound on tokens seen (computed): $500\times256\times4096\approx524$M - about **0.10%** of the 500B pre-training. Our reading: SFT mostly *formats* capabilities that the corpus built; it cannot add much by itself.

### Q5.3 Does it work?
Table 5, chain-of-thought: GSM8K 82.9, MATH 46.8, MGSM-zh 73.2, CMATH 84.6. SFT alone lifted MATH from the base model's 36.2 to 46.8. Paper: on MATH, DeepSeekMath-Instruct "surpasses all open-source models and the majority of proprietary models (e.g., Inflection-2 and Gemini Pro) by at least 9% absolute" (Sec. 3.2) - the closest open rival is InternLM2-Math 20B at 37.7, so the margin is 9.1 (computed; WizardMath-v1.1 7B is 13.8 behind, Gemini Pro 14.2 behind). With tools it reaches 57.4 on MATH ("approaches an accuracy of 60% on MATH, surpassing all existing open-source models").

---

## 6. From PPO to GRPO: what actually gets deleted (slides 11-12)

### Q6.1 What does PPO look like, and what are its two problems here?
PPO maximises the clipped surrogate (paper Eq. 1):

$$
\mathcal{J}_{PPO}(\theta)=\mathbb{E}_{q,\,o\sim\pi_{\theta_{old}}}\,\frac{1}{|o|}\sum_{t=1}^{|o|}\min\Big[\rho_t A_t,\ \mathrm{clip}(\rho_t,\,1-\varepsilon,\,1+\varepsilon)\,A_t\Big],
\qquad \rho_t=\frac{\pi_\theta(o_t\mid q,o_{\lt t})}{\pi_{\theta_{old}}(o_t\mid q,o_{\lt t})}\,.
$$

The advantage $A_t$ comes from GAE "based on the rewards $\{r_{\ge t}\}$ and a learned value function $V_\psi$" (Sec. 4.1.1); the KL penalty sits **inside the reward** at every token (Eq. 2): $r_t=r_\varphi(q,o_{\le t})-\beta\log\frac{\pi_\theta(o_t|q,o_{\lt t})}{\pi_{ref}(o_t|q,o_{\lt t})}$. The paper names the two problems: (i) the value function "is typically another model of comparable size as the policy model, it brings a substantial memory and computational burden"; (ii) "in the LLM context, usually only the last token is assigned a reward score ... which may complicate the training of a value function that is accurate at each token" (Sec. 4.1.1).

### Q6.2 What does GRPO replace it with?
For each question, sample a group $\{o_1,\dots,o_G\}$ from the old policy and use "the average reward of multiple sampled outputs, produced in response to the same question, as the baseline" (Sec. 4.1.1). Intro: "GRPO foregoes the critic model, instead estimating the baseline from group scores, significantly reducing training resources." No value model is trained or stored; the reference policy and the reward model stay frozen (paper Fig. 4 draws exactly this - four trained-or-frozen models in PPO, three in GRPO).

### Q6.3 Why is a group average a legitimate baseline?
Policy-gradient folklore (our reading): the gradient $\nabla_\theta\,\mathbb{E}_{o\sim\pi_\theta}[R]$ scales by $R-b$ for any baseline $b$ independent of $o$; subtracting the answer-independent mean removes variance without bias. PPO **learns** an estimate $V_\psi(s)$ of "expected reward from this prefix"; GRPO **estimates** $\mathbb{E}[R\mid q]$ directly by Monte Carlo over $G=64$ fresh samples of this exact question - standard error $\sigma/\sqrt{64}=\sigma/8$ - with no second network, nothing fitted, and nothing going stale. The paper adds a second reason: "reward models are typically trained on datasets of comparisons between outputs on the same question", so group-relative scoring "aligns well with the comparative nature of rewards models" (Sec. 4.1.1). Slide 12's cost argument (extra rollouts are cheaper than a second model at every step) is plausible but *slide-only (unverified)* - the paper does not state it in those words.

### Q6.4 What does GRPO give up?
(Our reading of the paper's own reasoning.) In outcome mode every token of an answer shares one advantage, so there is no per-token credit inside an answer - a critic could in principle tell the good tokens from the bad ones. And each question costs $G$ rollouts to get its baseline. The paper's defence for dropping the critic is Q6.1's problem (ii): with a last-token reward, an accurate per-token critic is hard to train anyway. Process supervision (Q7.4) recovers step-level credit without a critic.

<svg viewBox="0 0 860 330" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif" font-size="12.5">
<defs><marker id="m16b" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>
<text x="16" y="24" font-weight="bold" font-size="15">PPO (paper Fig. 4, top): four models</text>
<rect x="16" y="38" width="110" height="34" rx="6" fill="#fff4c2" stroke="#b08900"/><text x="71" y="60" text-anchor="middle">Policy  (train)</text>
<rect x="150" y="38" width="110" height="34" rx="6" fill="#fff4c2" stroke="#b08900"/><text x="205" y="60" text-anchor="middle">Value  (train)</text>
<rect x="284" y="38" width="110" height="34" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="339" y="60" text-anchor="middle">Reward  (frozen)</text>
<rect x="418" y="38" width="110" height="34" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="473" y="60" text-anchor="middle">Reference  (frozen)</text>
<rect x="560" y="38" width="130" height="34" rx="6" fill="#fff" stroke="#444"/><text x="625" y="60" text-anchor="middle">GAE + learned V</text>
<rect x="716" y="38" width="130" height="34" rx="6" fill="#fff" stroke="#444"/><text x="781" y="60" text-anchor="middle">KL inside reward r_t</text>
<g stroke="#444" stroke-width="1.5" fill="none" marker-end="url(#m16b)"><path d="M126,55 L148,55"/><path d="M260,55 L282,55"/><path d="M394,55 L416,55"/><path d="M473,72 L558,50"/><path d="M339,72 L714,50"/></g>
<line x1="16" y1="96" x2="846" y2="96" stroke="#bbb" stroke-dasharray="5,4"/>
<text x="16" y="122" font-weight="bold" font-size="15">GRPO (Fig. 4, bottom): three models + a group</text>
<rect x="16" y="140" width="110" height="34" rx="6" fill="#fff4c2" stroke="#b08900"/><text x="71" y="162" text-anchor="middle">Policy  (train)</text>
<rect x="284" y="140" width="110" height="34" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="339" y="162" text-anchor="middle">Reward  (frozen)</text>
<rect x="418" y="140" width="110" height="34" rx="6" fill="#e7ecff" stroke="#3b5bdb"/><text x="473" y="162" text-anchor="middle">Reference  (frozen)</text>
<rect x="560" y="132" width="130" height="50" rx="6" fill="#e6f7ea" stroke="#2b8a3e"/><text x="625" y="152" text-anchor="middle">Group of G=64</text><text x="625" y="170" text-anchor="middle">A_i,t = (r_i - mean)/std</text>
<rect x="716" y="140" width="130" height="34" rx="6" fill="#fff" stroke="#444"/><text x="781" y="162" text-anchor="middle">KL added to loss</text>
<g stroke="#444" stroke-width="1.5" fill="none" marker-end="url(#m16b)"><path d="M126,157 L282,157"/><path d="M394,157 L416,157"/><path d="M473,174 L558,157"/><path d="M690,157 L714,157"/><path d="M781,176 L781,196"/><path d="M781,196 L71,196 L71,176"/></g>
<text x="300" y="216" fill="#c92a2a">KL: not part of the rewards - a separate loss term, so A stays a pure reward statistic</text>
<rect x="16" y="240" width="830" height="70" rx="8" fill="#fafafa" stroke="#999"/>
<text x="30" y="262" font-weight="bold">Value model = PPO's estimate of E[reward | prefix];</text>
<text x="30" y="280">GRPO replaces that learned estimate with a 64-sample Monte Carlo estimate of E[reward | question].</text>
<text x="30" y="298">Dropped: one trained policy-sized network and GAE tuning. Kept: clipping (per token) and the reference-policy leash, now in the loss.</text>
</svg>

---

## 7. The GRPO objective, the advantages, and the KL term (slides 13-14)

### Q7.1 What is the objective, piece by piece?
Paper Eq. 3, with $\rho_{i,t}=\pi_\theta(o_{i,t}\mid q,o_{i,\lt t})/\pi_{\theta_{old}}(o_{i,t}\mid q,o_{i,\lt t})$:

$$
\mathcal{J}_{GRPO}(\theta)=\mathbb{E}_{q,\{o_i\}\sim\pi_{\theta_{old}}}\Bigg[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat A_{i,t},\ \mathrm{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\hat A_{i,t}\big]-\beta\,\mathbb{D}_{KL}[\pi_\theta\Vert\pi_{ref}]\Big\}\Bigg].
$$

- $G$: group size; $\varepsilon$: clip range; $\beta$: KL strength; $\pi_{ref}$: frozen reference policy.
- **Double averaging**: first over tokens ($1/|o_i|$), then over answers ($1/G$) - each answer weighs equally whatever its length (our reading of the formula).
- **Clipping is per token**, as in PPO. The slides note DeepSeek-R1 later rewrote the ratio per sequence - confirmed: R1's Eq. 1 uses $\pi_\theta(o_i\mid q)$ with clip $\varepsilon=10$ (guide 32, errata E2).
- **KL is subtracted directly in the loss**, not folded into rewards: the paper's reason is "avoiding complicating the calculation of $\hat A_{i,t}$" - otherwise normalisation would mix drift with task reward (our reading).

### Q7.2 What exactly is the advantage under outcome supervision?
Sec. 4.1.2: the reward model scores each full output, giving $\mathbf r=(r_1,\dots,r_G)$; "these rewards are normalized by subtracting the group average and dividing by the group standard deviation", and "the advantages $\hat A_{i,t}$ of all tokens in the output" equal that normalised reward:

$$
\hat A_{i,t}=\tilde r_i=\frac{r_i-\mathrm{mean}(\mathbf r)}{\mathrm{std}(\mathbf r)}\quad\text{for every token }t\text{ of }o_i .
$$

Properties (all recomputed): $\sum_i\tilde r_i=0$ and, with the population std, $\sum_i\tilde r_i^2=G$. For binary rewards with success fraction $p$: $\tilde r_{\text{correct}}=+\sqrt{(1-p)/p}$ and $\tilde r_{\text{wrong}}=-\sqrt{p/(1-p)}$. Worked cases:

| group | mean | std (pop) | GRPO advantages | Online RFT coefficients |
|---|---|---|---|---|
| $(1,1,1,0)$, easy question | 0.75 | 0.4330 | $(+0.577,+0.577,+0.577,-1.732)$ | $(1,1,1,0)$ |
| $G=8$, 1 of 8 correct | 0.125 | 0.3307 | $+2.646$ for the lone hit, $-0.378$ for the rest | $(1,0,0,0,0,0,0,0)$ |
| $G=8$, 7 of 8 correct | 0.875 | 0.3307 | $+0.378$ for the hits, $-2.646$ for the lone miss | $(1,1,1,1,1,1,1,0)$ |
| RM scores $(0.9,0.2,0.6,0.1)$ | 0.45 | 0.3202 | $(+1.406,-0.781,+0.469,-1.093)$ | depends on the 0.5 cut |

Read the first row again: a *correct but expected* answer is only pushed up by $+0.577$, while the wrong one is pushed down by $-1.732$. GRPO spends its gradient on the **surprise**. Slide 14's statement "every token in response $i$ gets the same advantage under outcome supervision (one reward per full response)" is confirmed. The paper writes only $\mathrm{std}(\mathbf r)$ - population vs sample ($\times\sqrt{G/(G-1)}$, about 1.008 at $G=64$) is unverifiable (the released repo has evaluation code only; guide errata E3); all lesson numbers use the population std.

> *Interactive widget `dsm-coeff-lab` is in the HTML version.*

And a group that is all-right or all-wrong carries no reward gradient at all: numerator 0 for every answer (implementations add a small $\epsilon$ to the std). With binary rewards the wasted fraction is $p^G+(1-p)^G$ - at $G=64$ and $p=0.9$ that is just 0.0012, but at $G=4$ and $p=0.5$ it is 0.125.

> *Interactive widget `zero-signal` is in the HTML version.*

### Q7.3 Does clipping matter in this paper's actual run?
The clip table (with $\varepsilon=0.2$, recomputed), where the gradient is zero only when the min sits on the clipped, constant branch:

| $\rho$ | $\hat A$ | term $\min(\rho\hat A,\mathrm{clip}(\rho)\hat A)$ | gradient? |
|---|---|---|---|
| 1.3 | $+1$ | $\min(1.3,1.2)=1.2$ | no - already pushed up enough |
| 0.7 | $+1$ | $\min(0.7,0.8)=0.7$ | yes - recover a good token |
| 1.3 | $-1$ | $\min(-1.3,-1.2)=-1.3$ | yes - undo an over-push on a bad token |
| 0.7 | $-1$ | $\min(-0.7,-0.8)=-0.8$ | no - already pushed down enough |

But in this paper "The policy model only has a single update following each exploration stage" (Sec. 4.2, $\mu=1$). When the gradient is taken, $\pi_\theta=\pi_{\theta_{old}}$ numerically, $\rho=1$, and the clip never binds - which is exactly why Appendix A.1.5-A.1.6 may drop the min and clip. The clip matters for robustness, not for this run.

> *Interactive widget `grpo-adv` is in the HTML version.*

### Q7.4 What changes under process supervision?
Sec. 4.1.3: a **process reward model** scores every step; each output $o_i$ has $K_i$ steps ending at token indices index$(j)$. All step rewards of the whole group are pooled and normalised together, and each token's advantage is the sum of the normalised rewards of **its own and every later step** - the reward-to-go:

$$
\tilde r_i^{\mathrm{index}(j)}=\frac{r_i^{\mathrm{index}(j)}-\mathrm{mean}(\mathbf R)}{\mathrm{std}(\mathbf R)},\qquad
\hat A_{i,t}=\sum_{\mathrm{index}(j)\ge t}\tilde r_i^{\mathrm{index}(j)} .
$$

Worked ($G=2$, recomputed): $o_1$ steps end at tokens 10/25/40 with scores $(0.9,0.8,0.2)$; $o_2$ at 15/30 with $(0.7,0.9)$. Pooled mean 0.7, std 0.2608, normalised $(+0.767,+0.383,-1.917,0,+0.767)$; token advantages: $o_1\to(-0.767,-1.534,-1.917)$, $o_2\to(+0.767,+0.767)$. The well-scored first step of $o_1$ still ends negative - the solution later went wrong - and the faulty final step takes the most blame. Under outcome supervision every token of $o_1$ would share one number.

### Q7.5 What is the KL term, and why that strange formula?
Instead of PPO's per-token $\beta\log(\pi_\theta/\pi_{ref})$ subtracted in the reward, GRPO subtracts $\beta\,\mathbb{D}_{KL}[\pi_\theta\Vert\pi_{ref}]$ estimated per token by the unbiased estimator of Schulman (2020), Eq. 4, with $\rho=\pi_{ref}(o_{i,t}\mid\cdot)/\pi_\theta(o_{i,t}\mid\cdot)$:

$$
k_3=\rho-\log\rho-1 .
$$

- **Non-negative**: $f(x)=x-\log x-1$ has $f''\gt0$ and minimum $f(1)=0$ (since $\log x\le x-1$). The paper's "guaranteed to be positive" is strictly *non-negative* - it equals 0 only when $\pi_\theta=\pi_{ref}$ (our note; the slides say "can't accidentally reward drifting", the real reason is the shape).
- **Unbiased**: $\mathbb{E}_{\pi_\theta}[\rho]=\sum_o\pi_{ref}(o)=1$, so $\mathbb{E}[k_3]=\mathbb{E}[\log(\pi_\theta/\pi_{ref})]=\mathrm{KL}(\pi_\theta\Vert\pi_{ref})$.
- **Low variance** and never negative, where the naive log-ratio $k_1=-\log\rho$ swings in sign. Worked example ($\pi_\theta=(0.6,0.3,0.1)$, $\pi_{ref}=(0.3,0.5,0.2)$, recomputed): true KL $=0.1933$; $\mathbb{E}[k_1]=0.1933$ (unbiased) but $\mathrm{Var}[k_1]=0.3772$, with negative entries $(0.693,-0.511,-0.693)$; $\mathbb{E}[k_2]=0.2073$ (**biased**, too high) but tiny variance; $\mathbb{E}[k_3]=0.1933$ (unbiased) with $\mathrm{Var}=0.0017$ - about **220x lower variance than $k_1$**, and never negative.
- **Its gradient is a restoring force** (this is Eq. 20's second term): with $\rho=\pi_{ref}/\pi_\theta$, $\nabla_\theta k_3=(1-\rho)\nabla\log\pi_\theta$, so $-\beta k_3$ contributes $\beta(\pi_{ref}/\pi_\theta-1)\,\nabla\log\pi_\theta$. Over-weighting a token relative to the reference pushes it down; under-weighting pushes it up. At $\beta=0.04$: $+0.02$ and $-0.04$-scale corrections.

> *Interactive widget `dsm-k3` is in the HTML version.*

### Q7.6 What were the actual RL hyper-parameters?
Sec. 4.2, RL on DeepSeekMath-Instruct 7B: about **144K** chain-of-thought-format GSM8K/MATH questions from the SFT data ("We exclude other SFT questions" deliberately); reward model built "following Wang et al. (2023b)" (Math-Shepherd) and trained from DeepSeekMath-Base 7B at lr 2e-5; policy lr **1e-6**; KL coefficient **0.04**; **64 outputs** per question; max length **1024**; "training batch size is 1024" (outputs or questions is not stated - unverifiable, guide errata E5); single policy update per exploration stage.

---

## 8. The unified paradigm: one gradient formula, five methods (slides 15-18)

### Q8.1 What is Equation 5?
Sec. 5.2.1 - the gradient of *any* of these training methods:

$$
\nabla_\theta\,\mathcal{J}_{\mathcal A}(\theta)=\mathbb{E}_{(q,o)\sim\mathcal D}\Bigg[\frac{1}{|o|}\sum_{t=1}^{|o|}\underbrace{GC_{\mathcal A}(q,o,t,\pi_{rf})}_{\text{gradient coefficient}}\ \nabla_\theta\log\pi_\theta(o_t\mid q,o_{\lt t})\Bigg].
$$

Three components (slide 22 reuses them): the **data source** $\mathcal D$ (which samples exist at all), the **reward function** $\pi_{rf}$, and the **algorithm** $\mathcal A$ that turns both into the coefficient $GC$. Every derivation is the same one step: write the objective, differentiate, read off what multiplies $\nabla\log\pi_\theta$ (Appendix A.1, our derivation).

| method | data source | reward | gradient coefficient (paper/Table 10) | behaviour (recomputed) |
|---|---|---|---|---|
| SFT | $q,o\sim P_{sft}$ | human selection | $1$ (Eq. 7) | every token pushed up equally, forever |
| RFT | $o\sim\pi_{sft}$ | rule | $\mathbb I(o)$ (Eq. 10) | 1 if answer correct, else 0 |
| DPO | $o^+,o^-\sim\pi_{sft}$ | preference | $\sigma(\beta\Delta^--\beta\Delta^+)$ (Eq. 14) | signed, continuous, **self-limiting**: margin 5 with $\beta=0.5$ gives 0.076, margin 20 gives $4.5\times10^{-5}$ |
| Online RFT | $o\sim\pi_\theta$ | rule | $\mathbb I(o)$ (Eq. 11) | same 0/1, online data |
| PPO | $o\sim\pi_\theta$ | model | $A_t$ from GAE (Eq. 18) | per-token, needs critic |
| GRPO | $\{o_i\}\sim\pi_\theta$ | model | $\hat A_{i,t}+\beta(\pi_{ref}/\pi_\theta-1)$ (Eq. 21) | signed, graded, mean-zero advantage part |

Two derivation notes. (1) With $\pi_{\theta_{old}}=\pi_\theta$ (single update per exploration, Q7.3), PPO's integrand differentiates to $A_t\,\nabla\log\pi_\theta$ and GRPO's to $\big[\hat A_{i,t}+\beta(\pi_{ref}/\pi_\theta-1)\big]\nabla\log\pi_\theta$ - Eqs. 16-17, 19-20. (2) DPO's coefficient multiplies the *chosen* answer positively and the *rejected* answer negatively (Eq. 13 carries the minus). Slide 16's claim "GRPO is the only one whose coefficient is a continuous, signed number" is **incomplete**: DPO's is both continuous and signed too (and self-limiting, unlike SFT's constant 1). The real uniqueness is mean-zero + graded-by-RM-score + online.

> *Interactive widget `dsm-coeff-lab` is in the HTML version.*

### Q8.2 What does "online beats offline" mean, and how is it isolated?
Sec. 5.2.1: "Online sampling denotes that the training data is from the exploration results of the real-time training policy model, while offline sampling denotes that the training data is from the sampling results of the initial SFT model." RFT and DPO are offline; Online RFT and GRPO are online. Figure 5 (experiments on **DeepSeekMath-Instruct 1.3B**): "Online RFT is comparable to RFT in the early stage but gains an absolute advantage in the later stage". Why (our reading, a distribution-shift argument): offline data come from a frozen $\pi_{sft}$, so the gradient is an approximation that ignores importance weights $\pi_\theta/\pi_{sft}$; early on the two policies are nearly identical ("the actor and the SFT model exhibit close resemblance"), later they diverge and the offline gradients polish mistakes the current policy no longer makes. RFT vs Online RFT shares the reward and the coefficient, differing only in the data source, so Figure 5 isolates exactly that axis.

### Q8.3 What does "GRPO beats Online RFT" isolate?
Same online data source, same rule-derived reward signal; the only difference is the gradient coefficient. Online RFT "does not penalize incorrect responses and uniformly reinforces all responses with correct answers at the same level of intensity" while GRPO "uniquely adjusts its gradient coefficient based on the reward value" (Sec. 5.2.1). Figure 5 shows GRPO above Online RFT on both benchmarks - the payoff of signed, graded, mean-zero coefficients (plus, from Q7.2, surprise-scaled pushes). And "GRPO+PS shows superior performance compared to GRPO+OS, indicating the benefits of using fine-grained, step-aware gradient coefficients" - the third rung of the ladder: data source (offline to online), then coefficient (0/1 to graded), then supervision grain (outcome to process). Slides 17 and 18 retell these two contrasts - the numbers live in Figure 5's plot axes (about 56-66% GSM8K, 27-30% MATH), reported qualitatively by the paper, not as table values.

---

## 9. Iterative GRPO and the verified RL gains (slides 19-20)

### Q9.1 What iterates, and why?
Algorithm 1 (Sec. 4.1.4): each outer iteration (i) sets $\pi_{ref}\leftarrow\pi_\theta$, (ii) runs M GRPO steps - sample $G$ outputs per question, score with the reward model, compute group advantages, update the policy, and (iii) retrains the reward model "on new policy samples, with replay of 10% historical data". Two motivations: a reward model trained on an earlier policy's outputs "may not be sufficient to supervise the current policy model" (staleness - its judgments leave its training distribution), and the $\pi_{ref}$ reset re-centres the KL leash on the *latest* good policy, letting the policy travel farther over multiple iterations than one fixed anchor would allow (our reading for the second half). The replay keeps the retrained RM from forgetting its older judgments.

Figure 6 (7B, two iterations): "the iterative RL significantly improves the performance, especially at the first iteration" (Sec. 5.2.1) - the biggest jump comes first, exactly when the RM was staling fastest (slide 19). Small paper quirk: Algorithm 1 line 11 says "maximizing the GRPO objective (Equation 21)" - Eq. 21 is actually the *gradient coefficient*; the objective is Eq. 3 (verified in the paper text; a citation typo).

### Q9.2 What did DeepSeekMath-RL score?
Table 5 (Top-1). RL trains on nothing but the already-known CoT questions of GSM8K and MATH (144K), starting from DeepSeekMath-Instruct 7B - still it beats DeepSeekMath-Instruct "across all evaluation metrics":

| benchmark | Instruct | RL | gain (computed) | RL data? |
|---|---|---|---|---|
| GSM8K (CoT) | 82.9 | 88.2 | +5.3 | in-domain |
| MATH (CoT) | 46.8 | 51.7 | +4.9 | in-domain |
| MGSM-zh (CoT) | 73.2 | 79.6 | +6.4 | out-of-domain |
| CMATH (CoT) | 84.6 | 88.8 | +4.2 | out-of-domain |
| MATH+Python | 57.4 | 58.8 | +1.4 | out-of-domain format |
| GSM8K+Python | 83.7 | 86.7 | +3.0 | out-of-domain format |
| MGSM-zh+Python | 72.0 | 78.4 | +6.4 | out-of-domain format |
| CMATH+Python | 84.3 | 87.6 | +3.3 | out-of-domain format |

Slide 20's three verified gains match, and its CMATH point ("out-of-domain for the RL data ... generalizes beyond exactly what was trained on") is the paper's own design: benchmarks lacking RL data still improved. Context anchors from Table 5: RL 88.2 GSM8K beats every open 7B-70B model; MATH 51.7 is the first open-source pass above 50% (Sec. 1.2) yet still below GPT-4 52.9 / Gemini Ultra 53.2 - and below its own tool-integrated 58.8. With 64-sample self-consistency: **60.9%** on MATH (abstract). Memory bonus (our estimate, not the paper's): about 2 trained + 2 frozen 7B models for PPO $\approx252$ GB of weights in mixed precision vs 1 trained + 2 frozen $\approx140$ GB for GRPO - about **44% less**, and the price is generating $G=64$ samples per question.

---

## 10. Why does RL work here? Pass@K versus Maj@K (slide 21)

### Q10.1 Definitions
For one question with $K$ samples at temperature 0.7 (Fig. 7 caption):

- **Pass@K**: probability that at least one of $K$ samples is correct, $1-(1-p_c)^K$ - "is a correct answer somewhere among K samples?" From $n$ samples with $c$ correct, the unbiased estimate is $1-\binom{n-c}{K}/\binom{n}{K}$. Checked: $n=10,c=3$ gives Pass@1 $=0.300$, Pass@2 $=0.533$, Pass@5 $=0.917$.
- **Maj@K**: "does the most common answer among K samples happen to be correct" - the plurality vote. As $K\to\infty$ it tends to 1 if the correct answer is the *mode* of the answer distribution and to 0 otherwise.

> *Interactive widget `passk` is in the HTML version.*

### Q10.2 What did the experiment show?
Figure 7 (GSM8K and MATH, $K\in\{1,4,8,16,32,64\}$, Instruct vs RL curves): "RL enhances Maj@K's performance but not Pass@K" (Sec. 5.2.2). Try it: toy before/after distributions (values chosen to mirror Fig. 7's shape; all cells enumerated exactly):

- Instruct: correct 0.30, biggest wrong 0.35, then 0.20, 0.15.
- RL: correct 0.45, biggest wrong 0.25, then 0.20, 0.10.

| K | Pass@K Instruct | Pass@K RL | Maj@K Instruct | Maj@K RL |
|---|---|---|---|---|
| 1 | 0.300 | 0.450 | 0.300 | 0.450 |
| 4 | 0.760 | 0.908 | 0.317 | 0.554 |
| 16 | 0.997 | 1.000 | 0.339 | 0.780 |
| 64 | 1.000 | 1.000 | 0.301 | 0.971 |

Both Pass@64 values are already $\approx1$ (correct answer present), so RL can barely move the ceiling. Maj@64 flips from 0.301 - the *wrong* mode wins the vote about 68% of the time (0.677, computed by enumerating all 64-vote count vectors) - to 0.971. That is the slide's whole point in four numbers.

> *Interactive widget `dsm-sharpen` is in the HTML version.*

<svg viewBox="0 0 860 300" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,sans-serif" font-size="12.5">
<text x="200" y="24" text-anchor="middle" font-weight="bold">Instruct: answer distribution (one question)</text>
<text x="620" y="24" text-anchor="middle" font-weight="bold">After GRPO (same question)</text>
<line x1="40" y1="238" x2="380" y2="238" stroke="#444"/><line x1="460" y1="238" x2="800" y2="238" stroke="#444"/>
<rect x="70" y="154" width="60" height="84" fill="#2f9e44"/><rect x="150" y="140" width="60" height="98" fill="#c92a2a"/>
<rect x="230" y="182" width="60" height="56" fill="#c92a2a"/><rect x="310" y="196" width="60" height="42" fill="#c92a2a"/>
<text x="100" y="146" text-anchor="middle">0.30</text><text x="180" y="132" text-anchor="middle">0.35</text><text x="260" y="174" text-anchor="middle">0.20</text><text x="340" y="188" text-anchor="middle">0.15</text>
<rect x="490" y="112" width="60" height="126" fill="#2f9e44"/><rect x="570" y="168" width="60" height="70" fill="#c92a2a"/>
<rect x="650" y="182" width="60" height="56" fill="#c92a2a"/><rect x="730" y="210" width="50" height="28" fill="#c92a2a"/>
<text x="520" y="104" text-anchor="middle">0.45</text><text x="600" y="160" text-anchor="middle">0.25</text><text x="680" y="174" text-anchor="middle">0.20</text><text x="755" y="202" text-anchor="middle">0.10</text>
<text x="100" y="258" text-anchor="middle">correct</text><text x="245" y="258" text-anchor="middle">wrong answers</text>
<text x="520" y="258" text-anchor="middle">correct</text><text x="665" y="258" text-anchor="middle">wrong answers</text>
<text x="200" y="282" text-anchor="middle">Pass@64 = 1.00, Maj@64 = 0.301 (the 0.35 wrong mode wins the vote)</text>
<text x="620" y="282" text-anchor="middle">Pass@64 = 1.00, Maj@64 = 0.971 (the correct mode wins the vote)</text>
<text x="430" y="296" text-anchor="middle" fill="#555">A question with P(correct) = 0 stays at 0 for both metrics - Pass@K is the ceiling, Maj@K is what sharpening moves.</text>
</svg>

### Q10.3 What does the paper conclude from this?
"RL enhances the model's overall performance by rendering the output distribution more robust ... the improvement is attributed to boosting the correct response from TopK rather than the enhancement of fundamental capabilities" (Sec. 5.2.2), citing Wang et al. (2023a) on a misalignment problem in SFT models that preference alignment can fix. Our reading: in *this* setup - in-distribution SFT questions, naive nucleus sampling, a learned RM - RL re-weights answers the model can already produce; it makes the correct answer more likely to *win the vote*, so plain Top-1 decoding harvests it.

### Q10.4 What would move Pass@K?
The paper's own answer (Sec. 5.2.3): out-of-distribution prompts, better exploration (tree-search decoding), and reward models that generalise. A question with $p_c=0$ (correct answer never sampled) stays at 0 under any sharpening - Pass@K's ceiling is set by the model's coverage, not by its ranking.

---

## 11. Limits and open threads (slide 22, plus Sec. 6)

### Q11.1 What are the three directions, mapped onto Equation 5?
Slide 22 mirrors Sec. 5.2.3:

| component | paper's statement | direction named |
|---|---|---|
| Data source | "we only use the questions from the instruction tuning stage and a naive nucleus sampling" - a candidate reason "that our RL pipeline only improves the Maj@K performance" | OOD prompts, tree-search decoding, efficient inference for exploration |
| Algorithm | "all methods now fully TRUST the signal of the reward function" - yet "even the PRM800K datasets ... still contain approximately 20% of incorrectly annotations" | reward-noise-robust RL; weak-to-strong alignment methods |
| Reward function | RMs must generalise OOD, or RL "may merely stabilize the distribution of LLMs rather than improve their fundamental capabilities"; and RMs should express uncertainty | better process reward models at scale |

### Q11.2 What limitations does the paper itself state?
Sec. 6: quantitative reasoning is much stronger than "geometry and theorem-proof" ("in our dry run, the model cannot handle problems related to triangles and ellipses, which may indicate data selection bias in pre-training and fine-tuning"); and "restricted by the model scale, DeepSeekMath is worse than GPT-4 on few-shot capability" (similar zero- and few-shot scores, while GPT-4 improves with examples).

### Q11.3 How did DeepSeek-R1 change GRPO?
Two slides disagree with each other: slide 3 says GRPO was "used unchanged in DeepSeek-R1", slide 13 says R1 simplified to one ratio per whole response. The paper trail (guide 32, errata E2, R1 Sec. 3.2.1 and Eq. 1): R1 keeps the group advantages and the KL-in-loss, but writes the ratio per **sequence**, uses clip $\varepsilon=10$ in stage 2 (a lower value "can lead to the truncation of gradients for a significant number of tokens"), later makes rewards rule-based, and resets $\pi_{ref}$ every 400 steps. So "used unchanged" is a slide error; slide 13's technical note is the correct one.

---

## Reading list (slide 23)

- **Paper**: Shao et al., DeepSeekMath, https://arxiv.org/abs/2402.03300 (v3; HTML with the grey maj@32 cells: https://arxiv.org/html/2402.03300v3).
- **Official repository** (evaluation code and checkpoints; the RL training code is not released): https://github.com/deepseek-ai/DeepSeek-Math. Evaluation README with the exact CoT / tool-integrated prompts: `evaluation/README.md`. Model cards: HF `deepseek-ai/deepseek-math-7b-rl` and `-instruct` (CoT prompt template; MIT code licence, DeepSeek model licence).
- PPO: Schulman et al., https://arxiv.org/abs/1707.06347; KL estimator: Schulman, *Approximating KL divergence*, http://joschu.net/blog/kl-approx.html.
- Verified chapter with the derivations and errata: `guide/31-deepseekmath.md`; the sequel: `guide/32-deepseek-r1.md`; the RL foundations: `guide/30-rl-rlhf-rlvr-grpo.md`.
- Slide-listed third-party reads (not independently verified here): Raschka's PPO-vs-GRPO survey; Yamani's GRPO walkthrough (Hugging Face LLM Course); Sulahian's pipeline reproduction; Lambert's Interconnects post on GRPO variants.

---

## Revision bullets

- Two contributions: a 120.2B-token math corpus mined from Common Crawl by an iteratively retrained fastText classifier (35.5M pages in 4 rounds; stop because 98% of iteration 4's data was already collected), and GRPO, which drops PPO's value network.
- Pipeline: OpenWebMath seed (500K pos / 500K neg), fastText (dim 256, lr 0.1, 3-gram, min count 3, 3 epochs), 40B deduplicated CC pages scored and kept top-40B tokens (probe experiments at 40/80/120/160B); domains with over 10% collected share marked math; humans annotate URL patterns; uncollected matching pages join the seed; 10-gram decontamination against GSM8K/MATH/CMATH/AGIEval.
- Corpus evidence: beats MathPile/OpenWebMath/Proof-Pile-2 on all 8 benchmarks at 1.3B/150B tokens (GSM8K 23.8, MATH 13.6, CMATH 41.5); passes 16.85/11.03/2.89/1.25 explain the plateaus; the 50B-token point isolates quality from repetition.
- Base 7B = Coder-v1.5 + 500B tokens (56% corpus, 4% AlgebraicStack, 10% arXiv, 20% code, 10% text), lr 4.2e-4, batch 10M: GSM8K 64.2, MATH 36.2 (beats Minerva 540B's 58.8/33.6; loses OCW and MMLU-STEM); MMLU 42.9 to 54.9, BBH 42.9 to 59.5, code flat.
- Code-first beats a general-token control on every column at 1.3B (21.9 vs 19.1 GSM8K); mixing helps tools (19.7/13.5) but hurts no-tool math and prevents code forgetting (HumanEval 29.3); arXiv-only training gives no gain, sometimes loss (miniF2F-test 21.7 to 16.4 / 11.9 at 7B).
- SFT: 776K examples (CoT/PoT/tool), 500 steps x batch 256, constant lr 5e-5, at most 524M tokens (0.10% of pre-training); Instruct: GSM8K 82.9, MATH 46.8 (9.1 over the best open rival).
- GRPO: $\hat A_{i,t}=(r_i-\bar r)/\mathrm{std}$ (outcome) summed per token; $\sum\hat A=0$, $\sum\hat A^2=G$; binary closed form $+\sqrt{(1-p)/p}$, $-\sqrt{p/(1-p)}$; all-equal groups give zero gradient. Process mode: pooled step-reward normalisation, advantage = reward-to-go.
- KL: $k_3=\rho-\log\rho-1$, $\rho=\pi_{ref}/\pi_\theta$; non-negative, unbiased ($\mathbb E\rho=1$), variance about 220x below the naive log-ratio; gradient $\beta(\pi_{ref}/\pi_\theta-1)\nabla\log\pi_\theta$, a restoring force; sits in the loss, not the reward.
- Single update per exploration stage makes $\pi_\theta=\pi_{\theta_{old}}$, $\rho=1$, so the clip never binds in this paper's runs (that is why Appendix A.1 drops min/clip).
- Unified paradigm (Eq. 5): gradient $=\mathbb E_{\mathcal D}[\frac1{|o|}\sum_t GC\,\nabla\log\pi_\theta]$. GCs: SFT 1; RFT/Online RFT $\mathbb I(o)$; DPO $\sigma(\beta\Delta^--\beta\Delta^+)$ (also continuous and signed, self-limiting); PPO $A_t$; GRPO $\hat A+\beta(\pi_{ref}/\pi_\theta-1)$.
- Fig. 5 ladder (1.3B): offline $\lt$ online (data source), 0/1 $\lt$ graded (coefficient), outcome $\lt$ process (grain).
- Iterative GRPO: RM retrained on fresh samples with 10% replay, $\pi_{ref}$ reset each iteration; biggest jump at iteration 1 (Fig. 6).
- RL results (144K CoT questions, $G=64$, $\beta=0.04$, policy lr 1e-6, RM lr 2e-5, max 1024): GSM8K 88.2 (+5.3), MATH 51.7 (+4.9, first open model over 50%), MGSM-zh 79.6, CMATH 88.8; tool-integrated MATH 58.8; maj@64 self-consistency 60.9 on MATH.
- Why RL works: Fig. 7 shows Maj@K up, Pass@K flat - probability sharpening onto answers already in the sample space ("boosting the correct response from TopK"), not new capability; $p_c=0$ questions stay 0.
- Open threads: OOD prompts and better decoding; noise-robust algorithms (PRM800K has about 20% label errors); RM generalisation/uncertainty/process RM. Stated limits: weak geometry/theorem proving (triangles and ellipses dry run) and weak few-shot scaling vs GPT-4. R1 later changes the ratio to per-sequence with $\varepsilon=10$.

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / repo / code says | Status |
|---|---|---|---|
| Slide 2, "51.7% ... approaching GPT-4 and Gemini-Ultra" | approaching | GPT-4 52.9, Gemini Ultra 53.2 (Table 5, Top-1 CoT); Gemini Ultra's 94.4 GSM8K cell is maj@32 grey | confirmed; "approaching" is exact |
| Slide 3, "2.3x larger than any prior public corpus" | 2.3x | 120.2/51.9 = 2.32 vs Proof-Pile-2; 8.84 vs OpenWebMath; ~7x Minerva's 17.5B web pages (guide E2) | confirmed |
| Slide 3, "used unchanged in DeepSeek-R1" | unchanged | R1: sequence-level ratio, $\varepsilon=10$ in stage 2, 400-step reference resets (guide 32) | corrected (slide 13's note is right) |
| Slide 5, "nearly 9x (120.2B vs 13.6B), verified" | 9x | 8.84x | confirmed |
| Slide 5, stop rule 98%; 35.5M pages; 4 iterations | as stated | Sec. 2.1 verbatim | confirmed |
| Slide 6, "Proof-Pile-2 barely helps [Chinese]" | barely helps | paper: "limited improvement and may even hinder"; PP-2 adds +7.6 CMATH but -6.2 Gaokao-QA | corrected (slide overstates) |
| Slide 6, wins every benchmark | every | Table 1: best in all 8 columns (23.8/13.6/4.8/56.3/33.1/41.5/5.9/23.6) | confirmed |
| Slide 7, plateau story | repetition | passes 16.85/11.03/2.89/1.25; plus Fig. 3's 50B-token point = quality, not only size | confirmed, made complete |
| Slide 8, beats all open baselines; > Minerva 540B | as stated | Table 2: yes on all 8 vs open; Minerva comparison true on GSM8K +5.4 / MATH +2.6, false on OCW (15.4 vs 17.6) and MMLU-STEM (56.5 vs 63.9) | confirmed with caveat |
| Slide 9, code-first | controlled | Table 6: 21.9 vs 19.1, 17.4 vs 14.3 - the control is general-400B; experiment at 1.3B, 7B itself not ablated | confirmed; scale nuance added |
| Slide 10, arXiv no help | confirmed | Tables 8-9; paper's own three untested caveats | confirmed |
| Slide 11, "another network roughly the size of the policy" | as stated | Sec. 4.1.1: "another model of comparable size as the policy model" | confirmed |
| Slide 12, "generating a few extra rollouts is far less expensive" | cost argument | not stated in the paper in those words | slide-only (unverified) |
| Slide 13, GRPO objective | Eq. 3 | matches; token-level clip; KL in loss; R1 difference confirmed in R1 Eq. 1 | confirmed |
| Slide 14, KL "can't accidentally reward drifting" | drift | correct reason is $k_3\ge0$ with equality only at $\rho=1$; paper says "guaranteed to be positive", strictly non-negative | clarified |
| Slide 14, one advantage per response (outcome) | as stated | Sec. 4.1.2 $\hat A_{i,t}=\tilde r_i$ for all tokens | confirmed; std divisor unverifiable (E3, no training code in repo) |
| Slide 16, "GRPO is the only one [continuous, signed]" | only GRPO | DPO's Eq. 14 coefficient is also continuous and signed (self-limiting); SFT/RFT/others as slide says | corrected (slide incomplete) |
| Slide 17/18, online beats offline; GRPO beats Online RFT; PS beats OS | Figure 5 | Fig. 5, qualitative, about 56-66% GSM8K / 27-30% MATH axes; experiment model is DeepSeekMath-Instruct 1.3B | confirmed (paper reports no numbers) |
| Slide 19, 10% replay; reference reset; biggest jump in iteration 1 | as stated | Algorithm 1; Sec. 4.1.4 "10% of historical data"; "especially at the first iteration" | confirmed; Algorithm 1's "Equation 21" link is a paper typo (objective is Eq. 3) |
| Slide 20, gains +5.3/+4.9/+4.2; out-of-domain | as stated | Table 5 recomputed (+5.3, +4.9, +6.4 MGSM-zh, +4.2; tool rows +3.0/+1.4/+6.4/+3.3); 144K CoT questions only | confirmed |
| Slide 21, Maj@K up, Pass@K not | as stated | Fig. 7, temperature 0.7, K in {1,...,64}; Sec. 5.2.2 | confirmed |
| Repo | "official code, data, model checkpoints" | evaluation/ + replicate/ + HF checkpoints only; MIT code licence, model licence; eval README prompt "{question}\nPlease reason step by step, and put your final answer within \boxed{}." | confirmed; RL training code absent |
| RL "training batch size is 1024" | not on slides | Sec. 4.2; outputs vs questions not stated | could not verify (guide E5) |
| $\mathrm{std}(\mathbf r)$ divisor | not on slides | Sec. 4.1.2 leaves it unstated; population used throughout this lesson; differs from sample std by $\sqrt{G/(G-1)}\approx1.008$ at $G=64$ | could not verify (guide E3) |

Every number in this lesson was recomputed in node (`scratchpad/wtest/dwtest_deepseekmath.js`): corpus ratios and passes, tokens/page, mixture splits, SFT token bound, all advantage tables, the KL estimator table with variances, DPO/PPO/GRPO coefficients, the memory estimate, RL gains and margins, the Pass@K/Maj@K tables (exact enumeration), the pipeline toy, and the Table 7/8 deltas.
