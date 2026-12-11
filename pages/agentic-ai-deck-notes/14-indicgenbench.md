# IndicGenBench: can an LLM *write* in 29 Indic languages? (a question-driven lesson)

Deck: `slides/indicgenbench_indicgenbench-slides.pdf` (30 slides). Main sources: the **paper** Singh, Gupta, Bharadwaj, Tewari, Talukdar (Google Research India), *IndicGenBench: A Multilingual Benchmark to Evaluate Generation Capabilities of LLMs on Indic Languages*, ACL 2024, arXiv 2404.16816 v2 (I read the whole paper, with tables 1-22), the **official data repository** `google-research-datasets/indic-gen-bench` (README checked 11 Dec 2026), the **Airavata model card** on Hugging Face, and the verified chapter `guide/21-indicgenbench.md` (its numbers were re-checked against the paper before use, not copied).
Rule: the paper and the code decide what is true. The slides decide only the order of study. Slide-only numbers are marked *slide-only (unverified)*; figure values I measured myself from plots are marked *Figure-measured (approx)*.
The boxes with sliders and buttons are interactive (open the HTML version). Reused shared widget: `metric-f1`.
Companion: the previous lesson 13 covers the understanding benchmark [IndicXTREME](13-indicxtreme.md).

---

## 0. The flow of the deck

One question drives the deck: **a chatbot may *understand* Hindi, but can it *produce* correct Santali, Tibetan or Odia text — and how would we know?** IndicGenBench's answer: take four trusted English benchmarks, pay professional translators to extend them into up to 29 Indic languages, and score *generation*.

<svg viewBox="0 0 860 190" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar14" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="90" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="90" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar14)"><path d="M200,85 L228,85"/><path d="M420,85 L448,85"/><path d="M640,85 L668,85"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="64" font-weight="bold">1. The problem</text><text x="105" y="84">generation is what users</text><text x="105" y="102">see; LLMs lag English</text><text x="105" y="120">on every task</text>
<text x="325" y="64" font-weight="bold">2. Build the data</text><text x="325" y="84">4 source benchmarks,</text><text x="325" y="102">translate into 29 langs,</text><text x="325" y="120">5 tasks, chrF + token-F1</text>
<text x="545" y="62" font-weight="bold">3. Pick metrics</text><text x="545" y="82">chrF for long text,</text><text x="545" y="100">token-F1 for spans,</text><text x="545" y="118">macro avg over languages</text>
<text x="760" y="64" font-weight="bold">4. Measure</text><text x="760" y="84">7 LLM families, tiers</text><text x="760" y="102">and shots, exemplar</text><text x="760" y="120">language, FT vs ICL, tax</text>
</g>
<text x="430" y="165" text-anchor="middle" fill="#666">Idea chain: same items in every language, honest metrics, then one leaderboard and the reasons behind every gap.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (the gap), 3 (scope, tiers), 4 (five tasks), 5 (why translate), 7, 9, 11, 13, 14, 16 (build + coverage), 17 (metrics), 18 (leaderboard), 19 (tiers, asymmetry), 20 (shots), 21 (exemplar language), 22 (FT vs ICL), 23-24 (tokenizer), 25 (Indic LLM), 26-28 (errors) | full sections with questions |
| EXAMPLE | 8 (CrossSum-IN example), 10 (FLORES-IN example), 12 (XQuAD-IN example), 15 (XorQA-IN example) | small tables inside Sections 2 and 4 |
| REFERENCE | 1 (title), 6 (annotators and pay), 29 (licences), 30 (reading list) | Sections 3, 14 |

### Background box: words you need first

- **LLM / decoder**: a model that predicts the next token; it *generates* text token by token. GPT-4, PaLM-2, LLaMA, Gemma, BLOOM are decoders.
- **Encoder, NLU**: a model like BERT that turns text into vectors; natural-language *understanding* tasks score a **label** (positive/negative) or a **span index**. The model never writes a sentence.
- **NLG (generation)**: the output is free text. Here: summaries, translations, answers.
- **Benchmark**: a fixed test set with answers, plus a scoring rule.
- **Multi-way parallel**: the *same* source items exist in every included language (same article, same sentence, same question). Comparing languages then holds the task fixed.
- **Resource tier**: Higher (9), Medium (7), Low (13) — grouped by how much web text the language has. "Higher" is **relative**: even Hindi is small next to English.
- **Script**: the writing system (Devanagari, Bengali, Telugu, ...). Related languages often share a script; 13 scripts appear here.
- **Shot / in-context example (exemplar)**: one worked example placed in the prompt. "One-shot" = one exemplar, "few-shot" = several.
- **Fine-tuning**: updating the model's weights on a small task dataset.
- **Instruction-tuned (IT)** vs **pretrained (PT)**: IT models are tuned to follow instructions; PT models just continue text.
- **chrF**: character n-gram F-score between the model's text and a reference; missing characters are punished 4x more than extra ones (beta = 2). Used for long outputs.
- **SQuAD token-F1**: overlap of word tokens between a short answer and a gold span (see lesson 13).
- **Tokenizer fertility**: how many sub-word tokens one word costs, on average.
- **Xx**: shorthand for "the target Indic language" (xx to en = translate into English).

---

## 1. Why a generation benchmark is a different test (slides 2-3)

### Q1.1 What gap does IndicGenBench fill that IndicXTREME did not?
IndicXTREME scores *understanding*: an encoder answers classification questions about Indic text, fine-tuned on English. Nobody ever has to write Hindi. User-facing tasks are different: "summarise this notice in Chhattisgarhi", "translate to Santali", "answer in Telugu". The paper's abstract says the benchmark evaluates "user-facing generation tasks" (Abstract; Sec. 1). A model can classify correctly and still write broken verb inflections, wrong script, or drift into Hindi — and only a generation benchmark can see it.

### Q1.2 How does scoring change when the output is free text?
Three structural differences (our reading, built on the paper's metric choice in Sec. 3):

| Dimension | Classification / understanding | Generation |
|---|---|---|
| Output | one label from a closed set | any string in the target language |
| Chance level | guessable (50%, 33%) | near 0: no partial credit for nonsense |
| Metric | accuracy, span F1 | overlap of characters (chrF) or answer tokens (token-F1) |
| Reference risk | labels are exact | the gold text is one translator's choice |
| Failure modes tested | comprehension | comprehension **plus** fluency, script, inflection, staying in-language |

The measurement risk (paper Sec. 6 states it as a limitation): translated data "may miss some India-specific entities and linguistic nuances".

### Q1.3 What does the benchmark find about understanding vs generation?
The paper's headline asymmetry: translating **into** a low-resource language degrades much faster than translating **out of** it. For PaLM-2-L on FLORES-IN, English→target drops 56.9 → 41.9 chrF from higher to low tier, while target→English drops only 68.2 → 62.6 (Table 3). The paper's reading: "current LLMs are better at understanding than generation" (Sec. 3.2a). Why the asymmetry? (our reading) To translate out, the model must place correct probability on every target token; writing a low-resource language is the weakest skill, while input can be read through cognates, entities and script overlap. This is tested again with the two XorQA tasks in Section 7.

---

## 2. Scope: 29 languages, three tiers, five tasks (slides 3-4, 16)

### Q2.1 Which languages, and how are they grouped?
29 Indic languages, 13 writing scripts, 4 language families (Table 7). Tiers follow "the availability of web text resources" (Sec. 2), refined by Google Translate coverage and Doddapaneni et al. (2023), which uses Joshi et al. (2020) (App. A):

- **Higher (9):** Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Tamil, Telugu, Urdu.
- **Medium (7):** Assamese, Bhojpuri, Nepali, Odia, Punjabi, Pashto, Sanskrit.
- **Low (13):** Awadhi, Haryanvi, Tibetan, Garhwali, Konkani, Chhattisgarhi, Rajasthani, Maithili, Manipuri (Meitei script; the paper writes "Meithi"), Malvi, Marwari, Santali (Ol Chiki), Bodo.

Nine plus seven plus thirteen = 29. "Higher" is relative, and the paper is explicit (footnote 2): "there are only 160K Hindi Wikipedia articles" against 6.6M+ English — a ratio of $6.6/0.16 \approx 41$ (recomputed).

### Q2.2 Why do some sources say "4 tasks" and others "5"?
Both are right. The **paper** counts five tasks because XorQA-IN is scored in **two variants** (Table 1): CrossSum-IN, FLORES-IN, XQuAD-IN, XORQA-IN-XX, XORQA-IN-EN. The **official repository** ships four dataset folders (`crosssum_in`, `flores_in`, `xquad_in`, `xorqa_in`), because both XorQA variants share one dataset with both answer strings. Five tasks, four datasets — one release.

### Q2.3 What exactly is the input and output of each task?

| Task | Input | Output | Metric | Source |
|---|---|---|---|---|
| CrossSum-IN | English news article | summary in the target language | chrF | CrossSum (XL-Sum, BBC) |
| FLORES-IN | one sentence (both directions: en→xx, xx→en) | one-sentence translation | chrF | FLORES-200 |
| XQuAD-IN | passage + question, **all in one Indic language** | short answer span from the passage | token-F1 | XQuAD (from SQuAD) |
| XORQA-IN-EN | question in an Indic language + **English passage** | answer span in **English** | token-F1 | XOR-TyDi |
| XORQA-IN-XX | same input | answer span **in the question's language** | token-F1 | new variant |

The two XorQA variants reuse the same data but test different skills: -EN checks the model can find the answer through a language barrier, -XX checks it can then *write* the answer in the user's language. On XorQA-IN-XX, an English answer scores token-F1 = 0 against an Indic gold span (no shared tokens), so the metric itself enforces "answer in the right language".

Slide 14 calls XorQA-IN-EN "cross-lingual retrieval"; note (our reading): in IndicGenBench the gold passage is *given*, so no retrieval happens — it is cross-lingual reading comprehension, inherited from XOR-TyDi's setup.

### Q2.4 Which languages are in which task? (slide 16)

| Task | Languages | Who is missing |
|---|---|---|
| CrossSum-IN | 29 | none |
| FLORES-IN | 29 | none |
| XQuAD-IN | **12** | 17 languages |
| XORQA-IN-XX / -EN | 28 | only **Nepali** ("We do not collect translations for Nepali", footnote 5) |

XQuAD-IN = "all 9 higher-resource languages … and 3 medium-resources languages, namely, Assamese, Odia, and Punjabi" (footnote 3). **The slide says 11 — that is wrong**: nine plus three is twelve, and Table 19 lists twelve Indic language rows plus English, and the repo confirms 12. The slide's own parenthetical "plus the 3 medium-resource languages" already implies 9+3.

### Q2.5 How big is each dataset? (recomputed from the paper's own numbers)

| Task | per language | languages | total | Paper Table 1 splits |
|---|---|---|---|---|
| CrossSum-IN | 100 train + 100 dev + 500 test = 700 | 29 | 700×29 = 20,300 ("20.3k") | 2.9k / 2.9k / 14.5k |
| FLORES-IN | 997 + 1012 = 2,009 | 29 | 2,009×29 = 58,261 ("58.2k") | – / 28.9k / 29.3k |
| XQuAD-IN | 20/100 + 20/100 + 240/1190 passages/QA | 12 | 3,360 passages; 1,390×12 = 16,680 QA ("16.6k") | 1.2k / 1.2k / 14.3k |
| XORQA-IN (each) | 100 + 500 + 539 = 1,139 | 28 | 1,139×28 = 31,892 ("32k") | 2.8k / 14k / 15.1k |

Two rounding details: 1190×12 = 14,280, which the paper prints as 14.3k and the repo README prints as 14.2k (both describe 14,280; the repo truncates). And the repo's `flores_in` "dev"/"test" filenames are FLORES-200's *dev* (997) and *devtest* (1012); FLORES-200's own 992-sentence test set "is not public" (Sec. 2), the same reason XOR-TyDi's test set is absent (footnote 4).

---

## 3. Why translate instead of writing fresh data? (slides 5-6)

### Q3.1 What are the paper's three stated reasons?
From Sec. 2 (each quoted idea verified):

1. **Multi-way parallel data.** Translating the same items "allows researchers to attribute performance due to task knowledge vs. language understanding". With per-item scores $s_{i\ell} = \mu + a_i + b_\ell + \varepsilon_{i\ell}$ (item difficulty $a_i$, language effect $b_\ell$), comparing languages on the *same* items cancels $a_i$ exactly; with independent items the item-difficulty difference $ \bar a_{I_\ell} - \bar a_{I_{\ell'}}$ never cancels. (The regression-sketch is our formalisation; the paper's claim is the first bullet.)
2. **No clean source corpus.** "For many low-resource languages in INDICGENBENCH, clean text knowledge corpus (e.g., Wikipedia) is not available" — you cannot scrape a BBC-like set in Awadhi or Malvi.
3. **Inherited quality control.** "By focusing only on translation quality in the target Indic languages, we are able to leverage the quality control that went into designing the source benchmarks." Annotators only had to get the *translation* right; the passages, questions and answers were already tested.

The cost side (paper Sec. 6, plus critiques in Section 14): English-centric content, translation artefacts, one gold string per item, inherited licences, possible contamination from long-public sources.

### Q3.2 Who translated, and for how much? (slide 6)
"Annotators were professional data labelers" — contractors at the authors' organisation and at a vendor, "paid competitive rates in compliance with applicable labor laws and prevailing market rates" (Sec. 2). Pay varied by language "ranging from USD 2.80 per hour for Pashto to USD 15.90 per hour for Tibetan" — a factor of $15.90/2.80 = 5.68$ between the cheapest and the most expensive language, following local market rates. Only *translation* quality was managed; the slide's implication (there was no separate QA of task design) follows from reason 3 above.

---

## 4. How each dataset was built (slides 7-16)

### Q4.1 CrossSum-IN (slides 7-8)
CrossSum (Bhattacharjee et al., 2023) is multi-way parallel summarisation in 45 languages, built from XL-Sum's BBC news articles. Steps: sample **700** English article-summary pairs (100 train / 100 dev / 500 test); translate the **summary only** into each target language, "while the article stays in English" (the model's job is producing the summary *directly* in the target language, never via an intermediate English summary — the slide's point). CrossSum already covered 9 of the 29; for those, 100/100/500 examples were *resampled* from the original data "to maintain equity" (Sec. 2) so every language has the same size. The remaining 20 languages needed freshly collected human translations of the English summaries — and the paper claims this yields "the first-ever evaluation dataset for up to 18 Indic languages" (Sec. 2; I could not verify the exact 18 count against CrossSum's own language list).

Slide 8's point stands: colour-coded span alignment comes from CrossSum's matching pipeline; it is a property of the *source* dataset (slide-only description).

### Q4.2 FLORES-IN (slides 9-10)
FLORES-200 (NLLB) already had human translations in 22 of the 29 languages. The remaining 7 were translated by humans, giving 2,009 sentences per language (997 dev + 1,012 devtest), 58,261 examples total. This is *sentence-level* translation: one sentence in, one sentence out, no context and no question (slide 10), which is exactly what makes every language's output directly comparable. **FLORES-IN is the only task with no training split** (Table 1 shows "-"), because FLORES-200 ships no train set — exemplars for prompting come "from the dev set in the case of FLORES-IN" (App. C).

### Q4.3 XQuAD-IN (slides 11-12)
XQuAD (Artetxe et al., 2020) translated 240 passages and 1,190 QA pairs from the SQuAD v1.1 dev set into 10 languages ("Hindi being the only Indic language", Sec. 2). IndicGenBench reuses that set **as the test set**, and builds new train/dev splits from SQuAD itself: 20 passages / 100 QA pairs from SQuAD train, and 20/100 from SQuAD dev. All 280 passages and 1,390 QA pairs were translated into 12 Indic languages. Slide 12's "multilingual" definition matches Sec. 2: passage, question and answer are **all in the same Indic language** at a time (the paper's example is Punjabi). Unlike FLORES there is no second direction: nothing is asked through English.

### Q4.4 XorQA-IN, the two-stage pivot (slides 13-15)
XOR-TyDi has questions in non-English languages, English passages and English answers; its Indic languages are Bengali and Telugu. Test = the 302 Bengali + 237 Telugu = 539 examples "from the XOR-TYDI dev set" (its test set is not public, footnote 4). Train/dev = 600 examples sampled from XOR-TyDi's train (100 / 500, equally Bengali and Telugu). Then two translation stages:

- Stage 1: translate the Bengali/Telugu questions into English (normalising the source side);
- Stage 2: fan the English questions out into every target language (Xx-question), and separately translate the English answers into every target language (Xx-answer).

<svg viewBox="0 0 840 210" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="12.5">
<defs><marker id="a14" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#444"/></marker></defs>
<text x="420" y="20" text-anchor="middle" font-size="15" font-weight="bold">XorQA-IN: pivot through English, then recombine into two tasks</text>
<rect x="20" y="45" width="170" height="64" rx="6" fill="#e7f0ff" stroke="#4c6ef5"/>
<text x="105" y="66" text-anchor="middle">XOR-TyDi: 302 Bn + 237 Te</text><text x="105" y="84" text-anchor="middle" font-size="11.5">En passage, En answer</text><text x="105" y="99" text-anchor="middle" font-size="11.5">test (dev of XOR-TyDi)</text>
<rect x="240" y="45" width="150" height="64" rx="6" fill="#fff4e0" stroke="#f08c00"/>
<text x="315" y="66" text-anchor="middle">Stage 1: Bn/Te Q</text><text x="315" y="84" text-anchor="middle" font-size="11.5">human: to English Q</text><text x="315" y="99" text-anchor="middle" font-size="11.5">+ En answers given</text>
<rect x="440" y="20" width="200" height="46" rx="6" fill="#fff4e0" stroke="#f08c00"/>
<text x="540" y="40" text-anchor="middle">Stage 2a: En Q -> Xx Q</text><text x="540" y="56" text-anchor="middle" font-size="11.5">28 languages (no Nepali)</text>
<rect x="440" y="88" width="200" height="46" rx="6" fill="#fff4e0" stroke="#f08c00"/>
<text x="540" y="108" text-anchor="middle">Stage 2b: En answer -> Xx answer</text><text x="540" y="124" text-anchor="middle" font-size="11.5">same 28 languages</text>
<g stroke="#444" stroke-width="1.4" marker-end="url(#a14)"><line x1="190" y1="77" x2="238" y2="77"/><line x1="390" y1="70" x2="438" y2="45"/><line x1="390" y1="86" x2="438" y2="110"/></g>
<rect x="130" y="150" width="260" height="50" rx="6" fill="#e6fcf5" stroke="#0ca678"/>
<text x="260" y="171" text-anchor="middle" font-weight="bold">XorQA-IN-EN</text><text x="260" y="189" text-anchor="middle" font-size="11.5">(Xx Q, En passage) -> En answer, token-F1</text>
<rect x="450" y="150" width="260" height="50" rx="6" fill="#e6fcf5" stroke="#0ca678"/>
<text x="580" y="171" text-anchor="middle" font-weight="bold">XorQA-IN-XX (new)</text><text x="580" y="189" text-anchor="middle" font-size="11.5">(Xx Q, En passage) -> Xx answer, token-F1</text>
<g stroke="#444" stroke-width="1.4" marker-end="url(#a14)"><line x1="520" y1="66" x2="330" y2="148"/><line x1="580" y1="134" x2="580" y2="148"/></g>
<text x="420" y="205" text-anchor="middle" font-size="11.5">Why pivot? One normalisation plus N fan-outs, instead of translators for every (Bn or Te) -> target pair.</text>
</svg>

Why a pivot at all? Without one, the question side alone would need up to $2 \times 28 = 56$ distinct source→target translator briefs (every Bengali and Telugu question into every target language), each a different language pair to hire for. Normalising through English needs one Bn/Te→English pass, plus one fixed En→target pass per language that every remaining task reuses (both XorQA variants; the answer side is English-source in any case). Sec. 2 describes the two stages. The price is one extra human step whose errors propagate to all 28 targets (our reading).

### Q4.5 Why do all four constructions share one shape?
Every task: (1) pick a subset of a public, quality-controlled English-source dataset; (2) reuse existing Indic translations where they exist, pay for the rest; (3) keep every language at the same size per task; (4) ship a small train split (except FLORES-IN) "for efficient adaptation of LLMs" via fine-tuning or in-context learning (Sec. 2). The example slides (8, 10, 12, 15) illustrate exactly this shape from the paper's Table 1; the span colour-coding on slide 8 and the red/blue error highlights on slides 27-28 correspond to the paper's Figures 1-style examples and Figures 4-5 respectively (I could not re-verify their rendering from the extracted slide text).

---

## 5. The metrics: chrF and token-F1 (slide 17)

### Q5.1 Why chrF for CrossSum-IN and FLORES-IN?
The paper (Sec. 3, Evaluation Metrics): "token-level metrics like ROUGE and BLEU are not reliable for low-resource languages" — citing Bapna et al. (2022) — "since tokenization itself is often the weak link" (slide 17's phrasing). So summarisation and translation are scored with chrF (Popović, 2015), the character n-gram F-score. chrF needs no word tokenizer at all, and it gives partial credit for a partly correct word.

**chrF, exactly as `sacrebleu` computes it.** Remove spaces; for each character n-gram order $n = 1..N$ (default $N=6$), let $C_n$ be the multiset of n-grams, and write $m_n$ for the clipped matches (min of counts). Per order:

$$P_n = \frac{m_n}{\lvert C_n(\hat y)\rvert},\qquad R_n = \frac{m_n}{\lvert C_n(y)\rvert}.$$

Skip any order where either side has no n-grams ("effective order"); average the remaining precisions and recalls, then combine **once** with an $F_\beta$, $\beta=2$:

$$\text{chrF} = 100\cdot\frac{(1+\beta^2)\,\bar P\,\bar R}{\beta^2\bar P+\bar R}.$$

Because $\beta^2 = 4$, recall is weighted four times as much as precision: missing content hurts more than extra characters. I reimplemented this and it reproduces `sacrebleu` to all printed digits on every pair I tried (7/7).

> *Interactive widget `igb-chrf` is in the HTML version.*

**Worked example A (English morphology).** Reference "the cats sat", hypothesis "the cat sat". One letter ends a word differently. Sentence chrF = **68.66**; sentence BLEU on the same pair = **34.67** (computed with `sacrebleu`). The word-level 4-gram BLEU collapses because *cats* ≠ *cat*, while almost every character n-gram still matches.

**Worked example B (Devanagari inflection).** Reference "वह घर जाता है" (he goes home), hypothesis "वह घर जाती है" (she goes home; one vowel sign differs). chrF = **62.9**, BLEU = **35.36**. This is exactly the error class native speakers reported for Awadhi and Chhattisgarhi (Sec. 3.7): wrongly inflected verbs. chrF scores a near-miss fairly; a word metric scores the whole word as wrong.

There is a trade-off (our reading): chrF gives partial credit *by character overlap*, so Hindi words leaking into a close Devanagari language still share many character n-grams with the true Awadhi words — chrF likely under-penalises "bleeding into Hindi".

### Q5.2 Why token-F1 for the three QA tasks?
"To stay consistent with existing literature on QA tasks, we report SQuAD-style Token-F1" (Sec. 3) — the XQuAD/XOR-TyDi convention, so scores remain comparable with those benchmarks' histories. Normalise (lowercase, strip punctuation and English articles), count shared tokens with multiplicity:

$$P = \frac{o}{\lvert T(\hat y)\rvert},\quad R = \frac{o}{\lvert T(y)\rvert},\quad F_1 = \frac{2PR}{P+R}.$$

| Prediction | Gold | P | R | F1 |
|---|---|---|---|---|
| "in the year 1997" | "1997" | 1/3 | 1.0 | **0.500** |
| "31 August 1997 in Paris" | "31 August 1997" | 0.6 | 1.0 | **0.750** |
| "Princess Diana of Wales" | "Diana, Princess of Wales" | 1.0 | 1.0 | **1.000** |
| "Kensington Palace" | "Kensington Palace gardens" | 1.0 | 2/3 | **0.800** |

(All recomputed.) Two consequences matter for this paper. (1) Verbosity is punished — a correct but chatty answer loses points, which plausibly (our reading, the paper does not explain it) contributes to GPT-4's *English* XorQA-IN-EN score of 37.9 sitting **below** its Indic average of 46.0 in Table 2. (2) A wrong-language answer scores 0 in XorQA-IN-XX, good; but token-F1 also penalises a *valid paraphrase* of a gold answer that happens to differ from the single translator's string — a structural downside of translated gold spans (our reading).

A paper typo worth knowing: the caption of the appendix Table 10 says "For question answering we measure the F1/EM score", but the main text says Token-F1, the few-shot tables' captions "F1 scores are reported" agree, and no EM numbers exist anywhere — the "/EM" is a leftover. Exact match is a separate SQuAD metric; the paper reports only F1.

> *Interactive widget `metric-f1` is in the HTML version.*

### Q5.3 How are per-language scores turned into one number?
Each task's "Avg." is a **macro average over languages**: $\bar S = \frac{1}{\lvert\mathcal L\rvert}\sum_\ell S_\ell$, and Table 2's averages exclude English (I verified: including English would give 7.8, not 7.2, for PaLM-2-XXS CrossSum-IN). With tiers, the weighted form is

$$\bar S = \frac{9\,\bar S_H + 7\,\bar S_M + 13\,\bar S_L}{29},$$

which is **not** the mean of the three tier means: for PaLM-2-L CrossSum-IN, $\bar S_H = 25.2$, $\bar S_M = 23.1$, $\bar S_L = 17.5$ (recomputed from Table 16's 29 rows, and matching the paper's tier rows), so the weighted average is $(9\cdot25.2+7\cdot23.1+13\cdot17.5)/29 = 21.24$, matching Table 2's 21.2, while the mean of tier means would be 21.93. The 13 low-tier languages carry $13/29 = 45\%$ of the weight.

> *Interactive widget `igb-avg` is in the HTML version.*

---

## 6. The one-shot leaderboard (slide 18)

### Q6.1 Which models were compared, and in what protocol?
From Sec. 3: open — **mT5** (B, L, XL, XXL; fine-tuned only, Table 6), **LLaMA-7B/13B/65B** ("LLaMA-2 could not be used due to a restrictive licence", footnote 6), **BLOOM-7B**, **BLOOMZ-7B** (instruction-tuned multilingual), **Gemma-7B-PT and -IT**; proprietary — **GPT-3.5, GPT-4**, **PaLM-2-XXS/XS/S/L**. **Gemini is never evaluated** (it appears only in the related-work list). Appendix B.5 adds the Hindi-focused **Airavata** (Section 12). Protocol: **one-shot prompting** on every task (Table 2), exemplar drawn "randomly from the training set (from the dev set in the case of FLORES-IN)", one fixed prompt per dataset for all models (Table 15), decoding at temperature 0 for PaLM-2 and GPT, **0.1 for LLaMA** because at 0 "the performance of LLaMA were coming out to be close to 0 for many of our datasets" (App. C).

### Q6.2 What does Table 2 say? (all values below were recomputed against the per-language Tables 16-19)

| Model | CrossSum-IN chrF | FLORES-IN en→xx / xx→en | XQuAD-IN F1 | XorQA-IN-XX F1 | XorQA-IN-EN F1 |
|---|---|---|---|---|---|
| *English: GPT-4* | 30.3 | – | 64.8 | – | 37.9 |
| *English: PaLM-2-L* | 41.1 | – | 83.7 | – | 71.4 |
| LLaMA-7B | 3.7 | 11.5 / 21.6 | 3.8 | 7.4 | 10.4 |
| LLaMA-13B | 4.1 | 13.3 / 24.1 | 4.5 | 10.4 | 12.1 |
| LLaMA-65B | 4.6 | 18.1 / 32.7 | 7.1 | 16.5 | 16.3 |
| BLOOM-7B | 3.8 | 18.3 / 31.2 | 13.8 | 7.9 | 23.6 |
| BLOOMZ-7B | 1.2 | 40.8 / 48.4 | 53.7 | 7.0 | 49.0 |
| Gemma-7B-PT | 0.0 | 32.1 / 50.4 | 0.5 | 11.7 | 23.8 |
| Gemma-7B-IT | 11.6 | 18.6 / 29.2 | 35.3 | 13.5 | 24.8 |
| GPT-3.5 | 16.3 | 29.2 / 47.7 | 33.2 | 21.6 | 35.5 |
| GPT-4 | 17.6 | 32.1 / 54.5 | 55.7 | 23.4 | 46.0 |
| PaLM-2-XXS | 7.2 | 24.0 / 43.4 | 34.6 | 13.5 | 36.8 |
| PaLM-2-XS | 15.5 | 40.7 / 58.3 | 62.2 | 29.5 | 47.8 |
| PaLM-2-S | 18.5 | 43.5 / 61.6 | 66.7 | 31.6 | **57.4** |
| PaLM-2-L | **21.2** | **47.5 / 65.1** | **69.3** | **37.4** | 55.9 |

I recomputed every row from the per-language appendix tables (29 rows for CrossSum-IN and FLORES-IN, 28 for the two XorQA tasks — no Nepali — 12 for XQuAD-IN; English excluded from every "Avg." row) and every "Avg." matched to rounding.

### Q6.3 What does the leaderboard prove — and what only *seems* proven?
- **Size helps within a family.** "larger models from the same LLM family perform better" (Sec. 3.1); PaLM-2-L is best on 4 of 5 tasks; on XorQA-IN-EN "PaLM-2-S performs slightly better" (57.4 vs 55.9).
- **English-centric pre-training does not transfer for free.** LLaMA-65B is below *PaLM-2-XXS* (the smallest PaLM-2) on every task (4.6 vs 7.2, 18.1/32.7 vs 24.0/43.4, 7.1 vs 34.6, 16.5 vs 13.5, 16.3 vs 36.8).
- **BLOOMZ "works the best on three out of five tasks"** (Sec. 3.1) — but read the sentence's scope: it sits in the open-models paragraph, and the very next sentence says "On CROSSSUM-IN and XORQA-IN-XX it falls behind LLaMA and Gemma". So BLOOMZ is the best *open model* on FLORES-IN, XQuAD-IN and XORQA-IN-EN — it never beats PaLM-2-L on any task. (It does beat GPT-4 on XorQA-IN-EN: 49.0 vs 46.0, recomputed from Table 2 — one task where the 7B open model tops GPT-4.) The slide's "wins 3 of 5 tasks **outright**" is wrong. One more nuance (our reading): on FLORES-IN *xx→en alone*, Gemma-7B-PT's 50.4 actually edges BLOOMZ's 48.4; BLOOMZ "wins" the task only when the two directions are averaged ((40.8+48.4)/2 = 44.6 vs (32.1+50.4)/2 = 41.25).
- **Instruction tuning is task-shaped.** BLOOMZ (instruction-tuned, multilingual) jumps on short-QA (XQuAD 53.7 vs BLOOM's 13.8) but stays near zero on summarisation (1.2) and XorQA-IN-XX (7.0). Gemma-7B-PT scores **0.0** on CrossSum-IN yet 32.1/50.4 on FLORES-IN: the base model knows the languages but cannot follow the summarisation format; instruction tuning lifts CrossSum to 11.6 while *dropping* FLORES (18.6/29.2) — chat models answer differently than a bare MT prompt wants (our reading).
- **The English gap.** PaLM-2-L: $41.1-21.2 = 19.9$ ($\rho = 48.4\%$) on CrossSum-IN, $83.7-69.3 = 14.4$ ($17.2\%$) on XQuAD-IN, $71.4-55.9 = 15.5$ ($21.7\%$) on XorQA-IN-EN. GPT-4: 12.7, 9.1, and **−8.1** (its Indic XorQA-IN-EN average *exceeds* its English score). So both the paper's "significant room for improvement (20+ ChrF or Token-F1 points) across all tasks" and slide 18's "trails by 20+ points" are loose: no comparable gap for the best model reaches 20 (19.9 rounds to it), and one GPT-4 cell is negative.

---

## 7. Resource tiers and the direction asymmetry (slide 19)

### Q7.1 How fast do scores fall across tiers?
Table 3 (one-shot, recomputed above from Tables 16-19):

| Model | CrossSum H/M/L | FLORES en→xx H/M/L | FLORES xx→en H/M/L | XQuAD H/M | XorQA-XX H/M/L | XorQA-EN H/M/L |
|---|---|---|---|---|---|---|
| LLaMA-65B | 4.4/4.6/4.7 | 18.2/15.4/19.5 | 31.5/30.0/35.0 | 8.8/1.9 | 17.7/13.5/17.1 | 16.4/14.0/17.3 |
| Gemma-7B-IT | 13.9/11.5/10.0 | 17.6/15.0/21.3 | 33.7/26.1/27.7 | 38.8/24.8 | 18.9/8.3/12.2 | 29.5/23.9/21.9 |
| BLOOMZ-7B | 1.5/1.7/0.6 | 67.7/39.4/22.9 | 59.1/50.2/40.0 | 55.5/48.1 | 10.8/2.8/6.2 | 64.7/45.8/39.5 |
| GPT-4 | 19.4/17.9/16.3 | 36.2/30.7/29.9 | 59.6/55.2/50.5 | 56.1/54.6 | 25.8/21.6/22.6 | 49.4/50.0/41.8 |
| PaLM-2-L | 25.2/23.1/17.5 | 56.9/45.9/41.9 | 68.2/65.6/62.6 | 72.5/59.8 | 41.9/36.7/34.6 | 57.3/57.9/53.9 |

Strong models fall monotonically H > M > L on most tasks, but **not everywhere** — several cells go the other way (all recomputed): LLaMA-65B and Gemma-7B-IT score *higher* on the low tier than the high tier in FLORES (en→xx 19.5 > 18.2; 21.3 > 17.6); GPT-4's XorQA-IN-XX low tier (22.6) beats its medium (21.6); PaLM-2-L's XorQA-IN-EN medium (57.9) beats its high (57.3). Slide 19's "drops across every task" is a summary, not a law.

> *Interactive widget `igb-tier` is in the HTML version.*

<svg viewBox="0 0 780 330" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="12.5">
<text x="390" y="22" text-anchor="middle" font-size="15" font-weight="bold">PaLM-2-L FLORES-IN chrF by tier (one-shot, Table 3): generating falls faster than reading</text>
<line x1="70" y1="270" x2="740" y2="270" stroke="#333"/><line x1="70" y1="270" x2="70" y2="50" stroke="#333"/>
<text x="62" y="274" text-anchor="end" font-size="11">0</text><text x="62" y="176" text-anchor="end" font-size="11">40</text><text x="62" y="103" text-anchor="end" font-size="11">70</text>
<line x1="68" y1="172" x2="740" y2="172" stroke="#ddd"/><line x1="68" y1="99" x2="740" y2="99" stroke="#ddd"/>
<rect x="120" y="128.5" width="52" height="141.5" fill="#f08c00"/><text x="146" y="122" text-anchor="middle">56.9</text>
<rect x="178" y="100" width="52" height="170" fill="#4c6ef5"/><text x="204" y="94" text-anchor="middle">68.2</text>
<text x="174" y="290" text-anchor="middle">Higher</text>
<rect x="350" y="156" width="52" height="114" fill="#f08c00"/><text x="376" y="150" text-anchor="middle">45.9</text>
<rect x="408" y="106" width="52" height="164" fill="#4c6ef5"/><text x="434" y="100" text-anchor="middle">65.6</text>
<text x="404" y="290" text-anchor="middle">Medium</text>
<rect x="580" y="166" width="52" height="104" fill="#f08c00"/><text x="606" y="160" text-anchor="middle">41.9</text>
<rect x="638" y="114" width="52" height="156" fill="#4c6ef5"/><text x="664" y="108" text-anchor="middle">62.6</text>
<text x="634" y="290" text-anchor="middle">Low</text>
<rect x="130" y="305" width="14" height="14" fill="#f08c00"/><text x="150" y="317">en -&gt; xx (write Indic): drop 15.0 points (26%)</text>
<rect x="480" y="305" width="14" height="14" fill="#4c6ef5"/><text x="500" y="317">xx -&gt; en (read Indic): drop 5.6 points (8%)</text>
</svg>

### Q7.2 Why is *generating* into a language harder than reading from it?
Paper's observation (a), Table 3: en→xx "drops significantly" (56.9 → 41.9 for PaLM-2-L) "whereas the performance in the xxen direction does not fall this drastically" (68.2 → 62.6), and "This highlights that current LLMs are better at understanding than generation" (Sec. 3.2a). The XorQA pair mirrors it: -XX (must answer in the Indic language) falls $41.9-34.6 = 7.3$ points, -EN (English answer) only $57.3-53.9 = 3.4$. Mechanism (our reading, consistent with the above): reading gets help from entity names, numbers and cognates; writing must emit correct target tokens, and any missing sub-skill (fertility, low training text, format) is paid on every token.

Why do some cells *rise* in the low tier? Paper's observation (b): "many languages in the lower category being similar to Hindi and written in the same script Devanagari" — ten of the 13 low-tier languages are Devanagari and Hindi-related, so Hindi competence leaks into them. The genuinely isolated languages sit lowest: in Table 17's per-language rows, PaLM-2-L en→xx is 27.9 for Santali, 19.5 for Manipuri, 11.3 for Bodo, versus 50+ for most Devanagari languages. For LLaMA and Gemma the "tier" ordering breaks so badly that low > high in FLORES-IN — script similarity dominates the tier label (our reading). BLOOMZ's en→xx collapse from 67.7 to 22.9 is the sharpest (the explanation, that BLOOM's pre-training covers the higher-tier Indic languages far better than the low-tier ones, is an outside fact about BLOOM's data, not stated in this paper).

---

## 8. More in-context examples (slide 20)

### Q8.1 How many shots were possible, and what changed?
Because "CROSSSUM-IN and XQUAD-IN input passages are long, we are only able to perform 0-and-1-shot prompting. For XORQA-IN-XX and XORQA-IN-EN we perform 0-to-3-shot prompting, and for FLORES-IN we perform 0, 1 and 5-shot prompting" (Sec. 3.3). Table 4 (FLORES-IN en→xx / XorQA-IN-XX), recomputed rows:

| Model | FLORES en→xx 0/1/5 | XorQA-XX 0/1/2/3 |
|---|---|---|
| LLaMA-7B | 8.0 / 11.5 / 11.4 | 5.0 / 7.4 / 9.0 / 9.2 |
| LLaMA-65B | 14.0 / 18.1 / 18.3 | 12.3 / 16.5 / 18.7 / 19.4 |
| PaLM-2-XXS | 0.8 / 24.0 / 26.9 | 8.9 / 13.5 / 15.8 / 17.5 |
| PaLM-2-L | 31.1 / 47.5 / 49.3 | 31.9 / 37.4 / 39.7 / 41.1 |

Appendix values: CrossSum-IN PaLM-2-L 7.7 → 21.2 (one shot +13.5); XQuAD-IN PaLM-2-L 50.6 → 69.3 (+18.7); XorQA-IN-EN PaLM-2-L 31.4 → 55.9 → 66.3 → 70.3.

### Q8.2 What is the "first shot dominates" arithmetic?
From 0→1 and (49.3−47.5)/4 = 0.45 per extra shot for PaLM-2-L FLORES; for XXS, 0.8→24.0 is +23.2 while 1→5 adds 2.9 total (0.73 per shot). The first shot is worth as much as the whole 1→5 stretch 8–9 times over — or 32–36 of the per-shot increments. Why? (our reading) One exemplar fixes **format and output language** — which language, script, how long — and the 0.8 zero-shot score of PaLM-2-XXS is mostly format failure. Extra exemplars add only small content signal. LLaMA's nearly flat curve (18.1 → 18.3) shows prompting cannot manufacture underlying language knowledge.

Two honest caveats: (1) neither the slide's "improves monotonically" nor the paper's "we observe that increasing the amount of supervision … improves performance" is exactly true — in Table 14, LLaMA's FLORES xx→en goes 32.7 → 30.3 *down* from 1 to 5 shots (LLaMA-7B: 21.6 → 19.8; en→xx LLaMA-7B dips 11.5 → 11.4); (2) one odd pair: on XorQA-IN-EN, zero-shot PaLM-2-XS scores 15.6, *below* XXS's 31.0 (Table 13) — unexplained in the paper.

---

## 9. The language of the exemplar (slide 21)

### Q9.1 English, Hindi or the test language as the one-shot exemplar?
Table 5 (PaLM-2-L rows shown; the pattern repeats for all PaLM-2 sizes):

| Exemplar | CrossSum H/M/L | XQuAD H/M | XorQA-XX H/M/L | XorQA-EN H/M/L |
|---|---|---|---|---|
| English | 0.4/0.2/0.6 | 71.7/69.8 | 37.7/33.2/29.7 | 28.7/27.5/26.2 |
| Hindi | 4.7/7.0/13.8 | 72.6/71.0 | 39.7/34.6/31.2 | 45.5/44.8/41.5 |
| Test language | 25.2/23.1/17.5 | 72.5/59.8 | 41.9/36.7/34.6 | 57.3/57.9/53.9 |

"Hindi in-context exemplars are much more useful for all models as compared to their English counterparts" (Sec. 3.4). The paper reads the order as relatedness: "prompting in the test language (Lang) provides the best performance, followed by Hindi (Hi) and then English". With an English exemplar on CrossSum-IN the model writes an English summary — scores ≈ 0.2-0.6 chrF against Indic references. It is a language-of-output failure, not a summarisation failure (our reading).

### Q9.2 How much of the in-language benefit does Hindi recover?
Recovery fraction $r = (S_{\text{Hi}}-S_{\text{En}})/(S_{\text{Lang}}-S_{\text{En}})$, recomputed: CrossSum-IN low tier $(13.8-0.6)/(17.5-0.6) = 0.78$ but high tier $(4.7-0.4)/(25.2-0.4) = 0.17$; XorQA-IN-EN low tier 0.55. So a Hindi exemplar recovers most of the gain exactly where Hindi shares script and vocabulary with the test language — and helps least for Tamil, Telugu, Santali (own scripts).

### Q9.3 Is "test language > Hindi > English" really consistent everywhere? (slide 21)
No — the paper itself says "for smaller models, performance with Hindi exemplars comes extremely close to prompting in the test language, even better sometimes" (Sec. 3.4), and the exceptions are not only small models:

- PaLM-2-XXS XQuAD-IN medium: En 31.9 < Hi 33.3, but **Lang 26.8 is worst**.
- PaLM-2-*L* XQuAD-IN medium: En 69.8 and Hi 71.0 both **beat** the in-language exemplar's 59.8 (recomputed; also XS: 62.2/63.5 vs 53.3).

The paper does not explain the XQuAD medium anomaly. Our hypotheses: medium-tier exemplars in their own script cost more tokens (fertility, Section 11) or are less familiar; and the medium tier is small here (3 languages). Also note English beats Hindi nowhere else in Table 5.

---

## 10. Fine-tuning vs few-shot prompting (slide 22)

### Q10.1 What was fine-tuned, how?
Table 6: mT5 (B/L/XL/XXL) and PaLM-2 (XXS/XS) fine-tuned on the released train splits of *all* languages including English, dev-set early stopping, one run per configuration ("we just perform one run … due to prohibitive costs of fine-tuning LLMs multiple times", App. C). mT5 hyperparameter search: batch {16, 32, 64}, LR {5e-3 … 1e-5}; PaLM-2: batch {16, 32, 64}, LR {5e-4 … 1e-5}; selection by validation chrF or token-F1.

### Q10.2 Who wins where? (recomputed from Table 6)

| Model | CrossSum H/M/L | XQuAD H/M | XorQA-XX H/M/L | XorQA-EN H/M/L |
|---|---|---|---|---|
| mT5-XXL (FT) | 25.9/24.2/10.4 | 62.0/44.4 | 28.8/23.6/21.9 | 70.3/68.9/59.1 |
| PaLM-2-XS (FT) | 28.5/25.6/18.8 | 40.2/16.9 | 30.4/23.6/19.6 | 69.1/66.6/56.6 |
| PaLM-2-XXS (few-shot FS) | 7.7/7.6/6.7 | 37.2/26.8 | 22.7/12.3/16.4 | 51.6/47.1/38.4 |
| PaLM-2-XS (few-shot FS) | 18.4/16.4/13.0 | 65.1/53.3 | 39.2/32.0/29.5 | 67.0/65.3/56.5 |

- **Short-span QA: mT5 (fine-tuned) wins.** "older generation mT5 models significantly outperform smaller PaLM-2 models in most cases" (Sec. 3.5) — mT5-XXL XQuAD 62.0 vs PaLM-2-XS's fine-tuned 40.2. Plausible reason (paper's own framing): mT5's span-corruption pre-training is close to emitting short spans; and since "the parameter count for PaLM-2 models is not public" (footnote 7), size cannot be blamed. But (our reading): fine-tuned PaLM-2-XS on XQuAD-IN (40.2) sits far below its own few-shot 65.1, which suggests its fine-tuning was sub-optimal rather than PaLM-2 lacking span skill; with one run per cell, noise is unquantified.
- **Long-form: PaLM-2 wins, and fine-tuning still pays.** CrossSum fine-tuning beats few-shot by 14.8/12.1/9.8 (XXS) shrinking to 10.1/9.2/5.8 (XS); the paper concludes "for even larger model sizes, it might be better to learn in-context" (Sec. 3.5).
- **For QA, in-context catches up and passes.** "the gap between few-shot prompting and fine-tuning significantly increases from 2-4% (in XXS) to 9-10% (in XS)" on XorQA-IN-XX (XXS: +4.6/+1.4/+3.5; XS: +8.8/+8.4/+9.9 — recomputed, so the "9-10%" is the three tiers 8.4-9.9). On XQuAD-IN for PaLM-2-XS "its much better to perform in-context learning". On XorQA-IN-EN in-context "reaches the fine-tuning performance" (67.0 vs 69.1).
- One odd cell: fine-tuned mT5-XXL's low-tier CrossSum (10.4) is *below* mT5-B's 15.1 — driven by Santali 5.9 and Tibetan 7.0 (Table 21, verified); the paper does not discuss it.

---

## 11. The tokenizer tax (slides 23-24)

### Q11.1 What is fertility, and what does Figure 2 show?
"Token fertility" is "the average number of sub-words that a word is broken down into" (Sec. 3.6). The paper measures it with OpenAI's BPE tokenizer (PaLM-2's is not public, footnote 8) and reads the range "from 4.1 for Pashto to 19.9 for Tibetan". I measured every bar in Figure 2 from the rendered figure pixels, calibrated so that Pashto = 4.1 and Tibetan = 19.9 (they match the text exactly):

| Script group | Languages (Figure-measured fertility, approx) |
|---|---|
| Latin | English ≈ **1.2** |
| Arabic | Pashto 4.1, Urdu 4.1 |
| Devanagari | Garhwali 4.8, Rajasthani 4.8, Hindi 5.0, Chhattisgarhi 5.0, Marwari 5.0, Bhojpuri 5.1, Maithili 5.1, Malvi 5.1, Haryanvi 5.2, Awadhi 5.3, Nepali 7.4, Konkani 7.4, Marathi 7.5, Bodo 7.9 |
| Bengali | Bengali 8.3, Assamese 9.1 |
| Gurumukhi / Odia | Punjabi 8.1, Odia 17.8 |
| Others | Sanskrit 9.2, Gujarati 10.3, Tamil 12.3, Santali 14.0, Telugu 14.4, Kannada 15.2, Malayalam 16.3, Tibetan 19.9 |

(All ≈, read off Figure 2; Manipuri is listed by the paper's figure order at ≈ 7.4.) Two findings matter:

1. The spread is enormous: Tibetan costs $19.9/1.2 \approx 16.6\times$ the tokens of English for the *same words*, and $19.9/4.1 = 4.85\times$ Pashto's.
2. **Fertility tracks script, not the resource tier** (our reading from the same figure): the Devanagari cluster sits at 4.8-7.9 regardless of tier (Hindi 5.0 is "higher"; Awadhi 5.3 is "low"), while higher-tier Tamil 12.3, Kannada 15.2, Malayalam 16.3 and Telugu 14.4 sit *above* low-tier Devanagari languages. The paper's phrase "mid-low resource languages suffer from high token fertility" (Figure 2 caption) is imprecise: the worst-hit languages are the ones whose scripts the byte-level BPE mangles, a set that overlaps only partly with the tier list.

<svg viewBox="0 0 780 360" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif" font-size="12">
<text x="390" y="20" text-anchor="middle" font-size="15" font-weight="bold">Fertility follows script, not tier (Figure 2, pixel-measured, approx)</text>
<g font-size="11" fill="#333">
<text x="200" y="52" text-anchor="end">English (Latin, tier: high)</text><rect x="208" y="40" width="23" height="14" fill="#91a7ff"/><text x="238" y="51">1.2</text>
<text x="200" y="78" text-anchor="end">Pashto (Arabic, medium: lowest Indic)</text><rect x="208" y="66" width="77" height="14" fill="#f783ac"/><text x="292" y="77">4.1</text>
<text x="200" y="104" text-anchor="end">Hindi (Devanagari, higher)</text><rect x="208" y="92" width="94" height="14" fill="#ffd43b"/><text x="309" y="103">5.0</text>
<text x="200" y="130" text-anchor="end">Awadhi (Devanagari, low)</text><rect x="208" y="118" width="100" height="14" fill="#ffd43b"/><text x="315" y="129">5.3</text>
<text x="200" y="156" text-anchor="end">Marathi (Devanagari, higher)</text><rect x="208" y="144" width="141" height="14" fill="#ffd43b"/><text x="356" y="155">7.5</text>
<text x="200" y="182" text-anchor="end">Assamese (Bengali, medium)</text><rect x="208" y="170" width="171" height="14" fill="#63e6be"/><text x="386" y="181">9.1</text>
<text x="200" y="208" text-anchor="end">Gujarati (own script, higher)</text><rect x="208" y="196" width="193" height="14" fill="#e8dbff"/><text x="408" y="207">10.3</text>
<text x="200" y="234" text-anchor="end">Tamil (own script, higher)</text><rect x="208" y="222" width="231" height="14" fill="#e8dbff"/><text x="446" y="233">12.3</text>
<text x="200" y="260" text-anchor="end">Santali (Ol Chiki, low)</text><rect x="208" y="248" width="263" height="14" fill="#ff922b"/><text x="478" y="259">14.0</text>
<text x="200" y="286" text-anchor="end">Kannada (own script, higher)</text><rect x="208" y="274" width="285" height="14" fill="#e8dbff"/><text x="500" y="285">15.2</text>
<text x="200" y="312" text-anchor="end">Odia (Oriya script, medium)</text><rect x="208" y="300" width="334" height="14" fill="#ff922b"/><text x="549" y="311">17.8</text>
<text x="200" y="338" text-anchor="end">Tibetan (own script, low: highest)</text><rect x="208" y="326" width="373" height="14" fill="#e03131"/><text x="588" y="337">19.9</text>
</g>
<line x1="208" y1="32" x2="208" y2="348" stroke="#333"/>
<text x="285" y="358" text-anchor="middle" font-size="10">bar length = tokens per word (18.8 px per token; Pashto = 4.1 = 77 px)</text>
</svg>

### Q11.2 What does a high fertility cost? (slide 24's arithmetic)
Paper's chain: high fertility → "fewer in-context examples can be input to the LLM during inference" → worse scores (Sec. 3.6, pointing at Table 4), more truncation, and higher price (citing Ahia et al. 2023 and Petrov et al. 2023 on tokenization inequity). The budget arithmetic with the paper's 1920-token context (Figure 3) and $W$ words per XQuAD-IN exemplar: tokens per example $= W\cdot\phi$, so exemplars that fit $= \lfloor B/(W\phi)\rfloor$ including the test item.

> *Interactive widget `igb-budget` is in the HTML version.*

For an illustrative $W=170$: English ($\phi\approx1.2$) fits 9 examples (8 shots), Pashto ($\phi=4.1$) fits 2, Tibetan ($\phi=19.9$) fits **0** — not even the test item (need $W \le 1920/(2\cdot19.9) = 48$ words for one shot). For one-shot Tibetan you must shrink an XQuAD passage to under 50 words; the real passages are much longer.

### Q11.3 What exactly does Figure 3 plot, and is slide 24 right about it?
Figure 3: "% of examples from the XQuAD-IN test set that fit in a 1920 token window" per language, for 0-5 in-context examples. Slide 24 says English "still fits 5 in-context examples for over 80% of its test set" and Oriya/Punjabi "fall to near 0% by just 2-3 examples". I measured the plotted curves from the figure pixels (the two hidden points behind the semi-transparent legend were recovered from their blended colour):

| shots | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| English | 100 | 99 | 92 | 86 | **81** | **71** |
| Hindi / Marathi | 99 | 87/88 | 77 | 65/67 | (hidden) | 21/20 |
| Gujarati | 90 | 71 | 39 | 6 | 2 | 0 |
| Assamese | 97 | 79 | 64 | 33 | 6 | 1 |
| Oriya / Punjabi | 99/82 | 53/52 | 9/9 | ~0/1 | 0 | 0 |

(All *Figure-measured (approx)*, ±1-2 points.) Verdict: the Oriya/Punjabi part of the slide is right (9% at 2 shots, ~0 by 3), but the English claim is **off by one**: at **4** examples over 80% still fits; at **5** it is ≈ 71%. Slide 24's causal reading, that lower-resource languages also "see fewer worked examples", matches the figure directly.

---

## 12. Does specialising in one Indic language help? (slide 25)

### Q12.1 What is Airavata and what happened when it was tested?
Airavata is "primarily pre-trained and fine-tuned on English and Hindi language data" (App. B.5) — on the model card: 7B, OpenHathi base, instruction-tuned on IndicInstruct, primary focus Hindi. Evaluated on 6 Indic languages, one-shot, against similar-sized open models (Table 8):

| Model | CrossSum hi | FLORES en→xx hi | XQuAD hi | XorQA-XX hi | XorQA-EN hi |
|---|---|---|---|---|---|
| Airavata | 0.3 | 55.9 | 48.7 | **46.8** | 31.6 |
| LLaMA | 6.0 | 19.0 | 16.6 | 30.3 | 19.4 |
| BLOOMZ | 1.1 | **66.8** | **64.3** | 18.6 | **67.6** |

"Airavata performs significantly better than LLaMA on the Hindi language, across tasks, except for CSSUM-IN [CROSSSUM-IN] summarization tasks. BLOOMZ outperforms Airavata on most tasks in the Hindi language." (App. B.5). The slide's "clearly beats LLaMA on Hindi" drops the CrossSum-IN exception (0.3 vs 6.0 — Airavata is *worse* there). Off-Hindi the single-language bet fails: Bengali FLORES en→xx is 8.5 for Airavata vs 73.9 for BLOOMZ. And the honest context (Sec. 3.7/App. B.5): "there is no LLM that is pre-trained or fine-tuned on a broad set of Indic languages, or a majority of the 29 languages". Specialisation buys one language; broad multilingual pre-training is what generalises.

---

## 13. What actually goes wrong: the qualitative study (slides 26-28)

### Q13.1 How was it done?
"We randomly select 20 examples each in the CROSSSUM-IN and FLORES-IN tasks for the following languages which are reviewed by native speakers: Awadhi, Haryanvi, Chhatisgarhi, Konkani, and Assamese" (Sec. 3.7), using the best model PaLM-2-L. That is 20 per task per language — the study is small, which is itself a caveat (our note; the paper gives no error-rate estimate, only examples).

### Q13.2 The three error classes, with the paper's own examples (Figures 4-5)

| Class | Where | Paper's example |
|---|---|---|
| Mixed language, wrong inflection | summaries and MT into Hindi-related Devanagari languages (Awadhi, Haryanvi, Chhattisgarhi) | translation into Chhattisgarhi mixes "standard Hindi words and incorrect inflections for verbs" (Figure 5a caption) |
| Hallucination | CrossSum-IN | Haryanvi summary: model says William and Harry "opened a new garden"; the garden was planted and "has been open since spring" (Figure 4a); Awadhi summary adds an unspecified age, "Model hallucinates the age of the person" (Figure 4b) |
| Wrong polysemy sense; missing information | FLORES-IN | Konkani: "hearing" (the legal sense first, "listening" second) rendered with the listening words both times; Assamese: the phrase "to shop" — "the model does not produce translation for the crucial information" (Figure 5b) |

Which error would which metric catch? (our reading) chrF sees inflection near-misses as small losses but near-misses also *score well* (example B scores 62.9), so a Hindi-tinted Awadhi output keeps high chrF; hallucinated sentences lower chrF only by how little of the reference they match; token-F1 for QA would score a wrong-sense Konkani span low. Automatic metrics cannot tell "wrong belief" from "paraphrase" — this is why the qualitative pass exists.

---

## 14. Licences, limitations, reading list (slides 29-30 plus what the slides lack)

### Q14.1 Whose licences does the benchmark inherit — and why? (slide 29)
"In compliance with licenses of the original datasets" (App. E): XQuAD-IN and FLORES-IN → **CC BY-SA 4.0**; CrossSum-IN → **CC BY-NC-SA 4.0** (non-commercial); XORQA-IN → **MIT** (the slide's table is exactly this; the repo README confirms). The reason is structural: because the benchmark is *translated extension*, "building on existing benchmarks means inheriting their licensing constraints too" (slide 29) — a direct cost of the design choice in Section 3.

### Q14.2 What limitations do the authors state?
- (Sec. 6) "it may miss some India-specific entities and linguistic nuances. Future work can explore translocalization" — the data is English content in Indic words.
- (Sec. 6) "INDICGENBENCH doesn't cover long-form generation and reasoning tasks."
- (App. C) "we fix a prompt for all models" and exemplars are random, with no prompt search — acknowledged as "a limitation of this work" (prompt choice can change LLM scores dramatically).
- (App. C) "For all fine-tuning runs, we just perform one run" — no variance estimate anywhere.

### Q14.3 What critiques would an examiner add? (all *our reading* unless stated)
- **Cultural grounding**: BBC news and SQuAD-style Wikipedia topics; no India-specific entities (the authors admit this). Contrast IndicXTREME's IndicQA, built from Indic Wikipedia.
- **Contamination risk**: the source datasets (FLORES, XQuAD/SQuAD, XL-Sum) are public and old, so their English sides (and Hindi/Urdu sides) may sit in LLM pre-training data; the fresh translations mitigate but do not remove this, and the paper does not test it.
- **Gold = one translator's string**: token-F1 punishes valid paraphrases of that string; no human-judgement cross-check is reported for the metrics.
- **Fertility was measured with one tokenizer** that belongs to at most some of the evaluated models (GPT models; PaLM-2's is private), so the "tax" is model-dependent.
- The qualitative study is 20 items × 2 tasks × 5 languages, one model.
- The release's XQuAD-IN README count (14.2k) vs the paper's 14.3k is only rounding (both = 14,280) — but read it as a reminder to recompute.

### Reading list (slide 30)
Paper: [arXiv 2404.16816](https://arxiv.org/abs/2404.16816) (v2 = ACL 2024). Data and per-task files: `github.com/google-research-datasets/indic-gen-bench`, also on Hugging Face (google/indicgenbench collection). Source datasets: CrossSum (Bhattacharjee et al., 2023), FLORES-200 (NLLB Team, 2022), XQuAD (Artetxe et al., 2020), XOR-TyDi QA (Asai et al., 2021). Companion: IndicXTREME (Doddapaneni et al., 2023) — lesson 13. Tokenization context: Ahia et al. 2023 ("Do all languages cost the same?"), Petrov et al. 2023, MYTE (Limisiewicz et al., 2024) — the paper's suggested fix: "Alternate tokenization and encoding approaches are required" (Sec. 3.6).

---

## Revision bullets

- IndicGenBench = 5 generation tasks over 29 Indic languages (13 scripts, 4 families; tiers 9 higher / 7 medium / 13 low), built by translating 4 English-source benchmarks; the repo ships 4 datasets (XorQA-IN scored in two variants).
- Sizes: CrossSum-IN 700×29 = 20.3k (100/100/500; summary translated, article stays English); FLORES-IN 2,009×29 = 58.2k (997 dev + 1,012 devtest; no train); XQuAD-IN 12 langs, 1,390 QA×12 = 16.6k (test = XQuAD's 240/1190; train/dev = 20+20 passages); XORQA-IN 28 langs (no Nepali), 1,139×28 = 32k per variant (test 302 Bn + 237 Te).
- Why translate: multi-way parallel data isolates the language effect; no clean corpus for low-resource languages; inherits the source benchmarks' quality control.
- Metrics: chrF (char n-grams N=6, β=2, F over averaged P̄ and R̄) for the two long-output tasks; SQuAD token-F1 for the three QA tasks (no EM despite one caption's "F1/EM"). Averages are macro over languages, English excluded; $(9\bar S_H+7\bar S_M+13\bar S_L)/29$, not the mean of tier means (21.24 vs 21.93 for PaLM-2-L CrossSum).
- One-shot: PaLM-2-L best on 4/5 (21.2 / 47.5-65.1 / 69.3 / 37.4 / 55.9; PaLM-2-S 57.4 wins XorQA-EN); GPT-4 17.6 / 32.1-54.5 / 55.7 / 23.4 / 46.0; LLaMA-65B below PaLM-2-XXS everywhere; BLOOMZ best *open* model on 3/5 (FLORES, XQuAD, XorQA-EN) but 1.2 and 7.0 on CrossSum and XorQA-XX.
- English gaps (PaLM-2-L): 19.9 (48%), 14.4 (17%), 15.5 (22%); GPT-4: 12.7, 9.1, −8.1 (Indic above English). The "20+ points" phrasing is loose.
- Tiers: generate-into degrades faster than read-from (PaLM-2-L FLORES −15.0 vs −5.6; BLOOMZ −44.8 vs −19.1; GPT-4 −6.3 vs −9.1 = counterexample). Devanagari/Hindi similarity rescues many low-tier languages; Santali/Manipur/Tibetan/Bodo/Odia are the real floor.
- Shots: first exemplar dominates (XXS FLORES 0.8→24.0→26.9; +23.2 then 0.73/shot). LLaMA barely moves, and its 1→5 xx→en *dips* (32.7→30.3) — not strictly monotone.
- Exemplar language: Lang > Hindi > English (e.g. CrossSum L: 17.5 / 13.8 / 0.6); Hindi recovery fraction 0.78 low tier vs 0.17 high; XQuAD-IN medium is the exception (En 69.8 / Hi 71.0 vs Lang 59.8).
- FT vs ICL: mT5-XXL best fine-tuned QA (XQuAD 62.0), PaLM-2-XS best fine-tuned summarisation (28.5); few-shot beats fine-tuning for QA as size grows (+1.4→+9.9 XorQA-XX), still behind on CrossSum (gap shrinks 14.8→5.8).
- Fertility (Figure 2, measured): English ≈1.2, Pashto/Urdu 4.1 (lowest Indic), Tibetan 19.9; Devanagari cluster 4.8-7.9 — script, not tier. Budget: 1920 tokens = $B/(W\phi)$ examples; Figure 3 (measured): English fits >80% to 4 shots, ≈71% at 5; Oriya/Punjabi ≈0 by 3 shots.
- Airavata (Hindi-centric): best only on Hindi XorQA-XX (46.8); BLOOMZ beats it on most Hindi tasks and everywhere off-Hindi (Bengali 73.9 vs 8.5).
- Errors found by native speakers (20 × 2 tasks × 5 languages): Hindi-mixed outputs with wrong inflections, hallucinated details ("opened a new garden"), wrong polysemy sense (Konkani "hearing"), dropped content ("to shop").
- Licences inherit: CC BY-SA 4.0 (XQuAD-IN, FLORES-IN), CC BY-NC-SA 4.0 (CrossSum-IN), MIT (XORQA-IN).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / repo says | Status |
|---|---|---|---|
| XQuAD-IN language count | "covers only 11" (slide 16) | 12 = 9 higher + 3 medium (footnote 3; Table 19 has 12 Indic rows; repo: 12) | corrected (slide error) |
| Task count | "five tasks" (slides 2, 18) | Table 1 lists 5 (XorQA in -XX/-EN); repo ships 4 dataset folders | confirmed |
| BLOOMZ ranking | "wins 3 of 5 tasks outright" (slide 18) | best **among open-source LLMs** on FLORES-IN, XQuAD-IN, XorQA-IN-EN; falls behind on CrossSum-IN and XorQA-XX; and Gemma-7B-PT 50.4 beats BLOOMZ 48.4 on xx→en alone | corrected |
| English gap | "every model trails by 20+ points" (slide 18) | paper says "20+ … across all tasks", but best-model gaps recompute to 19.9 / 14.4 / 15.5; GPT-4's Indic XorQA-EN is 8.1 *above* its English | corrected (loose) |
| Shots curve | "improves monotonically" (slide 20) | mostly, but FLORES xx→en LLaMA 32.7 → 30.3 (and 7B dips 11.5 → 11.4 en→xx) | corrected |
| Exemplar order | "test language > Hindi > English … consistent everywhere" (slide 21) | paper states the order but admits exceptions; XQuAD-IN medium: En 69.8 / Hi 71.0 beat Lang 59.8 (all PaLM-2 sizes) | corrected |
| QA metric caption | — | Table 10 caption "F1/EM" leftover; main text = SQuAD-style token-F1; no EM reported | confirmed (paper typo) |
| Figure 3 reading | "English fits 5 examples for over 80%" (slide 24) | pixel-measured ≈ 81% at **4** shots, ≈71% at 5 | corrected (Figure-measured, approx) |
| Figure 3 reading | "Oriya and Punjabi near 0% by 2-3 examples" (slide 24) | measured 9% at 2, ~0-1% at 3 | confirmed (approx) |
| Fertility values | English "near 1", Pashto 4.1, Tibetan 19.9 (slide 23) | text: 4.1 and 19.9; English bar measured ≈1.2 | confirmed (approx) |
| Fertility framing | "purely a tokenizer artifact" (slide 23) | true, but Fig. 2 caption's "mid-low resource" framing is imprecise: fertility follows script (Devanagari 4.8-7.9 across tiers; Tamil 12.3, Telugu 14.4 in the higher tier) | clarified (our reading) |
| Airavata | "clearly beats LLaMA on Hindi" (slide 25) | "across tasks, except for CSSUM-IN" (CrossSum-IN Hindi: 0.3 vs 6.0) | corrected (slide overstates) |
| Table 2 vs Table 18 | — | PaLM-2-L English XorQA-IN-EN: 71.4 (Table 2) vs 71.5 (Table 18 en row, -EN); 71.4 equals Table 18's -XX value | minor paper inconsistency |
| Table 15 labels | — | rows 4 and 5 both labelled "XORQA-IN-XX"; the fifth prompt ("Generate an answer in English") is the XORQA-IN-EN template | paper typo |
| XQuAD-IN test size | — | 1190×12 = 14,280 = "14.3k" (paper) vs repo README "14.2k" (truncation) | confirmed (rounding) |
| "First-ever evaluation set for up to 18 languages" | — | paper Sec. 2 claim; 18 not re-derivable from this paper alone | unverified |
| "20 predictions" per language | slide 26 | "We randomly select 20 examples each" (Sec. 3.7) | confirmed |
| FLORES-IN dev/test naming | — | release "dev"/"test" = FLORES-200 dev (997) / devtest (1012); its 992-example test set is not public (repo README + Sec. 2) | confirmed |
| Gemini | never mentioned on slides | absent from all experiments; related-work mention only | confirmed |

Every number above was recomputed in Python (dataset arithmetic, all tier averages from the 29/28/12-row per-language tables, gaps, drops, recovery fractions, shot arithmetic, budget math, chrF vs `sacrebleu`, token-F1), and every widget number is checked in a node test.
