# IndicXTREME: a zero-shot benchmark for Indic languages, with the corpus and the model built around it (a question-driven lesson)

Deck: `slides/indicxtreme_indicxtreme-slides.pdf` (28 slides). Main sources: the **IndicXTREME paper** "Towards Leaving No Indic Language Behind" (Doddapaneni et al., ACL 2023, arXiv 2212.05409 v3 = camera-ready), the **official repository** `github.com/AI4Bharat/IndicBERT` and the released model cards (`ai4bharat/IndicBERTv2-MLM-only` and siblings, checked 11 Dec 2026). Verified numbers were also cross-read against `guide/20-indicxtreme.md` and each quoted value re-checked against the paper's own tables.
Rule: the paper, its tables and the released code decide what is true. The slides decide only the order of study. Slide-only numbers are marked *slide-only (unverified)*. A beginner term is defined at first use; anything the paper does not say is labelled "our reading" or "could not verify". The Hugging Face dataset card `ai4bharat/IndicXTREME` is access-gated (HTTP 401), so it could not be checked.
Previous lessons: [02 Reasoning Gym](02-reasoning-gym.md), [03 ART-E](03-art-e-email-agent.md). Full chapter with all derivations: `guide/20-indicxtreme.md`.

---

## 0. The flow of the deck

One promise drives the whole deck: **a multilingual model should work on a language it was never fine-tuned on.** For the 22 scheduled Indic languages the promise is untested, because no benchmark measured it. The paper builds the corpus, the benchmark and the model together, then reads the verdict.

<svg viewBox="0 0 860 200" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="13">
<defs><marker id="ar13" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="40" width="190" height="100" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="230" y="40" width="190" height="100" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="450" y="40" width="190" height="100" rx="10"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="670" y="40" width="180" height="100" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar13)"><path d="M200,90 L228,90"/><path d="M420,90 L448,90"/><path d="M640,90 L668,90"/></g>
<g text-anchor="middle" fill="#222">
<text x="105" y="62" font-weight="bold">1. The gap</text><text x="105" y="84">models promise</text><text x="105" y="102">zero-shot transfer,</text><text x="105" y="120">but 15 of 22 Indic</text><text x="105" y="138">languages untested</text>
<text x="325" y="62" font-weight="bold">2. Three builds</text><text x="325" y="84">corpus 20.9B tokens,</text><text x="325" y="102">benchmark 9 tasks,</text><text x="325" y="120">105 test sets,</text><text x="325" y="138">IndicBERT v2 278M</text>
<text x="545" y="62" font-weight="bold">3. A fixed protocol</text><text x="545" y="84">fine-tune on English,</text><text x="545" y="102">select on English dev,</text><text x="545" y="120">test on 7-18 Indic</text><text x="545" y="138">languages per task</text>
<text x="760" y="62" font-weight="bold">4. The verdict</text><text x="760" y="84">IndicBERT family wins</text><text x="760" y="102">7 of 9 tasks,</text><text x="760" y="120">Left-Behinds stay near</text><text x="760" y="138">chance - and why</text>
</g>
<text x="430" y="172" text-anchor="middle" fill="#666">Idea chain: find what is unmeasured, build the measuring stick, freeze the protocol, then read what the numbers say.</text>
</svg>

**What each slide is for:**

| Role | Slides | How this lesson treats them |
|---|---|---|
| KEY idea | 2 (why a benchmark), 4 (scope), 6 (task suite), 7-11 (corpus), 12 (COPA), 13-15 (QA), 17 (XPara), 18 (Sentiment), 19-21 (adopted sets, human rule), 22 (protocol), 23-26 (dev sets, transfer, results, gap) | full sections with questions |
| EXAMPLE | 5 (language table), 16 (QA counts), 20 (XNLI verification) | tables and "try it" blocks inside the section |
| COMPARE | 3 (Table 1 landscape) | one table plus the fertility row, Section 1 |
| REFERENCE | 1 (title), 27 (ethics, short section), 28 (links) | answered or listed at the end |

Slide 4 says 24 languages, "4 families"; the paper's Sec. 5 counts 5 families because English (Germanic) rides along with the 4 Indic families (Indo-European, Dravidian, Sino-Tibetan, Austroasiatic, Table 14).

### Background box: words you need first

- **Pretraining**: the model reads raw text (no labels) and learns to predict hidden words (Masked Language Modeling, MLM). **Fine-tuning**: the pretrained model gets a small labelled set for one task and is trained a little more.
- **Encoder**: a model that turns a sentence into a vector (BERT-style). A **task head** is a small layer on top that maps the vector to labels.
- **Zero-shot cross-lingual transfer**: fine-tune on English labels, then test on another language with no examples of it. The hope is that the encoder puts translated sentences in nearby places.
- **Benchmark**: a fixed set of test sets plus rules for scoring. **Test set**: used only for scoring. **Dev set**: used to pick model settings.
- **Multilingual model**: one model over many languages (mBERT: 104 languages; XLM-R: 100).
- **WordPiece / subword**: words are split into pieces from a fixed **vocabulary** table. **Fertility**: the average number of subword pieces per word (lower is better).
- **Script**: the writing system (Devanagari, Tamil, Ol Chiki, Perso-Arabic). Many Indic scripts derive from Brahmi, so a 1-to-1 character mapping exists between them.
- **LID** (language identification): a tool that guesses the language of a text.
- **NLI**: given a premise and a hypothesis, decide entail / neutral / contradict. **Paraphrase**: two sentences with the same meaning.
- **IOB2 tagging**: `B-X` starts an entity of type X, `I-X` continues it, `O` is outside.
- **Upsampling**: feeding small languages more often than their raw share. **Macro average**: average per-language scores; **micro average**: pool all examples.

---

## 1. Why Indic languages need their own benchmark (slides 2-4)

### Q1.1 What exactly does the benchmark measure?
The zero-shot recipe: "fine-tuning the model on English and testing on the available Indic test sets" (Sec. 6.1). A score on IndicXTREME is therefore a statement about the **pretrained representation**, not about training data in the target language - that is the property the benchmark isolates.

### Q1.2 What breaks today? (slide 2)
The paper names three failures (Sec. 1):

| Failure | Paper's wording (quote) | Numbers |
|---|---|---|
| Model coverage | "only 15 languages are supported by the popular XLM-R model" | 15 of 22 scheduled languages; Bodo, Dogri, Kashmiri absent from CC-100 and mC4 |
| Data starvation | "the size of pretraining data is much smaller than that of English" | low-resource languages get "a very poor share of the model's capacity and vocabulary" |
| Benchmark coverage | out of "10 tasks only three contain evaluation data for more than two Indic languages" | "the maximum number of Indic languages for any task is just seven"; 15 of 22 in no task (XTREME-R) |

### Q1.3 How does the new work compare with what existed? (slide 3, Table 1)

| | XTREME | XTREME-R | XGLUE | IndicXTREME |
|---|---|---|---|---|
| Indic language-task sets | 25 | 28 | 5 | **105** |
| Avg test instances / task | 1691.9 | 1842.7 | 3845.6 | 2008 |

| Corpus | Wikipedia | CC-100 | mC4 | IndicCorp v2 |
|---|---|---|---|---|
| Indic languages | 20 | 15 | 12 | **23** |
| Indic tokens | 0.2B | 5.0B | 20.2B | 14.4B |
| Verified source URLs | yes | no | no | **yes** |

| Model | mBERT | XLM-R | MuRIL | IndicBERT |
|---|---|---|---|---|
| Indic / total languages | 11/104 | 15/110 | 16/17 | **23/24** |
| Fertility (lower is better) | 2.8 | 2.2 | 1.7 | **1.7** |

Notes the slide does not make:

- The "2008" average does not recompute from Table 2's own sizes (I get 1,754 to 1,847 depending on how the ranged NER/QA test sizes are filled in): *could not verify*.
- mC4 has MORE Indic tokens than IndicCorp. The paper's footnote 1 answers with citations: mC4 contains "a significant amount of offensive and pornographic content" and content "does not belong to the designated language", because its URLs are unverified. The design choice is quality over quantity.
- Slide 3 says IndicCorp is "the only pretraining corpus built exclusively from human-verified source URLs". Table 1 itself puts a checkmark for verified URLs on **Wikipedia** too, so "only" is wrong as written; the defensible claim is "the only crawled CommonCrawl-style corpus".

### Q1.4 What is fertility, and why does the table row matter?
Fertility (Acs 2019, cited in Appendix K) is the average number of subword pieces one word becomes. mBERT's tokenizer burns 2.8 pieces per word, IndicBERT 1.7. With the standard 512-token input limit (Appendix C), roughly $512/2.8 \approx 183$ words fit in an mBERT window versus $512/1.7 \approx 301$ for IndicBERT - about 1.6x more text per example, plus every token carries more meaning. Appendix K adds the failure mode: fertility "is higher for mni due to script mismatch between FLORES (Bengali) and IndicCorp (Meitei)". A vocabulary that has never seen a script shatters its words. Figure 2 (paper-only, not in the slides) plots fertility per language for all four models; mBERT's Manipuri bar reaches over 5.

### Q1.5 Who are "Winners" and "Left-Behinds"? (slide 5)
Joshi et al. (2020, Table 14) grade each language by how much NLP resource it has: class 5 = "Winners", class 1 = "Left-Behinds". Of the 24 IndicCorp languages, 9 are class 1: Bodo, Dogri, Konkani, Khasi, Kashmiri, Maithili, Manipuri, Santali, Sindhi. Of these, **7 get evaluation sets** - Dogri and Khasi are in the corpus but in no benchmark. The winners among Indic languages are exactly Bengali, Hindi, Urdu (English is a 5th-class winner). Slide 5 says "nine are class-1 Left-Behinds" among languages "newly added to IndicXTREME"; the paper's sentence ("nine languages in IndicXTREME are the so-called 'Left-Behinds'") counts all 9 class-1 languages of Table 14, including the two with no test set. The clean facts are: 9 class-1 languages in the corpus, 7 evaluated, 3 winners. (Our reading of the counting.)

### Q1.6 What are the three contributions? (slide 4)

| Contribution | Size | Paper claim |
|---|---|---|
| IndicCorp v2 | 20.9B tokens, 24 languages, 1.1B sentences | "2.3x increase over prior work" (computed 2.38x), 12 new languages |
| IndicXTREME | 9 tasks, 105 test sets, 52 new | "each task covering 7-18 Indic languages"; abstract says 20 languages |
| IndicBERT v2 | BERT-base, 278M parameters | "supports all 24 languages in IndicCorp" |

The abstract's "2 points over a strong baseline" is the headline result; Section 6.3 of this lesson shows it depends on the averaging scheme.

---

## 2. The nine tasks: inputs, outputs, and how each test set was built (slides 6, 12-21)

### Q2.1 What does each task look like as data? (slide 6, Table 2)

| Task | Category | Input → output | Dev/test per language | Creation | #Lang | Metric | English training data |
|---|---|---|---|---|---|---|---|
| IndicSentiment | Classification | review → positive/negative | 156 / 1000 | human-translated (new) | 13 | Acc | Amazon Multilingual Reviews |
| IndicXNLI | Classification | premise + hypothesis → 3 labels | 2490 / 5010 | MT, partly verified | 12 | Acc | MultiNLI |
| IndicCOPA | Classification | premise + 2 alternatives → plausible one | - / 500 | human-translated (new) | 18 | Acc | Social IQa (COPA has no train split) |
| IndicXParaphrase | Classification | 2 sentences → paraphrase or not | - / 2002 | MT-then-write (new) | 10 | Acc | PAWS-X English |
| M-Intent | Classification | utterance → 1 of 60 intents | 2033 / 2974 | adopted (human-made) | 7 | Acc | MASSIVE English |
| Naamapadam | Structure | tokens → IOB2 entities | 52-13460 / 607-1080 | tags projected + corrected (new) | 9 | F1 | CoNLL-2003 |
| M-SlotFill | Structure | utterance → slot tags | 2033 / 2974 | adopted (human-made) | 7 | F1 | MASSIVE English |
| IndicQA | QA | paragraph + question → answer span | - / 1517-2017 | native creation (new) | 11 | F1 | SQuAD |
| FLORES | Retrieval | sentence embeddings → matching sentence | - / 1012 | adopted (human-translated) | 18 | Acc | none - no fine-tuning |

Counting checks (recomputed from Table 2): $13+12+18+10+7+9+7+11+18 = 105$ test sets; the four new datasets contribute $18+11+10+13 = 52$ new sets, matching "52 have been newly created" (Sec. 1). Five of nine tasks have in-language dev sets (Sentiment 156, XNLI 2490, Intent 2033, NER 52-13460, Slot 2033); COPA, XParaphrase, QA and FLORES do not (Table 2).
Language coverage arithmetic (recomputed from the nine language-wise tables, Appendix O): Bengali, Hindi, Kannada, Malayalam and Telugu appear in all 9 tasks; Tamil in 8; Gujarati, Marathi, Punjabi in 7; Assamese, Odia, Urdu in 6; Nepali in 2; Bodo, Konkani, Sindhi, Kashmiri, Manipuri in 1. The union is **21** languages - while the abstract and Table 24 both say 20 (see Q6.2).

### Q2.2 How was IndicCOPA built, and why are the translators randomized? (slide 12, Sec. 3.1)
COPA asks for the more plausible **cause or effect** of a premise, so the label lives in fine causal relations. The English COPA test set is "manually translate[d] ... into 18 Indic languages" (Sec. 3.1). The design guard: "The premise and the choices from the original dataset are randomized and assigned to translators to avoid any bias" (Sec. 3.1); pieces are re-grouped after translation.
Why bother (our illustration of the failure it blocks): suppose one translator renders the premise and the correct alternative in careful formal style, and another renders the wrong alternative casually. A model can then pick by style matching, with no causal reasoning. Randomizing pieces across translators makes translation style independent of the label, so that channel closes.
Fine-tuning uses the English Social IQa dataset "since COPA itself has no training split" (Sec. 3.1).

### Q2.3 How was IndicQA built, and what cheats does the two-phase design block? (slides 13-15, Sec. 3.1, Appendix E)
Contexts come from Indic Wikipedia about "Indic history, monuments, authors, politicians, festivals" (Sec. 3.1): topics are ranked by how many Indic-language Wikipedias carry them, articles averaging under 10 sentences are dropped, and contexts are paragraphs of 8-10 sentences (Appendix E.1). No English source exists anywhere - the dataset is native creation.
Two phases (Appendix E.2):

| Phase | What the annotator sees | What they do | Cheat it blocks |
|---|---|---|---|
| 1. write questions | an English **Google-Translate** rendering of the paragraph, both halves | writes questions in the Indic language | copying a context sentence and prepending a wh-word (lexical-overlap shortcut): "the annotators cannot copy a sentence ... by prepending a wh word" |
| 2. mark answers | only the **first, larger** part of the original Indic paragraph | marks answer spans | the assumption that every question has an answer: questions written about the withheld 2-3 sentences become "naturally unanswerable" |

The unanswerables are realistic: on-topic, plausible, but unsupported by the visible text. Guidelines (Appendix E.3): at least 2 questions per paragraph; answers "should not have a span of more than five continuous words"; questions unambiguous without context; minimal overlap with the paragraph; answer inside one sentence; never mark a whole sentence or a pronoun; mark the most relevant occurrence when the string repeats. 2-3 annotators per language, on the Haystack tool.

### Q2.4 How big is IndicQA? (slide 16, Table 7)
Try it: the paper's text says 18,579 questions, 13,283 answerable (71.5%), 5,292 unanswerable (28.5%) - both percentages computed. Re-adding Table 7's own rows gives 18,586 / 13,294 / 5,291, and the printed Total row (18,579 / 13,283 / 5,292) is internally inconsistent: $13283 + 5292 = 18575$, not 18,579. The four numbers disagree with each other inside one printed table (all four still in v3). I quote the text's totals, as the paper's own prose does.
One open question: how are unanswerable ("NA") questions scored? SQuAD-2.0 convention scores 1 only when the prediction is empty. The paper is silent; the released `fine-tuning/qa/qa.py` uses the HF `squad` metric (v1-style) and only predicts empty when no span survives (checked in `guide/20-indicxtreme.md`): *could not verify* the NA convention.

> *Interactive widget `ix-avg` is in the HTML version.*

### Q2.5 How was IndicXParaphrase built, and why are non-paraphrases created by entity swaps? (slide 17, Sec. 3.1, Appendix F)
1,001 English sentences are taken "such that each sentence is at least 10 words long" (mean length 17, Appendix F), machine-translated by IndicTrans into 10 languages, then humans **verify and correct** each translation and write, for every sentence, one paraphrase and one non-paraphrase. So each language holds a parallel 1001-way triplet; test size is $2 \times 1001 = 2002$ pairs, balanced by construction. 2 annotators per language, on Google Sheets.
The instructions (Appendix F): paraphrases minimise word overlap, "use temporal phrase swapping where ever possible" (he fell and got hurt → he got hurt when he fell), swap active/passive, use synonyms; non-paraphrases "swap named entities, pronouns, adjectives, adverbs" (John drove Jane to the market → Jane drove John to the market), and restrict negation and antonyms.
Why entity swaps (our reading): a bag-of-words model scores "John drove Jane" and "Jane drove John" as identical token multisets. High lexical overlap with different meaning forces the model to use word order and roles. Paraphrases are written to minimise overlap, so surface similarity **anti-correlates** with the label - the opposite of the naive heuristic. And "Contrary to prior works like Yang et al. (2019), we do not use back-translation" (Sec. 3.1): back-translation injects MT noise a model could key on instead of meaning. Fine-tuning data is PAWS-X English.

### Q2.6 How was IndicSentiment built? (slide 18, Sec. 3.1, Appendix G)
Real product reviews are "one-dimensional and a vast majority ... highly polarized which makes classification easy" (Sec. 3.1) - a lexicon would saturate them. Instead: products from 15 categories on Amazon, Flipkart and Myntra; one annotator group lists the **aspects** that matter (for a dress: material, colour, sleeves); a *different* group writes natural positive and negative reviews concentrating on those aspects; reviews are written in English and manually translated into 13 languages, "thus making it a 13-way parallel dataset" (Sec. 3.1). 2 annotators per language. Parallelism matters for reading results: the same 1000 items in every language means language-to-language score differences reflect the language, not different content. Fine-tuning uses Amazon Multilingual Reviews English. Annotators were "instructed not to use offensive language" (Appendix G).

### Q2.7 What about the four adopted datasets? (slides 19-20, Sec. 3.2, Appendices H-I)
**IndicXNLI** is the Aggarwal et al. (2022) machine-translated XNLI. Because XNLI contains "text that is a transcription of spoken language", translations are "structurally and semantically incorrect" in places; this work "manually verify the translations of some parts of the test set" (Sec. 3.2). Slide 20's status numbers are Table 9: of 5,010 instances per language, verified/corrected: as 3000/1918, bn 1510/835, hi 4000/1142, kn 1370/264, ml 3200/2427, mr 1648/944, or 2107/1820, te 872/527; gu, pa, ta not started. Recomputed: 17,707 verified so far, 9,877 corrections = **55.8%** of verified items needed correcting; per-language correction rates run from 19.3% (kn) to 86.4% (or). Table 10 compares scores before and after (75.0 vs 75.0 average; per-language at most 1.2 points). The authors promise completion "over a period of six months" - so this test set is honest about being unfinished.
**Naamapadam** (Mhaske et al. 2022): "the English sentence was NER tagged using an off-the-shelf model", tags "automatically projected to the Indic language sentence via word alignments", then "verified and corrected by annotators" (Sec. 3.2), in IOB2. Training/validation uses CoNLL-2003.
**FLORES** is the Indic part of FLORES-101/200: 1,012 sentences "manually translated into 18 Indic languages", used with "mean-pooled representations from the final layer" and no fine-tuning (Sec. 3.2).
**MASSIVE** (FitzGerald et al. 2022): Amazon Alexa queries, "60 intents and 55 slot types ... in 51 languages"; the 7-Indic-language subset is taken as-is, English train/val used for the baselines (Sec. 3.2).

### Q2.8 What is the common thread? (slide 21, Sec. 3.2)
The paper's own sentence: "ALL the evaluation sets included in IndicXTREME were created with human supervision. In other words, they were either translated or post-edited or created or verified by humans." (Sec. 3.2). And "The datasets for three tasks, viz., NER, QA, and paraphrase detection were created from scratch without any translation from English sources" (Sec. 1) - note for XParaphrase this means the *pairs* are written natively while the seed sentences were machine-translated (Appendix F).

<svg viewBox="0 0 860 330" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="ar13b" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<text x="430" y="20" text-anchor="middle" font-weight="bold" font-size="14">Four creation paths - every path ends at a human</text>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="10" y="34" width="200" height="256" rx="8"/></g>
<g stroke="#c05621" fill="#fdf0e6"><rect x="222" y="34" width="200" height="256" rx="8"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="434" y="34" width="200" height="256" rx="8"/></g>
<g stroke="#7048e8" fill="#f3e8ff"><rect x="646" y="34" width="204" height="256" rx="8"/></g>
<g fill="#222">
<text x="110" y="54" text-anchor="middle" font-weight="bold">A. Human translation</text>
<text x="110" y="74" text-anchor="middle">IndicCOPA, IndicSentiment</text>
<text x="110" y="94" text-anchor="middle">English source text</text>
<line x1="110" y1="102" x2="110" y2="122" stroke="#555" marker-end="url(#ar13b)"/>
<text x="110" y="142" text-anchor="middle">pieces shuffled across</text>
<text x="110" y="158" text-anchor="middle">translators (COPA)</text>
<line x1="110" y1="166" x2="110" y2="186" stroke="#555" marker-end="url(#ar13b)"/>
<text x="110" y="206" text-anchor="middle">manual translation</text>
<line x1="110" y1="214" x2="110" y2="234" stroke="#555" marker-end="url(#ar13b)"/>
<text x="110" y="254" text-anchor="middle">regrouped into items</text>
<text x="110" y="270" text-anchor="middle">n-way parallel</text>
<text x="322" y="54" text-anchor="middle" font-weight="bold">B. Native creation</text>
<text x="322" y="74" text-anchor="middle">IndicQA (no English source)</text>
<text x="322" y="94" text-anchor="middle">Indic Wikipedia paragraph</text>
<line x1="322" y1="102" x2="322" y2="122" stroke="#555" marker-end="url(#ar13b)"/>
<text x="322" y="142" text-anchor="middle">Phase 1: EN MT view,</text>
<text x="322" y="158" text-anchor="middle" font-weight="bold">human writes Indic questions</text>
<line x1="322" y1="166" x2="322" y2="186" stroke="#555" marker-end="url(#ar13b)"/>
<text x="322" y="206" text-anchor="middle" font-weight="bold">Phase 2: second human</text>
<text x="322" y="222" text-anchor="middle">marks spans on part 1 only</text>
<text x="322" y="242" text-anchor="middle">withheld part - NA questions</text>
<text x="534" y="54" text-anchor="middle" font-weight="bold">C. MT, then verify</text>
<text x="534" y="74" text-anchor="middle">IndicXPara seeds, IndicXNLI</text>
<text x="534" y="94" text-anchor="middle">IndicTrans / earlier MT</text>
<line x1="534" y1="102" x2="534" y2="122" stroke="#555" marker-end="url(#ar13b)"/>
<text x="534" y="142" text-anchor="middle" font-weight="bold">humans correct (XPara, some XNLI)</text>
<line x1="534" y1="150" x2="534" y2="170" stroke="#555" marker-end="url(#ar13b)"/>
<text x="534" y="190" text-anchor="middle">humans write paraphrase and</text>
<text x="534" y="206" text-anchor="middle">entity-swapped non-paraphrase</text>
<text x="534" y="230" text-anchor="middle">XNLI: 55.8% of verified</text>
<text x="534" y="246" text-anchor="middle">items needed correction</text>
<text x="748" y="54" text-anchor="middle" font-weight="bold">D. Adopt, then verify</text>
<text x="748" y="74" text-anchor="middle">Naamapadam (NER)</text>
<text x="748" y="94" text-anchor="middle">English side auto-tagged</text>
<line x1="748" y1="102" x2="748" y2="122" stroke="#555" marker-end="url(#ar13b)"/>
<text x="748" y="142" text-anchor="middle">tags projected by</text>
<text x="748" y="158" text-anchor="middle">word alignment</text>
<line x1="748" y1="166" x2="748" y2="186" stroke="#555" marker-end="url(#ar13b)"/>
<text x="748" y="206" text-anchor="middle" font-weight="bold">annotators correct (IOB2)</text>
<text x="748" y="230" text-anchor="middle">MASSIVE, FLORES:</text>
<text x="748" y="246" text-anchor="middle">already human-made, taken as-is</text>
</g>
<text x="430" y="316" text-anchor="middle" fill="#666">NER, QA and paraphrase pairs were built "from scratch without any translation from English sources" (Sec. 1).</text>
</svg>

---

## 3. IndicCorp v2: building the pretraining corpus (slides 7-11)

### Q3.1 Why news sites, and why verify URLs by hand? (slides 7-8, Sec. 4.1)
"With the goal of creating a clean and diverse corpus, we choose news articles as our primary sources" (Sec. 4.1). New sources are found "through news repositories and automatic web searches": the most frequent words of a language become the search queries. The found URLs are mixed - the paper notes some host "offensive content or machine-generated content" - so "each annotator is asked to visit the URL and verify that it is a genuine website containing clean data in the language of interest" (Sec. 4.1). Across languages "1-33% of the URLs are noisy and we discard them". Only then does the open-source `webcorpus` toolkit crawl. Slide 8 is right that this is the step behind Table 1's "Verified source URLs" row - and that human supervision is not limited to the benchmark.

### Q3.2 What are the four filters? (slides 9-10, Sec. 4.2, Appendix J)
Computed consequences in bold where the paper states them:

| Filter | Rule | Effect |
|---|---|---|
| LID | paragraph level, cld3 and langdetect in parallel (cld3 misses Assamese and Odia); Bodo and Dogri unsupported, so skipped there | removes other-language text |
| Script | drop a sentence if the native-script character ratio "is less than 0.75" (Appendix J) | removes transliteration and injected English |
| Punctuation | strip punctuation; document dropped if under 10 words remain | kills boilerplate snippets |
| Offensive | in-house lists for 17 languages ("close to 90 words/phrases per language", ambiguous terms included on native-speaker advice) merged with the NLLB list for 209 languages; remove sentence on any listed word, whole phrase for phrases | **corpus 23.1B to 20.9B tokens = 9.52% reduction (computed)** |

The paper's own estimate of web-crawl quality comes from Kreutzer et al. (2022) - the same audit cited in footnote 1 against mC4. After filtering, "we add data from Wikipedia and OSCAR" following IndicCorp v1 (Sec. 4.2).

### Q3.3 How big is the corpus, really? (slide 11, Table 3)
The de-duplicated totals (Table 3, in millions of tokens): v1 = 8,789; v2 = 20,920. Recomputed: $20920/8789 = 2.38$ (paper rounds to "2.3x"); Hindi $6107/1860 = 3.28$ ("3.3x" in the paper); Indic-only total $20920 - 6501 = 14{,}419$M = 14.4B, and "6.5B tokens of Indian English content curated from Indian websites" (Sec. 4) completes 20.9B. Twelve languages are new since v1 (Bodo, Dogri, Konkani, Khasi, Kashmiri, Maithili, Manipuri, Nepali, Sanskrit, Santali, Sindhi, Urdu - Table 3 shows them as "-" in v1).
Two oddities the slide repeats without notice:

- Tamil **shrinks** from 582M (v1) to 476M (v2), Punjabi from 773M to 732M - a "growth" corpus losing two large languages; no source explains it: *could not verify*.
- "The corpus contains 1.08 billion tokens from the bottom 11 low-resource languages" (Sec. 4). The 11 smallest Table 3 entries sum to ~301M; adding Urdu (667M) gives ~1.03B. Neither way reaches 1.08B: *could not verify*.

---

## 4. IndicBERT v2: what was actually trained (paper Sec. 5, Appendices A-D, K; slides 4, 25)

### Q4.1 Where does 278M come from, and why is the vocabulary so big?
Architecture (Appendix C): "the default hyperparameters of BERT-Base with 12 encoder layers", hidden 768, FFN 3072, "a maximum sequence length of 512", 12 attention heads. Recomputed parameter count (Appendix C's own numbers):

| Part | Formula | Parameters |
|---|---|---:|
| token embeddings | $250{,}000 \times 768$ | 192,000,000 |
| positions | $512 \times 768$ | 393,216 |
| segments | $2 \times 768$ | 1,536 |
| embedding LayerNorm | $2 \times 768$ | 1,536 |
| one encoder layer | $4(768^2+768) + 2\cdot768\cdot3072 + 3072 + 768 + 4\cdot768$ | 7,087,872 |
| twelve layers | $\times 12$ | 85,054,464 |
| pooler | $768^2 + 768$ | 590,592 |
| **total** | | **278,041,344 = 278M** |

The token-embedding table alone is **69.05%** of the model (all embedding parameters together 69.2%). The "big" model is mostly vocabulary - and that is deliberate: a 250K WordPiece vocabulary (Sec. 5, "vocabulary size to 250K tokens" for 24 languages and 13 scripts) is what keeps fertility at 1.7 instead of 2.8. Two side checks: with an mBERT-sized 119K vocabulary the same stack would be ~177.5M (mBERT reports 172M; the residual is bookkeeping - our reading); and the paper's "~7.5x more parameters" over IndicBERT v1 (33M) computes to $278/33 = 8.4$ - a paper typo (confirmed against the repo README).
Cost (Appendices A, C): 1M steps, global batch 4096, AdamW with peak lr 5e-4, 50K warm-up then linear decay, on v3-128 TPUs - "The models take 11 days to train", an estimated 9,562.9 kWh and 5.4 MTCO2e per model; fine-tuning adds an estimated 72 kWh on A100s.

### Q4.2 How is the skewed data handled, and why is alpha = 0.3 a compromise?
Languages compete for every gradient step. With language share $p_i$, training samples it with probability
$$
q_i = \frac{p_i^{\alpha}}{\sum_j p_j^{\alpha}},
$$
so the per-language boost is $q_i/p_i = p_i^{\alpha-1}\big/\sum_j p_j^{\alpha}$. For $\alpha \lt 1$ writing $d(p^{\alpha-1})/dp = (\alpha-1)p^{\alpha-2} \lt 0$ shows the boost is strictly decreasing in $p_i$: the smaller the language, the bigger the boost. $\alpha = 1$ is proportional sampling, $\alpha = 0$ is uniform.
Worked toy (computed, Hindi 6107M, Sanskrit 125M, Santali 4M): $p = (0.979, 0.020, 0.0006)$; at $\alpha = 0.3$, $q = (0.703, 0.219, 0.078)$; boosts $0.72\times$, $10.9\times$, $121.5\times$. Hindi still gets 70% of the sampling mass, while a 4M-token language is seen ~122x more often than its raw share would allow - enough to learn, not so much that every sentence memorises. Santali at class 1 (a 4M-token corpus) is exactly the case the paper wants to lift.

> *Interactive widget `ix-sampling` is in the HTML version.*

Sec. 5 also: WordPiece is learned "from a uniformly sampled fraction of the upsampled data", and `<lang-id>` tokens are prepended, since "training multilingual models with language tokens improve performance" (Sec. 5, citing Ramesh et al. 2022).

### Q4.3 What are the model variants, and what does each factor change one at a time? (Sec. 6.2, Sec. 5)

| Variant | Objective | Extra data | Isolates |
|---|---|---|---|
| IndicBERT v2 | MLM | IndicCorp v2 + Wikipedia + OSCAR | the base recipe |
| +Samanantar | MLM + TLM | mined high-quality parallel data, 11 languages | clean parallel data |
| +Back-Trans | MLM + TLM | IndicCorp machine-translated to English by IndicTrans | noisy parallel data |
| IndicBERT-SS | MLM (scripts unified) | all Indic scripts transliterated to Devanagari ("a 1-1 mapping between characters", Sec. 6.2) | script sharing |
| v1-data | MLM | same recipe on the smaller IndicCorp v1 | corpus effects |

TLM (Conneau and Lample 2019) concatenates a sentence and its translation and masks tokens in both halves, so recovering a masked Hindi token may require attending to its English pair: the objective that trains alignment. Baselines for comparison (Appendix D): mBERT (104 languages of Wikipedia, 119K vocab, 172M), XLM-R (CC-100, 250K vocab, 278M), MuRIL (16 Indic languages, 197K vocab, 237M, MLM+TLM with translated and transliterated data), IndicBERT v1 (ALBERT, 33M, seq len 128, sentences). One check: Appendix D says XLM-R uses "a combination of MLM and TLM objectives", but the original XLM-R paper trains with MLM only - the slide-less detail is flagged as a likely paper slip (see the checks table).

---

## 5. The evaluation protocol and how to read its metrics (slide 22)

<svg viewBox="0 0 860 250" xmlns="http://www.w3.org/2000/svg" font-family="system-ui" font-size="12.5">
<defs><marker id="ar13c" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#555"/></marker></defs>
<g stroke="#3b5bdb" fill="#e7ecff"><rect x="20" y="50" width="220" height="120" rx="10"/></g>
<g stroke="#e8890c" fill="#fff4e0"><rect x="290" y="50" width="220" height="120" rx="10"/></g>
<g stroke="#2b8a3e" fill="#e6f7ea"><rect x="560" y="50" width="280" height="120" rx="10"/></g>
<g stroke="#555" fill="none" marker-end="url(#ar13c)"><path d="M240,90 L288,90"/><path d="M510,90 L558,90"/></g>
<g fill="#222">
<text x="130" y="76" text-anchor="middle" font-weight="bold">1. fine-tune per task</text>
<text x="130" y="98" text-anchor="middle">English training data</text>
<text x="130" y="118" text-anchor="middle">grid: lr in {1e-5, 3e-5, 5e-6}</text>
<text x="130" y="138" text-anchor="middle">weight decay in {0, 0.01}</text>
<text x="400" y="76" text-anchor="middle" font-weight="bold">2. select configuration</text>
<text x="400" y="98" text-anchor="middle">best config on the</text>
<text x="400" y="118" text-anchor="middle" font-weight="bold">ENGLISH dev set</text>
<text x="700" y="76" text-anchor="middle" font-weight="bold">3. evaluate zero-shot</text>
<text x="700" y="98" text-anchor="middle">7-18 Indic test sets per task</text>
<text x="700" y="118" text-anchor="middle" font-weight="bold">no Indic label ever seen</text>
<text x="700" y="138" text-anchor="middle">retrieval: no fine-tuning,</text>
<text x="700" y="156" text-anchor="middle">mean-pooled last layer</text>
</g>
<text x="430" y="215" text-anchor="middle" fill="#666">The one change for fairness: task-specific grid search "for all the models that we compare with" (Sec. 6.1), since most prior work reused one setting.</text>
</svg>

### Q5.1 What exactly is frozen in the protocol? (slide 22, Sec. 6.1, Appendix N)
Each model is "independently fine-tuned for each task" on the English training set; model selection happens "on the English development set"; the chosen model then runs on every Indic test set. Fine-tuning details (Appendix N): grid over learning rates [1e-5, 3e-5, 5e-6] and weight decay [0, 0.01]; batch 32 with 10% warm-up and fp16 on A100s; MASSIVE intent and slot share one setting (lr 1e-5, weight decay 0.1, batch 256) "since they come from the same underlying data". The paper's fairness argument for re-tuning baselines: "While most works in literature use the same hyperparameters for fine-tuning models on various tasks, we find that task-specific hyperparameter-tuning improves performance. For a fair comparsion, we perform hyperparamter-tuning for all the models" (Sec. 6.1).
Retrieval stands outside fine-tuning entirely: "we directly use the mean pooled sentence representation from the last layer of the pretrained models" (Sec. 6.1). So nothing can hide a bad representation space there.

### Q5.2 Why ship no Indic training data?
Because IndicXTREME measures **zero-shot transfer** (Sec. 3: "Since the benchmark is designed to evaluate models in a zero-shot setting, we only create test sets"). With Indic training data, a good Odia score could come from in-language supervision - a different, easier property - and submitters could differ in how much they used, breaking comparability. The fixed protocol makes score differences attributable to the pretrained representation. The trade-off the paper itself documents: in-language and in-family data do help (Table 5), so benchmark scores are a **lower bound** on what a model could do with target-language data (our reading of the paper's own tables).
This is why slide 6 can say "models are always trained on English": without Indic training sets, no other recipe is possible.

### Q5.3 Which metrics are used, and what is chance?
Table 2 fixes: accuracy for the five classification tasks and retrieval; F1 for Naamapadam, M-SlotFill and IndicQA. Chance levels matter for reading the numbers:
$$\mathrm{Acc} = \frac{100}{N}\sum_{i=1}^{N} \mathbf{1}[\hat y_i = y_i], \qquad \tilde s = \frac{s-c}{100-c}.$$

| Task | Output space | Chance $c$ | IndicBERT v2, chance-normalised (computed) |
|---|---|---|---|
| Sentiment, COPA, XPara | 2 labels | 50% | 88.3 → 76.6%, 62.7 → 25.4%, 56.9 → 13.8% |
| XNLI | 3 labels | 33.3% | 73.0 → 59.5% |
| M-Intent | 60 intents | 1.67% | 78.8 → 78.4% |
| FLORES retrieval | 1012 candidates | 0.099% | 69.4 → 69.4% |

> *Interactive widget `ix-chance` is in the HTML version.*

For QA, the span metric is the SQuAD-style token-overlap F1 over normalised token multisets: $\mathrm{Prec} = |P \cap G|/|P|$, $\mathrm{Rec} = |P \cap G|/|G|$, $\mathrm{F1} = 2\,\mathrm{Prec}\,\mathrm{Rec}/(\mathrm{Prec}+\mathrm{Rec})$; exact match (EM) needs identical token lists. The benchmark table reports only F1 (Table 2), and the NA handling is undocumented (Q2.4). Try the metric on your own pair of sentences:

> *Interactive widget `metric-f1` is in the HTML version.*

One Indic trap the paper does not discuss (our reading): whitespace-token F1 is not equally strict across languages. In Tamil, markers fuse onto nouns, so gold "Chennai" against predicted "Chennaiyil" ("in Chennai") gives overlap 0 - computed F1 = 0; in Hindi the postposition is a separate word ("Shah Jahan ne" vs gold "Shah Jahan"), computed F1 = 0.8. The 5-word cap and no-pronoun rules keep spans short, which shrinks this boundary disagreement.
> *Interactive widget `ix-ner` is in the HTML version.*
A worked span-F1 example (computed): gold "Mughal emperor Shah Jahan"; predictions "emperor Shah Jahan in 1632" (F1 0.667), "Shah Jahan" (0.667), "Mughal emperor Shah Jahan" (1.0, EM 1). Over the three, F1 = 77.8 and EM = 33.3.

### Q5.4 Macro or micro? (and the Table 24 trap)
Table 4 averages **over languages** (macro): every language counts once. A micro average pools examples. For IndicQA, IndicBERT v2's per-language F1 with per-language question counts gives macro 48.31 vs micro 48.20 (computed) - small here because IndicQA sizes are similar (1,517-2,017). It would matter more where sizes spread: toy example, languages at F1 80 with 1,080 items and F1 60 with 607 items give macro 70.0 but micro 72.8.
The second trap: Table 24 averages per language over **only that language's available tasks** - 1 to 9 tasks, mixed metrics. Comparing Bodo's 80.4 (its single Sentiment entry) with Telugu's 70.2 (a 9-task average including QA) compares different baskets. Both traps say the same thing: before reading any IndicXTREME average, ask what it averages.

---

## 6. Results: what the benchmark says (slides 23-26)

### Q6.1 Does the benchmark separate models? (slide 25, Table 4)
Table 4 (averaged across languages; F1 for structure/QA, accuracy elsewhere):

| Model | Sent | XNLI | COPA | XPara | Intent | NER | Slot | QA | FLORES |
|---|---|---|---|---|---|---|---|---|---|
| IndicBERT v1 | 61.8 | 42.8 | 51.0 | 47.5 | - | 25.3 | - | 10.1 | 1.1 |
| mBERT | 69.5 | 54.7 | 51.7 | 55.2 | 13.2 | 63.0 | 6.2 | 32.9 | 32.3 |
| XLM-R | 84.0 | 69.7 | 60.1 | 56.7 | 66.6 | 71.7 | 50.0 | 44.8 | 3.1 |
| MuRIL | 85.1 | 72.4 | 58.9 | **60.8** | 77.2 | **74.3** | 57.0 | 48.3 | 52.3 |
| v1-data | 85.7 | 66.4 | 52.4 | 49.6 | 25.8 | 58.3 | 34.4 | 37.6 | 54.9 |
| IndicBERT v2 | **88.3** | 73.0 | 62.7 | 56.9 | 78.8 | 73.2 | 56.7 | 47.7 | 69.4 |
| +Samanantar | **88.3** | **74.3** | **63.0** | 57.0 | 78.8 | 72.4 | **57.3** | 49.2 | 64.7 |
| +Back-Trans | 87.5 | 69.7 | 53.8 | 50.7 | 77.4 | 71.9 | 54.6 | 42.2 | 68.6 |
| IndicBERT-SS | 88.1 | 73.9 | 64.2 | 56.4 | **80.7** | 66.6 | **57.3** | **49.7** | **71.2** |

Reading it as the paper does: "It is clear that there is no single best model on the benchmark. However, IndicBERT v2 family of models beat the baselines in 7/9 tasks" (Sec. 7). Recomputed wins (best family variant vs best baseline): Sentiment 88.3 vs 85.1, XNLI 74.3 vs 72.4, COPA 64.2 vs 60.1, Intent 80.7 vs 77.2, Slot 57.3 vs 57.0 (a hair), QA 49.7 vs 48.3, retrieval 71.2 vs 52.3; MuRIL keeps XPara (60.8 vs 57.0) and NER (74.3 vs 73.2). The paper also says plain-MLM IndicBERT v2 "by itself performs much better than the standard baselines", with "the only exception ... that MuRIL outperforms IndicBERT v2 in the paraphrase detection and NER tasks" (Sec. 7). Strictly by Table 4 the exceptions also include Slot (MuRIL 57.0 vs 56.7) and QA (MuRIL 48.3 vs 47.7) - though the QA values look transposed against the per-language table (checks below) and 0.3 on Slot is inside the error bars of Q6.8.
The retrieval column is the sharpest separation, 3.1 (XLM-R) to 71.2 (SS). Why retrieval is so diagnostic (our reading): its score is nearest-neighbour accuracy over **raw** mean-pooled vectors, with "no fine-tuning" and no task head (Secs. 3.2, 6.1), so nothing downstream can repair a misaligned space - it measures translation pairs being nearest neighbours directly.

> *Interactive widget `ix-flores` is in the HTML version.*

### Q6.2 What does Table 24 add, and how faithful is it to the per-language tables?
Table 24 lists each language averaged over its own tasks, with claims "IndicBERT v2 performs the best on 17/20 languages" (Sec. 7). Recomputed from Table 24's own columns: the best family model (v2, +Samanantar, +Back-Trans, SS) beats the best baseline on **17** of the 20 columns; it loses Kashmiri (mBERT 11.9 vs best family 2.1), Manipuri (mBERT 2.5 vs 0.5) and Sindhi (XLM-R 64.0 vs 63.4). So 17/20 is exactly right.
The counting puzzle around languages, from primary data:

- The nine per-language tables (Tables 15-23) cover a union of **21** languages.
- Table 24's columns are exactly **20** (the abstract's "20 languages"): Nepali is missing from it even though it has a FLORES score (79.9 for IndicBERT v2).
- Sec. 7 says IndicXTREME "can only evaluate 19 of the 24 languages present in IndicCorp". From Table 14 + the per-language tables, the correct figure is 21 evaluated (24 minus Dogri, Khasi and English): the "19" does not recompute - *paper inconsistency, unresolved in v3*. (Our reading: the authors may be counting Table 24's 20 minus one, but no source says so.)
And one more recomputation that the paper's tables make awkward: Table 24's own `avg` column matches the mean of its 20 columns (e.g. IndicBERT 57.75 vs printed 57.8), but its individual language entries do **not** equal the mean of that language's per-task values in Tables 15-23 - nine of twenty entries for IndicBERT v2 are higher or lower by 1.9 to 3.2 points (e.g. bn 69.1 printed vs 71.4 computed). Excluding FLORES from the per-language mean brings most entries within 0.4 (mr within 0.8), so a different task subset or run set may be behind it - *could not verify*.

### Q6.3 How robust is the "2 points" headline?
Table 4's nine task columns average (computed) to: mBERT 42.08, XLM-R 56.30, MuRIL 65.14, v1-data 51.68, IndicBERT v2 67.41, +Samanantar 67.22, +Back-Trans 64.04, SS 67.57. Against the strongest baseline, MuRIL: +2.27 (v2) and +2.43 (SS) - "an absolute improvement of 2 points over a strong baseline" (abstract). But the same data averaged the other way (Table 24, stated avgs) gives MuRIL 53.3 vs 57.8 = **+4.5**. The difference is weighting: retrieval, where the family leads MuRIL by 17-19 points (except +Samanantar, +12.4), sits in 18 languages and dominates the per-language average. Excluding FLORES from the Table 4 mean leaves MuRIL 66.75 vs 67.16: **+0.41**. The abstract claim is true, but "mostly retrieval" is the honest reading (computed).

### Q6.4 Do the ablations prove what they claim? (paper-only: none of these appear on a slide)
All deltas vs plain IndicBERT v2 in Table 4 (computed):

| Ablation | Task deltas (vs IndicBERT v2) | Conclusion |
|---|---|---|
| v1-data | v2 minus v1-data: +2.6 +6.6 +10.3 +7.3 +53.0 +14.9 +22.3 +10.1 +14.5 (sum +141.6) | the larger, broader corpus helps every task; Intent/Slot gains are partly Urdu, absent from v1 (Intent-ur 1.1, Table 19) |
| +Samanantar | 0.0 +1.3 +0.3 +0.1 0.0 -0.8 +0.6 +1.5 -4.7 | clean parallel data: small classification/QA gains, slight NER loss, retrieval -4.7. The paper's "increases the model performance across the board" (Sec. 7) overstates it (our reading) |
| +Back-Trans | all nine negative (sum -30.3) | "machine-translated data hurts performance" (Sec. 7); parallel-data quality beats quantity |
| IndicBERT-SS | -0.2 +0.9 +1.5 -0.5 +1.9 -6.6 +0.6 +2.0 +1.8 | script sharing helps (Maithili FLORES 38.1 → 79.2, Table 23) and hurts NER (73.2 → 66.6, e.g. gu 72.5 → 64.0, Table 20) |

Appendix M adds Figure 3: performance rises with pretraining data "for all tasks across languages, except for IndicXParaphrase", and NER only with "a high variance"; the authors "hypothesize ... the model's inability to learn good representations for noun phrases" (Appendix M) - which matter for both entity resolution and the entity-swap non-paraphrases.

### Q6.5 Does an in-language dev set help? (slides 23, Table 5)
Table 5 prints $X_{+Y}$: performance with in-language (Hindi/Tamil stand-ins per family) or in-family dev selection, plus gain over English-dev selection. Backing out English-dev scores and comparing with Table 4 (computed): 22 of the 28 entries agree exactly; 6 do not (mBERT NER-family off by 0.1, IndicBERT XNLI-family 0.8, +Back-Trans NER 0.1 / XNLI 1.0) - *could not verify* the cause. Examples that do check: IndicBERT Sentiment $92.5 - 4.2 = 88.3$ = Table 4; XLM-R NER $73.0 - 1.3 = 71.7$ = Table 4.
Findings (Sec. 7): "models fine-tuned with in-family development sets generally perform on par with those fine-tuned with in-language sets, and give better performance than that obtained using English validation sets". The largest gain anywhere is +5.6 (+Back-Trans, Sentiment, in-language). Practical recipe: when a target language has no dev set, pick hyperparameters on its family sibling.
Slide 23's reading is exactly this, with Hindi/Tamil as family proxies.

### Q6.6 Is Hindi a better transfer language than English? (slide 24, Tables 6, 8)
Two experiments, one reference row (IndicBERT v2 +Samanantar):
**Gold zero-shot**: fine-tune on **real Hindi** training data (Naamapadam, MASSIVE) instead of English. Controls (Appendix H): the Hindi NER set "restrict[s] the size ... to 11k examples to match the size of the English set", and "we remove English and Hindi testsets while computing the average" - so "more data" and "source scoring itself" are excluded as confounds. Deltas (computed from Table 4's +Samanantar row vs Table 6): NER $75.9 - 72.4 = +3.5$, Intent $81.9 - 78.8 = +3.1$, Slot $67.9 - 57.3 = +10.6$. Per model (Table 8): every model improves, +1.9 (MuRIL) to +6.4 (mBERT), mean +3.57.
**Silver zero-shot**: machine-translate the English training data **into Hindi** (IndicTrans; QA uses the MLQA translations), then transfer from Hindi. Sent +2.0, XNLI +2.7, XPara +0.5; but COPA $51.9 - 63.0 = -11.1$ and QA $46.4 - 49.2 = -2.8$. The paper's explanation: "The COPA task ... even small perturbations in the data leads to bad performance" and "translating QA datasets by preserving the answers spans is typically error prone" (Sec. 7). So the related-language claim holds for clean data and for labels that survive translation noise; MT data injects noise the fragile tasks cannot absorb. (The Sec. 7 text says "The results are shown in Table 4" for silver zero-shot, but the values are in Table 6 - a small cross-reference slip.)
Slide 24's caption matches all of this.

### Q6.7 Winners vs Left-Behinds: what does the gap look like, and why? (slide 26, Table 24, Table 11)
"We can see a clear performance drop for extremely low-resource languages (those below the 10th percentile in Table 3)" (Sec. 7). The paper's example, IndicCOPA: "Santhali and Sindhi performance on IndicXCOPA is 25.9% & 17.7% less than that for Hindi" - recomputed from the +Samanantar row of Table 17 (hi 63.7, sat 47.2, sd 52.4): $(63.7-47.2)/63.7 = 25.9\%$, $(63.7-52.4)/63.7 = 17.7\%$, absolute gaps 16.5 and 11.3 points. Which row those numbers come from is not stated in the paper; the plain IndicBERT v2 row would give 22.8% and 5.1% (computed). And Santali's 47.2 is **below** the 50% chance line of a binary choice - chance-normalised $-5.6\%$: for that model-language pair, no measurable transfer (computed).
Three causes, paper-stated (Sec. 7): "Apart from lacking pretraining data, there are two other important reasons": "(i) no shared script among languages" (Santali's Ol Chiki, Kashmiri/Sindhi's Perso-Arabic), and "(ii) no linguistic cousin in the corpus to act as a bridge" (Santali is Austroasiatic; its only corpus cousin, Khasi, is written in Latin script).
The hardest cases in the whole benchmark are script mismatches: Manipuri appears in Bengali script in FLORES but was pretrained in Meitei script - FLORES retrieval 0.2-2.5 for every model (Table 23), LID accuracy **0** (Table 11): "mni is 0 due to script mismatch between FLORES and IndicCorp" (Appendix K caption). Kashmiri (0.06M tokens, Arabic script) retrieval spans 0.3 to 11.9 across models (Table 23): mBERT's 11.9 is the best, but every model is far below its own other-language levels. The LID probe itself (Appendix L) is elegant: prepend [MASK] and ask the model to emit the right `<lang-id>` token with no fine-tuning; every language except Manipuri scores 93.5 to 100 (Table 11).

### Q6.8 How big are the error bars?
Single runs, no error bars are reported (Sec. 7 and appendix tables give one number each). Recomputed: for IndicCOPA, 500 items, $p = 0.63$: $\mathrm{SE} = \sqrt{p(1-p)/N} \approx 2.2$ points per language (95% half-width 4.2); a two-model difference is about 3.1 independent points; averaging 18 languages divides the single-language SE by $\sqrt{18}$, to about 0.52 points. Two honest caveats: the same 500 items are translated in 18 languages, so per-language errors are positively correlated and the true SE is larger (our reading); and several Table 4 cells cannot reproduce from the per-language tables at all (below). So differences of under a point - Slot's 57.3 vs 57.0, Intent's 78.8 - are within noise on this evidence.

---

## 7. Ethics: annotators, data, licences (slide 27, Ethics Statement)

| Claim | Paper source |
|---|---|
| Competitive monthly salary, "determined based on the qualification and the prior experience" and local government norms | Ethics Statement |
| All annotators "native speakers of the respective languages and from the Indian subcontinent", told the data would be public | Ethics Statement |
| "The annotated datasets have no personally identifying information"; both annotated data and crawled corpus "checked for any offensive data and discarded if present" | Ethics Statement |
| Code and models MIT; dataset CC-0 | Ethics Statement |

---

## 8. Errors and limitations

The paper's own Limitations section: (1) news crawling "could potentially encompass the biases which propagate in public channels", no debiasing done; (2) LID tools are "unavailable for some of the very low-resource languages like Bodo, Dogri, Khasi", so cleaning relied on Unicode spans; (3) models benefit from in-language training/dev data, and the authors "call upon the community" to build it; (4) "there is still work required in terms of building datasets for hundreds of extremely low-resource languages".
Critiques beyond the paper (our reading, each testable): (a) **translationese** - IndicCOPA, IndicSentiment and FLORES are English-origin content rendered in Indic languages, so they measure transfer on Western-origin scenarios; only IndicQA and Naamapadam start from Indic text; (b) **contamination risk** - Wikipedia text is in the pretraining mix, and IndicQA contexts and FLORES draw on Wikimedia sources, so contexts may have been seen (new questions and spans were not); (c) **single runs** (Q6.8); (d) the default English-dev selection under-selects by up to 5.6 points (Table 5, +Back-Trans Sentiment), so Table 4 can understate a model; (e) baseline and IndicBERT families differ in corpus, objective and vocabulary at once - only the internal ablations change one factor at a time.

---

## Revision bullets

- IndicXTREME measures **zero-shot cross-lingual transfer**: fine-tune per task on English, select on the English dev set (per-task grid: lr {1e-5, 3e-5, 5e-6}, wd {0, 0.01}), test on 7-18 Indic test sets; no Indic training data shipped; retrieval uses mean-pooled last-layer vectors with no fine-tuning.
- Nine tasks (5 classification, 2 structure, 1 QA, 1 retrieval), 105 test sets (13+12+18+10+7+9+7+11+18), 52 new (18 COPA + 11 QA + 10 XPara + 13 Sentiment); union of per-language tables covers 21 languages; abstract and Table 24 say 20 (Nepali, FLORES-only, is dropped); Sec. 7's "19 of 24" does not recompute.
- Every evaluation set has a human step: translated (COPA - with piece shuffling across translators; Sentiment), native (QA - two-phase English-MT view + withheld-second-part spans, 13,283 answerable of 18,579), MT-then-verified (XPara pairs; XNLI 55.8% of verified items corrected), projected-then-corrected (Naamapadam IOB2), adopted human-made (MASSIVE, FLORES).
- Metrics: accuracy (5 tasks + retrieval), span F1 (QA; EM defined but unreported; NA scoring undocumented), entity-level F1 with IOB2 (NER, Slot). Chance: 50 (binary), 33.3 (XNLI), 1.67 (60 intents), 0.099 (1012 candidates); normalise $\tilde s=(s-c)/(100-c)$ before comparing tasks.
- Table 4: family best beats best baseline on 7/9; MuRIL keeps XPara 60.8 and NER 74.3. Table 24: family best on 17/20 languages; loses ks (mBERT 11.9), mni (mBERT 2.5), sd (XLM-R 64.0 vs 63.4).
- Averages: Table 4 mean over 9 tasks +2.27 over MuRIL; Table 24 +4.5; without FLORES +0.41. Read every average against its weighting.
- Ablations (one factor at a time): corpus v2 over v1 helps everywhere (+53.0 Intent); clean TLM small gains but -4.7 retrieval; back-translated TLM hurts all 9 tasks; script sharing rescues low-resource Devanagari (Maithili FLORES 38.1 → 79.2) but costs NER (-6.6).
- In-family (Hindi/Tamil) dev selection ≈ in-language selection, both beat English-dev; largest gap +5.6. Gold Hindi transfer: +3.5 NER, +3.1 Intent, +10.6 Slot (size-capped at 11k, en/hi test excluded); silver Hindi transfer: +2.0/+2.7/+0.5 but COPA -11.1, QA -2.8.
- Left-Behinds: below-10th-percentile languages drop hard; Santali COPA 47.2 is below the 50% chance line; causes: no data, no shared script, no cousin. Manipuri fails script match (LID 0, retrieval ≈ 0.3).
- IndicCorp v2: 20.9B tokens (+ 6.5B Indian English), 24 languages, 2.38x v1; human-verified URLs (1-33% discarded); LID/script-0.75/punctuation/offensive filters (23.1B → 20.9B, 9.52%).
- IndicBERT v2: 278M (278,041,344 computed; 69.05% is the token table), 250K WordPiece, `<lang-id>` tokens, temperature sampling $\alpha = 0.3$ (boost $\propto p_i^{-0.7}$), 1M steps, batch 4096, 11 days on v3-128, ~9,563 kWh.
- Fertility: mBERT 2.8, XLM-R 2.2, MuRIL 1.7, IndicBERT 1.7 - about 183 vs 301 words in a 512 window; Manipuri's script mismatch breaks it.
- Single runs, no error bars: one-language COPA SE ~2.2 points, 18-language mean ~0.52 (upper bound, correlated items).

## Checks and differences (kept at the end on purpose)

| Item | Slide says | Paper / code / repo says | Status |
|---|---|---|---|
| Slide 2: coverage claims | 15 of 22 by XLM-R; XTREME-R 3 of 10 tasks, max 7; 15 of 22 unrepresented | identical in Sec. 1 | confirmed |
| Slide 3: "the only pretraining corpus built exclusively from human-verified source URLs" | "only" | Table 1 marks Wikipedia verified too | corrected |
| Slide 3: Table 1 numbers, fertility row | as shown | matches Table 1; Fig. 2 plots fertility (mni spikes from script mismatch) | confirmed |
| Slide 4: "20-language" benchmark; corpus "24 languages, 4 families" | | abstract: 20 languages; Table 24 has 20 columns (Nepali absent though evaluated); Sec. 5 counts 5 families with English | confirmed, counting puzzle flagged |
| Slide 5: "nine class-1 Left-Behinds ... newly added" | 9 | 9 class-1 in Table 14, but only 7 of them are evaluated (Dogri, Khasi have no test set); 3 winners | clarified (our reading) |
| Slide 6 / Table 2 | task table | matches Table 2; per-language availability recomputed (5 languages in all 9 tasks, Tamil 8, Nepali 2) | confirmed |
| Slide 8: URL rejection rate | 1-33% | Sec. 4.1 identical | confirmed |
| Slide 10: filter shrink 23.1B → 20.9B | "9.5%" | 9.52% computed | confirmed |
| Slide 11: 2.38x, Hindi 3.28x; "bottom 11 = 1.08B" | first two confirmed (paper rounds to 2.3/3.3); 11 smallest Table 3 rows sum to ~301M (~1.03B with Urdu) | *could not verify*; slide repeats the paper's text |
| Slide 12: translator shuffle, Social IQa | as stated | Sec. 3.1 identical | confirmed |
| Slides 13-15: two-phase QA, guidelines | as stated | Appendix E identical | confirmed |
| Slide 16: 18,579 / 71% / 28% | as stated | text totals confirmed; Table 7's own rows sum to 18,586 / 13,294 / 5,291 and the printed Total row is inconsistent (13,283 + 5,292 = 18,575) | confirmed with paper-internal inconsistency |
| Slide 17: XPara recipe; "no back-translation" | as stated | Appendix F identical | confirmed |
| Slide 18: Sentiment recipe | as stated | Appendix G identical | confirmed |
| Slide 20: XNLI verification numbers, avg 75.0 | as stated | Tables 9-10 identical; 55.8% correction rate computed | confirmed |
| Slide 22: protocol | as stated | Sec. 6.1 + Appendix N identical (grid, batch 32, fp16, MASSIVE shared config) | confirmed |
| Slide 23 / Table 5 | subscripts = gains over English dev | 22 of 28 entries back out exactly against Table 4; 6 off by 0.1-1.0 | confirmed, 6-cell inconsistency (could not verify) |
| Slide 24: gold/silver deltas +3.5 / +3.1 / +10.6 | as stated | Table 6 vs Table 4 +Samanantar row, computed; Table 8 per-model mean +3.57 | confirmed |
| Slide 25: Table 4 | as shown | matches Table 4 print; but Table 4's own cells vs the per-language tables: Sentiment off on 6 rows (up to 4.5 points), COPA off on all 8 rows (+0.1 to +0.6, Table 4 higher), QA MuRIL 48.3 / IndicBERT 47.7 vs recomputed 47.7 / 48.3 (looks transposed) | confirmed vs print; Table-4-internal inconsistencies *could not verify* |
| Slide 25: bolded cells | 73.9 (SS XNLI) and 63.0 (Sam COPA) bolded | neither is the column max (74.3 and 64.2 are) | paper bolding slip, noted |
| Slide 26 / Table 24 | as shown | matches Table 24 print; per-language entries vs Tables 15-23: 9 of 20 rows off by 1.9-3.2 points (FLORES-exclusion hypothesis brings most within 0.4); 17/20 claim recomputes exactly (losses ks, mni, sd) | confirmed vs print; Table-24 provenance *could not verify* |
| Slide 26: Santali/Sindhi drops | 25.9% / 17.7% | reproduce from the +Samanantar COPA row only; plain row would give 22.8% / 5.1%; source row not stated in the paper | confirmed, row ambiguity flagged |
| Slide 26: "19 of 24" | as stated | Tables 15-23 evaluate 21 of 24 (minus Dogri, Khasi, English) | paper inconsistency, unresolved in v3 |
| Slide 27: ethics | as stated | Ethics Statement identical; repo licence MIT confirmed | confirmed |
| Table 1: "Avg #test ins./task 2008" | | does not recompute from Table 2 sizes (1,754-1,847) | *could not verify* |
| IndicQA NA scoring | not on slides | paper silent; released `qa.py` uses the v1-style `squad` metric | *could not verify* (code partially answers) |
| Appendix D: XLM-R "MLM and TLM" | not on slides | original XLM-R paper trains with MLM only (and drops NSP) | likely paper slip, flagged |
| Abstract: "~7.5x more parameters" (Sec. 5 text) | not on slides | 278/33 = 8.4; repo confirms 278M | paper typo |
| HF dataset card `ai4bharat/IndicXTREME` | | HTTP 401 (access-gated), card unchecked | could not verify |

Reading list (slide 28): Doddapaneni et al., ACL 2023 (arXiv 2212.05409) - the source of every table; Joshi et al. 2020 - the Winners/Left-Behinds taxonomy; Hu et al. 2020 (XTREME) and Ruder et al. 2021 (XTREME-R); Aggarwal et al. 2022 (IndicXNLI); Mhaske et al. 2022 (Naamapadam); Costa-jussa et al. 2022 (the 209-language offensive list); FitzGerald et al. 2022 (MASSIVE); official code and checkpoints: `github.com/AI4Bharat/IndicBERT`, model cards `ai4bharat/IndicBERTv2-*` on Hugging Face.
