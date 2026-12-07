# DSTN Studio validation

## Source and teaching checks

- Followed the workspace `INDEX.md`, titled **Master source index**, through the storage, bus and growth topic indexes into the numbered lecture extracts. No separate `master_index.md` was found in the inspected material.
- Inspected all 45 worked-concept records for prerequisite terms, a concrete problem, architectural location, three visible mechanism steps, a rendered figure, relationships, a failure or limit, exam model answers, direct source slides and a worked assessment. All 45 include matching original slide controls. The [coverage report](coverage.md) lists the exact references and maps Parts A–H of the master prompt.
- Verified 101 distinct images against gallery anchors and byte-for-byte Git blob identity in the local Pages Hub checkout. The 112 lesson cards reuse some of them. The live gallery was unreachable from the session. The HTML embeds the verified originals.
- Included all nine questions from the available December 2025 comprehensive paper in paper order, with marks and scope labels. Inspected both saved copies and two mid-sem papers when determining that scope. The 20 additional exercises and one integrated exercise are original teaching problems.
- Rechecked the integrated problem’s port and disk budgets. Eleven direct endpoints and three ISLs per fabric need 11 F ports and six E-mode ports. Eight 8 TB RAID 10 drives supply 32 TB usable and 2,400 healthy disk IOPS against 2,340 needed. Degraded-array performance requires a separate check.

## Browser and standalone checks

Tested the final HTML via direct file opening in Chrome 158.0.8127.108 at 1440 × 1000 and at 390 × 844.

| Check | Observed result |
|---|---|
| Teaching views | All 16 lessons rendered. Checked the 45 concept records, all source and internal anchors, and desktop and mobile views of the SCSI worked example. |
| Architecture explorer | Selected all 10 physical overview nodes and all 45 mechanism selections. Verified highlight, diagram and destination link. |
| Solutions | All 91 solution panels opened and closed individually. Reveal all and Hide all updated every solution panel. |
| Labs | 23 panels rendered. Ran 22 selectable walkthrough scenarios with Next, Previous and Restart. Exercised positive and negative cases of the stateful simulations and 14 form-reset controls. |
| Calculators | Port budget and RAID 10 examples reproduced their worked results. The RAID example used 30.600 TB and 2,340.0 back-end IOPS as inputs to the disk decision. |
| Slide references | Every embedded image decoded. Tested a concept-specific slide button, slide navigation and closing from desktop and mobile, pinning a chosen slide and resuming concept tracking. |
| Search and revision | Topic and worked-concept search, the 295-entry searchable and filterable glossary, progress reload, progress reset and revision mode passed. |
| Link and runtime audit | No duplicate IDs, no missing internal targets, 134 verified local file references, no required HTTP(S) requests, and no JavaScript page errors. |
| Standalone copy | Copied the HTML into an empty folder, opened a worked concept directly, enlarged its embedded slide, and revealed its answer. Networking was disabled and only the HTML document was requested. |

## Limits

Browser automation exercised Chrome; Safari and Firefox were outside this test run. Separate glossary entries and slide sources support the 45 major concepts, with smaller terms explained within their parent concepts or in the glossary. The historical FC-AL and parallel SCSI labs simplify some timing and address behavior. The port calculator gives an aggregate budget; the detailed design still needs a per-switch placement check. External reference links retain their repository or web destinations and are optional for offline study.

## Expanded exam bank

The added archive contains eight attachments, 46 worked questions, and 16 original source pages. The previous nine December 2025 solutions and its three original pages remain available. The shared solution became readable after sign-in. The archive uses its paper-level question map, prerequisite tables, numbered solution, problem-specific figures, separate final-answer callouts, and study references. For the December 2025 paper, the closest-cylinder graph from the sample is presented as one stated convention alongside the exact minimum-seek-time analysis.

Chrome was run on the final bundle with networking disabled at 1440 × 960 and 390 × 844. It opened and closed all 46 added answers individually, selected every paper, opened each paper’s original scan and navigated pages, verified 69 local source links in the added answers, exercised topic filtering, deep links, the seek-graph selector and the current-paper disk-size and credit examples. The standalone file also loaded a paper by deep link and decoded its original scan with one local document request. No browser page errors or HTTP requests were observed in this suite.

Technical review checked the spanning-tree role tables against the legible diagrams, the two RAID-DP XOR reconstructions, the seek totals, the two Hamming syndromes, the switch port counts and the workload calculations. The file flags the unreadable topology labels in the 2023 source, missing geometry or modeling assumptions for under-specified questions, and the need for genuine Linux execution screenshots for the utilities assignment.

## Topic-wise exam browser

Verified that all 55 past-paper questions and 21 original practice or design entries have at least one topic assignment. Checked the 53 distinct topics and every indexed slide destination used by the topic map. Eight topics have no direct question or exercise and retain their source links.

Offline Chrome checks visited all 53 topic views, confirmed deduplication within a topic, and tested topic search, mixed-question subpart labels, question previews, and navigation to and from existing answers in the current exam, archive, practice set and integrated exercise. The standalone copy opened topic deep links on mobile. Re-ran the 46-question archive suite through **By paper** to check that worked solutions, scans, filters and original paper deep links still work. No page errors or HTTP requests were observed in either suite.

## Inline visual walkthroughs

The course page uses the shared example’s problem-first sequence, labeled diagram steps and replay controls. All 45 worked concepts have their own walkthrough in the lesson and the architecture explorer. The integrated lifecycle starts with a separate six-step WRITE trace. The diagrams are conceptual and the indexed original slides remain available beside the lessons.

Offline Chrome checks exercised all 149 concept diagram stages, checked reverse message direction for SCSI status, used the Next control by keyboard, reviewed the expanded diagram transcript, and checked the buffer-slot and snapshot-pointer changes. Desktop and mobile checks used 1440 × 960 and 375 × 812 for the walkthroughs. The lesson bundle retained 101 embedded slide images. The exam regression suites passed for the 53-topic map and all 55 worked past-paper questions. No page errors or HTTP requests were observed.

## Complete original slide library

Compared all 616 embedded image payloads with the supplied local gallery. Every image was byte-identical and decoded in offline Chrome. The eight document groups and 47 subsections match the supplied gallery. Tested slide search, gallery deep links, modal navigation in both directions, focus return, and pinning an additional slide from a lesson’s complete lecture section. Checked desktop and mobile layouts. Gallery thumbnails load when a subsection opens. The standalone file is approximately 56 MiB.

The scope comparison used the Master source index, Reading index, and storage topic index. Added illustrated RAID controller and deduplication examples, and linked to the sequential pre-midsem material in the full course guide. The 47 current worked concepts contain 156 concept diagram stages. The offline topic bank and past-paper checks passed with no required HTTP requests or page errors.

## Sequential lessons

The five chapters now follow a Finance write through preparation, target connection and access, fabric traffic, storage and recovery, and design verification. Each of the 47 concepts starts with a specific question and a short explanation before its diagram. The detailed terms and exam wording are expandable references below the example. Reordered the worked concepts and kept their existing fragment identifiers.

Offline Chrome checks confirmed five chapter checkpoints, all 16 module transitions, concept links and ordering, keyboard operation, and the integrated WRITE example. Checked desktop and mobile widths, all 156 diagram stages, all 616 original gallery images, the 53-topic exam map, and all 55 past-paper questions.

## Finance case and visual recaps

Added an opening diagram for the fictional Finance report, its private volume on a shared array, and the recovery paths for file deletion and site outage. All 16 lessons now have visual recaps. Longer worked reasoning and design notes are available as expandable sections. The original slides, checks, diagrams and exam solutions remain available.
