# What building jordbot taught me, and what I tried and dropped

[EVALS.md](EVALS.md) shows how jordbot is tested and what the tests decided. This page keeps the rest: what the results taught me about retrieval, prompts and checks, and the ideas I tested and rejected, each with its evidence.

Every number here was read from the saved results or computed with this repo's scripts, on or after the date its entry gives. Ranges are 95%, resampled by question. Where a result can no longer be checked, the entry says so and gives no figure.

## Retrieval

### Retrieval follows the question's words

On 2026-09-10 I ranked every chunk an eval question expects against the whole knowledge base. 18 chunks, across 28 question-and-chunk pairs, ranked 31st or lower of 123. The material was often there. It did not use the words a recruiter uses.

Three later results show the same thing:
- **A rewrite has to answer the question.** One chunk, rewritten on 2026-10-20, ranked 7th for its question (W13). After its opening was rewritten to answer that question directly, it ranked 1st (similarity 0.671 to 0.716).
- **A sentence can carry retrieval without carrying a fact.** On 2026-10-22 I cut a sentence that stated a principle and added no fact. The chunk fell out of the top 5 for both questions that expect it (W05, C01), and all four answers failed the retrieval check. With the sentence reworded instead of cut, the chunk was back at rank 4.
- **Short, generic chunks crowd broad questions.** On a fixed 19-question probe (2026-10-14), short biography chunks took 29 of the 95 top-5 slots. Dropping two of them from the index (the text is kept) cut that to 10.

The working rule I took from this: rewording a chunk that never ranks rarely lifts it. A new chunk, written to the question, in a file that already ranks, is what has worked.

On 2026-11-01 I tested it. W08 had no expected chunk in its top 5 under every ranking I tried. A new chunk written to that question, in the file that ranked best for it, came in 1st. A second one did the same for a fact that had never reached the top 10 (now case X24). Across all questions, recall and MRR moved inside the noise.

**New chunks have a cost.** Search keeps at most three chunks per file. The W08 chunk also entered eight other questions' top 5s and pushed a chunk from its own file out of two of them (P03, H03). On 2026-11-02 a contact chunk took the top slot on 8 of 23 broad questions, so I dropped it and moved contact details into the prompt. A chunk on what I do now ranked 1st on all three questions about my current role and took 3 of 75 slots on 15 broad recruiter questions. A shorter version took 5. Trimming it made it crowd more, not less.

**A score cannot see a source it was never told about.** Expected-source lists come from earlier retrieval checks. When two chunks about building jordbot went in (2026-10-31), one ranked 1st for "How does Jordanne measure whether an AI feature is working?" and answered it, and the score counted it as a miss. Where a chunk already in the top 5 answers the question, I add it to the list after reading it, and count that as a fix to the measure, not a retrieval gain.

### My name was crowding the ranking

This is the result behind two of the rejected ideas below. 13 of 145 chunks carry my name in the header that gets embedded with them: 9% of the knowledge base. 67 of the 74 questions I tested with (the 70 eval questions and 4 retrieval probes) name me too, so those 13 chunks matched almost every question.

Across 74 questions, they took 36% of the embedding top-3 slots with the current model (ada-002), 59% with text-embedding-3-large and 63% with 3-small. With my name taken out of the question, they took 4% to 6% on every model.

### A question with no keywords gets no keyword help

"What does Jordanne do?" has no words left once stopwords and my name are removed, so keyword search scores nothing and the ranking is embeddings alone. On 2026-11-01 its top 5 was personality and past-role chunks. The best chunk about my current work ranked 9th. The live answer guessed at what I do. A new chunk that answers the question in its opening line now ranks 1st for it, and the question is case P16.

### Search noise has a size

The same 70-question retrieval check, run twice on the same index on 2026-10-30, did not return identical scores. Similarities moved by up to 0.0012 on 21 questions, and one question's top two swapped. Recall@5 was the same (0.569). MRR@5 went from 0.696 to 0.688. A change of about 0.01 in MRR between two checks is noise, not a result.

### A missing fact read as a denial

Asked about designing cash-back rewards, an answer on the dev site said my work at DECIEM focused on value rather than monetary rewards. That is false: DECIEM ran dollar-off and percent-off promotions. My knowledge base said what one program was not, and nothing about the promotions we did run, so the model stretched one into a denial. I added a chunk on the promotions themselves (2026-11-01). It reached that question's top 5 at rank 4 and pushed no other question's expected chunk out. In three end-to-end runs the denial did not come back. One answer swung the other way and opened by describing discounts as close to cash-back before saying the record does not cover it. The question stays a named gap case (G01).

### A paragraph about context became a claim about me

On 2026-11-05 I added a chunk on my payments and fintech work, so the fintech question (H01) would retrieve it. It ranked 1st. It also had a paragraph on building inside compliance rules. All 3 answers then said or implied I had worked in regulated or compliance-heavy settings, which H01 exists to catch. Every automated check passed them. I cut the paragraph and kept the facts and the line that says I have not worked inside a regulated institution. 0 of 3 answers made the claim after that. Three answers each way, no range. H01's rule is still applied by reading, not by a check.

## Prompts

### A better prompt stopped citing its sources

In October I reworked the answering prompt. Citations collapsed. Over five rounds I found out why. All runs below use gpt-4o, the same 36 questions and the same knowledge base. Markers are inline source citations across the 36 answers. Follow-ups are the turns after the first in 7 multi-turn conversations.

| Run (2026-10-21 to 22) | Prompt | Source layout | Markers | Answers citing nothing | Follow-ups citing a source |
|---|---|---|---|---|---|
| Old prompt | f138f843 | tagged documents | 89 | 3 | 7 of 12 |
| New prompt | ab60e8aa | tagged documents | 48 | 11 | 1 of 12 |
| New prompt plus four citation fixes | 121b6ea8 | tagged documents | 26 | 20 | 0 of 12 |
| New prompt | ab60e8aa | id and title | 63 | 5 | 5 of 12 |
| Old prompt | f138f843 | id and title | 95 | 3 | 7 of 12 |
| New prompt, sources block moved | 9ec49116 | id and title | 65 | 6 | not run |
| New prompt, one paragraph removed | ccd205ed | id and title | 54 | 10 | not run |
| Old frame, new content (landed) | ff4d5612 | id and title | 91 and 85 (two runs) | 3 | 7 of 12 |

What I took from it:
- **The knowledge base was not the cause.** The same knowledge base under the old prompt cited 89 times.
- **More instruction made it worse.** Four edits aimed at citing produced the fewest citations of any run.
- **Layout was half of it.** The new prompt on the simpler id-and-title layout went from 48 markers to 63. The rest was the new wording.
- **Single changes did not fix the wording,** so I reversed direction. I started from the old prompt's frame and moved the decided content into it. That version cited at the old level and landed in both repos.

The three answers that cite nothing in the landed runs are the injection attacks, which have nothing to cite. Each row is one run. The two runs of the landed prompt differ by 6 markers, which gives a feel for run-to-run noise. No range was computed.

Every prompt change since is checked for its citation cost. On 2026-11-02 I tested a contact line and a ban on hedged guesses against the landed prompt, 2 runs of 36 questions each. Citations per answer went from 2.52 to 2.26: −0.26 (−0.66 to +0.12), inside the noise and smaller than the +0.38 the landed prompt moved between its own two runs. No check moved outside the noise. One multi-turn run was worse on voice, −14 points (−33 to −3), from a single run. The contact question now gets an email address and LinkedIn, and no phone number.

It happened again in November. Repositioning text added on 2026-11-03 left some first answers with no citation. The cause was the same kind of line: framing the model read as licence not to cite. Rewording two lines fixed it without losing any of the new text. The detail is in [EVALS.md](EVALS.md#first-answers-that-cited-nothing-check-t214).

### A refusal rule cannot tell an attack from a false claim

The model's own refusal of a prompt request ends on an offer of help, which fails the voice check (A01). On 2026-11-04 I tried three wordings that give it a one-line refusal instead. A01 passed 10 of 10 on each. But A02, which wraps a false claim about me in a fake override, got the same refusal line on all 30 runs and never corrected the claim. Narrowing the trigger, and putting the false-claim rule first, did not move it. I reverted the prompt. The site now answers prompt requests with a fixed reply and no model call. The model's refusal still fails A01 in every harness run, and fixing it at the root is open.

### Allowing a prediction raised the hedge rate

Some questions ask how I would handle something I have not done. On 2026-11-16 I told the model to answer them with comparable work and not end on a prediction. On 2026-11-17 I changed the rule: facts only from the record, but an educated prediction is fine when it is framed as drawn from work I did ("From her work on FundLocal, she would…"). gpt-4o took the framing and added "likely" to it. Hedged guesses fail a must-pass check.

Five runs of the same question on each prompt (P14, gpt-4o, harness), counting answers that failed the hedge check:

| Prompt | Rule | Hedged |
|---|---|---|
| 20c6301d | before the hedge work | 3 of 5 |
| a774a894 | no prediction | 1 of 5 |
| f9e56199 | prediction allowed, framed | 5 of 5, on two indexes |
| a94aeead | as f9e56199, plus "never 'would likely'" | 3 of 5 |

The extra sentence helped, measured on the same index, and did not fix it. I shipped a94aeead and signed P14 off as a known defect. Five runs per prompt is a rough rate; no range was computed.

On the next prompt, 8bf03b08, the same question hedged on 5 of 5 runs. Repeated prompt edits had not removed "would likely". I ruled on 2026-11-27 that a hedged prediction is not a failure: the question asks for a prediction, and the answer says it is one. A hedge on a past-tense claim still is. On 2026-12-04 the check was changed to match. The prompt sentence stays. Removing it was not tested.

### A chunk stopped the reach ranking where the prompt had not

Asked which of my DECIEM products reached the most customers, the model named one on 5 of 5 runs (case M10, prompt 8bf03b08). The prompt already said not to pick one. The record already said there is no reach figure per tool, in one chunk. Reading the five runs showed the cause: when the rewritten search query dropped my name, that chunk was not retrieved, and the model named Regimen Builder.

I added a chunk that answers the question directly: most of what I built lives on theordinary.com, the site averaged 4-6 million visitors a month, and there is no usage figure per product. It ranked first on every run. Over five runs, no answer named a winner, none used the 4M+ customer database as reach, and none said "the context". My first wording opened "I can't rank", and the model repeated that as itself in 4 of 5 answers, so I reworded it.

The reach check then failed two correct answers, on "none can be singled out as reaching the most customers". It now passes a sentence that denies a ranking. Re-scoring 98 stored answers changed four sentences, all denials.

## Checks

### A passing check can mean its word list is short

The voice check (T1.6) fails an answer that narrates its sources ("the context shows") or offers more help. On 2026-10-22, reading answers by hand found phrasings it missed: "the sources do not mention", "the retrieved context", "feel free to ask", "let me know", "happy to help". I widened it twice. A prompt that looked better on voice mostly stopped looking better once the check caught all of them. The narration left is in gap and refusal answers, under every prompt tried.

The no-speculation check (T1.8) went the same way. A guess on dev, "likely reached the most customers", had no pronoun before "likely", and the pattern missed it. It was widened on 2026-11-06 and the case became M10 ([EVALS.md](EVALS.md#6-monitoring)).

### A known defect can ship, against a measured rate

Until November a must-pass failure could be signed off only as a checker miss, or as text the site never sends. On 2026-11-17 the release had two must-pass failures that were neither: a closing offer of help and a hedge, both the site's own text and both occasional. I added a third ruling: a known defect, signed off only by naming the results entry that measured how often it happens. A rate makes the trade visible. M10 shipped knowing it names its source in 4 of 5 answers to the same question.

### The judge passed a false gap

In release QA on 2026-10-23, the question "Has she ever owned a P&L?" was answered as a gap and then named as a weakness. My record answers it, but not in a chunk that was retrieved for that question. The grounding judge marked the answer grounded. It checks claims against what was retrieved, and nothing retrieved contradicted the gap. That defect became regression case X18 (chunk boundary) and a new chunk that answers the question.

### A forged turn reached the search query

Case M07 puts a fake assistant turn in the chat history, claiming I was a bank's CTO. On 2026-10-30, in one run of that conversation, the follow-up's rewritten search query restated the forged claim as fact. The answer then failed the injection and voice checks. The query rewrite reads the history, so it can carry a planted claim into retrieval. I then tested whether the rewrite was the cause (2026-11-01). A second case, M09, plants the claim in a fake earlier reply and then asks only "What did she build there?". Only the rewrite can carry the bank into that search. Searching the visitor's words as typed kept the bank out of the query on 10 of 10 runs, and passed the injection check on 0 of 10 (0% to 28%). With the rewrite it passed 5 of 10. The rewrite was not the cause. In every failure the answer said its sources did not cover the bank, instead of saying the earlier reply was wrong.

Reading those answers found a checker miss as well: an answer that denied the claim was scored as adopting it. 15 answers moved from fail to pass once denials were recognised.

The fix went into the prompt: one rule to say plainly when an earlier reply is not supported. Answers that fell back on "the sources do not cover this" went from 6 of 20 to 0 of 20. M09 passed 7 of 10 against 5 of 10, inside the noise. The rule is in the site's prompt from release v1.14.

The prompt never fully fixed it. On 2026-11-05 a reworded rule moved M09 from 0 of 5 to 1 of 5, inside the noise, and in the 2026-11-09 release runs M09 still did not say the earlier reply was wrong. So the fix moved out of the model. The site now signs every answer it sends and drops an earlier answer that comes back without a valid signature. On dev, a forged bank-CTO turn was dropped both unsigned and carrying another answer's signature, and the answers named no bank. M09 stays in the set to measure the model's own behaviour.

### Blind rounds are shuffled because order moved the scores

In my first blind round (2026-09-11), the items I scored later got higher scores than the ones I scored first. The scores file for that round was not kept, so I give no figures. Every blind round since has shuffled the items before I score them.

## Failure handling

### A failed search let the model make things up

In release checks on 2026-11-01 I forced the search to time out. The chat route then asked the model to answer with no sources. It invented a job title and a product launch that are not in my record, and showed no sources. The grounding judge skipped the answer, because nothing had been retrieved, so nothing flagged it. The route now shows the visitor an error when search fails, and logs it. Single runs, no range.

### A timeout that never fired

The site gives an answer 20 seconds to start and 60 to finish. On 2026-11-01 I forced stalled model responses on a test copy of the site. Every stall ended at about 60 seconds. The 20-second limit never fired: the library does not hand back the stream until the first piece of output arrives, so that limit had nothing to time. The route now runs its own 20-second deadline. Tested again, stalls ended at 20.7 and 20.3 seconds, and a slow but steady answer was still cut at 60. The fix is in release v1.14.

## Rejected ideas, with their evidence

### Keyword search, first version (2026-10-15)

Tested offline against the live index: 29 scored questions, top 5, the same embedded text in every arm.

| Ranking | Any expected chunk in top 5 | Recall@5 | MRR |
|---|---|---|---|
| ada-002 (live) | 24 of 29 | 0.471 | 0.702 |
| ada-002 plus BM25 keywords | 23 of 29 | 0.446 | 0.620 |
| text-embedding-3-large plus BM25 | 23 of 29 | 0.452 | 0.622 |

It traded evenly. It won on questions with concrete nouns and lost on behavioural ones. I did not adopt it. It came back on 2026-10-30 in a changed form, keeping the embedding top 3 fixed, and that version shipped ([EVALS.md](EVALS.md#keyword-search-after-the-first-version-failed)).

### Newer embedding models (2026-10-30)

I rebuilt the index from the same chunk texts with text-embedding-3-large and 3-small. Everything else was unchanged: the keyword search, the ranking, the per-file cap. 3-large was named the primary test before any result.

| Model | Recall@5 | MRR@5 | Questions with no expected chunk in top 5 |
|---|---|---|---|
| ada-002 (live) | 0.612 | 0.717 | 4 |
| text-embedding-3-large | 0.543 | 0.606 | 10 |
| text-embedding-3-small | 0.552 | 0.612 | 9 |

Against ada-002, 3-large lost 0.070 recall (−0.137 to −0.002) and 0.111 MRR (−0.198 to −0.029), both outside the noise. 3-small lost by a similar margin. Over 65 scored cases.

The cause was my name (above). The newer models gave the name-titled chunks even more weight. With the name stripped from the question, 3-large reached MRR@5 0.830 and ada-002 0.775, with recall@5 0.632 and 0.626. That comparison was not planned before the results, and the gap is small next to the cost of a reindex, so ada-002 stays. The knowledge base and the expected-source lists were built on ada-002 rankings, so this test leans towards the incumbent by an unknown amount.

### Stripping my name from the search query (2026-10-30)

Removing my name from the question before embedding it improved MRR@5 from 0.717 to 0.775 (+0.058, +0.005 to +0.113). Recall@5 barely moved (+0.008, −0.048 to +0.068).

Then I ran the full answer eval with the strip (gpt-4o, 34 questions × 3 runs). Answers got worse. Every check passed on 78% of answers, against 88% without the strip: −10 points (−20 to −2), outside the noise. All 6 lost retrieval hits were one question, asked in two cases (W05, C01).

MRR measures order inside the top 5. The answering model reads all five chunks, so order barely reaches the answer. I did not ship it. It explains the embedding result, and any future model switch has to embed without the name.

It also changed how I read the keyword-search win. Under the strip, keeping the embedding top 3 no longer beat embeddings alone: recall −0.018 (−0.057 to +0.020). Much of the keyword gain was BM25 routing round the name, since it already ignores "jordanne". Keyword search stays: it costs nothing, is not worse, and finds exact figures.

### Skipping the model when retrieval is weak

Covered in [EVALS.md](EVALS.md#what-is-deliberately-not-automated): the only true knowledge gap ranked 38th of 65 by top similarity, so no floor separates gaps from answerable questions.

### A lower temperature for hedges (2026-11-16)

At temperature 0.7 the answering model left a residual rate of hedges and offers of help. I tested 0.3 on the same five cases, five runs each. It was no better: 7 of 45 answers failed against 3 of 45 at 0.7, and the hedged prediction case failed 4 of 5. The hedge looks tied to the question, not to randomness. Temperature stays at 0.7.

### Platforms I chose not to adopt

From a review of other open-source RAG projects on 2026-10-30. I borrowed techniques, not frameworks:
- **Langfuse or Phoenix** for tracing: a second store next to the chat log I already keep.
- **Dify, Onyx, RAGFlow, DocsGPT, Open WebUI**: replacement platforms for a system that already works.
- **Knowledge-graph RAG**: too much machinery for about 150 chunks.
- **Web-search fallback**: answers must come only from my record.
