---
title: "How to turn text into numbers"
module: 11
order: 1
summary: "Decide which distinctions a text model should keep, then tokenize and batch short messages."
objectives: ["Trace a byte pair encoding merge","Build token IDs and padding masks","Identify what a bag of words loses"]
prerequisites: ["python"]
quiz: [{"question":"Which representation always gives the same result for “dogs chase cats” and “cats chase dogs” with this simple split?","options":["Ordered token IDs","Word counts","Adjacent word pairs"],"answer":1,"hint":"Count each distinct word independently.","explanation":"Counts discard positions. The ordered tokens differ, as do the adjacent pairs dogs–chase and cats–chase."},{"question":"A three-token sequence is padded to five tokens. With 1 for valid positions, what is its right-padding mask?","options":["1 1 1 0 0","0 0 1 1 1","1 1 1 1 1"],"answer":0,"hint":"Right padding puts both extra slots after the real tokens.","explanation":"The first three positions remain valid. The second option describes left padding and the last would count the two artificial tokens."}]
---

## A number is a name here

Imagine two delivery notes, “dogs chase bikes” and “bikes chase dogs”. We need a way for a model to distinguish the two. A **token** is one unit that the model reads. A **tokenizer** cuts text into units and maps each to an integer identifier in a saved list called the **vocabulary**.

Give “dogs” ID 2, “chase” ID 3 and “bikes” ID 4. Our messages become `[2, 3, 4]` and `[4, 3, 2]`. These numbers act like shelf labels. The fact that 4 is twice 2 says nothing about how similar the words are. Always save the vocabulary with the model. Reordering it silently changes every lookup.

## Pick a useful unit

- **Words** are convenient in our examples. A split at spaces treats “bike” and “bike!” as different entries and fails in text without spaces.
- **Characters** reuse a smaller set of pieces. A model must combine more positions to see a whole word. Even what looks like one printed character can contain several Unicode code points.
- **Subwords** allow a common stem such as “bike” to combine with “s”. This lets a model describe some unseen words with familiar parts.

Lowercasing could help match “Bike” with “bike”, but it also merges “US” with “us”. Save the preprocessing decisions and apply them consistently. Learn frequencies and vocabulary only from training text.

## Learn a merge

Try a simplified within-word version of **byte pair encoding** (BPE), starting with individual characters in “bike”, “bike” and “biking”. Count pairs of adjacent pieces. The pairs “b i” and “i k” both occur three times. Break ties by choosing the alphabetically first pair. Merge “b i” into “bi” everywhere. Count again. “bi k” occurs three times, so merge to “bik”. The next winning pair “bik e” occurs twice.

| Word | Before | After three merges |
| --- | --- | --- |
| bike | b i k e | bike |
| biking | b i k i n g | bik i n g |

At inference reuse the learned merges in order. “bikes” can become “bike s” if “s” is available. A character outside the starting alphabet needs an unknown symbol or another fallback. A byte-level tokenizer can instead begin with all possible bytes.

Other approaches make different segmentation choices. WordPiece tokenizers commonly select the longest available initial piece, then continuation pieces. A unigram tokenizer assigns scores to possible pieces and can compare complete segmentations using sums of log probabilities. See the papers on [subword translation](https://aclanthology.org/P16-1162/) and [unigram segmentation](https://arxiv.org/abs/1804.10959).

## Batch different lengths

Reserve ID 0 for padding and ID 1 for unknown words. To batch “dogs chase bikes” with “dogs chase”, fill the shorter row with a padding token. A **mask** records which positions to count.

| Message | Token IDs | Valid positions |
| --- | --- | --- |
| Long | 2, 3, 4 | 1, 1, 1 |
| Short | 2, 3, 0 | 1, 1, 0 |

A model must actually use this mask when reading context and scoring outputs. Assigning an ID alone cannot make a token invisible. For a fixed length limit, **truncation** discards tokens. Check whether an important phrase such as “do not deliver” is falling off the end. Other special tokens can mark the start and end of a sequence.

## Try a count baseline

A **bag of words** counts occurrences per vocabulary entry. Both original messages have counts `[0, 0, 1, 1, 1]`. For a large vocabulary most entries would be zero, making the representation **sparse**. A pair of neighboring words, called a bigram, would distinguish the messages. More generally an $n$-gram keeps $n$ consecutive units at the cost of more possible combinations.

For document search we may want rare words to matter more. One version of **TF-IDF** multiplies a word's count in a document by the natural logarithm of the total document count divided by the number of documents containing that word. In four notes, a word present in all four gets zero weight because $\ln 1=0$. One occurrence unique to one note gets $\ln4\approx1.386$. This can highlight useful names or amplify typos. Compare against raw counts on real queries before trusting it.
