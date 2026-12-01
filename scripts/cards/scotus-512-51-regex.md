---
license: other
tags:
  - vectormesh
  - vector-cache
  - legal
  - designed-features
---

# SCOTUS opinions, chunks of 512 tokens with 51 shared: legal patterns per chunk

For every opinion of the SCOTUS task of LexGLUE (`coastalcph/lex_glue`, config `scotus`,
revision `c23fdff1a6bf74e0e1a71cb86f1e781d37da888c`), one row per chunk that says which of
58 legal patterns occur in it: case citations by reporter, statutes, constitutional amendments,
procedural posture and doctrinal vocabulary. These are designed features, found with
regular expressions; no model is involved.

Built for the [MADS MachineLearning course](https://github.com/raoulg/MADS-MachineLearning-course),
lesson 4, as the second stream next to the embeddings in
[`pttrn-io/scotus-512-51-bge-large-en-v1.5`](https://huggingface.co/datasets/pttrn-io/scotus-512-51-bge-large-en-v1.5).

## Aligned with the embeddings

The chunks are cut exactly as in the embedding cache: the tokenizer of
`BAAI/bge-large-en-v1.5`, windows of 512 tokens, 51 tokens shared between neighbours, no
cap on the number of chunks. Row `i` is the same opinion in both caches, and chunk `j` of
an opinion covers the same tokens in both, so `chunked_regex` and `embed` have the same
number of rows per opinion.

| column | type | |
|---|---|---|
| `chunked_regex` | float `(chunks, 58)` | 1 where a pattern occurs in a chunk, 0 where it does not |
| `label` | int | the issue area, 0 to 12 |
| `source_idx`, `source_split` | int, str | the row in `coastalcph/lex_glue` |

Splits: 6,400 train (lex_glue's train and validation splits together) and 1,400 test.
Chunks per opinion: median 16, p95 53, at most 261.

## The 58 features

The patterns are those of `notebooks/4_language/legal_patterns.py` in the course
repository. A harmonizer folds surface variants into one feature (every `347 U.S. 483`
becomes `cite:US`), and a pattern became a feature when it occurs in at least 50
opinions of train. The column order is below and in `features.json`.

| column | feature |
|---|---|
| 0 | `cite:US` |
| 1 | `cite:SCT` |
| 2 | `cite:LED2D` |
| 3 | `cite:LED` |
| 4 | `cite:USC` |
| 5 | `cite:F2D` |
| 6 | `dissent` |
| 7 | `reversed` |
| 8 | `due process` |
| 9 | `concurrence` |
| 10 | `affirmed` |
| 11 | `amend:first` |
| 12 | `amend:fourteenth` |
| 13 | `certiorari` |
| 14 | `cite:FSUPP` |
| 15 | `amend:fourth` |
| 16 | `remanded` |
| 17 | `equal protection` |
| 18 | `antitrust` |
| 19 | `amend:fifth` |
| 20 | `patent` |
| 21 | `probable cause` |
| 22 | `vacated` |
| 23 | `death penalty` |
| 24 | `amend:sixth` |
| 25 | `commerce clause` |
| 26 | `collective bargaining` |
| 27 | `per curiam` |
| 28 | `summary judgment` |
| 29 | `double jeopardy` |
| 30 | `deportation` |
| 31 | `immigration` |
| 32 | `self-incrimination` |
| 33 | `attorney's fees` |
| 34 | `amend:eighth` |
| 35 | `punitive damages` |
| 36 | `amend:eleventh` |
| 37 | `establishment clause` |
| 38 | `capital punishment` |
| 39 | `sovereign immunity` |
| 40 | `writ of habeas corpus` |
| 41 | `free exercise` |
| 42 | `class action` |
| 43 | `de novo` |
| 44 | `preliminary injunction` |
| 45 | `voting rights` |
| 46 | `search and seizure` |
| 47 | `freedom of speech` |
| 48 | `trademark` |
| 49 | `amend:seventh` |
| 50 | `taxable income` |
| 51 | `amend:fifteenth` |
| 52 | `harmless error` |
| 53 | `stare decisis` |
| 54 | `labor union` |
| 55 | `eminent domain` |
| 56 | `amend:tenth` |
| 57 | `standing to sue` |

Built with vectormesh 0.19.1, 2026-11-28.
