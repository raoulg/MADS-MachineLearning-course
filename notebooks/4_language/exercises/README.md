# The exercise of lesson 4

A study of your own over the opinions of the Supreme Court: a design, a search over it,
and your reading of the result. The nine steps of a study, with their commands, are in
[`docs/your-study.md`](../../../docs/your-study.md); this page says what is in this folder.

| file | what it is | you change it when |
|---|---|---|
| [`designs.py`](designs.py) | the models: `one_stream` and `two_streams`, built from an `encoder` and a `head` | your idea needs another block or another model |
| [`study.toml`](study.toml) | your answers: the name of the study, your idea, what you expect, your minutes | every study |
| [`study.py`](study.py) | the search space `SPACE`, and one call that runs the study | every study |
| [`harness.py`](harness.py) | how a run trains: optimizer, loss, metrics, early stopping, the baseline | your study asks for another training |
| [`data.py`](data.py) | the opinions as two streams of chunks, `share` and `max_chunks` | rarely |
| [`notebook_helper.py`](notebook_helper.py) | the runs and tables `06_exercise.ipynb` uses | never |
| `page.toml` | your own words on your page (`make page LESSON=4`) | after every study |

## Run it

```bash
make design LESSON=4
```

builds every combination of the options and prints the shape after every block, before
anything is trained.

```bash
make study LESSON=4
```

reads your answers from `study.toml`, then runs the study: a baseline, the search, the winner once more,
and its difference with the baseline in points. Run Part 1 of `06_exercise.ipynb` first:
it measures what one trial costs on your machine, and your `minutes` are turned into
trials at that cost. The runs go to the Optuna studies `lesson4-study-<study>` (the search) and
`lesson4-study-<study>-runs` (the baseline and the winner); `make share LESSON=4` hands
them in. Every run carries `designs.py`, its confusion matrix (so the F1 of every issue
area), `n_params`, and the FLOPs of the head on an opinion of `chunks_read` chunks.

Without make, from the lesson folder:

```bash
cd notebooks/4_language && uv run python -m exercises.designs
```

```bash
cd notebooks/4_language && uv run python -m exercises.study
```

## The data

The opinions are those of notebooks 4.3 and 4.5: lex_glue's train years (1946–1982),
carved into 4,000 opinions to train on, 500 to validate on and 500 to test on. A run is
scored on validation; test is left alone, for the end of the course.

An opinion comes as two streams of the same chunks of 512 tokens, each a `Padded` batch
(4.3): the values, and a mask that is True where a chunk is real and False where it is
padding. vectormesh's components carry the mask along, so a design never handles it.

- `embed`: one `bge-large-en-v1.5` vector of 1024 numbers per chunk;
- `regex`: per chunk a 0 or 1 for each of 58 legal patterns, standardised with the mean
  and the standard deviation over the run's training opinions (4.5).

## The axes of the trainer

`Axes` in `harness.py`. A search space sets them beside the choices of the design.

- `share`: the share of the training opinions a run trains on, from 0.05 to 1, the same
  share of every issue area (at least one opinion each). The opinions under a smaller
  share are a subset of those under a larger one. Every run logs `n_train`.
- `max_chunks`: the most chunks a run reads of an opinion, its first ones, from 1 to 234
  (the longest opinion). Every run logs `chunks_read`, the chunks it reads of an opinion
  on average.
- `lr`, `epochs`.

An epoch is a fixed number of optimizer steps, one pass over all 4,000 training
opinions, whatever the share: under a share of 0.25 an epoch passes over its opinions
four times. A run stops once its validation macro F1 has not improved for `patience`
epochs in a row (`earlystop` in `harness.py`), or after `epochs` epochs, and keeps the weights of its
best epoch.

## The choices of the design

`Config` in `designs.py`.

- `width`: the numbers per chunk after the projection (4.3: 64).
- `attention`: the chunks of an opinion attend to each other before the aggregation,
  with `heads` heads. Within a chunk bge has attended already; across chunks this adds
  parameters the training opinions must train. It adds no position vectors, so it does
  not see the order of the chunks (4.2). The mean right after it makes the pair a
  weighted mean of the chunks; a block between them (the feed-forward layer of a
  `TransformerBlock`, 4.2) would let the mixed chunks change before they are averaged.
- `aggregate`: the mean of the real chunks (`"mean"`), or a mean weighted by a learned
  score per chunk (`"weighted"`): attention with one learned query, the same for every
  opinion.
- `regex`: picks the model. Off is `one_stream`, the embedding alone; on is
  `two_streams`, with the masked mean of the legal patterns concatenated beside the
  opinion's vector (4.5).
- `dense`: a hidden layer of `width` numbers with GELU and `dropout` before the
  classifier. Without it the model is linear after the projection, up to the attention.

## A design of your own

A design is a function that takes a `Config` and the sizes of the data and returns a
model, written as a vectormesh expression: `Serial([...])` for blocks in a row,
`Parallel([...])` for blocks side by side.

**A block that is there or not.** Give `Config` a field (`residual: bool = False`), put
the block in the row where it belongs, with `nn.Identity()` when it is off, and add the
axis to `SPACE` in `study.py`: `"residual": Choice([False, True])`.

```python
Attention(width, num_heads=config.heads, dropout=0.1)
if config.attention
else nn.Identity(),
```

**A model with other wiring.** Write it as a function of its own beside `one_stream` and
`two_streams`, reuse `encoder` and `head` where they fit, and let `opinion` pick it from
a field of `Config`. Two models side by side read more easily than one model full of
`if`.

**A block vectormesh does not have.** Write an `nn.Module` with one `forward` and use it
in the row like any other block. `Stream` in `designs.py` is one.

The study refuses to start when `SPACE` and `Config` disagree: an axis `Config` does not
know, or an option `SPACE` leaves out.
