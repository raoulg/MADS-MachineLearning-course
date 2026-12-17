# The exercise of lesson 1

A study of your own over a head on cached image vectors: a design, a search over it, and
your reading of the result. The nine steps of a study, with their commands, are in
[`docs/your-study.md`](../../../docs/your-study.md); this page says what is in this folder.

| file | what it is | you change it when |
|---|---|---|
| [`designs.py`](designs.py) | the model: `head`, built from a `hidden_block` and the blocks around it | your idea needs another block or another model |
| [`study.toml`](study.toml) | your answers: the name of the study, your idea, what you expect, your minutes | every study |
| [`study.py`](study.py) | the search space `SPACE`, and one call that runs the study | every study |
| [`harness.py`](harness.py) | how a run trains: optimizer, loss, metrics, early stopping, the baseline | your study asks for another training |
| [`data.py`](data.py) | the published caches, by dataset and encoder, and `n_train` | rarely |
| `page.toml` | your own words on your page (`make page LESSON=1`) | after every study |

## Run it

```bash
make design LESSON=1
```

builds every combination of the options and prints the shape after every block, before
anything is trained.

```bash
make study LESSON=1
```

reads your answers from `study.toml`, then runs the study: a baseline, the search, the winner rerun
`repeats` times (a field of `Lesson1` in `harness.py`), and its difference with the baseline in points. Run Part 1 of
`05_exercises.ipynb` first: its search measures what one trial costs on your machine,
and your `minutes` are turned into trials at that cost. The runs go to the Optuna studies
`lesson1-study-<study>` (the search) and `lesson1-study-<study>-runs` (the baseline and
the winner); `make share LESSON=1` hands them in. Every run carries `designs.py` and logs
every metric (`hpo.measure.metrics`): the search maximises the `objective` of your
answers, and the others are there for a question you ask later.

Without make, from the lesson folder:

```bash
cd notebooks/1_representation_and_head && uv run python -m exercises.designs
```

```bash
cd notebooks/1_representation_and_head && uv run python -m exercises.study
```

## Your questions

Your answers are in `study.toml`, one key per question. A study does not start while
`study`, `idea` or `expects` is empty.

- `study`: your first name, a dash, and what it studies, in lowercase letters, digits
  and dashes: `"sam-highway-on-eurosat"`.
- `idea`: what your study investigates, in a few words of your own.
- `builds_on`: the idea yours builds on. Empty, it builds on the exercise as handed
  out; after that, name an idea of the class as the class page shows it:
  `builds_on = "blissful-bee-18"`.
- `expects`: what you expect to happen, and why. One line, written before you run. It
  is stored with the study and never checked: it is there so the result can surprise
  you.
- `objective`: the metric the search maximises: `"accuracy"`, or `"macro_recall"` when
  every class should count as much, however rare. Every run logs both, and every metric
  per class.
- `minutes`: the time you give the study on this machine.

`SPACE` says which axes the search searches, over which ranges, and which it fixes to
one value. Which axes do the trials you can afford cover well enough to read?

## The data

A run trains on the vectors of a published cache: images of a dataset, each passed
once through a frozen encoder (notebook 01). `CACHES` in `data.py` lists them:

- datasets: `dtd` (47 textures), `eurosat` (10 kinds of land), `oxford-flowers` (102
  flowers) and `fashion-mnist` (10 kinds of clothing);
- encoders: `dinov2-small` (384 numbers per image), `resnet-18` and
  `mobilenet_v2_1.0_224` for every dataset, `dinov2-base` and `dinov2-large` on DTD only.

A run trains on the train split and is scored on the test split after every epoch.

## The axes of the trainer

`Axes` in `harness.py`. A search space sets them beside the choices of the design.

- `dataset`, `encoder`: the cache a run trains on.
- `n_train`: the training vectors a run takes, a shuffled subset (the same for every run
  of one size). The DTD cache is stored grouped by label, so its first rows are a few
  classes, not a smaller sample of all of them. Left out, a run takes them all.
- `lr`, `epochs`.

A run trains for `epochs` epochs (a field of `Lesson1`) and keeps its last one. `earlystop`, a field of
`Lesson1` in `harness.py`, holds the keywords of vectormesh's EarlyStopping, or `None`. A dict such as

```python
{"patience": 3, "delta": 0.0, "monitor": "test_loss", "mode": "min", "save": False, "verbose": False}
```

stops a run once its validation loss has not fallen by more than `delta` for `patience`
epochs in a row, and keeps the weights of its best epoch. `monitor` is the validation
loss (`"test_loss"`, mode `"min"`) or a metric of `metrics` in `fit` by its name
(`"accuracy"`, `"macro_recall"`, `"macro_f1"`, mode `"max"`).

The baseline is one linear layer from the vector to a score per class, on
`dinov2-small`, run `repeats` times on the dataset of your winner.

## The choices of the design

`Config` in `designs.py`.

- `n_hidden_layers`: the Dense layers of the hidden block, at least 1. Without a hidden
  block the head is the linear baseline, which the study measures by itself.
- `hidden_dim`: the units of every hidden layer.
- `activation`, `norm`, `dropout`: what each Dense layer does after its Linear.
  `norm="none"` and `dropout=0.0` leave their part in as the identity.
- `sigma`: Gaussian noise on the input vectors while training, relative to the spread
  of each vector (notebook 05, E5). Off at evaluation.
- `skip`: the route around the hidden block.
  - `"none"`: the block alone.
  - `"add"`: a skip connection, vectormesh's `Skip`: the input, projected to
    `hidden_dim`, is added to the block's output. The gradient has a short route past
    the block, so a deep block still learns.
  - `"highway"`: a gate between two routes, vectormesh's `Highway`:
    `gate * block(x) + (1 - gate) * x`, with `gate = sigmoid(W·x)`, one number between
    0 and 1 for every hidden unit. Where the gate is near 1 the unit comes from the
    block, where it is near 0 from the block's input. A highway blends a block with
    its own input, so the vector is projected to `hidden_dim` first.

  `Skip` and `Highway` put a LayerNorm on their input, before the block and the route
  around it. `norm` is the norm inside every Dense layer of the block, so `norm="none"`
  with a skip still has that one LayerNorm.

## A design of your own

A design is a function that takes a `Config` and the sizes of the data and returns a
model, written as a vectormesh expression: `Serial([...])` for blocks in a row,
`Parallel([...])` for blocks side by side.

**A block that is there or not.** Give `Config` a field (`norm_out: bool = False`), put
the block in the row where it belongs, with `nn.Identity()` when it is off, and add the
axis to `SPACE` in `study.py`: `"norm_out": Choice([False, True])`.

```python
nn.LayerNorm(hidden) if config.norm_out else nn.Identity(),
```

**A model with other wiring.** Write it as a function of its own beside `head`, reuse
`hidden_block` where it fits, and let a small function pick the model from a field of
`Config`. Two models side by side read more easily than one model full of `if`.

**A block vectormesh does not have.** Write an `nn.Module` with one `forward` and use it
in the row like any other block. `Grid` and `SqueezeExcite` in lesson 2's
[`designs.py`](../../2_kernels_state_and_gates/exercises/designs.py) are such blocks.

The study refuses to start when `SPACE` and `Config` disagree: an axis `Config` does not
know, or an option `SPACE` leaves out.
