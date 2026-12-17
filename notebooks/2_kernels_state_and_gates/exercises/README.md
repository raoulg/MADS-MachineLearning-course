# The exercise of lesson 2

A study of your own over a model of one heartbeat: a design, a search over it, and your
reading of the result. The nine steps of a study, with their commands, are in
[`docs/your-study.md`](../../../docs/your-study.md); this page says what is in this folder.

| file | what it is | you change it when |
|---|---|---|
| [`designs.py`](designs.py) | the model `beat`: a reader (`one_kernel`, `two_kernels`, `with_grid`), `blocks` and a `head` | your idea needs another block or another model |
| [`study.toml`](study.toml) | your answers: the name of the study, your idea, what you expect, your minutes | every study |
| [`study.py`](study.py) | the search space `SPACE`, and one call that runs the study | every study |
| [`harness.py`](harness.py) | how a run trains: optimizer, loss with `class_weight`, metrics, early stopping, the baseline | your study asks for another training |
| [`data.py`](data.py) | the heartbeats, split by patient | rarely |
| [`notebook_helper.py`](notebook_helper.py) | the runs and tables `04_exercise.ipynb` uses | never |
| `page.toml` | your own words on your page (`make page LESSON=2`) | after every study |

## Run it

```bash
make design LESSON=2
```

builds every combination of the options and prints the shape after every block, before
anything is trained.

```bash
make study LESSON=2
```

reads your answers from `study.toml`, then runs the study: a baseline, the search, the winner rerun, and
its difference with the baseline in points. Run Part 1 of `04_exercise.ipynb` first: it
measures what one trial costs on your machine, and your `minutes` are
turned into trials at that cost. The runs go to the Optuna studies `lesson2-study-<study>` (the search) and
`lesson2-study-<study>-runs` (the baseline and the winner); `make share LESSON=2` hands
them in. Every run carries `designs.py` and its whole confusion matrix: the search
maximises the `objective` of your answers, and every other metric can be read from the
runs later.

Without make, from the lesson folder:

```bash
cd notebooks/2_kernels_state_and_gates && uv run python -m exercises.designs
```

```bash
cd notebooks/2_kernels_state_and_gates && uv run python -m exercises.study
```

## The data

MIT-BIH, single beats of 187 steps and one channel, `(batch, 187, 1)`, split by patient
(`pttrn-io/heartbeats-mitbih-raw`): three classes, N, S and V. A study trains on train
without six patients (`splits` in `data.py` names them), and is scored on those six,
whom the model never saw. Test is left alone: it is for the end of the course, not for
choosing a design.

## The axes of the trainer

`Axes` in `harness.py`. A search space sets them beside the choices of the design.

- `class_weight`: weighs every class in the loss by `(n / (k * n_class)) ** class_weight`,
  so 0 is the plain loss and 1 weighs every class as much as the others, however rare.
- `n_train`: the train beats a run keeps, drawn with a fixed seed; all of them by
  default.
- `lr`, `epochs`.

Every run trains `epochs` epochs and keeps its last one. `earlystop` of the harness
stops a run once its validation loss has not fallen by more than `delta` for `patience`
epochs in a row, and keeps the weights of its best epoch, for instance

```python
{"patience": 3, "delta": 0.0, "monitor": "test_loss", "mode": "min", "save": False, "verbose": False}
```

`monitor` is the validation loss (`"test_loss"`, mode `"min"`) or a metric of `metrics`
in `fit` by its name (`"accuracy"`, `"macro_recall"`, `"macro_f1"`, mode `"max"`).

## The choices of the design

`Config` in `designs.py`, each a bet about the data (slide 18).

- `kernel_size`, `width`, `depth`: how far one position sees, through depth. Every block
  is a kernel of `kernel_size` over `width` channels, a norm and a GELU, followed by a
  downsample of 2.
- `downsample`: a max pool of 2 (`"pool"`) or a kernel of 3 with stride 2 (`"stride"`).
- `parallel`: a second, wider kernel of `wide_kernel` steps beside the first, the two
  concatenated on the channels and joined back to `width` by a kernel of 1
  (`two_kernels`).
- `fold`: the beat folded to a grid of 11 rows of 17 steps and read by a 2D kernel of 3
  by 3, added to what the kernels read (`with_grid`).
- `state`: a GRU over the shortened beat.
- `skip`: the route around the kernel, norm and GELU of every block.
  - `"none"`: the block alone.
  - `"add"`: a skip, vectormesh's `Skip`: the block's input added to its output.
  - `"highway"`: a gate between the same two routes, vectormesh's `Highway`:
    `gate * block(x) + (1 - gate) * x`, with `gate = sigmoid(W·x)`, one number between
    0 and 1 for every channel at every position. Where the gate is near 1 the block
    passes, where it is near 0 its input does.
  - `"excite"`: a skip with squeeze-excite on the block's route before the add
    (`SqueezeExcite`): a mean over the sequence, a narrow network and a sigmoid give
    every channel of the block one multiplier, and the block's input is added to what
    passes.

  `Skip` and `Highway` put a LayerNorm on their input, before the block and the route
  around it. `norm` is the norm inside every block, so `norm="none"` with a skip still
  has that LayerNorm.
- `sigma`, `norm`, `dropout`: Gaussian noise on the beat relative to its spread, a norm
  in every block (`"none"`, `"batch"`, `"layer"`), dropout before the head.

`depth` is at least 1: without a block the model is the linear baseline, which the study
measures by itself.

## A design of your own

A design is a function that takes a `Config` and the sizes of the data and returns a
model, written as a vectormesh expression: `Serial([...])` for blocks in a row,
`Parallel([...])` for blocks side by side.

**A block that is there or not.** Give `Config` a field (`attention: bool = False`), put
the block in the row where it belongs, with `nn.Identity()` when it is off, and add the
axis to `SPACE` in `study.py`: `"attention": Choice([False, True])`.

```python
Recurrent(width, width, kind="gru", n_layers=1) if config.state else nn.Identity(),
```

**A model with other wiring.** Write it as a function of its own beside `one_kernel`,
`two_kernels` and `with_grid`, reuse `kernel`, `blocks` and `head` where they fit, and
let `reader` (or `beat`) pick it from a field of `Config`. Models side by side read more
easily than one model full of `if`.

**A block vectormesh does not have.** Write an `nn.Module` with one `forward` and use it
in the row like any other block. `Grid` and `SqueezeExcite` in `designs.py`
are such blocks.

The study refuses to start when `SPACE` and `Config` disagree: an axis `Config` does not
know, or an option `SPACE` leaves out.
