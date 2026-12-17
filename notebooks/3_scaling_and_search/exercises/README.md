# The exercise of lesson 3

A study of your own over the seven-domain image mix: a design, a search over it, and your
reading of the result on a Pareto front of accuracy against what one image costs. The
nine steps of a study, with their commands, are in
[`docs/your-study.md`](../../../docs/your-study.md); this page says what is in this folder.

| file | what it is | you change it when |
|---|---|---|
| [`designs.py`](designs.py) | the model `mix`: it chooses rows, reads them flat or with a `kernel`, and ends in a `head` or in `experts` | your idea needs another block or another model |
| [`study.toml`](study.toml) | your answers: the name of the study, your idea, what you expect, your minutes | every study |
| [`study.py`](study.py) | the search space `SPACE`, and one call that runs the study | every study |
| [`harness.py`](harness.py) | how a run trains: optimizer, loss, metrics, early stopping, the baseline | your study asks for another training |
| [`data.py`](data.py) | the mix as two vectors per image, `per_class`, `drop_domain`, `encoder`, `form` | rarely |
| [`notebook_helper.py`](notebook_helper.py) | the runs, tables and fronts `05_exercise.ipynb` uses | never |
| `page.toml` | your own words on your page (`make page LESSON=3`) | after every study |

## Run it

```bash
make design LESSON=3
```

builds every combination of the options and prints the shape after every block, before
anything is trained.

```bash
make study LESSON=3
```

reads your answers from `study.toml`, then runs the study: a baseline, the search, the winner once more,
and its difference with the baseline in points. Run Part 1 of `05_exercise.ipynb` first:
it measures what one trial costs on your machine, and your `minutes` are turned into trials at
that cost. The runs go to the Optuna studies `lesson3-study-<study>` (the search) and
`lesson3-study-<study>-runs` (the baseline and the winner); `make share LESSON=3` hands
them in. Every run carries `designs.py`, its whole confusion matrix (so the recall of
every class), and what one image costs it: `flops_per_image` and `latency_us`, beside
`n_params`.

The search maximises the `objective` of your questions: `accuracy`, or `macro_recall`
when every class should count as much, however rare. Every run logs both. The Pareto
front of your study is drawn from its runs afterwards, in a cell of the notebook:

```python
from exercises.notebook_helper import plot_front, rows_of

plot_front(rows_of("lesson3-study-<your study>", by="<your option>"), "my study")
```

Without make, from the lesson folder:

```bash
cd notebooks/3_scaling_and_search && uv run python -m exercises.designs
```

```bash
cd notebooks/3_scaling_and_search && uv run python -m exercises.study
```

## The data

The mix is `pttrn-io/mix7-dinov2-small` (or `-base`): every image of seven datasets
(DTD, EuroSAT, flowers, Food-101, GTSRB, galaxies, blood cells), 321 classes in all, each
as two DINOv2 vectors: the CLS token and the mean of the patch tokens. A batch is
`(batch, 2, dim)`, `dim` 384 for `dinov2-small` and 768 for `dinov2-base`.

A run is scored on a validation split cut from train: 10% of every class, the same rows
for every run. Test is left alone, for the end of the course. Every number is
standardised with the mean and the spread of the run's train rows.

## The axes of the trainer

`Axes` in `harness.py`. A search space sets them beside the choices of the design.

- `encoder`: `dinov2-small` (384 numbers per vector) or `dinov2-base` (768).
- `per_class`: a cap, the most train rows a run takes of every class, a whole number
  from 1 to 2,397 (`PER_CLASS_ALL`, every row of the largest class, so every train row).
  A class with fewer rows than the cap stays whole, so a smaller cap pulls the classes
  towards equal sizes: at 80 a class of Food-101 has 80 of its 675 rows and a class of
  DTD all of its 72. The rows under a smaller cap are a subset of those under a larger
  one. Every run logs its cap, and `n_train`, the train rows that cap left it.
- `drop_domain`: one domain left out of train and validation, or `"none"`. A run without
  a domain is scored on the other six, so its accuracy is read against another run's on
  those six domains, from the recall per class every run logs.
- `form`: the two vectors as `(batch, 2, dim)` (`"flat"`), or each folded row by row
  into a grid (`"grid"`), `(batch, 2, 16, 24)` for small and `(batch, 2, 24, 32)` for
  base. The design's `kernel` reads the grid; the plain head flattens either form.
- `lr`, `epochs`.

An epoch is a fixed number of optimizer steps, one pass over every train row of the
whole mix, whatever the cap: under a cap that leaves a tenth of the rows, an epoch passes
over them ten times. So the epochs of two runs are the same steps. A run stops once its
validation accuracy has not improved for `patience` epochs in a row (`earlystop` of the
harness), or after `epochs` epochs (the harness's `epochs` when a config names none),
and keeps the weights of its best epoch.

## The choices of the design

`Config` in `designs.py`, each a bet about the data.

- `input`: the CLS vector, the patch mean, or both side by side.
- `width`, `depth`: the hidden layers of the head. With `moe` on, `width` is each
  expert's width.
- `norm`, `dropout`: a norm and dropout in every hidden layer; dropout sets a share of
  the hidden numbers to zero at random while training.
- `kernel`: the grid of the chosen vectors read by a 2D kernel (`channels`,
  `kernel_size`) and a pool (`pool`). Folded 16 x 24, numbers 24 apart in the vector are
  neighbours, and the kernel bets that neighbours belong together, as lesson 2 bet on a
  folded beat. It needs `"form": "grid"` in `SPACE`; on the flat vectors it is refused by
  name.
- `skip`: a skip around the hidden layers, vectormesh's `Skip`: the features, projected
  to `width`, are added to what the hidden layers make of them (lesson 1's `"add"`).
  `Skip` puts a LayerNorm on the features first.
- `moe`: `n_experts` heads behind a router that runs one of them per image (3.2).

`depth` is at least 1: without a hidden layer the head is the linear baseline, which the
study measures by itself.

## A control of equal compute

A question that adds an option to the model needs, beside it, the plain head that does
as many FLOPs per image: without it, a gain of the option may be one of more FLOPs.
`control_width(flops, d_in, n_classes)` in `designs.py` gives that head's width. Search
the option as `Choice([False, True])` beside `width`, over a range that holds the
control's width, and fix `per_class` and every axis your question does not study: the
trials without the option are the control. Part 2 of `05_exercise.ipynb` works it out
for 3.2's mixture.

## A design of your own

A design is a function that takes a `Config` and the sizes of the data and returns a
model, written as a vectormesh expression: `Serial([...])` for blocks in a row.

**A block that is there or not.** Give `Config` a field (`norm_out: bool = False`), put
the block in the row where it belongs, with `nn.Identity()` when it is off, and add the
axis to `SPACE` in `study.py`: `"norm_out": Choice([False, True])`.

```python
nn.LayerNorm(config.width) if config.norm_out else nn.Identity(),
```

**A model with other wiring.** Write it as a function of its own beside `head` and
`experts`, reuse `hidden_layers` where it fits, and let `mix` pick it from a field of
`Config`. Two models side by side read more easily than one model full of `if`.

**A block vectormesh does not have.** Write an `nn.Module` with one `forward` and use it
in the row like any other block. `Choose` and `Grid` in `designs.py`
are such blocks.

The study refuses to start when `SPACE` and `Config` disagree: an axis `Config` does not
know, or an option `SPACE` leaves out.
