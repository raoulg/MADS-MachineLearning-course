# The exercise of lesson 6

A study of your own over a forecast of tomorrow's electricity demand as a distribution:
a design, a search over it, and your reading of the result. The nine steps of a study,
with their commands, are in [`docs/your-study.md`](../../../docs/your-study.md); this page
says what is in this folder.

| file | what it is | you change it when |
|---|---|---|
| [`designs.py`](designs.py) | the model: a trunk (`linear_trunk` or `kernel_trunk`) and a head (`GaussianHead` or `QuantileHead`) in a `Forecast` | your idea needs another block or another model |
| [`study.toml`](study.toml) | your answers: the name of the study, your idea, what you expect, your minutes | every study |
| [`study.py`](study.py) | the search space `SPACE`, and one call that runs the study | every study |
| [`harness.py`](harness.py) | how a run trains: the loss of its head, the learning rate, early stopping, the baseline | your study asks for another training |
| [`measures.py`](measures.py) | what a run logs: CRPS, MAE, coverage and width, and the correction on the calibration year | your study asks for another measure |
| [`data.py`](data.py) | the demand of one state in four parts | rarely |
| `page.toml` | your own words on your page (`make page LESSON=6`) | after every study |

## Run it

```bash
make design LESSON=6
```

builds both trunks under both heads and prints the shape after every block, before
anything is trained.

```bash
make study LESSON=6
```

reads your answers from `study.toml`, then runs the study: a baseline, the search, the winner once more,
and its difference with the baseline. The first study on a machine starts with one trial
of the handed-out design (`timed` in `harness.py`), which measures what a trial costs
there; your `minutes` are turned into trials at that cost. The runs go to the Optuna studies
`lesson6-study-<study>` (the search) and `lesson6-study-<study>-runs` (the baseline and
the winner); `make share LESSON=6` hands them in.

Without make, from the lesson folder:

```bash
cd notebooks/6_uncertainty && uv run python -m exercises.designs
```

```bash
cd notebooks/6_uncertainty && uv run python -m exercises.study
```

## The data

The half-hourly demand of one Australian state (`australian_electricity.py` in the
lesson folder), cut in calendar time into four parts: train (every year before the last
three), then a validation year, a calibration year and a test year. A window is four
days of history, 192 half hours, and the next day, 48 half hours, scaled with the mean
and the standard deviation of the train part (`forecasting.windows`).

Each part has one job:

- **train**: the weights, with the loss of the head (the negative log-likelihood for a
  Gaussian head, the pinball loss for a quantile head, 6.2.2 and 6.2.4), with Adam at
  `lr`, until the validation loss has not fallen for 5 epochs (`patience` in `harness.py`) or for at most
  `epochs`; the model keeps its best epoch (`forecasting.fit`, as in 6.1 and 6.2).
- **validation**: the CRPS the search chooses on, and the other measures without prefix.
- **calibration**: the correction of 6.2.8, fitted without touching the weights: a shift
  that moves the middle onto the truth on average, and per interval (10%, 30%, 50%, 70%,
  90%) a widening of both ends so that it holds its share of the truths. A Gaussian head
  is read as its ten quantiles first.
- **test**: every measure once more under the prefix `test_`, before and after the
  correction; read once for the winner and never chosen on.

## The measures of a run

On validation, and with the prefix `test_` on test:

| measure | what it is |
|---|---|
| `crps` | the CRPS of the forecast, averaged over every half hour (scaled units) |
| `mae` | the absolute error of its middle (mu, or the mean of q45 and q55) |
| `coverage_90` | the share of truths inside the 90% interval; 0.9 when it keeps its word |
| `width_90_mw` | the mean width of the 90% interval, in MW of this series |

and on test after the correction `test_crps_corrected`, `test_coverage_90_corrected`
and `test_width_90_mw_corrected`. CRPS and MAE are in scaled units, so they read the
same across series; a width in MW reads only against runs on the same series.

The baseline is the naive distribution of 6.2.5: a bell around the copied day, with per
half hour ahead the standard deviation of the naive forecast's errors on train.

## The axes of the trainer

`Axes` in `harness.py`. A search space sets them beside the choices of the design.

- `series`: the state whose demand is forecast, `"T1"` to `"T5"`. Each has its own
  scale. A setting of the study: one value, never drawn.
- `epochs`: the most epochs a run trains; early stopping on the validation loss picks
  the epoch it keeps. A setting of the study too.
- `lr`.

## The choices of the design

`Config` in `designs.py`. Like every model of 6.1 and 6.2, the forecast starts from the
seasonal naive forecast (tomorrow is today) and learns a correction on it.

- `kernels`: picks the trunk. Off is `linear_trunk`, which reads the 192 steps directly
  (the linear trunk of 6.2.6); on is `kernel_trunk`, two kernels of `kernel_size` steps
  over the history, each with a GELU and a max pool of `pool` steps, as lesson 2's
  kernels: with a pool of 4, 192 → 48 → 12 steps of `hidden` channels, flattened.
- `hidden`: the units of the trunk, and the channels of the kernels.
- `depth`: hidden layers of `hidden` units with a GELU and `dropout` after the trunk;
  with `depth=0` the trunk goes straight to the head.
- `head`: `"gaussian"` gives a mean and a standard deviation per half hour,
  (batch, 48, 2); `"quantile"` gives ten quantiles per half hour, at the levels 0.05,
  0.15, ..., 0.95, (batch, 48, 10). Both add the naive day to what they learn.

## Things to investigate

- Which head gives the lower CRPS, and is the winner on CRPS the winner on MAE too?
  Every run logs both.
- How far from 0.9 is `coverage_90` before the correction, and
  `test_coverage_90_corrected` after it? What did the correction cost in width
  (`test_width_90_mw` against `test_width_90_mw_corrected`)?
- Does a design found on T1 do as well on another state? Fix `series` to `"T3"`.

## A design of your own

A design is a function that takes a `Config` and returns a model. Blocks in a row are a
vectormesh `Serial([...])`; here the row is the trunk, and `Forecast` hands its output
and the naive day to the head.

**A block that is there or not.** Give `Config` a field (`residual: bool = False`), put
the block in the row where it belongs, with `nn.Identity()` when it is off, and add the
axis to `SPACE` in `study.py`: `"residual": Choice([False, True])`.

**A trunk with other wiring.** Write it as a function of its own beside `linear_trunk`
and `kernel_trunk`, give it the same shapes, (batch, 192) in and (batch, hidden) out,
and let `forecast` pick it from a field of `Config`.

**Another distribution.** Write a head as an `nn.Module` whose `forward` takes the
features and the naive day, as `GaussianHead` and `QuantileHead` do. The harness then
needs its loss (`probabilistic.LOSSES`) and `measures.py` a way to read it as quantiles.

The study refuses to start when `SPACE` and `Config` disagree: an axis `Config` does not
know, or an option `SPACE` leaves out.
