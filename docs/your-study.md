# Your study: instructions for a coding agent

A student pointed you here to walk the loop of a study with them: one idea, a design that
can test it, a search, and a result the class can build on. The loop has nine steps and
is the same in every lesson; it lives in the lesson's `exercises/` folder. The student
reads the same steps, with what each is for, on
[Your study, as a loop](https://raoulg.github.io/MADS-MachineLearning-course/huiswerk/your-study.html)
(`pages/huiswerk/your-study.html`); what a lesson brings to it (its data, its baseline, its
exercise notebook, its harness) stands there under "Per lesson", `#lesson-1`,
`#lesson-2`, `#lesson-3`, `#lesson-4`, `#lesson-5` and `#lesson-6`. Run every command from the root of the course repository (the directory with
`pyproject.toml` and `Makefile`).

## How you coach

The aim is that the student goes round this loop many times, because the feel for what a
choice does to a model comes from the rounds. How much you ask and how much you build
depends on the student. The section "For a student's assistant" of `CLAUDE.md` (or
`AGENTS.md`) at the root of the repository says how; outside the repository it is at
https://raw.githubusercontent.com/raoulg/MADS-MachineLearning-course/master/AGENTS.md.
In short:

- Read `ToM.md` at the root of the repository before you start, and keep it up to date:
  what this student grasps, what is still vague, what frustrated them, which help is on.
- For a student who finds the concepts hard, you propose a small experiment from the
  building blocks of the lesson, build it, help them run it, and read the result with
  them. A student who is finding their feet chooses and combines; a student who is ahead
  gets a challenge and less of your code.
- The **Ask** lines below are questions to choose from, not a list to get through. Pick
  the one or two this student can answer now. One they cannot answer before the run,
  you ask again in step 6, with the result in front of them.
- Step 6, reading the result together, is in every round. The other steps bend.
- When the student gets frustrated, find out what it is about, note it in `ToM.md`, and
  look for another way in.

## The commands

Each action has a `make` form and a plain form for a machine without make (`make --version`
tells you which you have). The plain form is what the `Makefile` recipe runs.

| Action | Lesson | With make | Without make |
| --- | --- | --- | --- |
| run the study | 1 | `make study` or `make study LESSON=1` | `uv run notebooks/1_representation_and_head/exercises/study.py` |
| run the study | 2 | `make study LESSON=2` | `uv run notebooks/2_kernels_state_and_gates/exercises/study.py` |
| run the study | 3 | `make study LESSON=3` | `uv run notebooks/3_scaling_and_search/exercises/study.py` |
| run the study | 4 | `make study LESSON=4` | `uv run notebooks/4_language/exercises/study.py` |
| run the study | 5 | `make study LESSON=5` | `uv run notebooks/5_unsupervised/exercises/study.py` |
| run the study | 6 | `make study LESSON=6` | `uv run notebooks/6_uncertainty/exercises/study.py` |
| read the student's own runs | any | `make optuna-dashboard` | `uv run optuna-dashboard sqlite:///artefacts/optuna/studies.db --artifact-dir artefacts/optuna/artifacts --port 8088` |
| build and open the student's page | any | `make page LESSON=<N>` | `uv run scripts/study_page.py --lesson <N> --open` |
| hand in | 1 | `make share LESSON=1` | `uv run scripts/submit_runs.py --lesson 1` |
| hand in | 2 | `make share LESSON=2` | `uv run scripts/submit_runs.py --lesson 2` |
| hand in | 3 | `make share LESSON=3` | `uv run scripts/submit_runs.py --lesson 3` |
| hand in | 4 | `make share LESSON=4` | `uv run scripts/submit_runs.py --lesson 4` |
| hand in | 5 | `make share LESSON=5` | `uv run scripts/submit_runs.py --lesson 5` |
| hand in | 6 | `make share LESSON=6` | `uv run scripts/submit_runs.py --lesson 6` |
| the class's ideas and runs | 1 | `make dashboard LESSON=1` | `uv run scripts/class_analysis.py --lesson 1 --open --no-pull`, then `uv run scripts/collect_runs.py --lesson 1 --no-pull --ui` |
| the class's ideas and runs | 2 | `make dashboard LESSON=2` | `uv run scripts/class_analysis.py --lesson 2 --open --no-pull`, then `uv run scripts/collect_runs.py --lesson 2 --no-pull --ui` |
| the class's ideas and runs | 3 | `make dashboard LESSON=3` | `uv run scripts/class_analysis.py --lesson 3 --open --no-pull`, then `uv run scripts/collect_runs.py --lesson 3 --no-pull --ui` |
| the class's ideas and runs | 4 | `make dashboard LESSON=4` | `uv run scripts/class_analysis.py --lesson 4 --open --no-pull`, then `uv run scripts/collect_runs.py --lesson 4 --no-pull --ui` |
| the class's ideas and runs | 5 | `make dashboard LESSON=5` | `uv run scripts/class_analysis.py --lesson 5 --open --no-pull`, then `uv run scripts/collect_runs.py --lesson 5 --no-pull --ui` |
| the class's ideas and runs | 6 | `make dashboard LESSON=6` | `uv run scripts/class_analysis.py --lesson 6 --open --no-pull`, then `uv run scripts/collect_runs.py --lesson 6 --no-pull --ui` |

`make optuna-dashboard` serves on `http://127.0.0.1:8088` (`OPTUNA_PORT=<port>` for
another port); its store exists once Part 1 of the lesson's exercise notebook has run.
`make share` takes `ARGS=--list` to show what would be handed in, and `make dashboard`
takes `METRIC=<name>` to read the class page on another logged metric (plain form:
`--metric <name>` on `class_analysis.py`). `make dashboard` reads the class's runs as
they were last fetched; `PULL=1` fetches the newest first (the first run fetches on its
own).

The lesson folders are `notebooks/1_representation_and_head/exercises/`,
`notebooks/2_kernels_state_and_gates/exercises/`,
`notebooks/3_scaling_and_search/exercises/`, `notebooks/4_language/exercises/`,
`notebooks/5_unsupervised/exercises/` and `notebooks/6_uncertainty/exercises/`. The
exercise notebook is `05_exercises.ipynb` in lesson 1, `04_exercise.ipynb` in lesson 2,
`05_exercise.ipynb` in lesson 3, `06_exercise.ipynb` in lesson 4 and `05_exercise.ipynb`
in lesson 5. Lesson 6 has no exercise notebook of its own: its study continues the
search of notebook 6.2 (`02_probabilistic.ipynb`), and the first `make study LESSON=6`
on a machine trains one handed-out design to measure what a trial costs there (the
study `lesson6-notebook`).

Lesson 3 adds two things to the loop. Every run logs what one image costs it,
`flops_per_image` and `latency_us`, beside `n_params`, so step 6 reads accuracy against
FLOPs as a Pareto front, not only the best trial (`rows_of` and `plot_front` in
`harness.py` draw it from the store). And a study of an architecture of the student's own
has a control of equal compute beside it: the plain head at the same FLOPs per image,
among the trials of the same space (`control_width` in `designs.py` gives its width from
the design's FLOPs; Part 2 of `05_exercise.ipynb` gives the recipe).

In lesson 4 a batch is an opinion's two streams as `Padded` batches, the chunk vectors and
the legal patterns, and the objective is `macro_f1`: 13 issue areas of very unequal size.
The harness's data knobs are `share` (the share of the training opinions) and
`max_chunks` (the most chunks a run reads of an opinion); every run logs `n_train` and
`chunks_read`, and its F1 per area (`f1_per_area` in `harness.py` sets runs side by side,
and `rows_of` gives the trials of a study as such runs).

In lesson 5 the task is counting the objects in a CLEVR image (8 classes, 3 to 10
objects), and a batch is an image's tokens from a cache, `(batch, 257, dim)`: the CLS token and
the 256 patch tokens after the first blocks of DINOv2. The design `Count` runs the last
blocks (`unfrozen` of them train, `start` is their weights), pools the tokens and puts a
head on them. The baseline is the linear probe on the frozen encoder. The harness's data
knob is `n_labels` (the train rows a run takes); every run logs it and `blocks_left`,
the blocks still to run after the cache it read (1 or 3).

Lesson 5 trains transformer blocks, so a GPU helps. A student whose laptop is slow may
run `05_exercise.ipynb` on Google Colab (its badge at the top opens it there); the laptop
stays the default. Its first code cell does nothing on a laptop. On Colab it clones the
course, installs it beside Colab's own torch, mounts Google Drive and sets
`MADS_OPTUNA_ROOT` to `MyDrive/MADS-ML/optuna`, so the Optuna store (`studies.db`, and
`artifacts/` beside it) lives on Drive and outlives the session. A study of their own runs
there in a cell, `!cd /content/MADS-MachineLearning-course && python
notebooks/5_unsupervised/exercises/study.py`, once `GITHUB_LOGIN` in that first cell holds
their GitHub login (no `gh` on Colab names the author of the idea); the clone starts fresh
every session, so their `study.py` and `designs.py` are uploaded into it or kept on Drive.
`make page` and `make share` run on the laptop. To bring the runs back:

1. In Google Drive, download the folder `MADS-ML/optuna` (Drive packs it as a zip) and
   unpack it, for instance to `~/Downloads/optuna`, so that
   `~/Downloads/optuna/studies.db` exists, with the folder `artifacts` beside it.
2. From the root of the course repository on the laptop:

   ```bash
   MADS_OPTUNA_ROOT=~/Downloads/optuna make page LESSON=5
   MADS_OPTUNA_ROOT=~/Downloads/optuna make share LESSON=5
   ```

In lesson 6 a run forecasts tomorrow's electricity demand as a distribution, as notebook
6.2 does: four days of half-hourly history in, a distribution over the next 48 half
hours out. The design `Forecast` starts from the seasonal naive forecast (tomorrow is
today) and learns a correction on it: an optional pair of kernels (`kernels`), a linear
trunk of `hidden` units, `depth` hidden layers, and a head, `head`: Gaussian (a mean and
a standard deviation per half hour) or quantile (ten quantiles, 0.05 to 0.95). The
harness trains a Gaussian head on the negative log-likelihood and a quantile head on the
pinball loss, with early stopping on the validation loss. The series is cut in calendar
time, and each part has one job:

- the train years give the weights;
- the validation year gives the number the search chooses on: the objective is `crps`,
  the CRPS of the forecast, and the search **minimises** it (the harness names the
  measures that are better lower, and the study carries those names). Every run logs
  on it `mae` (the error of the middle), `coverage_90` (the share of truths inside the
  90% interval) and `width_90_mw` (that interval's mean width in MW);
- the calibration year gives the correction of 6.2.8: a shift of the middle and a
  widening of every interval, fitted there without touching the weights (a Gaussian
  head is read as its ten quantiles first);
- the test year is only reported, for every run: the same measures with the prefix
  `test_`, and after the correction `test_crps_corrected`,
  `test_coverage_90_corrected` and `test_width_90_mw_corrected`. Nothing is chosen on it.

The baseline is the naive distribution of 6.2.5: a bell around the copied day, with the
spread of the naive errors on train per half hour ahead. `series` (the state, `T1` to
`T5`) and `epochs` (the most epochs a run trains) are settings of the study: fixed
values in the space, never drawn, which the baseline takes too. CRPS and MAE are in the
series' scaled units, so they read alike across series; a width in MW reads only against
runs on the same series. The class page of lesson 6 reads `crps` and never pools runs of
two series.

`MADS_OPTUNA_ROOT` names the folder of the store for every command that reads it
(`make study`, `make page`, `make share`, `make optuna-dashboard`, the notebooks); without
it they read
`artefacts/optuna`. `OPTUNA_STORE`, or `--store` on `submit_runs.py`, names the sqlite
file for `make share` alone, and wins over `MADS_OPTUNA_ROOT`.

## Before the loop: Part 1 of the exercise notebook

Part 1 of the lesson's exercise notebook walks steps 3 to 6 once, with a design and a
space that are given, and its runs are handed in with the study's in step 8. It measures
the baseline and what one trial costs on the student's machine, which steps 3 and 4 use.
Ask whether it has run on this machine; if not, the student runs it first.

## 1. Design

**Ask:** what is the model, as blocks in order? What shape does each block take and give?
Which block may the search leave out? Which idea does this first design build on (the
exercise as handed out, `Idea.handed_out(<N>).name`)?

The design is `designs.py`: a `Config` with the choices, one method per stage, and a
`forward` that calls them in order. The vectormesh coach knows which components each
lesson offers and holds questions for every stage of a design; take from it what this
student can use now. A student who cannot answer the questions above yet gets a first
design from you: the smallest model from the blocks of this lesson, with one stage the
search may leave out. The student reads the shapes in atlas before anything trains:

```bash
atlas-code-nightly view notebooks/1_representation_and_head/exercises   # lesson 1
atlas-code-nightly view notebooks/2_kernels_state_and_gates/exercises   # lesson 2
atlas-code-nightly view notebooks/3_scaling_and_search/exercises        # lesson 3
atlas-code-nightly view notebooks/4_language/exercises                  # lesson 4
atlas-code-nightly view notebooks/5_unsupervised/exercises              # lesson 5
atlas-code-nightly view notebooks/6_uncertainty/exercises               # lesson 6
```

## 2. Build

**Ask:** what is each optional stage's axis called? Are the shapes printed the ones the
sketch promised?

An optional stage carries `@option("<axis>")`, has a field in `Config`, and runs under
`if self.config.<axis>:` in `forward`. The file ends in `DESIGN = Design(...)` and
`DESIGN.show(example, ...)`, which builds every combination of the options and prints the
shape after every stage:

```bash
uv run notebooks/1_representation_and_head/exercises/designs.py   # lesson 1
uv run notebooks/2_kernels_state_and_gates/exercises/designs.py    # lesson 2
uv run notebooks/3_scaling_and_search/exercises/designs.py         # lesson 3
uv run notebooks/4_language/exercises/designs.py                   # lesson 4
uv run notebooks/5_unsupervised/exercises/designs.py               # lesson 5
uv run notebooks/6_uncertainty/exercises/designs.py                # lesson 6
```

## 3. Baseline

**Ask:** what does one trial cost here, and do they have an idea of how certain one result
is? The student reads the cost from Part 1 of the exercise notebook.

Training is partly stochastic: the same model from another seed lands a little elsewhere,
most of all after a short run on little data. When a run is cheap within their budget,
they can run it again and see how far apart the two land. A result also becomes more
certain with more epochs and with more data: both let a model converge to an accuracy
within a narrower band than a short run on little data. The point is that they know how
far to trust a number, not that they always run twice.

There is no command of its own: `study.py` measures the baseline before every search, in
step 5.

## 4. Budget and space

**Ask:** what is the study called? What does it investigate, in a few
words of their own, and which idea does it build on? What do they expect, and why? Which
metric does the search maximise? Which axes, over which ranges? How many minutes, and
what do those minutes buy on their machine?

A study fits its budget. One student has more hours, another a faster machine, and
together those set how many trials, how much data and how long a run they can afford:
`make study` turns `MINUTES` into trials at what a trial of Part 1 cost on their machine.
Ask what they trade to stay within it: fewer axes, a smaller share of the data, a narrower
range, fewer experiments. Which axes do the trials they can afford cover well enough to
read?

The answers become the six settings at the top of `study.py`: `STUDY`, `IDEA`
(`Idea.of(..., builds_on=...)`), `EXPECTS`, `OBJECTIVE`, `SPACE` and `MINUTES`. Every
option of the design needs an axis in `SPACE`, searched or fixed. The class reads `IDEA`
and `EXPECTS`, so they stay true to the student: a guess is enough for `EXPECTS`, and so
is "I do not know yet, I want to see what it does". When you proposed the experiment,
`IDEA` is what the two of you agreed on, in words the student recognises, and you may
suggest an idea of the class to build on and say why.

## 5. Search

**Ask:** is `study.py` set as they said? If the script refuses, what do they change: the
space, the design, or the name of the study?

```bash
make study LESSON=<N>
```

`make study` first asks at the terminal for whatever `STUDY`, `IDEA` or `EXPECTS` still
lacks, writes the answers into `study.py`, shows what will run and asks whether to start.
The search stops when `MINUTES` are up, even when trials run slower than Part 1
measured, and Ctrl-C stops it by hand; either way the winner is rerun from the trials so
far, and the next `make study` runs the trials still left. Raise `MINUTES` to give it
more.

The script runs an Optuna study over the space and the design, then reruns the winner,
the trial with the highest objective, as often as the baseline. It refuses a space that
leaves out an option or holds an axis that neither the design nor the trainer knows, and
a study that already holds trials of another space. Put a refusal to the student; do not quietly widen the space.

## 6. Read

This step is in every round, whoever built the design. Start from what the student sees:
open the dashboard and ask what they notice. A concept they found hard before the run is
explained here, from their own curves and trials.

**Ask:** what did each axis do to the objective and to `train_seconds`? How far is the
winner from the baseline, in points, and how far do they trust that difference, after
step 3? What does it cost against the runs below it? What does that say about what they
wrote in `EXPECTS`?

The highest score is interesting, but accuracy is not the only axis a model is judged on.
Set the runs against what they cost (`train_seconds`, the parameters, and in lesson 3 the
FLOPs per image): the runs that no other run beats on both lie on the Pareto front, and
along it the extra compute of the most accurate run is sometimes not worth what it adds.

Read the losers too: which trials scored low, and what do they share? A run that failed
where the student expected it to work is often the part of the study they learn most
from.

```bash
make optuna-dashboard
```

Every run logs more than the objective, for a question asked later.

## 7. Explain

The student builds their page and you talk it through with them, so that what stands on
the page is what they can say themselves. The page is what the teacher reads in class,
walking past, in three minutes.

```bash
make page LESSON=<N>
```

It writes `artefacts/study-page/lesson<N>/index.html` and serves it on the student's own
machine until Ctrl-C; the student reads it in the browser. Its tabs sit in a rail on
the left. Overview holds their ideas as a tree of titles, each idea under the one it
builds on, with what its winner moved from the idea it builds on (± its standard error)
and from its own baseline; opened, an idea shows what it expected. No idea is judged:
one that found nothing can teach as much as one that rose. Studies shows
one study at a time, picked by its title: the idea, the architecture, the search space,
the winner next to its baseline, the learning curves. Explore holds every finished trial
of all their studies: the student sets two fields against each other and a third in
colour, picks the studies, and filters (only the heads above 300k parameters, only the
trials above 0.82, only those that logged recall). Scaling sets the score of every trial
against the parameters of the head and against the FLOPs of training it, coloured by
encoder, and shows the training curves (train and test loss) per size of the head. A
view of Explore and every picture of Studies and Scaling can be starred; Starred gathers them all, and a switch on the
Overview shows them there too. Stars are saved in `exercises/stars.json`, with their
filters, so they are there again the next time the page opens; Design shows the design in Atlas. The pen beside the title of an opened idea edits that title
in `page.toml`. `make page LESSON=<N> ARGS=--no-serve` opens the written file instead,
and then a star or a title is not saved. What is the student's own stands in `exercises/page.toml` of the lesson
folder: `message`, `picture`, `surprised` and `next`, and under `[titles]` a title of
their own per study, by the study's name in study.py. The script creates that file with
empty keys once the lesson has runs, and never writes it afterwards; an empty key shows
as an open slot on the page. With no runs of the lesson in the store, `make page` stops
and says to run the study first: that is step 5.

The page is a starting point, not a form. A student who wants to see their runs another way
(another picture, another comparison, a layout that tells their story better) is
encouraged to build their own, better dashboard with Claude: from `scripts/study_page.py`
or from scratch, on the same store (`artefacts/optuna/studies.db`). What keeps it honest
stays: every score next to its baseline, and no axis that mixes two datasets. The student
decides what it shows; you build what they ask for.

This step is about a study of the student's own. When the page shows only the handed-out
study (one idea "handed out" in the tree, no expectation, no design script), the
student has no study of their own yet: say so, and go with them to step 1. Do not
interview them about the handed-out study.

**Ask, one question at a time, and wait for each answer before you ask the next:**

1. Do you understand everything on your own page?
2. Can you say in three sentences what you did, without looking?
3. What did you expect, and what surprised you?
4. What do you want to look into next, and which idea of the class does it build on?
5. Is there one picture that would carry your message, and what would be on it?

When the student cannot explain a part of the page, name that part and explain it from
their own runs, or go back with them to the step it belongs to: the blocks of the architecture and the Design tab to step 1, the
shapes to step 2, how far a number can be trusted to step 3, the budget, the axes and
ranges and a study's idea and expectation in the line of ideas to step 4, a refusal or a
missing trial to step 5, the winner against the baseline and against its cost to step 6,
and what a study builds on to step 9. Then ask them to say it themselves. A part that
stays unclear goes on the page as an open question, in `surprised` or `next`: the teacher
reads the page in class and can pick it up there. A starred view is the student's own question to
the trials: ask what they see in it, and do not star views for them.

Write `exercises/page.toml` once, after the last question, in the student's own words:

- `message`: what they did, the answer to question 2;
- `surprised`: what they expected against what happened, the answer to question 3;
- `next`: the next idea and the idea of the class it builds on, the answer to question 4;
- `picture`: the file of the picture, below.

Correct spelling and nothing else: do not write the message for them, do not improve or
shorten their sentences, and do not judge the page. A student who cannot find the words
is helped by a smaller question (what did you change, what happened to the score), and
what they answer is what you write down. Rebuild the page with the same
command and ask the student to read it back. A message of more than three sentences shows
on the page as "N sentences: say it in 3"; ask the student to say it shorter, and write
down what they say.

For the picture, the student says what it shows, and the picture is drawn as a file in
the lesson's `exercises/` folder, never as an answer in the chat. The beelddenker skill
draws it when you have it: it is in your list of skills or it is not. When it is not, say
that the student can install it from https://github.com/raoulg/beelddenker, and meanwhile
draw an `.svg` yourself from what the student said the picture shows. Name the file under
`picture` in `page.toml`, as a path relative to `exercises/`: an `.svg`, a `.png` or an
`.html` fragment. A file outside that folder, or one that does not exist, shows on the
page as a line saying so in the picture's slot. The student decides whether the picture
stays; one they do not want is taken out of `page.toml`.

## 8. Share

**Ask:** is the list of runs that will be handed in the one they mean to hand in?

Handing in follows [`docs/submit-runs.md`](submit-runs.md); go there and follow it. Every
run of the study carries `designs.py` as its design script.

## 9. Build on

**Ask:** which idea of the class does the next one build on, and what do they expect it to
add?

```bash
make dashboard LESSON=<N>
```

The class page has five views, in the same order every lesson: **Pareto curve**
(every finished trial, its score against its cost, the cheapest way to each
score as a black line; click a student to light their runs), **Learning curves**
(the train and test loss of every trial per epoch, per model size), **Heatmaps**
(grids of two axes over every search that tried both), **What a choice moved** (a dot per
search that tried a choice both ways) and **Ideas to build on** (a row per idea, the
best score first: its tags and student, what its final changed, its score and cost, and
how many ideas it builds on and how many build on it; click a column to sort, a change to
see every idea that made it, a row to open it with its question and the line to copy,
`builds_on = "blissful-bee-18"`). Beside the lessons, the chip
**over the lessons** opens a page of its own: per student the ideas, trials and minutes of
training of their own studies, a bar per lesson, the most at the top, with the handed-out search left out. The line the student copies
goes in `study.py`, and a new idea is a new `STUDY`: back to step 1. Look
in `ToM.md` at what the student now does without help, and leave that to them in the
next round.
