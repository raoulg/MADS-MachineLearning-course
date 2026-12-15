# Lesson 5 on Google Colab

The exercise of lesson 5 trains transformer blocks, so a GPU helps. Your laptop is the
default. When it is slow, Colab gives a GPU for free. This page is for the students who
take that route.

Four places are involved:

| place | what lives there |
|---|---|
| your laptop | your clone of the course, where you write `study.py` and `designs.py`, and where `make page` and `make share` run |
| GitHub | your fork of the course, which carries your code to Colab |
| the Colab runtime | a session with a GPU that runs the notebook and your study; it is gone when the session ends |
| Google Drive | the folder `MADS-ML/optuna`: the runs, which stay |

## Part 1: the notebook as handed out

1. Open [`05_exercise.ipynb`](05_exercise.ipynb) with the Colab badge at its top.
2. Ask for a GPU: Runtime > Change runtime type > T4 GPU.
3. Run the notebook. Leave `GITHUB_LOGIN` in the first code cell empty. Colab asks once
   to allow access to your Drive; the last line of that cell says where the runs go.

## Part 2: a study of your own

Your code reaches Colab through GitHub: your laptop pushes it to your fork of the
course, and the first code cell of the notebook fetches it from there.

1. Once, on your laptop, from the root of the course repository, make the fork and name
   it `fork`. Your clone keeps `origin`, the course as the teacher hands it out.

   ```bash
   gh repo fork --remote --remote-name fork
   ```

2. Write `exercises/study.py` and `exercises/designs.py` on your laptop, on your own
   branch. Commit, and push that branch to the fork:

   ```bash
   git push fork HEAD
   ```

3. On Colab, in the first code cell, fill in `GITHUB_LOGIN` (your GitHub login, no token
   or password) and `BRANCH` (the name of that branch). Run the cell: its last line names
   the code it fetched. Then run Part 1, because its search measures what a trial costs
   on this machine.
4. Run the study in a cell:

   ```python
   !cd /content/MADS-MachineLearning-course && python notebooks/5_unsupervised/exercises/study.py
   ```

After a change on your laptop: commit, `git push fork HEAD`, and run the first code cell
again; it fetches the newest commit. Edit the code on your laptop, not in the clone on
Colab: that clone is gone when the session ends.

## The same notebook from VS Code

The [Colab extension for VS Code](https://marketplace.visualstudio.com/items?itemName=Google.colab)
runs a notebook you open in VS Code on a Colab runtime. You keep your editor, and the
outputs land in the notebook file on your laptop, beside the rest of your work.

1. In VS Code, install the extension **Colab** (publisher Google). It asks for the
   Jupyter extension, which you already have.
2. Open `05_exercise.ipynb`, or your own copy of it.
3. Select Kernel > Colab > New Colab Server, sign in with your Google account and choose
   a GPU (T4).
4. Run the notebook as in Part 1 or Part 2. The first code cell sees that it runs on
   Colab: it fetches the course or your fork, mounts your Drive and points the store at
   `MyDrive/MADS-ML/optuna`. The Setup cell prints `the runs train on cuda`.
5. When you are done, stop the Colab server, so your GPU time is not spent idle.

The notebook file lives on your laptop, but the code runs on Colab, and the runtime does
not see your laptop's files. Your `study.py` and `designs.py` still reach Colab through
your fork, and the runs still come back through Drive, as below.

## From Colab back to your laptop

`make page` and `make share` run on your laptop: the page is served there, and handing in
uses your clone of the class runs repository and `gh`. The runs of a Colab session are in
the folder `MADS-ML/optuna` on your Google Drive: `studies.db` and, beside it, the folder
`artifacts` (the design script and the layer table of every run), which `make share`
hands in along with the runs. Bring both, as they are:

1. In Google Drive, right-click the folder `MADS-ML/optuna` and download it. Drive packs
   it as a zip; unpack it on your laptop, for instance to `~/Downloads/optuna`, so that
   `~/Downloads/optuna/studies.db` exists.
2. From the root of the course repository on your laptop, name that folder for both
   commands:

   ```bash
   MADS_OPTUNA_ROOT=~/Downloads/optuna make page LESSON=5
   ```

   ```bash
   MADS_OPTUNA_ROOT=~/Downloads/optuna make share LESSON=5
   ```

Without `MADS_OPTUNA_ROOT` both commands read the laptop's own store,
`artefacts/optuna`. Runs of a later Colab session go to the same folder on Drive: download
it again, and `make share` adds only the runs that are not handed in yet.
