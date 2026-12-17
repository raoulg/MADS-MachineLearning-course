# Lesson 5 on Google Colab

The exercise of lesson 5 trains transformer blocks, so a GPU helps. Your laptop is the
default. When it is slow, Colab gives a GPU for free, and the Colab extension of VS Code
makes a Colab server the kernel of the notebook: you stay in VS Code, in your clone of the
course, and the code runs on Colab's GPU. This page is for the students who take that
route.

Three places are involved:

| place | what lives there |
|---|---|
| your laptop | your clone of the course in VS Code, where you write `study.py` and `designs.py`, and where `make page` and `make share` run |
| the Colab server | a machine with a GPU that runs the cells of the notebook and your study; it sees its own disk (`/content`), not your laptop, and it is gone when you remove it or leave it idle |
| Google Drive | the folder `MADS-ML/optuna`: the runs, which stay |

## Once: the extension

Install the extension **Colab** of Google (`google.colab`) in VS Code. It asks you to
sign in with a Google account the first time you pick a Colab kernel.

## Part 1: the notebook as handed out

1. Open [`05_exercise.ipynb`](05_exercise.ipynb) in VS Code, from your clone.
2. Pick the kernel: Select Kernel > Colab > New Colab Server > GPU > T4. Sign in when
   asked.
3. Run the notebook. Leave `GITHUB_LOGIN` in the first code cell empty. Colab asks once
   to allow access to your Drive; the last line of that cell says where the runs go, and
   the setup cell prints `cuda`. On a server without a GPU (a CPU server, or a TPU) the
   first code cell stops with an error: remove that server and pick one with a GPU.

When a server is removed (by you, or by Colab after it stood idle), VS Code shows a
popup that asks you to re-open the notebooks that were connected to it. Do that before
you pick a new server: close the tab of the notebook and open the file again. A notebook
left open keeps its link to the removed server, and its cells do not run on a new one.

## Part 2: a study of your own

The server does not see your laptop, so your code goes to it by upload.

1. Write `exercises/study.py` and `exercises/designs.py` on your laptop. Pull the course
   first (`git pull`), so your `exercises` folder fits the course the first cell fetches.
2. In the Explorer of VS Code, right-click the folder `notebooks/5_unsupervised/exercises`
   and choose **Upload to Colab**. It lands on the server as `/content/exercises`.
3. In the first code cell, fill in `GITHUB_LOGIN` (your GitHub login, no token or
   password) and run the cell: it puts your folder in place of the fetched one, and its
   last line says "your uploaded exercises". Then run Part 1, because its search measures
   what a trial costs on this machine.
4. Run the study in a cell:

   ```python
   !cd /content/MADS-MachineLearning-course && python notebooks/5_unsupervised/exercises/study.py
   ```

After a change on your laptop: upload the folder again and run the first code cell again.
Edit the code on your laptop, not on the server: what is on the server is gone with it.

## How long the free GPU lasts

A free account gets an amount of compute that Google does not publish and does not
guarantee: it differs per account and per day. VS Code shows what you have left:

- In the status bar, bottom right, the Colab logo stands beside your usage per hour
  (as `1.20/hr`). Hover over it: the tooltip says how long your server may still last at
  that usage.
- When less than half an hour is left, the extension warns you with a popup.

Compare what the tooltip says with the `MINUTES` of your study before you start it. A
server with a GPU uses compute for as long as it exists, also when no cell runs. So keep
one server, and remove it when your study is done: `Colab: Remove Server` in the command
palette.

When the compute runs out in the middle of a study, little is lost. The runs are on your
Drive, the trials that finished are kept, and the next run of `study.py`, on a new server
another day, runs the ones left.

## From Colab back to your laptop

`make page` and `make share` run on your laptop: the page is served there, and handing in
uses your clone of the class runs repository and `gh`. The runs made on Colab are in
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
`artefacts/optuna`. Runs of a later Colab server go to the same folder on Drive: download
it again, and `make share` adds only the runs that are not handed in yet.
