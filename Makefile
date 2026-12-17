LESSON      ?=
ARGS        ?=
METRIC      ?=
ROSTER      ?=
PULL        ?=
OPTUNA_DIR  ?= $(or $(MADS_OPTUNA_ROOT),artefacts/optuna)
OPTUNA_PORT ?= 8088

LESSON_DIR = $(patsubst %exercises/study.py,%,$(wildcard notebooks/$(or $(LESSON),1)_*/exercises/study.py))
EXERCISES  = $(LESSON_DIR)exercises/
AS_PACKAGE = $(if $(LESSON_DIR),$(shell grep -ls '^from \.designs import' $(EXERCISES)study.py))
run = $(if $(AS_PACKAGE),cd $(LESSON_DIR) && uv run python -m exercises.$(1),uv run $(EXERCISES)$(1).py)

.DEFAULT_GOAL := help
.PHONY: help design study page share optuna-dashboard dashboard rehearsal has-exercises has-lesson

help:
	@echo "Your study                     (design and study default to LESSON=1)"
	@echo "  make design LESSON=<N>       the shape after every block of your design, before training"
	@echo "  make study LESSON=<N>        run your study over your design"
	@echo "  make page LESSON=<N>         your page of the lesson: ideas, design, search, results"
	@echo "  make share LESSON=<N>        hand in your runs as a pull request (ARGS=--list to preview)"
	@echo "  make optuna-dashboard        optuna-dashboard on your own runs (OPTUNA_PORT=$(OPTUNA_PORT))"
	@echo ""
	@echo "The class"
	@echo "  make dashboard LESSON=<N>    the class page and optuna-dashboard on the class's runs"
	@echo "                               PULL=1 fetch first, METRIC=<name>, ROSTER=<file>"
	@echo "  make rehearsal               rehearse a class on this machine (ARGS=\"--minutes <N>\")"

design: has-exercises
	$(call run,designs)

study: has-exercises
	$(if $(AS_PACKAGE),,uv run python -m hpo.exercise.ask $(EXERCISES)study.py)
	$(call run,study)

page: has-lesson
	uv run scripts/study_page.py --lesson $(LESSON) --open $(ARGS)

share: has-lesson
	uv run scripts/submit_runs.py --lesson $(LESSON) $(ARGS)

optuna-dashboard:
	@test -f $(OPTUNA_DIR)/studies.db || { echo "no runs yet in $(OPTUNA_DIR): run a study first"; exit 2; }
	uv run optuna-dashboard sqlite:///$(OPTUNA_DIR)/studies.db \
		--artifact-dir $(OPTUNA_DIR)/artifacts --port $(OPTUNA_PORT) $(ARGS)

dashboard: has-lesson
	uv run scripts/class_analysis.py --lesson $(LESSON) --open \
		$(if $(PULL),,--no-pull) $(if $(METRIC),--metric $(METRIC)) $(if $(ROSTER),--roster $(ROSTER))
	uv run scripts/collect_runs.py --lesson $(LESSON) --no-pull --ui $(ARGS)

rehearsal:
	uv run scripts/class_rehearsal.py $(ARGS)

has-exercises:
	@test -n "$(LESSON_DIR)" || { echo "lesson $(or $(LESSON),1) has no exercises/study.py"; exit 2; }

has-lesson:
	@test -n "$(LESSON)" || { echo "name the lesson: make $(MAKECMDGOALS) LESSON=<N>"; exit 2; }
