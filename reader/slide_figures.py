# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright"]
# ///
"""The figures of the reader, cut from the published lesson decks and the class page.

A deck slide is rendered in the system Chrome at 1920 x 1080 with every build step shown,
and the figure is the slide's body without its title, kicker and page number. A class page
figure is one plotly chart of `artefacts/class-analysis/lesson<N>/index.html` (written by
`make dashboard LESSON=<N>`), drawn at print size without the annotations that label a
point. The script reads the logins of the class from the runs repository
(`$MADS_RUNS_REPO`, default `../mads-runs`) and the display names of the teacher's roster
(`$MADS_ROSTER`, a TOML file of `login = "Name"` lines, under a `[names]` table or at the
top), and stops, naming the login or name, when one is readable in a figure.

The class figures exist for lesson 3. The figures of lessons 1 and 2 in `reader/img/lesson1`
and `reader/img/lesson2` are kept as files.

    uv run reader/slide_figures.py                    # every deck and class page
    uv run reader/slide_figures.py lesson3 class3     # only these
"""

import base64
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
DECKS = ROOT / "pages" / "presentaties"
OUT = Path(__file__).resolve().parent / "img"

# Slide ids per deck; the figure is saved as img/<lesson>/<id>.png.
SLIDES = {
    "lesson1": ("les1.html", ["supervised", "choices"]),
    "lesson2": (
        "les2.html",
        [
            "map",
            "beatfold",
            "axes",
            "kernel1d",
            "kernel2d",
            "down",
            "field",
            "fieldpool",
            "seqs",
            "diver",
            "walk",
            "depth-spread",
            "depth-gradient",
            "skiproute",
            "skip",
            "gate",
            "statescan",
            "scangate",
            "stategate",
            "catproblem",
            "squeeze",
            "family",
            "classes",
            "s-rhythm",
            "s-zoom",
            "s-crop",
            "s-question",
            "decomp",
            "bets",
            "design",
            "metric",
            "spine",
            "spine2",
        ],
    ),
    "lesson3": (
        "les3.html",
        [
            "map",
            "law-curves",
            "law-price",
            "grow-together",
            "scaling-laws",
            "data-for-parameters",
            "gopher",
            "compute-area",
            "chinchilla",
            "claim-or-size",
            "bet-or-scale",
            "routes-family",
            "highway-g",
            "highway-to-moe",
            "moe-parameters",
            "moe-at-scale",
            "moe-split",
            "moe-collapse",
            "grid-random",
            "tpe",
            "population",
            "space-grows",
            "halving",
            "slow-starter",
            "lr-valley",
            "schedule-or-race",
            "pareto-beaten",
            "pareto-front",
            "mix7",
            "your-budget",
            "your-front",
        ],
    ),
}

# Interactive slides get a few presses of their forward or play button first, so the
# figure shows the instrument at work instead of its empty start.
PRESSES = {
    "kernel1d": [("#k1fwd", 9)],
    "kernel2d": [("#kfwd", 48)],
    "field": [("button:has-text('output → input')", 1), ("#rfaend", 1)],
    "fieldpool": [("button:has-text('output → input')", 1), ("#rfbend", 1)],
    "gate": [("#gtoggle", 1)],
    "lr-valley": [
        ("[data-side='a'] button[data-act='ff']", 1),
        ("[data-side='b'] button[data-act='ff']", 1),
    ],
}

HIDE = ".strip, .kick, .pn, .mk, h2.t, .ctl, .tp, button, .seg"


def deck_figures(page: Page, lesson: str, deck: str, ids: list[str]) -> None:
    url = (DECKS / deck).as_uri()
    page.goto(url)
    page.wait_for_timeout(800)
    numbers = page.evaluate(
        "() => Object.fromEntries([...document.querySelectorAll('.deck > section')]"
        ".map((s, i) => [s.id, i + 1]))"
    )
    (OUT / lesson).mkdir(parents=True, exist_ok=True)
    for sid in ids:
        page.goto(f"{url}#{numbers[sid]}")
        page.reload()
        page.wait_for_timeout(900)
        for button, n in PRESSES.get(sid, []):
            target = page.locator(f"section#{sid} {button}").first
            for _ in range(n):
                target.click()
                page.wait_for_timeout(150)
        page.evaluate(
            "() => ['crumbs', 'hint', 'notes'].forEach(i => document.getElementById(i)?.remove())"
        )
        # Every build step shown, as on the last press of the slide.
        page.evaluate(
            "() => document.querySelectorAll('[data-build-in]')"
            ".forEach(e => e.classList.add('built'))"
        )
        page.wait_for_timeout(700)
        section = page.locator(f"section#{sid}")
        section.evaluate(
            f"(s) => s.querySelectorAll('{HIDE}').forEach(e => e.style.visibility = 'hidden')"
        )
        body = section.locator(".body").first
        body.screenshot(path=str(OUT / lesson / f"{sid}.png"))
        print(lesson, sid)


# The views of the class page that are cut, per lesson: (view, chart, file name, plotly
# relayout). A view is the id of its section (`view-<view>`), opened by its button in `nav.views`; the chart is its element. The
# chart of view 1 is coloured by the first design axis of the lesson's card that the page
# offers, on every trial, at the data share with the most points.
CLASS_FIGURES = {
    3: [
        ("front", "#front-fig", "class_front", {}),
        ("curves", "#curves", "class_curves", {}),
        # The dots of a search are coloured by student; without the legend no name is left.
        ("effects", "#effects", "class_effects", {"showlegend": False}),
        ("grids", "#own", "class_own", {}),
    ],
}

# Views whose every chart is cut as a file of its own: lesson, view, file name with the
# `data-name` of the chart (`depth_width_256`).
CLASS_PANELS = {
    3: [("grids", "class_grid_{name}")],
}

BACKGROUND = {"paper_bgcolor": "#f4f2ee", "plot_bgcolor": "#f4f2ee"}

# Runs in the page: drops the annotations that point at a point (the labels of points),
# draws the chart at print size and returns its image with the visible text it holds.
CUT_JS = """
async (el, a) => {
  const notes = (el.layout.annotations || []).filter(n => n.showarrow === false);
  await Plotly.relayout(el, Object.assign({annotations: notes}, a.look, a.relayout));
  const w = el.layout.width || 1300, h = el.layout.height || 760;
  await Plotly.relayout(el, {width: w, height: h});
  const texts = [...el.querySelectorAll('text')].map(t => t.textContent);
  const img = await Plotly.toImage(el, {format: 'png', width: w, height: h, scale: 2});
  return {img, texts, points: el.querySelectorAll('.scatterlayer .points path').length};
}
"""


def roster_names() -> list[str]:
    """The logins and display names of the roster `$MADS_ROSTER` names; empty without one."""
    path = os.environ.get("MADS_ROSTER")
    if not path or not Path(path).is_file():
        return []
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    table = data.get("names", data)
    return [x for k, v in table.items() if isinstance(v, str) for x in (str(k), v)]


def class_logins(lesson: int) -> list[str]:
    """The names to keep out of a figure: the directories of `lesson<N>/` on the main of
    the runs repository, the logins and the display names of the roster."""
    repo = Path(os.environ.get("MADS_RUNS_REPO", ROOT.parent / "mads-runs"))
    for remote in ("upstream", "origin"):
        listed = subprocess.run(
            ["git", "-C", str(repo), "ls-tree", "-d", "--name-only", f"{remote}/main:lesson{lesson}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if listed.returncode == 0:
            return [*listed.stdout.split(), *roster_names()]
    sys.exit(f"cannot read the logins of lesson {lesson} from the runs repository {repo}")


def cut_chart(page: Page, selector: str, path: Path, logins: list[str], relayout: dict) -> int:
    """Draw one plotly chart whole at print size and write it to `path`; returns its number of points.

    Annotations that label a point are left off. The visible text of the chart (title,
    annotations, legend, ticks, axis titles) is read before the image is written, and the
    script stops when a name in `logins` (a login or a roster name) is in it."""
    drawn = page.locator(selector).first.evaluate(
        CUT_JS, {"look": BACKGROUND, "relayout": relayout}
    )
    visible = " ".join(drawn["texts"]).lower()
    for login in logins:
        if login.lower() in visible:
            sys.exit(f"{path.name}: the name {login} is readable in the figure; nothing written")
    path.write_bytes(base64.b64decode(drawn["img"].split(",", 1)[1]))
    return drawn["points"]


def open_view(page: Page, view: str) -> None:
    page.locator(f"nav.views button[aria-controls=view-{view}]").click()
    page.wait_for_timeout(1500)


def front_chips(page: Page) -> None:
    """Colour view 1 by the first design axis the page offers, at the data share with most trials (the page's `data-busy`)."""
    page.locator("#view-front .chips[data-dim=colour] button:not([data-value=student])").first.click()
    page.wait_for_timeout(800)
    busy = page.locator("#view-front .chips[data-dim=split]").get_attribute("data-busy")
    page.locator(f"#view-front .chips[data-dim=split] button[data-value='{busy}']").click()
    page.wait_for_timeout(800)


def class_figures(page: Page, lesson: int) -> None:
    page.set_viewport_size({"width": 1500, "height": 1300})
    page.goto((ROOT / "artefacts" / "class-analysis" / f"lesson{lesson}" / "index.html").as_uri())
    page.wait_for_timeout(2500)
    logins = class_logins(lesson)
    out = OUT / f"lesson{lesson}"
    out.mkdir(parents=True, exist_ok=True)
    for view, selector, name, relayout in CLASS_FIGURES[lesson]:
        open_view(page, view)
        if selector == "#front-fig":
            front_chips(page)
        if page.locator(selector).count() == 0:
            print("class", name, "is not drawn by the page")
            continue
        print("class", name, cut_chart(page, selector, out / f"{name}.png", logins, relayout))
    for view, template in CLASS_PANELS[lesson]:
        open_view(page, view)
        grids = page.locator(f"#view-{view} .fig[data-name]").evaluate_all(
            "(g) => g.map(e => [e.id, e.dataset.name])"
        )
        for grid, label in grids:
            name = template.format(name=label)
            print("class", name, cut_chart(page, f"#{grid}", out / f"{name}.png", logins, {}))


def main() -> None:
    lessons = sys.argv[1:] or [*SLIDES, *(f"class{n}" for n in CLASS_FIGURES)]
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        for lesson, (deck, ids) in SLIDES.items():
            if lesson in lessons:
                deck_figures(page, lesson, deck, ids)
        for n in CLASS_FIGURES:
            if f"class{n}" in lessons:
                class_figures(page, n)
        browser.close()


if __name__ == "__main__":
    main()
