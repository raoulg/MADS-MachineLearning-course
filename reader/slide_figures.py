# /// script
# requires-python = ">=3.11"
# dependencies = ["playwright", "pillow"]
# ///
"""The figures of the reader, cut from the published lesson decks and the class page.

A deck slide is rendered in the system Chrome at 1920 x 1080 with every build step shown,
and the figure is the slide's body without its title, kicker and page number. A class page
figure is one plotly chart of `artefacts/class-analysis/lesson<N>/index.html`, with the
student names taken off its axes.

    uv run reader/slide_figures.py                    # every deck and class page
    uv run reader/slide_figures.py lesson3 class2     # only these
"""

import base64
import sys
from pathlib import Path

from PIL import Image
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


# Class page tabs per lesson: (tab label, theme label or None, file name, plotly relayout).
CLASS_FIGURES = {
    1: [
        ("What they investigated", "The encoder can move", "class_encoders", {}),
        ("What they investigated", "Capacity of the head", "class_capacity", {}),
        ("What they investigated", "Overfitting", "class_overfitting", {}),
        ("What they investigated", "A more complex head", "class_complexity", {}),
        ("Run again", None, "class_run_again", {"yaxis.showticklabels": False}),
        ("Search space", None, "class_search_space", {}),
        ("Two choices", None, "class_two_choices", {}),
        ("Cost", None, "class_cost", {}),
    ],
    2: [
        # The legend of the cost chart names the students, so it goes.
        ("Cost", None, "class_cost", {"showlegend": False}),
    ],
}

# Panels cut from one chart of subplots: lesson, tab, {file name: (x axis, y axis)}.
CLASS_PANELS = [
    (
        2,
        "Heatmaps",
        {
            "class_depth_width": ("xaxis", "yaxis"),
            "class_kernel_depth": ("xaxis2", "yaxis2"),
            "class_skip_depth": ("xaxis4", "yaxis4"),
        },
    ),
]


def class_panels(page: Page, lesson: int, tab: str, panels: dict) -> None:
    """Draw a chart of subplots whole and cut out the panels, each with its title and axes."""
    page.locator("button.tab", has_text=tab).first.click()
    page.wait_for_timeout(1500)
    plot = page.locator(".js-plotly-plot:visible").first
    scale = 2
    info = plot.evaluate(
        "async (el, s) => { const L = el._fullLayout;"
        " await Plotly.relayout(el, {paper_bgcolor: '#f4f2ee'});"
        " const img = await Plotly.toImage(el, {format: 'png', width: L.width, height: L.height, scale: s});"
        " const axes = {}; for (const k of Object.keys(L)) if (/^[xy]axis\\d*$/.test(k)) axes[k] = L[k].domain;"
        " return {img, w: L.width, h: L.height, m: L.margin, axes}; }",
        scale,
    )
    out = OUT / f"lesson{lesson}"
    sheet = out / f"_{tab.lower()}.png"
    sheet.write_bytes(base64.b64decode(info["img"].split(",", 1)[1]))
    whole = Image.open(sheet)
    m, axes = info["m"], info["axes"]
    pw, ph = info["w"] - m["l"] - m["r"], info["h"] - m["t"] - m["b"]
    for name, (xa, ya) in panels.items():
        (x0, x1), (y0, y1) = axes[xa], axes[ya]
        box = (
            max(0, m["l"] + x0 * pw - 70),
            max(0, m["t"] + (1 - y1) * ph - 30),
            min(info["w"], m["l"] + x1 * pw + 8),
            min(info["h"], m["t"] + (1 - y0) * ph + 62),
        )
        whole.crop(tuple(int(v * scale) for v in box)).save(out / f"{name}.png")
        print("class", name)
    sheet.unlink()


def class_figures(page: Page, lesson: int) -> None:
    page.set_viewport_size({"width": 1500, "height": 1300})
    page.goto(
        (
            ROOT / "artefacts" / "class-analysis" / f"lesson{lesson}" / "index.html"
        ).as_uri()
    )
    page.wait_for_timeout(2500)
    out = OUT / f"lesson{lesson}"
    out.mkdir(parents=True, exist_ok=True)
    for tab, theme, name, relayout in CLASS_FIGURES[lesson]:
        page.locator("button.tab", has_text=tab).first.click()
        page.wait_for_timeout(1200)
        if theme:
            page.locator("button.theme-tab:visible", has_text=theme).first.click()
            page.wait_for_timeout(1500)
        plots = page.locator(".js-plotly-plot:visible")
        if plots.count() > 1:
            # A grid of small charts: the panel that holds them, as shown.
            panel = plots.first.locator("xpath=..")
            panel.evaluate(
                "(el) => { for (let a = el; a; a = a.parentElement) {"
                " a.style.overflow = 'visible'; a.style.maxHeight = 'none'; a.style.height = 'auto'; } }"
            )
            panel.screenshot(path=str(out / f"{name}.png"))
        else:
            # One chart, drawn whole by plotly at print size.
            data_url = plots.first.evaluate(
                "async (el, r) => { await Plotly.relayout(el, Object.assign("
                "{paper_bgcolor: '#f4f2ee', plot_bgcolor: '#f4f2ee'}, r));"
                " return Plotly.toImage(el, {format: 'png', width: 1300, height: 760, scale: 2}); }",
                relayout,
            )
            (out / f"{name}.png").write_bytes(
                base64.b64decode(data_url.split(",", 1)[1])
            )
        print("class", name, plots.count())
    for panel_lesson, tab, panels in CLASS_PANELS:
        if panel_lesson == lesson:
            class_panels(page, lesson, tab, panels)
    if lesson == 1:
        # One grid of the two-choices chart on its own: dinov2-large, dropout against FLOPs,
        # the bottom-right panel of five by two.
        grid = Image.open(out / "class_two_choices.png")
        w, h = grid.size
        grid.crop((int(w * 0.795), int(h * 0.5), w, h)).save(
            out / "class_dropout_flops.png"
        )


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
