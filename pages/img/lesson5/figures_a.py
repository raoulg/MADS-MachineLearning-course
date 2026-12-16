# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets",
#     "numpy",
#     "pillow",
#     "torch",
#     "torchvision",
# ]
# ///
"""Pictures for slides cover to phi-removes of the lesson 5 deck (pages/presentaties/les5.html).

Run from the repository root:

    uv run pages/img/lesson5/figures_a.py               # every picture
    uv run pages/img/lesson5/figures_a.py views phi     # only these

Writes the a_*.png files next to this file. The diagrams of these slides are inline SVG in
the deck; this script makes only the photos and the reconstructions.

Data:
- EuroSAT tiles from blanchon/EuroSAT_RGB on the Hugging Face hub (read from the local cache
  when it is there), shuffled with seed 0 as notebooks 5.1 and 5.2 do;
- a_reconstructions.png: the autoencoder of notebook 5.1 (01_why_pretext_tasks_work.ipynb),
  its Encoder, Decoder and train loop with the notebook's settings (32 px, a latent of 128
  numbers, 6,000 train tiles, 40 epochs, seed 0), shown on the six test tiles the notebook
  shows;
- a_mnist.png: the same Encoder, Decoder and train loop on MNIST (one channel, 32 px, a
  latent of 128 numbers, 6,000 train digits, 40 epochs, seed 0), shown on the first six
  test digits, in the layout of a_reconstructions.png;
- a_view_*.png: a Highway test tile, with two of notebook 5.2's augmentations per view, at
  fixed settings so that the names under them are true;
- a_phi_*.png: a Pasture and a SeaLake test tile with nearly the same brightness, in colour
  and in grey;
- a_latentspace.png is a copy of notebooks/5_unsupervised/img/latentspace.png and is not
  made here.
"""

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, load_dataset
from PIL import Image
from torch import Tensor, nn
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as TF

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]

RES, DIM, BATCH = 32, 128, 256
N_TRAIN, N_TEST, EPOCHS = 6_000, 2_000, 40
SHOW = 6  # the notebook shows Xte[:6]
TILE_PX = 224  # each tile in a PNG, upscaled without smoothing


def save_tile(img: Image.Image, name: str, px: int = TILE_PX) -> None:
    img.resize((px, px), Image.Resampling.NEAREST).save(OUT / name)
    print("wrote", name)


def tensor_to_image(x: Tensor) -> Image.Image:
    arr = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(arr)


# --- notebook 5.1: Encoder, Decoder, train, as in the notebook -------------------------


class Encoder(nn.Module):
    def __init__(self, in_ch: int = 3, dim: int = DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, dim: int = DIM, out_ch: int = 3, res: int = RES):
        super().__init__()
        self.res, self.out_ch = res, out_ch
        self.net = nn.Sequential(
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Linear(256, out_ch * res * res),
            nn.Sigmoid(),
        )

    def forward(self, z: Tensor) -> Tensor:
        return self.net(z).reshape(-1, self.out_ch, self.res, self.res)


def train(
    model: nn.Module, X: Tensor, epochs: int = EPOCHS, lr: float = 1e-3
) -> list[float]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        running = 0.0
        for i in range(0, len(X) - BATCH + 1, BATCH):
            xb = X[perm[i : i + BATCH]]
            opt.zero_grad()
            loss = F.mse_loss(model(xb), xb)
            loss.backward()
            opt.step()
            running += loss.item()
        history.append(running / max(1, len(X) // BATCH))
    return history


def reconstructions(ds: DatasetDict) -> None:
    to_tensor = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((RES, RES), antialias=True),
        ]
    )

    def pack(split: Dataset, n: int, seed: int = 0) -> Tensor:
        d = split.shuffle(seed=seed)
        X = torch.stack([to_tensor(d[i]["image"].convert("RGB")) for i in range(n)])
        return X

    torch.manual_seed(42)
    t0 = time.time()
    Xtr, Xte = pack(ds["train"], N_TRAIN), pack(ds["test"], N_TEST)
    print(f"packed in {time.time() - t0:.0f}s")
    torch.manual_seed(0)
    model = nn.Sequential(Encoder(), Decoder())
    t0 = time.time()
    hist = train(model, Xtr)
    print(
        f"trained {EPOCHS} epochs in {time.time() - t0:.0f}s, final MSE {hist[-1]:.5f}"
    )
    model.eval()
    with torch.no_grad():
        recon = model(Xte[:SHOW])
    gap = 24
    sheet = Image.new(
        "RGB", (SHOW * TILE_PX + (SHOW - 1) * gap, 2 * TILE_PX + gap), (244, 241, 236)
    )
    for j in range(SHOW):
        x = j * (TILE_PX + gap)
        sheet.paste(
            tensor_to_image(Xte[j]).resize(
                (TILE_PX, TILE_PX), Image.Resampling.NEAREST
            ),
            (x, 0),
        )
        sheet.paste(
            tensor_to_image(recon[j]).resize(
                (TILE_PX, TILE_PX), Image.Resampling.NEAREST
            ),
            (x, TILE_PX + gap),
        )
    sheet.save(OUT / "a_reconstructions.png")
    print("wrote a_reconstructions.png")


def mnist_reconstructions(_ds) -> None:
    from torchvision.datasets import MNIST

    root = ROOT / "notebooks/5_unsupervised/data"
    to_tensor = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((RES, RES), antialias=True),
        ]
    )
    g = torch.Generator().manual_seed(0)

    def pack(train: bool, n: int) -> Tensor:
        d = MNIST(root, train=train, download=False)
        idx = torch.randperm(len(d), generator=g)[:n] if train else range(n)
        return torch.stack([to_tensor(d[int(i)][0]) for i in idx])

    Xtr, Xte = pack(True, N_TRAIN), pack(False, SHOW)
    torch.manual_seed(0)
    model = nn.Sequential(Encoder(in_ch=1), Decoder(out_ch=1))
    t0 = time.time()
    hist = train(model, Xtr)
    print(
        f"trained {EPOCHS} epochs in {time.time() - t0:.0f}s, final MSE {hist[-1]:.5f}"
    )
    model.eval()
    with torch.no_grad():
        recon = model(Xte)
    gap = 24
    sheet = Image.new(
        "RGB", (SHOW * TILE_PX + (SHOW - 1) * gap, 2 * TILE_PX + gap), (244, 241, 236)
    )

    def grey(x: Tensor) -> Image.Image:
        return tensor_to_image(x.expand(3, -1, -1)).resize(
            (TILE_PX, TILE_PX), Image.Resampling.NEAREST
        )

    for j in range(SHOW):
        x = j * (TILE_PX + gap)
        sheet.paste(grey(Xte[j]), (x, 0))
        sheet.paste(grey(recon[j]), (x, TILE_PX + gap))
    sheet.save(OUT / "a_mnist.png")
    print("wrote a_mnist.png")


# --- tiles for the other slides ----------------------------------------------------------


def views(ds: DatasetDict) -> None:
    """A tile with a road in it, so that a crop, a flip and a rotation can be seen."""
    tile = ds["test"].shuffle(seed=0)[39]
    names = ds["test"].features["label"].names
    print("views of a", names[tile["label"]], "tile")
    img = tile["image"].convert("RGB")
    save_tile(img, "a_view_orig.png")
    v1 = TF.horizontal_flip(
        TF.resized_crop(img, top=8, left=20, height=40, width=40, size=[64, 64])
    )
    assert isinstance(v1, Image.Image)
    save_tile(v1, "a_view_1.png")
    v2_ = TF.adjust_brightness(TF.rotate(img, 20.0), 1.35)
    assert isinstance(v2_, Image.Image)
    save_tile(v2_, "a_view_2.png")


def pretext_tile(ds: DatasetDict) -> None:
    tile = ds["test"].shuffle(seed=0)[
        7
    ]  # a River tile: the hidden square holds the bend
    save_tile(tile["image"].convert("RGB"), "a_pretext_tile.png", px=256)


def phi_tiles(ds: DatasetDict) -> None:
    """A Pasture and a SeaLake tile: far apart in colour, close in brightness."""
    d = ds["test"].shuffle(seed=0)
    names = ds["test"].features["label"].names
    past, lake = names.index("Pasture"), names.index("SeaLake")
    cands = {past: [], lake: []}
    for k, label in enumerate(d["label"]):
        if label in cands:
            img = d[k]["image"]
            m = np.asarray(img.convert("RGB"), dtype=float).reshape(-1, 3).mean(0)
            grey = np.asarray(img.convert("L"), dtype=float)
            # how green a pasture is, how blue a lake is
            hue = (
                m[1] - (m[0] + m[2]) / 2 if label == past else m[2] - (m[0] + m[1]) / 2
            )
            cands[label].append((k, grey.mean(), grey.std(), hue))
    best = None
    for kp, gp, sp, hp in cands[past]:
        for kl, gl, sl, hl in cands[lake]:
            if abs(gp - gl) > 2 or abs(sp - sl) > 3 or gp < 70:
                continue
            if best is None or hp + hl > best[0]:
                best = (hp + hl, kp, kl)
    assert best is not None, "no pasture and lake tile that match"
    _, kp, kl = best
    print("phi tiles: pasture", kp, "lake", kl)
    for k, name in ((kp, "pasture"), (kl, "lake")):
        img = d[k]["image"]
        save_tile(img.convert("RGB"), f"a_phi_{name}.png")
        save_tile(img.convert("L").convert("RGB"), f"a_phi_{name}_grey.png")


def latentspace(_ds) -> None:
    shutil.copy(
        ROOT / "notebooks/5_unsupervised/img/latentspace.png", OUT / "a_latentspace.png"
    )
    print("copied a_latentspace.png")


PARTS = {
    "latentspace": latentspace,
    "pretext": pretext_tile,
    "views": views,
    "phi": phi_tiles,
    "reconstructions": reconstructions,
    "mnist": mnist_reconstructions,
}


def main() -> None:
    parts = sys.argv[1:] or list(PARTS)
    ds = load_dataset("blanchon/EuroSAT_RGB")
    for part in parts:
        PARTS[part](ds)


if __name__ == "__main__":
    main()
