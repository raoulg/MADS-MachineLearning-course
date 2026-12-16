"""Build the token caches of the CLEVR counting study of lesson 5, one per encoder and per
number of blocks still to run after the cache.

    uv run scripts/build_count_cache.py embed --encoder facebook/dinov2-small
    uv run scripts/build_count_cache.py build --encoder facebook/dinov2-small
    uv run scripts/build_count_cache.py check --encoder facebook/dinov2-small

The study fine-tunes the last blocks of a DINOv2 on counting the objects in a CLEVR
image. The first blocks stay frozen, so they run once, here, and their output tokens
are stored; a run of the study only computes the last blocks. A cache is named after
the blocks still to run on its tokens: `last3` leaves blocks 10 to 12, `last1` block 12.

`embed` reads the first 6,000 images of `train/0.tar` of
`clip-benchmark/wds_vtab-clevr_count_all` (pinned to a commit), squashes each to
224 x 224 and runs it through the encoder. It keeps the tokens that enter block 10
(`hidden_states[9]`: three blocks still to run) and the tokens that enter block 12
(`hidden_states[11]`: one block still to run), float16, in
`artefacts/sources/clevr-count/<encoder>/last<N>.npy`.

`build` turns those into one VectorCache per cut, `clevr-count-<encoder>-last<N>`,
with a `train` split (images 0..4999 of the shard) and a `test` split (5000..5999),
saved under `artefacts/caches/<name>/{train,test}`, the layout of the hub repo. It
writes the dataset card to `artefacts/cards/<name>.md`, ready for
`scripts/publish_cache.py --card`.

`check` loads each cache back, runs the remaining blocks and the final layer norm of
the encoder on the stored tokens of 16 train images, and compares the result with the
encoder's own last layer on the same images.

Columns: `tokens` (float16, `(257, dim)`: the CLS token and 256 patch tokens), `label`
(a ClassLabel, names "3" .. "10", the number of objects) and `source_idx` (the image's
position in the shard).
"""

import argparse
import io
import shutil
import tarfile
import time
from pathlib import Path
from typing import Self, cast

import numpy as np
import pyarrow as pa
import torch
from beartype import beartype
from datasets import Array2D, ClassLabel, Dataset, Features, Value
from huggingface_hub import hf_hub_download
from jaxtyping import Float, UInt8, jaxtyped
from PIL import Image
from pydantic import model_validator
from torch import Tensor
from transformers import AutoModel
from transformers.models.dinov2 import Dinov2Model
from vectormesh import VectorCache
from vectormesh.data.vectorizers import ChunkedVectorizer

ROOT = Path(__file__).resolve().parents[1]
ARTEFACTS = ROOT / "artefacts"
TOKENS = ARTEFACTS / "sources" / "clevr-count"
CACHES = ARTEFACTS / "caches"
CARDS = ARTEFACTS / "cards"

SOURCE = "clip-benchmark/wds_vtab-clevr_count_all"
SOURCE_REVISION = "8b5dce4d5393a04fb58b9261b22a881b02e379b1"
SHARD = "train/0.tar"
SPLITS = {"train": range(5000), "test": range(5000, 6000)}
N_IMAGES = max(r.stop for r in SPLITS.values())
NAMES = [str(n) for n in range(3, 11)]  # class k holds k + 3 objects

SIZE = 224
BLOCKS = 12
LEFT = (
    3,
    1,
)  # the blocks still to run after a cache; it holds hidden_states[BLOCKS - N]
N_TOKENS = 1 + (SIZE // 14) ** 2  # CLS and 16 x 16 patches of 14 pixels
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEVICE = (
    "mps"
    if torch.backends.mps.is_available()
    else "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def slug(encoder: str) -> str:
    return encoder.split("/")[-1]


def cache_name(encoder: str, left: int) -> str:
    return f"clevr-count-{slug(encoder)}-last{left}"


def tokens_path(encoder: str, left: int) -> Path:
    return TOKENS / slug(encoder) / f"last{left}.npy"


@jaxtyped(typechecker=beartype)
def read_shard(n: int) -> tuple[UInt8[np.ndarray, "n 224 224 3"], np.ndarray]:
    """The first `n` images of the shard, squashed to 224 x 224 (bicubic, no crop, so
    no object is cut off), and the class of each, 0 .. 7."""
    path = hf_hub_download(SOURCE, SHARD, repo_type="dataset", revision=SOURCE_REVISION)
    images: dict[str, np.ndarray] = {}
    labels: dict[str, int] = {}
    order: list[str] = []
    with tarfile.open(path) as tar:
        for member in tar:
            if not member.isfile():
                continue
            key, ext = member.name.rsplit(".", 1)
            if key not in images and key not in labels:
                if len(order) == n:
                    break
                order.append(key)
            handle = tar.extractfile(member)
            assert handle is not None
            data = handle.read()
            if ext == "cls":
                labels[key] = int(data.decode().strip())
            elif ext == "webp":
                im = Image.open(io.BytesIO(data)).convert("RGB")
                images[key] = np.asarray(
                    im.resize((SIZE, SIZE), Image.Resampling.BICUBIC)
                )
    if len(order) < n or any(k not in images or k not in labels for k in order):
        raise SystemExit(f"{SHARD}: fewer than {n} complete images")
    return np.stack([images[k] for k in order]), np.array([labels[k] for k in order])


@jaxtyped(typechecker=beartype)
def pixels(x: UInt8[np.ndarray, "b 224 224 3"]) -> Float[Tensor, "b 3 224 224"]:
    """Scaled to 0..1 and normalised with the ImageNet mean and std."""
    b = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    return ((b - MEAN) / STD).to(DEVICE)


def load_encoder(encoder: str) -> Dinov2Model:
    model = cast(Dinov2Model, AutoModel.from_pretrained(encoder).eval().to(DEVICE))
    blocks = len(model.encoder.layer)
    if blocks != BLOCKS:
        raise SystemExit(f"{encoder} has {blocks} blocks, expected {BLOCKS}")
    return model


def embed(encoder: str, batch: int) -> None:
    paths = {left: tokens_path(encoder, left) for left in LEFT}
    done = TOKENS / slug(encoder) / "done"
    if done.exists():
        print(f"{encoder}: tokens exist in {done.parent}; delete it to embed again")
        return
    done.parent.mkdir(parents=True, exist_ok=True)
    x, y = read_shard(N_IMAGES)
    np.save(done.parent / "labels.npy", y)
    model = load_encoder(encoder)
    dim = model.config.hidden_size
    out = {
        left: np.lib.format.open_memmap(
            p, mode="w+", dtype=np.float16, shape=(N_IMAGES, N_TOKENS, dim)
        )
        for left, p in paths.items()
    }
    print(f"{encoder}: dim {dim}, device {DEVICE}, {N_IMAGES} images")
    start = time.time()
    with torch.no_grad():
        for i in range(0, N_IMAGES, batch):
            hidden = model(
                pixel_values=pixels(x[i : i + batch]), output_hidden_states=True
            ).hidden_states
            for left in LEFT:
                out[left][i : i + batch] = hidden[BLOCKS - left].half().cpu().numpy()
    for m in out.values():
        m.flush()
    done.touch()
    print(f"embedded {N_IMAGES} images, {N_IMAGES / (time.time() - start):.0f}/s")


class StoredTokensVectorizer(ChunkedVectorizer):
    """Hand over the stored tokens of each row's image as float16: the encoder ran in
    `embed`, so this one reads its output by `source_idx`."""

    model_name: str = "facebook/dinov2-small"
    col_name: str = "tokens"
    input_col: str = "source_idx"
    dim: int = 384
    path: str = ""

    @model_validator(mode="after")
    def initialize_model(self) -> Self:
        dim = self.dim

        class StoredMetadata:
            hidden_size = dim

        self._metadata = StoredMetadata()
        self._effective_max_length = None
        self._stride = 0  # ty: ignore[invalid-assignment]
        return self

    @jaxtyped(typechecker=beartype)
    def __call__(
        self, inputs: list, batchsize: int
    ) -> dict[str, list[Float[Tensor, "tokens dim"]]]:
        stored = np.load(self.path, mmap_mode="r")
        batch = torch.from_numpy(np.asarray(stored[np.asarray(inputs)]))
        return {self.col_name: list(batch)}


def mb(folder: Path) -> float:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def build(encoder: str) -> None:
    folder = TOKENS / slug(encoder)
    if not (folder / "done").exists():
        raise SystemExit(f"{folder}: no tokens; run embed first")
    labels = np.load(folder / "labels.npy")
    for left in LEFT:
        name = cache_name(encoder, left)
        path = tokens_path(encoder, left)
        dim = np.load(path, mmap_mode="r").shape[-1]
        target = CACHES / name
        shutil.rmtree(target, ignore_errors=True)
        counts: dict[str, list[int]] = {}
        sizes: dict[str, float] = {}
        for split, rows in SPLITS.items():
            idx = np.arange(rows.start, rows.stop)
            counts[split] = np.bincount(labels[idx], minlength=len(NAMES)).tolist()
            features = {"label": ClassLabel(names=NAMES), "source_idx": Value("int64")}
            dataset = Dataset.from_dict(
                {"label": labels[idx].tolist(), "source_idx": idx.tolist()},
                features=Features(features),
            )
            cache = VectorCache.create(
                cache_dir=target,
                vectorizer=StoredTokensVectorizer(
                    model_name=encoder, dim=dim, path=str(path)
                ),
                dataset=dataset,
                dataset_tag=split,
                features=Features(
                    {**features, "tokens": Array2D((N_TOKENS, dim), "float16")}
                ),
                map_batch=250,
            )
            (target / cache.name).rename(target / split)
            built = VectorCache.load(target / split).dataset
            stored = built.data.schema.field("tokens").type
            assert stored.value_type == pa.float16(), stored  # reading upcasts it
            assert (
                np.asarray(built.with_format("numpy")["label"]) == labels[idx]
            ).all()
            sizes[split] = mb(target / split)
            print(
                f"{name}/{split}: {len(idx)} rows, {sizes[split]:.0f} MB, "
                f"classes {counts[split]}",
                flush=True,
            )
        CARDS.mkdir(parents=True, exist_ok=True)
        card = CARDS / f"{name}.md"
        card.write_text(write_card(encoder, left, dim, counts, sizes), encoding="utf-8")
        print(f"card: {card}")


def tail(model: Dinov2Model, h: Tensor, left: int) -> Tensor:
    """The last `left` blocks and the final layer norm, on the tokens `h`."""
    for block in model.encoder.layer[BLOCKS - left :]:
        out = block(h)
        h = out[0] if isinstance(out, tuple) else out
    return model.layernorm(h)


def check(encoder: str, n: int) -> None:
    x, y = read_shard(n)
    model = load_encoder(encoder)
    with torch.no_grad():
        output = model(pixel_values=pixels(x), output_hidden_states=True)
        for left in LEFT:
            depth = BLOCKS - left
            name = cache_name(encoder, left)
            for split in SPLITS:
                cache = VectorCache.load(CACHES / name / split)
                ds = cache.dataset
                print(
                    f"{name}/{split}: {len(ds)} rows, tokens "
                    f"{tuple(ds[0]['tokens'].shape)} stored as "
                    f"{ds.data.schema.field('tokens').type.value_type}, read as "
                    f"{ds[0]['tokens'].dtype}, label {ds.features['label'].names}, "
                    f"source_idx {ds[0]['source_idx'].dtype}"
                )
            rows = VectorCache.load(CACHES / name / "train").dataset[:n]
            assert (rows["source_idx"].numpy() == np.arange(n)).all()
            assert (rows["label"].numpy() == y).all()
            h = rows["tokens"].float().to(DEVICE)
            hidden = output.hidden_states[depth]
            tap = (h - hidden).abs().max().item()
            last = (tail(model, h, left) - output.last_hidden_state).abs().max().item()
            print(
                f"  {n} train images: stored tokens vs hidden_states[{depth}] max "
                f"|diff| {tap:.4f} (largest |token value| {hidden.abs().max():.1f}); "
                f"the last {left} block(s) + layernorm on the stored tokens "
                f"vs last_hidden_state max |diff| {last:.4f} (largest |value| "
                f"{output.last_hidden_state.abs().max():.1f})"
            )


def dots(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def write_card(
    encoder: str,
    left: int,
    dim: int,
    counts: dict[str, list[int]],
    sizes: dict[str, float],
) -> str:
    name = cache_name(encoder, left)
    repo = f"pttrn-io/{name}"
    depth = BLOCKS - left
    blocks = f"block {BLOCKS}" if left == 1 else f"blocks {depth + 1} to {BLOCKS}"
    still = "one block" if left == 1 else f"{left} blocks"
    title = "the last block" if left == 1 else f"the last {left} blocks"
    if left == 1:
        meaning = (
            f"the tokens of each image as they enter block {BLOCKS} of the {BLOCKS} "
            f"blocks of `{slug(encoder)}`: the last block is still to run, so with this "
            "cache you can train the last block, or only a head"
        )
    else:
        trainable = ", ".join(["one", "two", "three"][: left - 1])
        trainable += f" or {['one', 'two', 'three'][left - 1]}"
        meaning = (
            f"the tokens of each image as they enter block {depth + 1} of the {BLOCKS} "
            f"blocks of `{slug(encoder)}`: the last {left} blocks are still to run, so "
            f"with this cache you can train the last {trainable} blocks"
        )
    n = {s: len(r) for s, r in SPLITS.items()}
    table = "\n".join(
        f"| {k} | {counts['train'][i]} | {counts['test'][i]} |"
        for i, k in enumerate(NAMES)
    )
    return f"""---
license: cc-by-4.0
tags:
  - vectormesh
  - vector-cache
  - embeddings
  - image-classification
  - clevr
---

# CLEVR counting: `{slug(encoder)}` tokens with {title} still to run

`last{left}` in the name: {meaning}.

{dots(n["train"] + n["test"])} CLEVR images, each as the {N_TOKENS} tokens that `{encoder}`
hands from block {depth} to block {depth + 1}, with the number of objects in the image (3 to
10). The first {depth} blocks of the encoder ran once to make this cache; a model that
trains on it runs {blocks} itself, on a laptop. Built for lesson 5 of the
[MADS MachineLearning course](https://github.com/raoulg/MADS-MachineLearning-course).

| split | rows | size |
|---|---|---|
| `train` | {dots(n["train"])} | {sizes["train"]:.0f} MB |
| `test` | {dots(n["test"])} | {sizes["test"]:.0f} MB |

## What a row is

| column | type | |
|---|---|---|
| `tokens` | float16 `({N_TOKENS}, {dim})`, a fixed-shape `Array2D` | row 0 the CLS token, rows 1 to {N_TOKENS - 1} the 16 x 16 patch tokens, row by row from the top left |
| `label` | int, a `ClassLabel` named "3" .. "10" | the number of objects in the image: class 0 is 3 objects, class 7 is 10 |
| `source_idx` | int | the image's position in the source shard |

The tokens are `hidden_states[{depth}]` of the Hugging Face `{encoder}` model
(`output_hidden_states=True`): the output of block {depth}, before any layer norm. They
are stored in float16; reading the cache gives float32.

## What still has to run

{still.capitalize()} of the encoder and its final layer norm turn these tokens into the
encoder's output: {blocks} (`model.encoder.layer[{depth}:]` of the Hugging Face model)
and `model.layernorm`. Run on the stored tokens, they give the encoder's own
`last_hidden_state` up to the float16 rounding of the stored tokens.

```python
from transformers import AutoModel

model = AutoModel.from_pretrained("{encoder}")
blocks, norm = model.encoder.layer[{depth}:], model.layernorm

h = tokens  # (batch, {N_TOKENS}, {dim}), float32
for block in blocks:
    h = block(h)
h = norm(h)  # what the encoder hands out for these images
```

## How the images were prepared

Each image is converted to RGB and squashed as a whole to 224 x 224 with bicubic
interpolation: no crop, so no object is cut off. The pixels are scaled to 0..1 and
normalised with the ImageNet mean (0.485, 0.456, 0.406) and std (0.229, 0.224, 0.225).
The encoder cuts the image into 16 x 16 patches of 14 x 14 pixels.

## Splits and classes

`train` is images 0 to {n["train"] - 1} of the shard, `test` images {n["train"]} to
{n["train"] + n["test"] - 1}, in shard order: shuffle before you batch. There is no
validation split: carve one from train and leave test alone until the end.

| objects | train | test |
|---|---|---|
{table}

## Load it

```python
from vectormesh import VectorCache

train = VectorCache.from_hub("{repo}", split="train")
test = VectorCache.from_hub("{repo}", split="test")
tokens = train.dataset.with_format("torch")["tokens"]  # (rows, {N_TOKENS}, {dim})
```

Pin `revision=` to a commit for anything graded. This is a `save_to_disk` layout, not
parquet: `load_dataset()` will not read it, `VectorCache.load()` and
`VectorCache.from_hub()` will.

## Source

The images are the first {dots(n["train"] + n["test"])} of `{SHARD}` of
[`{SOURCE}`](https://huggingface.co/datasets/{SOURCE}) at revision `{SOURCE_REVISION}`,
the CLEVR counting task of the Visual Task Adaptation Benchmark as webdataset shards. A
row's `source_idx` is the image's position in that shard.

`scripts/build_count_cache.py` in
<https://github.com/raoulg/MADS-MachineLearning-course> builds this cache.

## Licence and attribution

This repository holds tokens computed from the images, not the images. CLEVR is released
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
(<https://cs.stanford.edu/people/jcjohns/clevr/>); this cache keeps that licence. Cite:

- J. Johnson, B. Hariharan, L. van der Maaten, L. Fei-Fei, C. L. Zitnick and R. Girshick.
  CLEVR: A Diagnostic Dataset for Compositional Language and Elementary Visual
  Reasoning. CVPR 2017.
- X. Zhai et al. A Large-scale Study of Representation Learning with the Visual Task
  Adaptation Benchmark. arXiv:1910.04867, 2019.
- M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR
  2024.
"""


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("step", choices=["embed", "build", "check"])
    p.add_argument("--encoder", required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n", type=int, default=16, help="images to check")
    args = p.parse_args()
    if args.step == "embed":
        embed(args.encoder, args.batch)
    elif args.step == "build":
        build(args.encoder)
    else:
        check(args.encoder, args.n)


if __name__ == "__main__":
    main()
