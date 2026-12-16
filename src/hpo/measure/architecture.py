"""The architecture of a model as data: every layer with the shape it takes and gives,
the graph of its blocks along which the tensors flow, and what one image costs it: the
FLOPs of its forward pass and the time that pass takes.

A run carries it twice: as the trial's note, which optuna-dashboard renders, and as the
artifact `architecture.json`, which the class view reads.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Iterator
from itertools import pairwise

import jaxtyping
import torch
from loguru import logger
from pydantic import BaseModel
from torch import Tensor, nn
from torch.overrides import TorchFunctionMode
from torch.utils.flop_counter import FlopCounterMode
from torchinfo import summary
from vectormesh.components import (
    JEPA,
    Dense,
    Lift,
    MoE,
    Parallel,
    Serial,
    Siamese,
    Skip,
    SparseMoE,
)
from vectormesh.types import Padded, TensorInput

# the rows of the batch a forward pass is timed on, and how many passes are timed
LATENCY_ROWS = 256
LATENCY_CALLS = 20
# the most nodes a graph keeps: a larger one would take `architecture.json` past the
# size a submission carries, and the layers and the signature would go with it
MAX_GRAPH_NODES = 500

# the shape of one input, or of each input of a model with more than one stream
Shape = list[int] | list[list[int]]


def _shape(size: object) -> Shape | None:
    if isinstance(size, list | tuple) and all(isinstance(d, int) for d in size):
        return [int(d) for d in size]
    if isinstance(size, list | tuple) and all(
        isinstance(s, list | tuple) and all(isinstance(d, int) for d in s) for s in size
    ):
        return [[int(d) for d in s] for s in size]
    return None


def _last_dim(shape: Shape | None) -> int | None:
    return shape[-1] if shape and isinstance(shape[-1], int) else None


def _parts(example: TensorInput) -> tuple[Tensor | Padded, ...]:
    return tuple(example) if isinstance(example, tuple | list) else (example,)


def _like(example: TensorInput, parts: tuple[Tensor | Padded, ...]) -> TensorInput:
    return parts if isinstance(example, tuple | list) else parts[0]


def _rows(example: TensorInput) -> int:
    return int(_parts(example)[0].shape[0])


def _on(example: TensorInput, device: torch.device) -> TensorInput:
    def moved(part: Tensor | Padded) -> Tensor | Padded:
        if isinstance(part, Padded):
            return Padded(values=part.values.to(device), mask=part.mask.to(device))
        return part.to(device)

    return _like(example, tuple(moved(part) for part in _parts(example)))


def _rows_like(part: Tensor, rows: int) -> Tensor:
    if part.is_floating_point():
        return torch.randn(rows, *part.shape[1:], dtype=part.dtype, device=part.device)
    return part[:1].expand(rows, *part.shape[1:]).clone()


def _batch_like(part: Tensor | Padded, rows: int) -> Tensor | Padded:
    """`rows` rows shaped as the rows of `part`: random for a float tensor, so a router
    spreads them over its experts as it would real rows; the first row repeated for any
    other input."""
    if isinstance(part, Padded):
        return Padded(
            values=_rows_like(part.values, rows), mask=_rows_like(part.mask, rows)
        )
    return _rows_like(part, rows)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def flops_per_image(model: nn.Module, example: TensorInput) -> int:
    """The floating-point operations of one forward pass of `model` over `example`,
    divided by its rows: a multiply and an add count as two. `FlopCounterMode` counts
    the operations that ran, so a sparse mixture of experts counts its router and the
    experts each row went to, not the experts it stores. Gradients stay on while it
    counts: without them `nn.MultiheadAttention` takes a fused kernel the counter does
    not see."""
    with torch.enable_grad(), FlopCounterMode(display=False) as counter:
        model(example)
    return round(counter.get_total_flops() / _rows(example))


def latency_per_image(model: nn.Module, example: TensorInput) -> float:
    """Microseconds per image of one forward pass over `LATENCY_ROWS` rows shaped as
    those of `example`: the median of `LATENCY_CALLS` timed passes after five untimed
    ones, with torch on one CPU thread. The shape checks of jaxtyping are off while it times,
    as in a deployed model."""
    device = next((p.device for p in model.parameters()), torch.device("cpu"))
    batch = _like(
        example, tuple(_batch_like(part, LATENCY_ROWS) for part in _parts(example))
    )
    threads = torch.get_num_threads()
    checking = jaxtyping.config.jaxtyping_disable
    torch.set_num_threads(1)
    jaxtyping.config.update("jaxtyping_disable", True)
    times = []
    try:
        with torch.inference_mode():
            for _ in range(5):
                model(batch)
            for _ in range(LATENCY_CALLS):
                _sync(device)
                start = time.perf_counter()
                model(batch)
                _sync(device)
                times.append(time.perf_counter() - start)
    finally:
        torch.set_num_threads(threads)
        jaxtyping.config.update("jaxtyping_disable", checking)
    return statistics.median(times) * 1e6 / LATENCY_ROWS


class _Unpadded(nn.Module):
    """`model` called on plain tensors: the values and the mask of every `Padded` part of
    `example`, in order, and every other part as it is. torchinfo walks tensors and
    tuples of them, not a `Padded`, so it is given this view of a model whose input
    holds one."""

    def __init__(self, model: nn.Module, example: TensorInput) -> None:
        super().__init__()
        self.model = model
        self.example = example

    def flat(self) -> list[Tensor]:
        out: list[Tensor] = []
        for part in _parts(self.example):
            out += [part.values, part.mask] if isinstance(part, Padded) else [part]
        return out

    def forward(self, *tensors: Tensor) -> Tensor:
        given, parts = list(tensors), []
        for part in _parts(self.example):
            if isinstance(part, Padded):
                parts.append(Padded(values=given.pop(0), mask=given.pop(0)))
            else:
                parts.append(given.pop(0))
        return self.model(_like(self.example, tuple(parts)))


class Layer(BaseModel):
    depth: int
    type: str
    name: str
    input_shape: Shape | None
    output_shape: Shape | None
    params: int | None  # for a leaf layer: the layers inside a block count for it
    leaf: bool

    def step(self) -> str:
        """The layer in the one-line signature: `Linear(384->256)`, or its type."""
        d_in, d_out = _last_dim(self.input_shape), _last_dim(self.output_shape)
        if self.params and d_in is not None and d_out is not None:
            return f"{self.type}({d_in}->{d_out})"
        return self.type


# The forms of vectormesh: a component made of components, which takes its shape from
# the components it holds. The graph shows what is inside a form, not the form.
FORMS = (Serial, Parallel, Skip, Lift, Siamese, JEPA)
# the modules of torch that only hold others
TORCH_HOLDERS = (nn.Sequential, nn.ModuleList, nn.ModuleDict)
# what a node tells of its block, read from the block's attribute of the same name;
# `num_experts` is told as `n_experts`
ATTRS = (
    "in_features",
    "out_features",
    "in_channels",
    "out_channels",
    "in_size",
    "out_size",
    "hidden_size",
    "num_embeddings",
    "embedding_dim",
    "num_heads",
    "num_layers",
    "kernel_size",
    "stride",
    "padding",
    "num_experts",
    "k",
    "kind",
    "p",
)

Attr = bool | int | float | str | list[int]


class Node(BaseModel):
    """One call of a block during the forward pass, one join of tensors, or an input or
    the output of the model.

    `kind` is the block's class (`Dense`, `Conv2D`, `Linear`), the operation of a join
    (`add`, `mul`, `cat`), or `input` and `output`. `name` is the block's path in the
    model (`dense.block.components.0`), empty for the others. `params` counts every
    parameter inside the block, so a `SparseMoE` counts all its experts; None for a node
    that is no block."""

    id: int
    kind: str
    name: str
    input_shapes: list[list[int]]
    output_shape: Shape | None
    params: int | None
    attrs: dict[str, Attr] = {}


class Edge(BaseModel):
    """The output of node `source` reaches node `target` as one of its inputs."""

    source: int
    target: int


class Graph(BaseModel):
    """The blocks of a model as the tensors flow between them on one forward pass.

    A block is a component of vectormesh (`Dense`, `Conv2D`, `Projection`, `Gate`,
    `SparseMoE`), a module of `torch.nn` (`Linear`, `Conv2d`, `BatchNorm2d`, `GELU`,
    `Dropout`), or a module of your own without modules inside it; the graph does not
    look inside a block. A form of vectormesh (`Serial`, `Parallel`, `Skip`, `Lift`) and
    a module that holds others (your design, `nn.Sequential`) are no nodes: the blocks
    inside them are. An operation outside a block that takes the tensors of two nodes or
    more (`hidden + skip`, `torch.cat`) is a join node. An operation on the tensors of
    one node (`flatten`, `view`, `x[:, rows]`, `permute`, `h * torch.sigmoid(h)`, and so
    also a function such as `F.relu` called outside a module) is no node: its edge runs
    from the block before it to the block after it. A boolean tensor is a mask and draws no edge."""

    nodes: list[Node]
    edges: list[Edge]

    @classmethod
    def of(cls, model: nn.Module, example: TensorInput) -> Graph:
        """The graph of `model` as one forward pass over `example` runs it, in eval mode
        and without gradients; the model's mode is restored afterwards."""
        tracer = _Tracer()
        handles = [
            handle
            for name, block in _blocks(model, "")
            for handle in (
                block.register_forward_pre_hook(
                    tracer.entering(name), with_kwargs=True
                ),
                block.register_forward_hook(tracer.leaving, with_kwargs=True),
            )
        ]
        training = model.training
        try:
            model.eval()
            parts = _parts(example)
            for stream, part in enumerate(parts):
                attrs: dict[str, Attr] = {"stream": stream} if len(parts) > 1 else {}
                if isinstance(part, Padded):
                    attrs["padded"] = True
                node = tracer.node("input", "", [], _tensors(part), None, attrs)
                tracer.produced(_tensors(part, masks=True), node)
            with torch.no_grad(), tracer:
                out = model(example)
            tracer.node("output", "", _tensors(out), [], None, {})
        finally:
            for handle in handles:
                handle.remove()
            model.train(training)
        return cls(
            nodes=tracer.nodes,
            edges=[Edge(source=s, target=t) for s, t in tracer.edges],
        )


def _is_block(module: nn.Module) -> bool:
    if isinstance(module, FORMS):
        return False
    origin = type(module).__module__
    if origin.startswith("vectormesh.components"):
        return True
    if origin.startswith("torch.nn.") and not isinstance(module, TORCH_HOLDERS):
        return True
    return next(module.children(), None) is None


def _blocks(module: nn.Module, name: str) -> Iterator[tuple[str, nn.Module]]:
    """The outermost blocks in `module`, with their paths."""
    if _is_block(module):
        yield name, module
        return
    for child_name, child in module.named_children():
        yield from _blocks(
            module=child, name=f"{name}.{child_name}" if name else child_name
        )


def _tensors(value: object, masks: bool = False) -> list[Tensor]:
    """The tensors in `value`, through tuples, lists, dicts and `Padded`, in order;
    boolean tensors only with `masks`."""
    if isinstance(value, Tensor):
        return [value] if masks or value.dtype != torch.bool else []
    if isinstance(value, Padded):
        return _tensors((value.values, value.mask), masks)
    if isinstance(value, list | tuple):
        return [t for item in value for t in _tensors(item, masks)]
    if isinstance(value, dict):
        return [t for item in value.values() for t in _tensors(item, masks)]
    return []


def _attr(value: object) -> Attr | None:
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, list | tuple) and all(isinstance(v, int) for v in value):
        return [int(v) for v in value]
    return None


def _attrs(block: nn.Module) -> dict[str, Attr]:
    attrs: dict[str, Attr] = {}
    for name in ATTRS:
        value = _attr(getattr(block, name, None))
        if value is not None:
            attrs["n_experts" if name == "num_experts" else name] = value
    if isinstance(block, Dense):
        norm, activation, dropout = block.layers[1], block.layers[2], block.layers[3]
        attrs["norm"] = str(getattr(norm, "kind", type(norm).__name__))
        attrs["activation"] = str(
            getattr(activation, "kind", type(activation).__name__)
        )
        attrs["dropout"] = float(getattr(dropout, "p", 0.0))
    if isinstance(block, MoE | SparseMoE) and len(block.experts):
        attrs["expert"] = type(block.experts[0]).__name__
    return attrs


def _join_kind(func: Callable[..., object]) -> str:
    """`add` for `torch.add`, `Tensor.__add__`, `__radd__` and `__iadd__`."""
    name = getattr(func, "__name__", str(func)).strip("_")
    for prefix in ("r", "i"):
        if name.startswith(prefix) and name[1:] in (
            "add",
            "sub",
            "mul",
            "matmul",
            "truediv",
        ):
            name = name[1:]
    return "div" if name == "truediv" else name


class _Tracer(TorchFunctionMode):
    """Builds the graph while the model runs. A hook on every block makes its node when
    the call starts and marks the tensors it gives as its output when it ends; inside a
    block nothing is traced. Outside the blocks every torch function passes by
    `__torch_function__`: one that takes the tensors of two nodes is a join, and the
    tensors any other gives keep the node of the tensors it took."""

    def __init__(self) -> None:
        super().__init__()
        self.nodes: list[Node] = []
        self.edges: list[tuple[int, int]] = []
        self.producer: dict[int, int] = {}  # id of a tensor -> the node that gave it
        self.alive: list[Tensor] = []  # the tensors traced, so no id is reused
        self.depth = 0  # the calls of blocks now running
        self.current = -1  # the node of the outermost block call now running

    def node(
        self,
        kind: str,
        name: str,
        inputs: list[Tensor],
        output: list[Tensor],
        params: int | None,
        attrs: dict[str, Attr],
    ) -> int:
        """A new node that takes `inputs`, with an edge from the node of each of them."""
        index = len(self.nodes)
        shapes = [list(t.shape) for t in output]
        self.nodes.append(
            Node(
                id=index,
                kind=kind,
                name=name,
                input_shapes=[list(t.shape) for t in inputs],
                output_shape=(shapes[0] if len(shapes) == 1 else shapes) or None,
                params=params,
                attrs=attrs,
            )
        )
        for tensor in inputs:
            source = self.producer.get(id(tensor))
            if source is not None and (source, index) not in self.edges:
                self.edges.append((source, index))
        return index

    def produced(self, tensors: list[Tensor], node: int) -> None:
        for tensor in tensors:
            self.producer[id(tensor)] = node
            self.alive.append(tensor)

    def entering(
        self, name: str
    ) -> Callable[[nn.Module, tuple[object, ...], dict[str, object]], None]:
        def hook(
            block: nn.Module, args: tuple[object, ...], kwargs: dict[str, object]
        ) -> None:
            if self.depth == 0:
                self.current = self.node(
                    type(block).__name__,
                    name,
                    _tensors((args, kwargs)),
                    [],
                    sum(p.numel() for p in block.parameters()),
                    _attrs(block),
                )
            self.depth += 1

        return hook

    def leaving(
        self,
        block: nn.Module,
        args: tuple[object, ...],
        kwargs: dict[str, object],
        out: object,
    ) -> object:
        """Marks what the block gives as its node's output. A block that gives back
        the tensor it took (`Identity`, `Dropout` in eval mode) gives a view of it
        instead, so the tensor it took keeps its own node for any other reader."""
        self.depth -= 1
        if self.depth:
            return None
        if isinstance(out, Tensor) and any(
            out is t for t in _tensors((args, kwargs), masks=True)
        ):
            self.depth += 1  # the view is no operation of the model
            out = out.view_as(out)
            self.depth -= 1
        tensors = _tensors(out)
        shapes = [list(t.shape) for t in tensors]
        node = self.nodes[self.current]
        node.output_shape = (shapes[0] if len(shapes) == 1 else shapes) or None
        self.produced(_tensors(out, masks=True), self.current)
        return out

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        if self.depth:
            return out
        given = _tensors(out, masks=True)
        if not given:
            return out
        taken = [t for t in _tensors((args, kwargs)) if id(t) in self.producer]
        sources = {self.producer[id(t)] for t in taken}
        if len(sources) >= 2:
            self.produced(
                given, self.node(_join_kind(func), "", taken, _tensors(out), None, {})
            )
        elif sources:
            # tensors of one node only (`h * torch.sigmoid(h)`): part of the edge
            self.produced(given, sources.pop())
        return out


class Architecture(BaseModel):
    signature: str
    n_params: int
    n_trainable: int
    # the FLOPs of one forward pass, per image, and its time in microseconds per image
    flops_per_image: int | None = None
    latency_us: float | None = None
    input_shape: Shape | None
    output_shape: Shape | None
    layers: list[Layer]
    # the blocks and the joins of one forward pass; None where tracing failed
    graph: Graph | None = None
    summary: str

    @classmethod
    def of(cls, model: nn.Module, example: TensorInput) -> Architecture:
        """The architecture of `model` on `example`, one batch input exactly as you would
        pass it as `model(example)`: a tensor, or a tuple of tensors for a model with
        two streams. Two rows are enough; they are moved to the model's device. The
        FLOPs are counted on `example` and the time on a batch of `LATENCY_ROWS` rows
        like it, both in eval mode; the model's mode is restored afterwards. A model
        whose graph cannot be traced, or has more than `MAX_GRAPH_NODES` nodes, gets
        none, with a warning; its run goes on."""
        device = next((p.device for p in model.parameters()), torch.device("cpu"))
        training = model.training
        try:
            model.eval()
            flops = flops_per_image(model, _on(example, device))
            latency = latency_per_image(model, _on(example, device))
        finally:
            model.train(training)
        try:
            graph = Graph.of(model, _on(example, device))
        except Exception as error:  # noqa: BLE001 - the graph never fails a run
            logger.warning(f"no graph of {type(model).__name__}: {error!r}")
            graph = None
        if graph is not None and len(graph.nodes) > MAX_GRAPH_NODES:
            logger.warning(
                f"no graph of {type(model).__name__}: {len(graph.nodes)} nodes, more "
                f"than the {MAX_GRAPH_NODES} architecture.json carries"
            )
            graph = None
        padded = any(isinstance(part, Padded) for part in _parts(example))
        view = _Unpadded(model, example)
        stats = summary(
            view if padded else model,
            input_data=view.flat() if padded else [example],
            device=device,
            verbose=0,
            depth=8 + padded,
            mode="eval",
            col_names=["input_size", "output_size", "num_params"],
        )
        # the view is one row above the model; its rows are left out
        infos = [info for info in stats.summary_list if info.depth >= padded]
        # A layer is a leaf when no layer ran inside it, the next row being no deeper:
        # also `nn.MultiheadAttention`, which holds `out_proj` and calls its weights
        # directly.
        parents = {
            id(info) for info, below in pairwise(infos) if below.depth > info.depth
        }
        layers = [
            Layer(
                depth=info.depth - padded,
                type=info.class_name,
                name=info.var_name,
                input_shape=_shape(info.input_size),
                output_shape=_shape(info.output_size),
                params=info.num_params if id(info) not in parents else None,
                leaf=id(info) not in parents,
            )
            for info in infos
            if info.class_name != "ModuleList"
        ]
        return cls(
            signature=" > ".join(layer.step() for layer in layers if layer.leaf),
            n_params=int(stats.total_params),
            n_trainable=int(stats.trainable_params),
            flops_per_image=flops,
            latency_us=round(latency, 3),
            input_shape=(
                _shape([list(part.shape) for part in _parts(example)])
                if padded
                else layers[0].input_shape
                if layers
                else None
            ),
            output_shape=layers[0].output_shape if layers else None,
            layers=layers,
            graph=graph,
            summary=str(stats),
        )

    def note(self) -> str:
        """The markdown optuna-dashboard shows as the trial's note."""
        return f"`{self.signature}`\n\n```\n{self.summary}\n```"
