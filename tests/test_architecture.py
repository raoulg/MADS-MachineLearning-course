"""What `Architecture.of` measures of a model: what one image costs it, the FLOPs of its
forward pass and the time that pass takes, and the graph of its blocks."""

import importlib.util
from pathlib import Path
from types import ModuleType

import torch
from loguru import logger
from torch import nn
from vectormesh.components import MoE, SparseMoE
from vectormesh.types import Padded

from hpo.measure import Architecture
from hpo.measure.architecture import MAX_GRAPH_NODES, Graph, Node

P, K, N_EXPERTS, WIDTH = 64, 321, 8, 8


def dense(width: int) -> nn.Module:
    return nn.Sequential(nn.Linear(P, width), nn.GELU(), nn.Linear(width, K))


def test_a_linear_layer_costs_a_multiply_and_an_add_per_weight() -> None:
    arch = Architecture.of(nn.Linear(10, 3), torch.zeros(2, 10))
    assert arch.flops_per_image == 2 * 10 * 3


def test_a_dense_head_counts_both_its_layers() -> None:
    arch = Architecture.of(dense(16), torch.zeros(2, P))
    assert arch.flops_per_image == 2 * (P * 16 + 16 * K)


def test_a_sparse_mixture_counts_its_router_and_the_one_expert_that_ran() -> None:
    torch.manual_seed(0)
    moe = SparseMoE([dense(WIDTH) for _ in range(N_EXPERTS)], P, K, k=1)
    router, expert = 2 * P * N_EXPERTS, 2 * (P * WIDTH + WIDTH * K)
    assert (router, expert) == (1_024, 6_160)
    for example in (torch.zeros(2, P), torch.randn(2, P)):
        assert Architecture.of(moe, example).flops_per_image == router + expert


def test_a_dense_mixture_counts_every_expert() -> None:
    moe = MoE([dense(WIDTH) for _ in range(N_EXPERTS)], P, K)
    arch = Architecture.of(moe, torch.zeros(2, P))
    expert = 2 * (P * WIDTH + WIDTH * K)
    # the softmax-weighted sum of the experts is no matrix product, so it is not counted
    assert arch.flops_per_image == 2 * P * N_EXPERTS + N_EXPERTS * expert


def test_the_latency_is_measured_and_the_mode_restored() -> None:
    model = dense(16).train()
    arch = Architecture.of(model, torch.zeros(2, P))
    assert arch.latency_us is not None and arch.latency_us > 0
    assert model.training


class Two(nn.Module):
    """A model of two streams: one linear layer over both side by side."""

    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(6, 2)

    def forward(self, x: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.head(torch.cat(x, dim=-1))


def test_a_model_with_two_streams_is_timed_on_both() -> None:
    arch = Architecture.of(Two(), (torch.zeros(2, 4), torch.zeros(2, 2)))
    assert arch.flops_per_image == 2 * 6 * 2
    assert arch.latency_us is not None and arch.latency_us > 0


# The graph of the blocks, on lesson 3's design as a student's run traces it.

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
SMALL = {"dim": 384, "height": 16, "breadth": 24, "n_classes": 321}


def designs_of(lesson: str) -> ModuleType:
    # under a name of its own: every lesson's folder has a module designs
    spec = importlib.util.spec_from_file_location(
        f"architecture_{lesson}_designs", NOTEBOOKS / lesson / "exercises/designs.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


LESSON3 = designs_of("3_scaling_and_search")


def mix_of(config: dict) -> nn.Module:
    """Lesson 3's model of `config`, at the sizes of dinov2-small."""
    return LESSON3.mix(LESSON3.Config(**config), **SMALL)


def graph_of(config: dict, grid: bool = False) -> Graph:
    model = mix_of(config)
    example = torch.randn(2, 2, 16, 24) if grid else torch.randn(2, 2, 384)
    return Graph.of(model, example)


def chain(graph: Graph) -> list[str]:
    """The kinds from the input to the output, of a graph that is one chain."""
    after = {edge.source: edge.target for edge in graph.edges}
    assert len(after) == len(graph.edges), "a node feeds two others"
    assert len({edge.target for edge in graph.edges}) == len(graph.edges), "a join"
    kinds = {node.id: node.kind for node in graph.nodes}
    (start,) = [node.id for node in graph.nodes if node.kind == "input"]
    path = [start]
    while path[-1] in after:
        path.append(after[path[-1]])
    assert len(path) == len(graph.nodes), "a node off the chain"
    return [kinds[i] for i in path]


def readers(graph: Graph, node: Node) -> list[Node]:
    by_id = {n.id: n for n in graph.nodes}
    return [by_id[e.target] for e in graph.edges if e.source == node.id]


def the_input(graph: Graph) -> Node:
    (start,) = [node for node in graph.nodes if node.kind == "input"]
    return start


def test_the_plain_head_is_one_chain_from_input_to_output() -> None:
    graph = graph_of({})
    assert chain(graph) == [
        "input",
        "Choose",
        "Flatten",
        "Dense",
        "Projection",
        "output",
    ]
    dense = graph.nodes[3]
    assert (dense.name, dense.input_shapes, dense.output_shape) == (
        "components.2.components.0.components.0",
        [[2, 384]],
        [2, 64],
    )
    assert dense.params == 384 * 64 + 64
    assert dense.attrs == {
        "in_size": 384,
        "out_size": 64,
        "norm": "none",
        "activation": "gelu",
        "dropout": 0.0,
    }


def test_an_operation_on_one_tensor_is_no_node_but_part_of_the_edge() -> None:
    class Pick(nn.Module):
        """A linear layer on row 0 of an image's two vectors."""

        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(384, 8)

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            return self.dense(image[:, [0]].flatten(1))

    # `image[:, rows]` and `.flatten(1)` lie between the input and the Linear: the
    # Linear reads the input, and neither operation is a node
    graph = Graph.of(Pick(), torch.randn(2, 2, 384))
    assert not {node.kind for node in graph.nodes} & {"getitem", "flatten", "view"}
    assert [node.kind for node in readers(graph, the_input(graph))] == ["Linear"]


def test_the_skip_reads_what_the_hidden_block_reads_and_an_add_joins_them() -> None:
    graph = graph_of({"skip": True})
    (flatten,) = [node for node in graph.nodes if node.kind == "Flatten"]
    branches = readers(graph, flatten)
    assert sorted(node.name for node in branches) == [
        "components.2.components.0.module.hidden.components.0",
        "components.2.components.0.module.projection",
    ]
    (add,) = [node for node in graph.nodes if node.kind == "add"]
    assert all(readers(graph, node) == [add] for node in branches)
    assert add.params is None and add.input_shapes == [[2, 64], [2, 64]]
    assert [node.kind for node in readers(graph, add)] == ["Projection"]


def test_a_sparse_mixture_is_one_node_that_counts_all_its_experts() -> None:
    model = mix_of({"moe": True})
    graph = Graph.of(model, torch.randn(2, 2, 384))
    assert chain(graph) == ["input", "Choose", "Flatten", "SparseMoE", "output"]
    moe = graph.nodes[3]
    assert moe.attrs["n_experts"] == 8 and moe.attrs["k"] == 1
    assert moe.params == sum(p.numel() for p in model.parameters())


def test_the_kernel_reads_the_grid_before_the_head() -> None:
    graph = graph_of({"kernel": True}, grid=True)
    assert chain(graph) == [
        "input",
        "Choose",
        "Grid",
        "Conv2D",
        "Activation",
        "Pool2D",
        "Flatten",
        "Dense",
        "Projection",
        "output",
    ]
    conv = graph.nodes[3]
    assert conv.input_shapes == [[2, 1, 16, 24]] and conv.attrs["kernel_size"] == 3


def test_a_model_of_torch_layers_shows_each_layer() -> None:
    graph = Graph.of(dense(16), torch.zeros(2, P))
    assert chain(graph) == ["input", "Linear", "GELU", "Linear", "output"]
    assert graph.nodes[1].attrs == {"in_features": P, "out_features": 16}


def test_a_layer_that_gives_back_what_it_took_leaves_its_input_to_other_readers() -> (
    None
):
    class Branches(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.same = nn.Identity()
            self.layer = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.same(x) + self.layer(x)

    graph = Graph.of(Branches(), torch.zeros(2, 4))
    assert sorted(node.kind for node in readers(graph, the_input(graph))) == [
        "Identity",
        "Linear",
    ]


def test_an_operation_on_the_tensors_of_one_node_is_no_join() -> None:
    class Swish(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Linear(4, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.layer(x)
            return self.head(h * torch.sigmoid(h))

    graph = Graph.of(Swish(), torch.zeros(2, 4))
    assert chain(graph) == ["input", "Linear", "Linear", "output"]


def test_a_shared_mask_draws_no_edge_between_the_streams() -> None:
    # lesson 4: two padded streams with one mask; the regex stream reaches only its own
    # aggregator, not the attention or the aggregator of the chunk stream
    designs = designs_of("4_language")
    mask = torch.tensor([[True] * 5, [True] * 3 + [False] * 2])
    streams = (
        Padded(torch.randn(2, 5, 1024), mask),
        Padded(torch.randn(2, 5, 58), mask),
    )
    model = designs.opinion(
        designs.Config(attention=True, regex=True),
        dim=1024,
        n_patterns=58,
        n_classes=13,
    )
    graph = Graph.of(model, streams)
    chunks, patterns = [node for node in graph.nodes if node.kind == "input"]
    assert (chunks.attrs["stream"], patterns.attrs["stream"]) == (0, 1)
    assert [node.kind for node in readers(graph, patterns)] == ["MaskedMeanAggregator"]
    assert [node.kind for node in readers(graph, chunks)] == ["Projection"]
    (attention,) = [node for node in graph.nodes if node.kind == "Attention"]
    by_id = {node.id: node for node in graph.nodes}
    assert [by_id[e.source].kind for e in graph.edges if e.target == attention.id] == [
        "Projection"
    ]


def test_a_graph_too_large_to_carry_is_left_out_and_its_run_goes_on() -> None:
    class Loop(nn.Module):
        """One small layer, run more times than a graph keeps nodes."""

        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for _ in range(MAX_GRAPH_NODES):
                x = self.layer(x)
            return x

    assert len(Graph.of(Loop(), torch.zeros(2, 4)).nodes) > MAX_GRAPH_NODES
    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING")
    try:
        arch = Architecture.of(Loop(), torch.zeros(2, 4))
    finally:
        logger.remove(sink)
    assert arch.graph is None and arch.layers and arch.signature
    assert any(f"than the {MAX_GRAPH_NODES}" in message for message in warnings)


def test_two_streams_are_two_inputs_and_a_cat_joins_them() -> None:
    graph = Graph.of(Two(), (torch.zeros(2, 4), torch.zeros(2, 2)))
    assert [node.kind for node in graph.nodes] == [
        "input",
        "input",
        "cat",
        "Linear",
        "output",
    ]
    assert [node.attrs for node in graph.nodes[:2]] == [{"stream": 0}, {"stream": 1}]
    edges = [(edge.source, edge.target) for edge in graph.edges]
    assert edges == [(0, 2), (1, 2), (2, 3), (3, 4)]


def test_the_graph_goes_into_architecture_json_and_back() -> None:
    model = mix_of({"skip": True})
    arch = Architecture.of(model, torch.randn(2, 2, 384))
    assert arch.graph is not None
    again = Architecture.model_validate_json(arch.model_dump_json())
    assert again.graph == arch.graph
    # an architecture recorded without a graph still reads
    assert Architecture.model_validate(arch.model_dump(exclude={"graph"})).graph is None


def test_a_model_that_cannot_be_traced_gets_no_graph_and_its_run_goes_on() -> None:
    class Shy(nn.Module):
        """Runs as any model, and refuses while a torch function mode watches it."""

        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if torch._C._is_torch_function_mode_enabled():
                raise RuntimeError("watched")
            return self.layer(x)

    warnings: list[str] = []
    sink = logger.add(warnings.append, level="WARNING")
    try:
        model = Shy().train()
        arch = Architecture.of(model, torch.zeros(2, 4))
    finally:
        logger.remove(sink)
    assert arch.graph is None
    assert arch.flops_per_image == 2 * 4 * 2 and model.training
    assert any("no graph of Shy" in message for message in warnings)
