# mypy: allow-untyped-defs
"""
Shape-aware choice of the CK-Tile GEMM instances offered to autotuning.

Every instance autotuning measures has to be compiled first, so the number of
instances offered sets the cost of a cold compile. This module orders the
instance families by how fast a model fitted to measurements expects them to be
for one (M, N, K), and keeps the first few.

A family is an instance without its padding flags. The flags follow from the
shape, so they are resolved here instead of being ranked. kBatch is a runtime
argument that needs no extra build, so it is left to autotuning.

Nothing here imports the template: an instance is any object with the fields of
CKTileGemmOperation, which keeps the module usable by the offline trainer.
"""

import functools
import hashlib
import json
import logging
import math
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any


log = logging.getLogger(__name__)

MODEL_VERSION = 1


@dataclass(frozen=True)
class SelectionRequest:
    """What a policy may look at. All dimensions are concrete."""

    arch: str
    dtype: str
    layout: str
    M: int
    N: int
    K: int


def family_id(op) -> str:
    return f"{op.pipeline}-{op.scheduler}-{op.epilogue}-{op.tile_m}x{op.tile_n}x{op.tile_k}"


def descriptor_id(op) -> str:
    """Names one build. Unlike op.name(), it tells padding variants apart."""
    return f"{family_id(op)}-p" + "".join(
        "1" if flag == "true" else "0"
        for flag in (op.m_is_padded, op.n_is_padded, op.k_is_padded)
    )


def catalog_hash(families: Iterable[str]) -> str:
    """Identifies the set of families a model was fitted on."""
    return hashlib.sha256("\n".join(sorted(set(families))).encode()).hexdigest()[:16]


# Shape features, shared with the trainer so that a fitted threshold or
# coefficient means the same thing on both sides.
SHAPE_FEATURES: dict[str, Callable[[int, int, int], float]] = {
    "log_m": lambda m, n, k: math.log2(m),
    "log_n": lambda m, n, k: math.log2(n),
    "log_k": lambda m, n, k: math.log2(k),
    "log_mn": lambda m, n, k: math.log2(m * n),
    "log_mnk": lambda m, n, k: math.log2(m * n * k),
    "log_m_over_n": lambda m, n, k: math.log2(m / n),
    "log_k2_over_mn": lambda m, n, k: math.log2(k * k / (m * n)),
    "log_min_mn": lambda m, n, k: math.log2(min(m, n)),
}


def cost_features(tile: Sequence[int], m: int, n: int, k: int) -> list[float]:
    """Regressors for the log time of one family with block tile `tile`."""
    tile_m, tile_n, tile_k = tile
    blocks = math.ceil(m / tile_m) * math.ceil(n / tile_n)
    steps = math.ceil(k / tile_k)
    waste = blocks * tile_m * tile_n / (m * n)
    log_blocks = math.log2(blocks)
    log_steps = math.log2(steps)
    return [
        1.0,
        log_blocks,
        log_steps,
        log_blocks * log_blocks,
        log_steps * log_steps,
        log_blocks * log_steps,
        math.log2(waste),
    ]


def _rank_fixed(entry, req: SelectionRequest) -> list[str]:
    return list(entry["fixed"])


def _rank_tree(entry, req: SelectionRequest) -> list[str]:
    node = entry["tree"]
    while "rank" not in node:
        value = SHAPE_FEATURES[node["feature"]](req.M, req.N, req.K)
        node = node["left"] if value <= node["threshold"] else node["right"]
    return list(node["rank"])


def _rank_table(entry, req: SelectionRequest) -> list[str]:
    """Mean slowdown over the nearest measured shapes, closer ones weighing more."""
    table = entry["table"]
    here = [math.log2(d) for d in (req.M, req.N, req.K)]
    near = sorted(
        (math.dist(here, [math.log2(d) for d in row["shape"]]), i)
        for i, row in enumerate(table["rows"])
    )[: table["neighbours"]]
    score = dict.fromkeys(table["families"], 0.0)
    for distance, i in near:
        for family, slowdown in zip(table["families"], table["rows"][i]["slowdown"]):
            score[family] += slowdown / (distance + 0.25)
    return sorted(score, key=lambda f: (score[f], f))


def _rank_cost(entry, req: SelectionRequest) -> list[str]:
    score = {}
    for family, coefficients in entry["cost"].items():
        tile = [int(t) for t in family.rsplit("-", 1)[1].split("x")]
        features = cost_features(tile, req.M, req.N, req.K)
        score[family] = sum(c * x for c, x in zip(coefficients, features, strict=True))
    return sorted(score, key=lambda f: (score[f], f))


# Each returns family ids, best first. The order may be partial and may name
# families that cannot serve the request; select() deals with both.
POLICIES: dict[str, Callable[[Any, SelectionRequest], list[str]]] = {
    "fixed": _rank_fixed,
    "tree": _rank_tree,
    # The tree, with a slot reserved in select().
    "tree_anchor": _rank_tree,
    "table": _rank_table,
    "cost": _rank_cost,
}


@functools.cache
def _load_model(path: str, mtime_ns: int) -> dict[tuple[str, str, str], Any]:
    with open(path) as f:
        model = json.load(f)
    if model.get("version") != MODEL_VERSION:
        raise ValueError(
            f"{path}: selection model version {model.get('version')}, "
            f"expected {MODEL_VERSION}"
        )
    return {(e["arch"], e["dtype"], e["layout"]): e for e in model["entries"]}


def load_model(path: str) -> dict[tuple[str, str, str], Any]:
    return _load_model(path, os.stat(path).st_mtime_ns)


def _padding_order(op, pad_mode: str):
    """Sort key: the padding variant to build comes first.

    "exact" pads only what the shape needs. "shared" pads everything, so that
    all shapes use one build per family.
    """
    flags = [f == "true" for f in (op.n_is_padded, op.k_is_padded, op.m_is_padded)]
    padded = sum(flags)
    return (-padded if pad_mode == "shared" else padded, flags)


def pick(
    ops: Sequence[Any],
    ranked: Sequence[str],
    budget: int,
    pad_mode: str = "exact",
    reserve: Sequence[str] = (),
) -> list[Any]:
    """At most `budget` of the eligible `ops`, one per family, in ranked order.

    With a `reserve`, the last slot of a budget of two or more goes to its first
    eligible family not already chosen. Slots the ranking leaves open go to the
    pipeline and epilogue combinations that are represented least.
    """
    families: dict[str, list[Any]] = {}
    for op in ops:
        families.setdefault(family_id(op), []).append(op)
    chosen = [f for f in dict.fromkeys(ranked) if f in families][:budget]
    if reserve and budget > 1:
        head = chosen[: budget - 1]
        anchor = [f for f in reserve if f in families and f not in head][:1]
        chosen = (head + anchor + chosen[budget - 1 :])[:budget]
    rest = [f for f in families if f not in chosen]
    while rest and len(chosen) < budget:
        used = [(families[f][0].pipeline, families[f][0].epilogue) for f in chosen]
        extra = min(
            rest,
            key=lambda f: used.count(
                (families[f][0].pipeline, families[f][0].epilogue)
            ),
        )
        chosen.append(extra)
        rest.remove(extra)
    return [
        min(families[f], key=lambda op: _padding_order(op, pad_mode)) for f in chosen
    ]


def select(
    ops: Sequence[Any],
    catalog: Iterable[str],
    req: SelectionRequest,
    policy: str,
    budget: int,
    model_path: str | None,
) -> list[Any] | None:
    """The instances to offer for `req`, or None when the model does not cover it.

    `ops` are the instances that can serve the request and `catalog` the
    families enumerated for its architecture, eligible or not.
    """
    if policy not in POLICIES:
        raise ValueError(
            f"Unknown CK-Tile selection policy {policy!r}, "
            f"expected one of {['off', *POLICIES]}"
        )
    if budget < 1:
        raise ValueError(f"CK-Tile selection budget must be positive, got {budget}")
    if model_path is None:
        log.debug("no ck tile selection model configured")
        return None
    entry = load_model(model_path).get((req.arch, req.dtype, req.layout))
    if entry is None:
        log.debug("ck tile selection model has no entry for %s", req)
        return None
    if entry["catalog"] != catalog_hash(catalog):
        log.warning(
            "The CK-Tile selection model %s was fitted on a different set of "
            "instances for %s %s %s; ignoring it",
            model_path,
            req.arch,
            req.dtype,
            req.layout,
        )
        return None
    return pick(
        ops,
        POLICIES[policy](entry, req),
        budget,
        entry.get("pad_mode", "exact"),
        # The best shape-independent family bounds the loss on a shape the tree
        # sends to the wrong leaf.
        reserve=entry["fixed"] if policy == "tree_anchor" else (),
    )
