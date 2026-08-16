#!/usr/bin/env python3
"""Apply the LB0.89-style graph-repair post-processing to prediction GEFFs.

Wraps the repair helpers extracted from
``biohub-yusuke-lb885-fork.ipynb`` (cell 14): motion relinking, single-frame
gap closing, strict gap-2 recovery, safe-division post-linking, division
geometry filtering, edge-consensus pruning, short-track filtering and
line-fit coordinate smoothing.

Usage:
    uv run python scripts/graph_repair.py \
        --pred-dir predictions/martis/unet_transformer/split_0 \
        --out-dir predictions/martis/unet_transformer_repair/split_0 \
        --data-dir data/train
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl
import tracksdata as td

import vendor_graph_repair as vgr


@dataclass
class RepairConfig:
    """All tunables of the graph-repair pipeline (defaults: exp034 preset)."""

    output_edge_max_um: float = 14.5
    output_enforce_next_frame: bool = True
    output_single_parent_repair: bool = True
    output_single_child_repair: bool = False
    output_prune_isolated: bool = True

    output_motion_relink: bool = True
    motion_relink_tight_um: float = 6.2
    motion_relink_relaxed_um: float = 10.4
    motion_relink_velocity_weight: float = 0.52
    motion_relink_learned_bonus: float = 0.78
    motion_relink_max_frame_nodes: int = 2800

    output_division_geometry_filter: bool = False
    div_parent_max_um: float = 10.5
    div_sister_max_um: float = 8.0
    div_drop_to_single_if_bad: bool = True

    output_gap_close: bool = True
    gap_close_max_gap: int = 1
    gap_close_um: float = 6.2
    gap_close_reuse_existing: bool = True
    gap_close_reuse_um: float = 3.4
    gap_close_max_added_frac: float = 0.052
    gap_close_max_added_abs: int = 2200

    gap_refine_synthetic: bool = True
    gap_refine_win_z: int = 1
    gap_refine_win_yx: int = 3
    gap_refine_max_shift_um: float = 3.1

    output_filter_short_tracks: bool = False
    output_min_track_len: int = 4
    output_keep_division_components: bool = True

    output_linefit_smooth: bool = True
    output_linefit_weight: float = 0.72
    output_linefit_window: int = 2
    output_linefit_max_shift_um: float = 1.55
    output_linefit_max_resid_um: float = 1.15
    output_linefit_guard_radius: int = 1
    output_linefit_skip_gap_edges: bool = True
    output_linefit_guard_branch: bool = True

    output_gap2_recovery: bool = True
    gap2_max_total_um: float = 9.7
    gap2_max_step_um: float = 4.05
    gap2_max_links_frac: float = 0.0032
    gap2_max_links_abs: int = 140
    gap2_require_context: bool = True
    gap2_frame_frac_cap: float = 0.0045

    output_safe_divisions: bool = True
    safe_div_max_um: float = 4.7
    safe_div_sister_max_um: float = 6.85
    safe_div_existing_child_max_um: float = 7.45
    safe_div_frame_frac_cap: float = 0.0072
    safe_div_global_frac_cap: float = 0.00375

    output_edge_consensus_prune: bool = True
    edge_consensus_min_distance_um: float = 8.8
    edge_consensus_min_motion_um: float = 6.2
    edge_consensus_max_learned_prob: float = 0.015
    edge_consensus_max_drop_frac: float = 0.0011
    edge_consensus_max_drop_abs: int = 160
    edge_consensus_protect_branch: bool = True

    @classmethod
    def from_json(cls, path: Path) -> "RepairConfig":
        data = json.loads(path.read_text())
        known = {f.name: f for f in fields(cls)}
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)


def _apply_config(cfg: RepairConfig, data_dir: Path) -> None:
    for f in fields(cfg):
        setattr(vgr, f.name.upper(), getattr(cfg, f.name))
    vgr.TEST_DIR = str(data_dir)


def _graph_to_dicts(
    graph,
) -> tuple[dict[int, dict[str, object]], list[dict[str, object]]]:
    nodes_by_id: dict[int, dict[str, object]] = {}
    for row in graph.node_attrs().iter_rows(named=True):
        node_id = int(row["node_id"])
        nodes_by_id[node_id] = {
            "node_id": node_id,
            "t": int(row["t"]),
            "z": float(row["z"]),
            "y": float(row["y"]),
            "x": float(row["x"]),
        }

    raw_edges: list[dict[str, object]] = []
    for row in graph.edge_attrs().iter_rows(named=True):
        edge_prob = row.get("edge_prob") if hasattr(row, "get") else None
        raw_edges.append(
            {
                "source_id": int(row["source_id"]),
                "target_id": int(row["target_id"]),
                "edge_prob": None if edge_prob is None else float(edge_prob),
            }
        )
    return nodes_by_id, raw_edges


def _save_graph(nodes_by_id: dict[int, dict[str, object]], edges: list[dict[str, object]], out_path: Path) -> None:
    old_to_new = {old: new for new, old in enumerate(sorted(nodes_by_id))}
    graph = td.graph.InMemoryGraph()
    for key in ("z", "y", "x"):
        graph.add_node_attr_key(key, pl.Float64, -999999.0)
    graph.bulk_add_nodes(
        [
            {
                "t": int(node["t"]),
                "z": float(node["z"]),
                "y": float(node["y"]),
                "x": float(node["x"]),
            }
            for node in nodes_by_id.values()
        ]
    )
    if edges:
        graph.add_edge_attr_key("edge_prob", pl.Float64, 0.0)
        graph.add_edge_attr_key("edge_dist", pl.Float64, 0.0)
        graph.bulk_add_edges(
            [
                {
                    "source_id": old_to_new[int(edge["source_id"])],
                    "target_id": old_to_new[int(edge["target_id"])],
                    "edge_prob": float(edge.get("edge_prob") or 0.0),
                    "edge_dist": float(edge.get("distance_um") or 0.0),
                }
                for edge in edges
            ]
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    graph.to_geff(out_path)


def repair_geff(pred_path: Path, out_path: Path, cfg: RepairConfig, data_dir: Path) -> dict[str, int]:
    _apply_config(cfg, data_dir)
    graph = vgr.graph_from_geff(pred_path)
    nodes_by_id, raw_edges = _graph_to_dicts(graph)
    nodes_by_id, edges, stats = vgr.filter_output_graph(
        nodes_by_id, raw_edges, dataset=pred_path.stem
    )
    if not nodes_by_id:
        raise RuntimeError(f"{pred_path.name}: post-processing removed every node")
    _save_graph(nodes_by_id, edges, out_path)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data" / "train",
    )
    parser.add_argument("--config", type=Path, default=None, help="JSON RepairConfig overrides")
    parser.add_argument("--limit", type=int, default=None, help="Only repair the first N geffs")
    args = parser.parse_args()

    cfg = RepairConfig()
    if args.config is not None:
        cfg = RepairConfig.from_json(args.config)

    geffs = sorted(args.pred_dir.glob("*.geff"))
    if args.limit is not None:
        geffs = geffs[: args.limit]

    total: dict[str, int] = {}
    for i, geff in enumerate(geffs, 1):
        out = args.out_dir / geff.name
        stats = repair_geff(geff, out, cfg, args.data_dir)
        for k, v in stats.items():
            total[k] = total.get(k, 0) + (v or 0)
        print(f"[{i}/{len(geffs)}] {geff.stem}: nodes+edges repaired -> {out}", flush=True)

    interesting = [
        "raw_edges",
        "motion_relink_edges",
        "gap_added_nodes",
        "gap2_added_edges",
        "safe_divisions_added",
        "edge_consensus_dropped",
        "pruned_isolated_nodes",
        "linefit_smoothed_nodes",
    ]
    print("\n=== repair summary ===")
    for k in interesting:
        if k in total:
            print(f"{k}: {total[k]}")


if __name__ == "__main__":
    main()
