#!/usr/bin/env python3
"""Thin CLI for offline causal connected-mesh derivation, PBR/COLMAP export, and 3D evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from embodied_navigation.common.runtime_io import atomic_write_json  # noqa: E402
from embodied_navigation.localization_mapping.semantic_mapping import (  # noqa: E402
    CausalMemoryLedger,
    HybridSceneStore,
    TwoDGSComparisonRunner,
    derive_connected_meshes_from_memory,
    export_colmap_dataset,
    export_pbr_asset_bundle,
    run_offline_recon_smoke,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline 3D connected-mesh derivation, PBR/COLMAP export, and geometric eval"
    )
    parser.add_argument("--smoke", action="store_true", help="Run synthetic CPU end-to-end smoke benchmark")
    parser.add_argument("--ledger-json", type=Path, default=None, help="Path to CausalMemoryLedger JSON")
    parser.add_argument("--hybrid-store-dir", type=Path, default=None, help="Optional HybridSceneStore directory")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for exported assets/reports")
    parser.add_argument("--as-of-ns", type=int, default=None, help="Strict causal prefix timestamp cutoff (ns)")
    parser.add_argument("--pose-revision", type=int, default=None, help="Strict pose revision cap")
    parser.add_argument("--base-dir", type=Path, default=None, help="Base dir for relative depth/RGB references")
    parser.add_argument("--export-pbr", action="store_true", help="Export PBR OBJ/MTL/textures/USDA bundle")
    parser.add_argument("--export-colmap", action="store_true", help="Export COLMAP sparse text dataset")
    parser.add_argument("--twodgs-backend", choices=("2dgs", "pgsr"), default="2dgs", help="2DGS/PGSR runner backend")
    args = parser.parse_args(argv)

    if args.smoke:
        if args.output_dir is not None:
            report = run_offline_recon_smoke(args.output_dir)
        else:
            with tempfile.TemporaryDirectory(prefix="offline_recon_smoke_") as tmp:
                report = run_offline_recon_smoke(Path(tmp))
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if (report["chamfer_improved"] and report["intrusion_improved"]) else 1

    if args.ledger_json is None or args.output_dir is None:
        parser.error("--ledger-json and --output-dir are required unless --smoke is set")

    ledger = CausalMemoryLedger.load(args.ledger_json)
    store = HybridSceneStore.load(args.hybrid_store_dir) if args.hybrid_store_dir is not None else None
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scene = derive_connected_meshes_from_memory(
        ledger,
        store,
        as_of_ns=args.as_of_ns,
        pose_revision=args.pose_revision,
        base_dir=args.base_dir,
    )
    derived_manifest = scene.export_meshes(out_dir / "derived_meshes")
    summary: dict[str, object] = {
        "derived_entities": len(scene.entities),
        "derived_manifest_rel": str(derived_manifest.relative_to(out_dir)),
    }

    if args.export_pbr:
        pbr_manifest = export_pbr_asset_bundle(scene, out_dir / "pbr_bundle")
        summary["pbr_manifest_rel"] = str(pbr_manifest.relative_to(out_dir))

    if args.export_colmap:
        colmap_info = export_colmap_dataset(
            ledger,
            out_dir / "colmap_dataset",
            as_of_ns=args.as_of_ns,
            pose_revision=args.pose_revision,
            base_dir=args.base_dir,
            copy_images=True,
            occlusion_mesh=scene,
        )
        runner = TwoDGSComparisonRunner(backend=args.twodgs_backend, vram_budget_gb=16.0, serial_only=True)
        summary["colmap"] = colmap_info
        summary["twodgs_plan"] = runner.run(
            colmap_dir=out_dir / "colmap_dataset",
            output_dir=out_dir / f"{args.twodgs_backend}_out",
            dry_run=True,
        )

    atomic_write_json(out_dir / "offline_recon_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
