#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.rwif4_bridge import export_rwif4_bank


def main() -> None:
    parser = argparse.ArgumentParser(description="Export float16 GEMM bank from RWIF4LAT")
    parser.add_argument("--lattice", required=True, help="Path to RWIF4 lattice file")
    parser.add_argument("--out-bank", required=True, help="Output .npy path")
    parser.add_argument("--out-meta", required=True, help="Output .meta.json path")
    parser.add_argument("--top-k", type=int, default=1024)
    parser.add_argument("--max-solids", type=int, default=0)
    args = parser.parse_args()

    stats = export_rwif4_bank(
        lattice_path=args.lattice,
        out_bank_path=args.out_bank,
        out_meta_path=args.out_meta,
        top_k=args.top_k,
        max_solids=(None if args.max_solids <= 0 else args.max_solids),
    )
    print(json.dumps(stats, indent=2))
    print(f"Saved bank: {Path(args.out_bank).resolve()}")
    print(f"Saved meta: {Path(args.out_meta).resolve()}")


if __name__ == "__main__":
    main()
