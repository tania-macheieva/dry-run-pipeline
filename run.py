import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import run_pipeline
from src.config import Config


def main():
    ap = argparse.ArgumentParser(
        description="Data Project — Variant 13 (dry-run support)"
    )
    ap.add_argument("--config", required=True, help="Path to config.yaml")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Override config: run only load+report, skip training (Variant 13)",
    )
    args = ap.parse_args()

    if args.dry_run:
        import yaml
        cfg_path = Path(args.config)
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        data["dry_run"] = True
        tmp_cfg = cfg_path.parent / "_tmp_dry_run_config.yaml"
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            yaml.dump(data, f, allow_unicode=True)
        run_pipeline(str(tmp_cfg))
        tmp_cfg.unlink(missing_ok=True)
    else:
        run_pipeline(args.config)


if __name__ == "__main__":
    main()
