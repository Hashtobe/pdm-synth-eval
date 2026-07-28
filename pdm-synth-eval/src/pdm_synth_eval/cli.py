from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import yaml

from pdm_synth_eval.core.dataset import load_and_prepare
from pdm_synth_eval.core.framework import evaluate_framework
from pdm_synth_eval.core.report import to_markdown


def _setup_logger(debug: bool) -> logging.Logger:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    return logging.getLogger("pdm-eval")


def _now() -> float:
    return time.perf_counter()


def _log_step(logger: logging.Logger, name: str):
    logger.info("=" * 72)
    logger.info(name)
    logger.info("=" * 72)


def main() -> None:
    p = argparse.ArgumentParser(prog="pdm-eval")
    p.add_argument("--real", required=True, help="Path to real CSV")
    p.add_argument("--synthetic", required=True, help="Path to synthetic CSV")
    p.add_argument("--schema", required=True, help="Path to schema YAML")
    p.add_argument("--usecase", required=True, help="Usecase key in usecases.yaml")
    p.add_argument("--usecases_config", default="config/usecases.yaml")
    p.add_argument("--out", default="results/results.json")
    p.add_argument("--out_md", default=None, help="Optional Markdown report path")

    p.add_argument("--debug", action="store_true", help="Enable verbose debug logging")
    p.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Evaluate only N rows per dataset. How they are drawn: see --sample_mode.",
    )
    p.add_argument(
        "--sample_mode",
        choices=["random", "head"],
        default="random",
        help=(
            "How --nrows is applied. 'random' (default): draw N rows at random from "
            "the full dataset, so both sides are drawn on a comparable basis. "
            "'head': take the first N rows in file order (legacy behaviour) - NOT "
            "representative if a file is sorted, e.g. by id."
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for --sample_mode random.",
    )

    args = p.parse_args()
    logger = _setup_logger(args.debug)

    t0 = _now()
    try:
        _log_step(logger, "0) Environment & paths")
        logger.info(f"Python: {sys.version.split()[0]}")
        logger.info(f"Working dir: {os.getcwd()}")
        logger.info(f"real:      {args.real}")
        logger.info(f"synthetic: {args.synthetic}")
        logger.info(f"schema:    {args.schema}")
        logger.info(f"usecases:  {args.usecases_config}")
        logger.info(f"usecase key: {args.usecase}")
        logger.info(f"out json:  {args.out}")
        logger.info(f"out md:    {args.out_md}")

        real_path = Path(args.real)
        syn_path = Path(args.synthetic)
        schema_path = Path(args.schema)
        usecases_path = Path(args.usecases_config)

        for fp, label in [
            (real_path, "real.csv"),
            (syn_path, "synthetic.csv"),
            (schema_path, "schema.yaml"),
            (usecases_path, "usecases.yaml"),
        ]:
            if not fp.exists():
                raise FileNotFoundError(f"Missing {label}: {fp}")

        _log_step(logger, "1) Load schema + usecases")
        t = _now()
        schema = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
        usecases = yaml.safe_load(usecases_path.read_text(encoding="utf-8"))
        if args.usecase not in usecases:
            raise ValueError(f"Usecase '{args.usecase}' not found in {usecases_path}")
        weights = usecases[args.usecase]
        logger.info(f"Loaded schema keys: {list(schema.keys())}")
        logger.info(f"Usecase weights: {weights}")
        logger.info(f"Step time: {_now() - t:.2f}s")

        _log_step(logger, "2) Read CSVs")
        t = _now()
        if args.nrows is not None and args.sample_mode == "head":
            # Nur zum Nachvollziehen früherer Läufe, nicht repräsentativ.
            logger.warning(
                f"sample_mode=head: taking the FIRST {args.nrows} rows in file order. "
                "If a file is sorted (e.g. by id), this subsample does not represent "
                "its parent dataset and the two sides are not comparable."
            )
            real_df = pd.read_csv(real_path, nrows=args.nrows)
            syn_df = pd.read_csv(syn_path, nrows=args.nrows)
        else:
            real_df = pd.read_csv(real_path)
            syn_df = pd.read_csv(syn_path)
            logger.info(f"full real shape: {real_df.shape}")
            logger.info(f"full syn  shape: {syn_df.shape}")
            if args.nrows is not None:
                n = int(args.nrows)
                if n > len(real_df) or n > len(syn_df):
                    raise ValueError(
                        f"--nrows={n} exceeds available rows "
                        f"(real={len(real_df)}, synthetic={len(syn_df)})."
                    )
                logger.info(
                    f"sample_mode=random: drawing {n} rows per dataset (seed={args.seed})"
                )
                real_df = real_df.sample(n=n, random_state=args.seed).reset_index(drop=True)
                syn_df = syn_df.sample(n=n, random_state=args.seed).reset_index(drop=True)

        logger.info(f"real shape: {real_df.shape}")
        logger.info(f"syn  shape: {syn_df.shape}")
        logger.info(f"Step time: {_now() - t:.2f}s")

        _log_step(logger, "3) Validate required columns")
        t = _now()
        cont = set(schema.get("continuous_features", []) or [])
        cat = set(schema.get("categorical_features", []) or [])
        required = cont | cat

        for k in ["target", "id_column", "time_column", "window_column"]:
            v = schema.get(k)
            if v:
                required.add(v)

        missing_real = sorted([c for c in required if c not in real_df.columns])
        missing_syn = sorted([c for c in required if c not in syn_df.columns])
        if missing_real or missing_syn:
            logger.error("Missing columns detected.")
            if missing_real:
                logger.error(f"Missing in REAL: {missing_real}")
            if missing_syn:
                logger.error(f"Missing in SYN:  {missing_syn}")
            raise ValueError("Schema/CSV mismatch: missing required columns.")
        logger.info("All required columns present.")
        logger.info(f"Step time: {_now() - t:.2f}s")

        _log_step(logger, "4) Preprocess (load_and_prepare)")
        t = _now()
        X_real, X_syn, meta = load_and_prepare(real_df, syn_df, schema)
        logger.info(f"X_real shape: {X_real.shape}")
        logger.info(f"X_syn  shape: {X_syn.shape}")
        if schema.get("target"):
            if getattr(meta, "y_real", None) is not None:
                logger.info(
                    "Target alignment: OK - labels taken from Meta, same row order as features "
                    f"(n={len(meta.y_real)}, classes={sorted(meta.y_real.unique().tolist())})"
                )
            else:
                logger.warning(
                    "Target alignment: labels fall back to the raw input frames. "
                    "Features and labels may be misaligned."
                )
        logger.info(f"Meta: {meta}")
        logger.info(f"Step time: {_now() - t:.2f}s")

        _log_step(logger, "5) Evaluate framework (metrics + aggregation)")
        t = _now()
        result = evaluate_framework(
            real=X_real,
            synthetic=X_syn,
            schema=schema,
            usecase_weights=weights,
            meta=meta,
            raw_real_df=real_df,
            raw_syn_df=syn_df,
        )
        logger.info(f"Total score: {result.get('total_score')}")
        logger.info(f"Module scores: { {k:v.get('score') for k,v in result.get('modules', {}).items()} }")
        logger.info(f"Step time: {_now() - t:.2f}s")

        _log_step(logger, "6) Write outputs")
        t = _now()

        # Herkunft des Laufs in der Ergebnisdatei festhalten.
        result["run_config"] = {
            "real": str(real_path),
            "synthetic": str(syn_path),
            "usecase": args.usecase,
            "n_rows_evaluated": int(len(real_df)),
            "subsampled": args.nrows is not None,
            "sample_mode": args.sample_mode if args.nrows is not None else "full",
            "seed": args.seed if (args.nrows is not None and args.sample_mode == "random") else None,
        }

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        logger.info(f"Wrote JSON: {out_path} ({out_path.stat().st_size} bytes)")

        if args.out_md:
            md_path = Path(args.out_md)
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(to_markdown(result), encoding="utf-8")
            logger.info(f"Wrote MD:   {md_path} ({md_path.stat().st_size} bytes)")

        logger.info(f"Step time: {_now() - t:.2f}s")
        logger.info(f"TOTAL time: {_now() - t0:.2f}s")
        sys.stdout.flush()

    except Exception as e:
        logger.error("Run failed.")
        logger.error(str(e))
        if args.debug:
            traceback.print_exc()
        else:
            logger.error("Re-run with --debug to see a full stack trace.")
        sys.stdout.flush()
        raise


if __name__ == "__main__":
    main()
