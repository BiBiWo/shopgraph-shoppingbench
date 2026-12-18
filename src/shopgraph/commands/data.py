"""Task generation, cleaning and training-set preparation."""

from __future__ import annotations

import json
import os
from pathlib import Path

from shopgraph.data.cleaning import clean_taskbank
from shopgraph.data.collection import build_sft_artifacts
from shopgraph.data.constraint_tasks import build_constraint_tasks, build_retrieval_pool
from shopgraph.data.dataset import (
    build_product_seed_dataset,
    build_product_task_splits,
    write_split_manifest,
)
from shopgraph.data.synthesis import (
    ShoppingBenchSynthesisBuilder,
    load_catalog_products,
    retrieval_targets,
    reward_product_ids,
)
from shopgraph.environment.client import ShoppingBenchClient
from shopgraph.evaluation.report import load_jsonl
from shopgraph.training.grpo.data import prepare_grpo_artifacts


def dataset_manifest(args) -> None:
    splits = {}
    for item in args.split:
        if "=" not in item:
            raise SystemExit("--split must use ROLE=JSONL")
        role, raw_path = item.split("=", 1)
        if not role or role in splits:
            raise SystemExit(f"invalid or duplicate split role: {role!r}")
        splits[role] = Path(raw_path)
    manifest = write_split_manifest(splits, args.task_type, Path(args.output))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_sft_data(args) -> None:
    summary = build_sft_artifacts(
        dataset=Path(args.dataset),
        traces=Path(args.traces),
        output_dir=Path(args.output_dir),
        task_type=args.task_type,
        protected_datasets=[Path(path) for path in args.protected_dataset],
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def seed_dataset(args) -> None:
    summary = build_product_seed_dataset(
        documents=Path(args.documents),
        output=Path(args.output),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        limit=args.limit,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def product_splits(args) -> None:
    manifest = build_product_task_splits(
        documents=Path(args.documents),
        output_dir=Path(args.output_dir),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        split_sizes={
            "train": args.train,
            "validation": args.validation,
            "evaluation": args.evaluation,
        },
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def constraint_tasks(args) -> None:
    client = (
        None
        if args.skip_retrieval_check
        else ShoppingBenchClient(args.base_url, timeout=args.search_timeout)
    )
    try:
        summary = build_constraint_tasks(
            documents=Path(args.documents),
            output=Path(args.output),
            protected_datasets=[Path(path) for path in args.protected_dataset],
            difficulty_counts={
                "easy": args.easy,
                "medium": args.medium,
                "hard": args.hard,
            },
            seed=args.seed,
            retriever=client.find_product if client is not None else None,
            search_pages=args.search_pages,
            retrieval_pool=Path(args.retrieval_pool) if args.retrieval_pool else None,
        )
    finally:
        if client is not None:
            client.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def retrieval_pool(args) -> None:
    with ShoppingBenchClient(args.base_url, timeout=args.search_timeout) as client:
        summary = build_retrieval_pool(
            documents=Path(args.documents),
            output=Path(args.output),
            protected_datasets=[Path(path) for path in args.protected_dataset],
            target=args.target,
            seed=args.seed,
            retriever=client.find_product,
            search_pages=args.search_pages,
            workers=args.workers,
            resume=args.resume,
        )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def harden_synthesis(args) -> None:
    if not args.allow_unchecked and not args.documents:
        raise SystemExit("strict harden-synthesis requires --documents")
    client = (
        None
        if args.allow_unchecked
        else ShoppingBenchClient(args.base_url, timeout=args.search_timeout)
    )
    raw_rows = load_jsonl(Path(args.raw))
    target_ids = {product_id for row in raw_rows for product_id in reward_product_ids(row)}
    product_cache = (
        load_catalog_products(Path(args.documents), target_ids) if args.documents else {}
    )

    def lookup(product_id: str) -> dict | None:
        return product_cache.get(product_id)

    def retrieval_check(row: dict) -> tuple[bool, str]:
        for query, target_ids in retrieval_targets(row, args.task_type):
            found = set()
            for page in range(1, args.search_pages + 1):
                found.update(
                    str(result.get("product_id"))
                    for result in client.find_product(query, page)
                    if result.get("product_id") is not None
                )
                if target_ids.issubset(found):
                    break
            if not target_ids.issubset(found):
                return False, "target_not_retrievable"
        if retrieval_targets(row, args.task_type):
            return True, ""
        return False, "target_not_retrievable_from_final_query"

    try:
        builder = ShoppingBenchSynthesisBuilder(
            task_type=args.task_type,
            protected_datasets=[Path(path) for path in args.protected_dataset],
            generator_model=args.generator_model,
            product_lookup=lookup if args.documents else None,
            retrieval_check=retrieval_check if client else None,
            strict=not args.allow_unchecked,
        )
        summary = builder.build(
            raw=Path(args.raw), output_dir=Path(args.output_dir), resume=args.resume
        )
    finally:
        if client is not None:
            client.close()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def clean_taskbank_command(args) -> None:
    inputs = {
        "product": Path(args.product_raw),
        "voucher": Path(args.voucher_raw),
        "shop": Path(args.shop_raw),
    }
    summary = clean_taskbank(
        inputs=inputs,
        documents=Path(args.documents),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        output_dir=Path(args.output_dir),
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def prepare_grpo(args) -> None:
    metadata = prepare_grpo_artifacts(
        dataset=Path(args.dataset),
        trace_files=[Path(path) for path in args.traces],
        output_dir=Path(args.output_dir),
        protected_datasets=[Path(path) for path in args.protected_dataset],
        reward_round=args.reward_round,
        reward_total_rounds=args.reward_total_rounds,
        order_independent=args.order_independent,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


def register(subparsers):
    manifest_command = subparsers.add_parser(
        "dataset-manifest", help="Hash dataset splits and reject task overlap"
    )
    manifest_command.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    manifest_command.add_argument(
        "--split", action="append", required=True, help="Repeat as ROLE=JSONL"
    )
    manifest_command.add_argument("--output", required=True)
    manifest_command.set_defaults(function=dataset_manifest)

    sft_data = subparsers.add_parser(
        "build-sft-data", help="Filter teacher traces and build action-only SFT splits"
    )
    sft_data.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    sft_data.add_argument("--dataset", required=True)
    sft_data.add_argument("--traces", required=True)
    sft_data.add_argument("--output-dir", required=True)
    sft_data.add_argument("--protected-dataset", action="append", default=[])
    sft_data.add_argument("--validation-ratio", type=float, default=0.1)
    sft_data.add_argument("--seed", type=int, default=42)
    sft_data.set_defaults(function=build_sft_data)

    seed = subparsers.add_parser(
        "seed-dataset", help="Build a protected-disjoint product smoke dataset"
    )
    seed.add_argument("--documents", required=True)
    seed.add_argument("--output", required=True)
    seed.add_argument("--protected-dataset", action="append", default=[])
    seed.add_argument("--limit", type=int, default=10)
    seed.set_defaults(function=seed_dataset)

    splits = subparsers.add_parser(
        "build-product-splits", help="Freeze disjoint Product train/validation/evaluation tasks"
    )
    splits.add_argument("--documents", required=True)
    splits.add_argument("--output-dir", required=True)
    splits.add_argument("--protected-dataset", action="append", default=[])
    splits.add_argument("--train", type=int, default=500)
    splits.add_argument("--validation", type=int, default=50)
    splits.add_argument("--evaluation", type=int, default=100)
    splits.add_argument("--seed", type=int, default=42)
    splits.set_defaults(function=product_splits)

    constraints = subparsers.add_parser(
        "build-constraint-tasks",
        help="Build protected-disjoint Product tasks from real catalog constraints",
    )
    constraints.add_argument("--documents", required=True)
    constraints.add_argument("--output", required=True)
    constraints.add_argument("--protected-dataset", action="append", default=[])
    constraints.add_argument("--easy", type=int, default=100)
    constraints.add_argument("--medium", type=int, default=100)
    constraints.add_argument("--hard", type=int, default=100)
    constraints.add_argument("--seed", type=int, default=42)
    constraints.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    constraints.add_argument("--search-pages", type=int, default=2)
    constraints.add_argument("--search-timeout", type=float, default=10)
    constraints.add_argument("--retrieval-pool")
    constraints.add_argument("--skip-retrieval-check", action="store_true")
    constraints.set_defaults(function=constraint_tasks)

    pool = subparsers.add_parser(
        "build-retrieval-pool",
        help="Build a resumable pool of products reachable through ShoppingBench search",
    )
    pool.add_argument("--documents", required=True)
    pool.add_argument("--output", required=True)
    pool.add_argument("--protected-dataset", action="append", default=[])
    pool.add_argument("--target", type=int, default=500)
    pool.add_argument("--seed", type=int, default=42)
    pool.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    pool.add_argument("--search-pages", type=int, default=2)
    pool.add_argument("--search-timeout", type=float, default=30)
    pool.add_argument("--workers", type=int, default=4)
    pool.add_argument("--resume", action="store_true")
    pool.set_defaults(function=retrieval_pool)

    synthesis = subparsers.add_parser(
        "harden-synthesis",
        help="Validate and freeze raw rows emitted by ShoppingBench run_synthesize.py",
    )
    synthesis.add_argument("--raw", required=True)
    synthesis.add_argument("--output-dir", required=True)
    synthesis.add_argument(
        "--task-type", choices=("product", "shop", "voucher", "web"), required=True
    )
    synthesis.add_argument("--generator-model", required=True)
    synthesis.add_argument(
        "--documents",
        help="ShoppingBench documents.jsonl; required by strict Shop/Voucher validation",
    )
    synthesis.add_argument("--protected-dataset", action="append", default=[])
    synthesis.add_argument(
        "--base-url",
        default=os.getenv("SHOPPINGBENCH_BASE_URL", "http://127.0.0.1:5631"),
    )
    synthesis.add_argument("--search-pages", type=int, default=2)
    synthesis.add_argument("--search-timeout", type=float, default=30)
    synthesis.add_argument("--resume", action="store_true")
    synthesis.add_argument(
        "--allow-unchecked",
        action="store_true",
        help="smoke tests only: accept rows without catalog and final-query retrieval checks",
    )
    synthesis.set_defaults(function=harden_synthesis)

    cleaning = subparsers.add_parser(
        "clean-taskbank",
        help="Audit raw Product/Voucher/Shop tasks and write product-disjoint frozen splits",
    )
    cleaning.add_argument("--product-raw", required=True)
    cleaning.add_argument("--voucher-raw", required=True)
    cleaning.add_argument("--shop-raw", required=True)
    cleaning.add_argument("--documents", required=True)
    cleaning.add_argument("--protected-dataset", action="append", default=[])
    cleaning.add_argument("--output-dir", required=True)
    cleaning.add_argument("--seed", type=int, default=42)
    cleaning.set_defaults(function=clean_taskbank_command)

    grpo_data = subparsers.add_parser(
        "prepare-grpo-data", help="Score repeated rollouts and retain reward-varying groups"
    )
    grpo_data.add_argument("--dataset", required=True)
    grpo_data.add_argument("--traces", action="append", required=True)
    grpo_data.add_argument("--output-dir", required=True)
    grpo_data.add_argument("--protected-dataset", action="append", default=[])
    grpo_data.add_argument("--reward-round", type=int, help="One-based curriculum round")
    grpo_data.add_argument("--reward-total-rounds", type=int, help="Planned curriculum rounds")
    grpo_data.add_argument("--order-independent", action="store_true")
    grpo_data.set_defaults(function=prepare_grpo)
