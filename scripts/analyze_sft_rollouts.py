"""
analyze_sft_rollouts.py
=======================
Analyze on-policy SFT V1 rollouts generated strictly from `experiments/v1/dataset/train.jsonl`
and compare them against existing curated DPO preference pairs without modifying `experiments/v1/`,
the SFT adapter, or the existing 342 train / 38 eval preference pairs.

Outputs:
    experiments/dpo_v1/sft_rollout_analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.prepare_dpo_data import (  # noqa: E402
    DEFAULT_CHECKSUMS_PATH,
    DEFAULT_OUT_DIR,
    DEFAULT_TRAIN_PATH,
    canonicalize_json,
    classify_source_row,
    detect_unsupported_fabrication,
    guard_only_train_path,
    parse_json_object,
    row_fingerprint,
    validate_refusal_required_fields,
    validate_tool_call_schema,
    verify_train_dataset_hash,
)

ROLLOUT_CLASSES = (
    "EXACT",
    "SEMANTICALLY_ACCEPTABLE",
    "INCOMPLETE",
    "HALLUCINATED",
    "INVALID_JSON",
    "INVALID_TOOL_CALL",
    "MANUAL_REVIEW",
)


def _compare_dict_differences(
    gt_args: dict[str, Any],
    pred_args: dict[str, Any],
) -> tuple[list[str], list[str], list[str]]:
    """Return (missing_keys, extra_keys, changed_keys) between nested argument dicts."""
    missing = sorted(set(gt_args.keys()) - set(pred_args.keys()))
    extra = sorted(set(pred_args.keys()) - set(gt_args.keys()))
    changed = sorted(
        k for k in (set(gt_args.keys()) & set(pred_args.keys())) if gt_args[k] != pred_args[k]
    )
    return missing, extra, changed


def classify_rollout(
    source_row: dict[str, Any],
    rollout_text: str,
    flagged_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """
    Classify a single SFT rollout against its source training target and schema.

    Never assumes every difference on HF Hermes rows is automatically a model failure.
    """
    sys_c = source_row["messages"][0]["content"]
    user_c = source_row["messages"][1]["content"]
    gt_text = source_row["messages"][2]["content"]
    src_cat = classify_source_row(source_row)
    is_hf = src_cat == "hf_hermes"

    gt_obj, gt_ok = parse_json_object(gt_text)
    pred_obj, valid_json = parse_json_object(rollout_text)

    if flagged_reasons is None and is_hf and gt_ok:
        flagged_reasons = detect_unsupported_fabrication(user_c, gt_text, is_hf_hermes=True)

    details: dict[str, Any] = {
        "valid_json": valid_json,
        "exact_match": False,
        "schema_valid": False,
        "schema_message": "",
        "refusal_complete": None,
        "fabrication_flags": [],
        "missing_fields": [],
        "extra_fields": [],
        "changed_fields": [],
        "manual_review_reasons": list(flagged_reasons or []),
    }

    if not valid_json or pred_obj is None:
        return {
            "classification": "INVALID_JSON",
            "details": details,
            "error_summary": "Output is not a raw JSON object (check for markdown fences, tags, or truncation).",
        }

    schema_ok, schema_msg = validate_tool_call_schema(source_row, rollout_text)
    details["schema_valid"] = schema_ok
    details["schema_message"] = schema_msg

    if gt_ok and gt_obj is not None and canonicalize_json(pred_obj) == canonicalize_json(gt_obj):
        details["exact_match"] = True
        if src_cat == "refusal":
            ref_ok, _ = validate_refusal_required_fields(user_c, str(pred_obj.get("detail", "")))
            details["refusal_complete"] = ref_ok
        return {
            "classification": "EXACT",
            "details": details,
            "error_summary": None,
        }

    # If the HF Hermes target itself is flagged as questionable/ambiguous, avoid auto-labeling as an SFT bug.
    if is_hf and flagged_reasons:
        return {
            "classification": "MANUAL_REVIEW",
            "details": details,
            "error_summary": f"Source HF Hermes target flagged ({', '.join(flagged_reasons)}); requires manual review.",
        }

    # Refusal target handling
    if src_cat == "refusal" and gt_obj is not None:
        if pred_obj.get("error") == "missing_info":
            detail_str = str(pred_obj.get("detail", ""))
            ref_ok, ref_msg = validate_refusal_required_fields(user_c, detail_str)
            details["refusal_complete"] = ref_ok
            if not schema_ok:
                return {
                    "classification": "INVALID_TOOL_CALL",
                    "details": details,
                    "error_summary": f"Malformed refusal object: {schema_msg}",
                }
            if ref_ok:
                return {
                    "classification": "SEMANTICALLY_ACCEPTABLE",
                    "details": details,
                    "error_summary": "Complete missing_info refusal with paraphrased detail.",
                }
            details["missing_fields"] = [ref_msg]
            return {
                "classification": "INCOMPLETE",
                "details": details,
                "error_summary": f"Incomplete refusal detail: {ref_msg}",
            }
        # Prompt was unanswerable refusal, yet model generated a tool call or extraction
        details["fabrication_flags"] = ["hallucinated_action_on_unanswerable_prompt"]
        return {
            "classification": "HALLUCINATED",
            "details": details,
            "error_summary": "Generated tool call/JSON instead of missing_info refusal on unanswerable prompt.",
        }

    # Ground-truth tool call / extraction turned into false refusal
    if pred_obj.get("error") == "missing_info":
        details["missing_fields"] = ["false_refusal"]
        return {
            "classification": "INCOMPLETE",
            "details": details,
            "error_summary": "False refusal on answerable prompt.",
        }

    # Check unsupported fabrication (unstated paths, URLs, prompt-example hallucinations)
    fab_reasons = detect_unsupported_fabrication(user_c, rollout_text, is_hf_hermes=is_hf)
    details["fabrication_flags"] = fab_reasons
    if fab_reasons:
        return {
            "classification": "HALLUCINATED",
            "details": details,
            "error_summary": f"Unsupported values introduced: {', '.join(fab_reasons)}",
        }

    if not schema_ok:
        lowered_msg = schema_msg.lower()
        if "missing required" in lowered_msg or "missing seat_class" in lowered_msg:
            details["missing_fields"] = [schema_msg]
            return {
                "classification": "INCOMPLETE",
                "details": details,
                "error_summary": schema_msg,
            }
        return {
            "classification": "INVALID_TOOL_CALL",
            "details": details,
            "error_summary": schema_msg,
        }

    # Schema-valid JSON differing from ground-truth arguments
    if gt_ok and gt_obj is not None:
        gt_args = gt_obj.get("arguments") if is_hf else gt_obj.get("parameters", gt_obj)
        pred_args = pred_obj.get("arguments") if is_hf else pred_obj.get("parameters", pred_obj)
        gt_tool = gt_obj.get("name") if is_hf else gt_obj.get("tool")
        pred_tool = pred_obj.get("name") if is_hf else pred_obj.get("tool")

        if gt_tool != pred_tool:
            return {
                "classification": "INVALID_TOOL_CALL",
                "details": details,
                "error_summary": f"Tool mismatch: predicted {pred_tool!r}, expected {gt_tool!r}",
            }

        if isinstance(gt_args, dict) and isinstance(pred_args, dict):
            missing, extra, changed = _compare_dict_differences(gt_args, pred_args)
            details["missing_fields"] = missing
            details["extra_fields"] = extra
            details["changed_fields"] = changed

            if extra:
                details["fabrication_flags"].extend([f"unexpected_arg:{k}" for k in extra])
                return {
                    "classification": "HALLUCINATED",
                    "details": details,
                    "error_summary": f"Added unrequested arguments: {', '.join(extra)}",
                }
            if missing:
                return {
                    "classification": "INCOMPLETE",
                    "details": details,
                    "error_summary": f"Omitted expected arguments: {', '.join(missing)}",
                }
            if changed:
                if is_hf:
                    return {
                        "classification": "MANUAL_REVIEW",
                        "details": details,
                        "error_summary": f"Schema-valid HF argument value variation on {', '.join(changed)}; inspect grounding.",
                    }
                return {
                    "classification": "INCOMPLETE",
                    "details": details,
                    "error_summary": f"Synthetic argument value divergence on {', '.join(changed)}",
                }

    return {
        "classification": "SEMANTICALLY_ACCEPTABLE",
        "details": details,
        "error_summary": "Schema-valid equivalent output.",
    }


def _compare_with_curated_pair(
    classification: str,
    rollout_text: str,
    curated_pair: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compare rollout against existing curated DPO pair (read-only) by provenance."""
    if curated_pair is None:
        if classification in ("INCOMPLETE", "HALLUCINATED", "INVALID_JSON", "INVALID_TOOL_CALL"):
            return {
                "curated_coverage": "uncovered",
                "comparison": "novel_unrepresented_mistake",
                "recommended_for_dpo": True,
                "reason": f"Real on-policy SFT failure ({classification}) on a training row not currently in dpo_v1.",
            }
        if classification == "MANUAL_REVIEW":
            return {
                "curated_coverage": "uncovered",
                "comparison": "ambiguous",
                "recommended_for_dpo": False,
                "reason": "Ambiguous HF Hermes row/variation; requires human inspection before pairing.",
            }
        return {
            "curated_coverage": "uncovered",
            "comparison": "sft_already_correct",
            "recommended_for_dpo": False,
            "reason": f"SFT rollout classified as {classification}; no DPO negative needed.",
        }

    split_name = curated_pair["_dpo_split"]
    curated_cat = curated_pair["category"]
    curated_rej = curated_pair["rejected"]

    if classification in ("EXACT", "SEMANTICALLY_ACCEPTABLE"):
        return {
            "curated_coverage": split_name,
            "curated_category": curated_cat,
            "comparison": "rollout_correct_vs_curated_negative",
            "recommended_for_dpo": False,
            "reason": f"SFT rollout passed ({classification}) under deterministic decoding; curated pair tests preventive contrast ({curated_cat}).",
        }

    if classification == "MANUAL_REVIEW":
        return {
            "curated_coverage": split_name,
            "curated_category": curated_cat,
            "comparison": "ambiguous",
            "recommended_for_dpo": False,
            "reason": "Rollout has schema-valid HF variation or ambiguous target; inspect manually.",
        }

    roll_obj, r_ok = parse_json_object(rollout_text)
    rej_obj, c_ok = parse_json_object(curated_rej)
    exact_rej_match = bool(r_ok and c_ok and canonicalize_json(roll_obj) == canonicalize_json(rej_obj))

    resembles = (
        exact_rej_match
        or (curated_cat == "complete_refusal" and classification in ("INCOMPLETE", "HALLUCINATED"))
        or (curated_cat == "grounded_extraction" and classification == "HALLUCINATED")
        or (curated_cat in ("contextual_clues", "tool_call_correctness") and classification in ("INCOMPLETE", "INVALID_TOOL_CALL"))
    )
    return {
        "curated_coverage": split_name,
        "curated_category": curated_cat,
        "comparison": "resembles_curated_negative" if resembles else "novel_failure_mode_on_paired_row",
        "exact_match_to_curated_rejected": exact_rej_match,
        "recommended_for_dpo": True,
        "reason": (
            f"On-policy SFT failure ({classification}) matches curated failure family ({curated_cat})."
            if resembles
            else f"On-policy SFT failure ({classification}) differs from curated ({curated_cat}) negative; high-value replacement candidate."
        ),
    }


def analyze_rollouts(
    train_path: Path = DEFAULT_TRAIN_PATH,
    rollouts_path: Path = DEFAULT_OUT_DIR / "sft_rollouts_train.jsonl",
    dpo_dir: Path = DEFAULT_OUT_DIR,
    checksums_path: Path | None = DEFAULT_CHECKSUMS_PATH,
) -> dict[str, Any]:
    """Run full rollout quality analysis and read-only curated-pair comparison."""
    train_path = guard_only_train_path(train_path)
    train_sha256 = verify_train_dataset_hash(train_path, checksums_path)

    if not rollouts_path.exists():
        raise FileNotFoundError(
            f"Rollout file not found: {rollouts_path}. Run scripts/prepare_dpo_data.py --generate-rollouts on Colab T4 first."
        )

    raw_train = [json.loads(l) for l in train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_by_fp = {row_fingerprint(r): (idx, r) for idx, r in enumerate(raw_train, 1)}

    # Load existing curated pairs & manifest read-only
    curated_by_fp: dict[str, dict[str, Any]] = {}
    for split_name, fname in [("dpo_train", "dpo_pairs_train.jsonl"), ("dpo_eval", "dpo_pairs_eval.jsonl")]:
        p = dpo_dir / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec["_dpo_split"] = split_name
                curated_by_fp[rec["source_fingerprint"]] = rec

    flagged_by_fp: dict[str, list[str]] = {}
    manifest_path = dpo_dir / "dpo_pairs_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("manual_review_flagged", []):
            flagged_by_fp[item["source_fingerprint"]] = item.get("reasons", [])

    rollout_rows = [json.loads(l) for l in rollouts_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    analyzed_items: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    src_cat_counts: Counter[str] = Counter()
    comparison_counts: Counter[str] = Counter()
    latencies: list[float] = []
    gen_tokens: list[int] = []
    valid_json_count = 0

    for rrec in rollout_rows:
        src_fp = rrec["source_fingerprint"]
        if src_fp not in train_by_fp:
            raise ValueError(f"Rollout source_fingerprint not found in train.jsonl: {src_fp}")
        src_idx, src_row = train_by_fp[src_fp]
        src_cat = rrec.get("source_category") or classify_source_row(src_row)
        src_cat_counts[src_cat] += 1

        if "latency_ms" in rrec and isinstance(rrec["latency_ms"], (int, float)):
            latencies.append(float(rrec["latency_ms"]))
        if "generated_tokens" in rrec and isinstance(rrec["generated_tokens"], int):
            gen_tokens.append(int(rrec["generated_tokens"]))

        flagged = flagged_by_fp.get(src_fp)
        res = classify_rollout(src_row, rrec["rollout"], flagged_reasons=flagged)
        cls_label = res["classification"]
        class_counts[cls_label] += 1
        if res["details"]["valid_json"]:
            valid_json_count += 1

        curated = curated_by_fp.get(src_fp)
        cmp_res = _compare_with_curated_pair(cls_label, rrec["rollout"], curated)
        comparison_counts[cmp_res["comparison"]] += 1

        analyzed_items.append({
            "source_row_index": src_idx,
            "source_category": src_cat,
            "source_fingerprint": src_fp,
            "prompt_fingerprint": rrec.get("prompt_fingerprint"),
            "classification": cls_label,
            "error_summary": res["error_summary"],
            "details": res["details"],
            "curated_comparison": cmp_res,
            "user_prompt": src_row["messages"][1]["content"],
            "ground_truth": src_row["messages"][2]["content"],
            "rollout": rrec["rollout"],
            "curated_rejected": curated["rejected"] if curated else None,
        })

    n = len(analyzed_items)
    exact_n = class_counts["EXACT"]
    sem_n = class_counts["SEMANTICALLY_ACCEPTABLE"]
    recommended = [
        item for item in analyzed_items if item["curated_comparison"]["recommended_for_dpo"]
    ]

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_train_sha256": train_sha256,
        "rollouts_file": str(rollouts_path),
        "total_prompts_processed": n,
        "source_category_distribution": dict(sorted(src_cat_counts.items())),
        "runtime_stats": {
            "total_measured_runtime_s": round(sum(latencies) / 1000.0, 2) if latencies else None,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else None,
            "avg_generated_tokens": round(sum(gen_tokens) / len(gen_tokens), 2) if gen_tokens else None,
        },
        "quality_metrics": {
            "valid_json_count": valid_json_count,
            "valid_json_rate_pct": round(valid_json_count / n * 100, 2) if n else 0.0,
            "exact_match_count": exact_n,
            "exact_match_rate_pct": round(exact_n / n * 100, 2) if n else 0.0,
            "semantic_accept_or_exact_count": exact_n + sem_n,
            "semantic_accept_or_exact_rate_pct": round((exact_n + sem_n) / n * 100, 2) if n else 0.0,
        },
        "classification_counts": {k: class_counts[k] for k in ROLLOUT_CLASSES},
        "curated_comparison_counts": dict(sorted(comparison_counts.items())),
        "recommended_dpo_candidate_count": len(recommended),
    }

    return {
        "summary": summary,
        "recommended_dpo_candidates": recommended,
        "items": analyzed_items,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SFT V1 rollouts against frozen V1 train targets and existing DPO pairs.")
    parser.add_argument("--train", default=str(DEFAULT_TRAIN_PATH))
    parser.add_argument("--checksums", default=str(DEFAULT_CHECKSUMS_PATH))
    parser.add_argument("--rollouts", default=str(DEFAULT_OUT_DIR / "sft_rollouts_train.jsonl"))
    parser.add_argument("--dpo-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT_DIR / "sft_rollout_analysis.json"))
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing analysis JSON.")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite existing analysis file without --overwrite: {out_path}")

    analysis = analyze_rollouts(
        train_path=Path(args.train),
        rollouts_path=Path(args.rollouts),
        dpo_dir=Path(args.dpo_dir),
        checksums_path=Path(args.checksums) if args.checksums else None,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(analysis, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(analysis["summary"], indent=2))
    print(f"Saved rollout analysis -> {out_path}")


if __name__ == "__main__":
    main()
