"""Bonus S2: so ablation `online_sampling` (GRPO + Dynamic Sampling) với GRPO gốc, cùng seed 22.

Nguồn:
  results/own/grpo_log.jsonl, results/own/manifest.json                 (GRPO gốc)
  results/abl_online_sampling/grpo_log.jsonl, .../manifest.json          (ablation)

Chạy: .venv/bin/python submission/stretch/s2_ablation_compare.py
Ghi: submission/stretch/s2_ablation.json
"""

import json
from pathlib import Path
from statistics import mean

RUNS = {"grpo": Path("results/own"), "grpo+online_sampling": Path("results/abl_online_sampling")}
METRICS = ("frac_reward_zero_std", "completions/clipped_ratio", "entropy", "clip_ratio/region_mean",
           "correctness", "completions/mean_length")
OUT = Path("submission/stretch/s2_ablation.json")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def config_diff(a, b):
    keys = sorted(set(a) | set(b))
    return {k: [a.get(k), b.get(k)] for k in keys if a.get(k) != b.get(k)}


def ds_counts(events):
    """Đếm nhóm từ kế hoạch DynamicSampler đã ghi trong manifest (`train.grpo.dynamic_sampling`)."""
    generated = sum(e["groups_generated"] for e in events)
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    return {
        "rollout_batches": len(events),
        "rounds_total": sum(e["rounds"] for e in events),
        "batches_needing_extra_rounds": sum(1 for e in events if e["rounds"] > 1),
        "groups_needed": sum(e["need"] for e in events),
        "groups_generated": generated,
        "groups_kept_signal": kept,
        "groups_filled_zero_std": filled,
        "groups_dropped": generated - kept - filled,
        "batches_with_fill": sum(1 for e in events if e["filled"]),
        "mean_signal_rate": mean(e["signal_rate"] for e in events),
    }


def rollout_groups(path, used_groups):
    """Đếm nhóm sinh ra trong file rollout (khóa generation, group) và tỷ lệ nhóm có tín hiệu trong batch train.

    Với run có Dynamic Sampling, log từng step của TRL lấy trung bình qua các vòng sinh,
    nên đếm lại trực tiếp từ rollout cho số chính xác.
    """
    groups = {}
    for row in read_jsonl(path):
        groups.setdefault((row["generation"], row["group"]), []).append(row["reward"])
    zero = sum(1 for rewards in groups.values() if max(rewards) - min(rewards) <= 1e-6)
    signal = len(groups) - zero
    return {"groups_generated": len(groups), "zero_std_generated": zero, "signal_generated": signal,
            "zero_std_frac_generated": zero / len(groups),
            "signal_groups_in_train_batches": min(signal, used_groups),
            "signal_share_of_train_batches": min(signal, used_groups) / used_groups}


def summarize(name, run_dir):
    logs = read_jsonl(run_dir / "grpo_log.jsonl")
    train = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["train"]["grpo"]
    fresh = [r for r in logs if not r["rollout_reused"]]
    reused = [r for r in logs if r["rollout_reused"]]

    def avg(rows, key):
        values = [r[key] for r in rows if r.get(key) is not None]
        return mean(values) if values else None

    at_steps = {step: {k: next(r for r in logs if r["step"] == step).get(k) for k in METRICS}
                for step in (1, 21, 41, 59)}
    return {
        "name": name,
        "seed": train["seed"],
        "data_sha256": train["data_sha256"],
        "wall_seconds": train["wall_seconds"],
        "generations": train["generations"],
        "first5": train["first5"],
        "last5": train["last5"],
        "fresh_steps_mean": {k: avg(fresh, k) for k in METRICS},
        "reused_steps_mean_clip_region": avg(reused, "clip_ratio/region_mean"),
        "fresh_step_seconds": avg(fresh, "step_time"),
        "zero_grad_steps": [r["step"] for r in logs if r.get("grad_norm") == 0.0],
        "at_steps": at_steps,
        "rollout_groups": rollout_groups(run_dir / "grpo_rollouts.jsonl", 4 * len(fresh)),
        "zero_grad_rollouts": sum(1 for r in fresh if r.get("grad_norm") == 0.0),
        "dynamic_sampling": ds_counts(train["dynamic_sampling"]) if train.get("dynamic_sampling") else None,
        "_config": train["config"],
    }


def main():
    base, abl = (summarize(name, path) for name, path in RUNS.items())
    diff = config_diff(base.pop("_config"), abl.pop("_config"))
    result = {"config_diff_grpo_vs_ablation": diff, "runs": [base, abl]}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
