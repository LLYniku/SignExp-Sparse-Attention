#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import time
from pathlib import Path


RUN_ID = "phase3g_eos_standard_remaining14_3model_4alg_gpu6_20260620"
PYTHON_BIN = os.environ.get("PYTHON_BIN", "/tmp/retroinfer-venv-ssp/bin/python")
GPU = "6"
DATASETS = [
    "narrativeqa",
    "multifieldqa_en",
    "2wikimqa",
    "musique",
    "gov_report",
    "qmsum",
    "multi_news",
    "trec",
    "triviaqa",
    "samsum",
    "passage_count",
    "passage_retrieval_en",
    "lcc",
    "repobench-p",
]
MODELS = ["llama-3.1-8b", "llama-3-8b-1048k", "qwen2.5-7b"]
METHODS = {
    "full_attention": {
        "attn_type": "Full_Flash_Attn",
        "extra": [],
    },
    "signexp_shared": {
        "attn_type": "SignExpGlobalSink4CompOptimized",
        "extra": [
            "--retrieval_budget",
            "0.018",
            "--signexp_keep_bits",
            "2",
            "--signexp_gen_keep",
            "1024",
            "--retro_default_budget_match",
        ],
    },
    "quest": {
        "attn_type": "QuestNativeLikeLastPage",
        "extra": [
            "--retrieval_budget",
            "0.018",
            "--quest_chunk_size",
            "16",
            "--quest_gen_keep",
            "1024",
            "--retro_default_budget_match",
        ],
    },
    "retro_est": {
        "attn_type": "RetroInfer",
        "extra": [
            "--retrieval_budget",
            "0.018",
            "--estimation_budget",
            "0.232",
            "--force_sparse_short_input",
        ],
    },
}


def append_command_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(text)
        if not text.endswith("\n"):
            f.write("\n")


def run_shell(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path, command_log: Path) -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    append_command_log(
        command_log,
        "\n## Command\n\n"
        f"- started: `{started}`\n"
        f"- cwd: `{cwd}`\n"
        f"- CUDA_VISIBLE_DEVICES: `{env.get('CUDA_VISIBLE_DEVICES', '')}`\n"
        f"- log: `{log_path}`\n\n"
        "```bash\n"
        + " ".join(cmd)
        + "\n```\n",
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        process = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=log_file, stderr=subprocess.STDOUT)
        return_code = process.wait()
    ended = time.strftime("%Y-%m-%d %H:%M:%S")
    append_command_log(command_log, f"- ended: `{ended}`\n- return_code: `{return_code}`\n")
    return return_code


def base_env(result_root: Path, runner_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": GPU,
            "LONGBENCH_LOCAL_ROOT": "/workspace/datasets/longbench/data",
            "RETRO_LONGBENCH_RESULT_ROOT": str(result_root),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(runner_root) + os.pathsep + env.get("PYTHONPATH", ""),
        }
    )
    return env


def pred_cmd(model: str, method: str) -> list[str]:
    spec = METHODS[method]
    return [
        PYTHON_BIN,
        "-u",
        "pred.py",
        "--task",
        ",".join(DATASETS),
        "--model",
        model,
        "--dtype",
        "bf16",
        "--device",
        "cuda:0",
        "--num_examples",
        "-1",
        "--attn_type",
        spec["attn_type"],
        "--stop_on_eos",
        *spec["extra"],
    ]


def eval_cmd(model: str, method: str) -> list[str]:
    return [
        PYTHON_BIN,
        "-u",
        "eval.py",
        "--model",
        model,
        "--attn_type",
        METHODS[method]["attn_type"],
    ]


def summarize(run_root: Path, runner_root: Path, full_root: Path) -> int:
    return subprocess.call(
        [
            PYTHON_BIN,
            str(runner_root / "phase3g_summarize_remaining14.py"),
            "--run-root",
            str(run_root),
            "--runner-root",
            str(runner_root),
            "--full-root",
            str(full_root),
        ],
        cwd=str(runner_root),
    )


def local_dataset_counts() -> dict[str, int]:
    root = Path("/workspace/datasets/longbench/data")
    counts = {}
    for dataset in DATASETS:
        path = root / f"{dataset}.jsonl"
        if not path.exists():
            counts[dataset] = 0
            continue
        with path.open("r", encoding="utf-8") as f:
            counts[dataset] = sum(1 for line in f if line.strip())
    return counts


def check_gpu_available(run_root: Path) -> bool:
    audit = run_root / "audit"
    audit.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["nvidia-smi"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (audit / "nvidia_smi_runtime_check.txt").write_text(result.stdout, encoding="utf-8")
    if result.returncode != 0:
        return False
    gpu_query = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    target_bus_ids = set()
    for line in gpu_query.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 2 and parts[0] == GPU:
            target_bus_ids.add(parts[1])
    query = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    target_processes = []
    for line in query.stdout.splitlines():
        if not line.strip():
            continue
        bus_id = line.split(",", 1)[0].strip()
        if bus_id in target_bus_ids:
            target_processes.append(line)
    (audit / "nvidia_compute_apps_before_launch.txt").write_text(query.stdout, encoding="utf-8")
    (audit / "nvidia_gpu6_compute_apps_before_launch.txt").write_text(
        "\n".join(target_processes) + ("\n" if target_processes else ""),
        encoding="utf-8",
    )
    return bool(target_bus_ids) and not target_processes


def write_basic_docs(run_root: Path) -> None:
    reports = run_root / "reports_only"
    reports.mkdir(parents=True, exist_ok=True)
    counts = local_dataset_counts()
    (run_root / "PLAN_zh.md").write_text(
        "\n".join(
            [
                "# Phase3-G 剩余 14 数据集运行计划",
                "",
                "## 目标",
                "",
                "在 qasper 与 hotpotqa 已完成后，继续使用 GPU6 单卡运行其余 14 个 LongBench 数据集。",
                "",
                "## 数据集",
                "",
                "- 排除：`qasper`, `hotpotqa`",
                f"- 运行：`{', '.join(DATASETS)}`",
                "",
                "## 配置",
                "",
                "- 模型：`llama-3.1-8b`, `llama-3-8b-1048k`, `qwen2.5-7b`",
                "- 算法：`Full`, `SignExp shared`, `Quest`, `Retro est`",
                "- EOS：沿用 Phase3-E/F 标准 EOS 并集停止逻辑，正式 generation 均带 `--stop_on_eos`。",
                "- GPU：只使用 GPU6，进程内 `cuda:0`。",
                "",
                "## 本地数据计数",
                "",
                "| dataset | samples |",
                "|---|---:|",
                *[f"| {dataset} | {counts.get(dataset, 0)} |" for dataset in DATASETS],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_root / "RESOURCE_INVENTORY_zh.md").write_text(
        "\n".join(
            [
                "# Resource Inventory",
                "",
                "- gpu_selected: GPU6",
                "- gpu_selection_policy: user_required_gpu6_only",
                "- cuda_visible_devices: `6`",
                "- excluded_datasets: `qasper`, `hotpotqa`",
                "- sign_value: untouched",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def write_blocker(run_root: Path, title: str, failures: list[str]) -> None:
    reports = run_root / "reports_only"
    reports.mkdir(parents=True, exist_ok=True)
    lines = [
        "# BLOCKER REPORT",
        "",
        f"## {title}",
        "",
        *[f"- {item}" for item in failures],
        "",
        "同一 run root 支持 resume：重新启动脚本时，`pred.py` 会按已写入 jsonl 行数跳过已完成样本。",
    ]
    (reports / "BLOCKER_REPORT_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--runner-root", type=Path, required=True)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    runner_root = args.runner_root.resolve()
    full_root = run_root / "full_results"
    longbench_dir = runner_root / "benchmark" / "longbench"
    command_log = run_root / "COMMANDS_AND_ENV_zh.md"
    command_log.write_text("# Commands and Environment\n\n", encoding="utf-8")

    write_basic_docs(run_root)
    summarize(run_root, runner_root, full_root)

    counts = local_dataset_counts()
    missing = [dataset for dataset, count in counts.items() if count <= 0]
    if missing:
        write_blocker(run_root, "本地数据缺失", [f"{dataset}: count={counts.get(dataset)}" for dataset in missing])
        return 2
    if not check_gpu_available(run_root):
        write_blocker(run_root, "GPU6 不满足启动条件", ["GPU6 上已有 compute process 或 nvidia-smi 不可用。"])
        return 3

    failures = []
    env = base_env(full_root, runner_root)
    for model in MODELS:
        for method in METHODS:
            pred_log = run_root / "logs" / f"full_{model}_{method}_remaining14.log"
            rc = run_shell(pred_cmd(model, method), longbench_dir, env, pred_log, command_log)
            summarize(run_root, runner_root, full_root)
            if rc != 0:
                failures.append(f"{model}:{method}:pred rc={rc}")
                continue

            eval_log = run_root / "logs" / f"full_{model}_{method}_remaining14_eval.log"
            rc = run_shell(eval_cmd(model, method), longbench_dir, env, eval_log, command_log)
            summarize(run_root, runner_root, full_root)
            if rc != 0:
                failures.append(f"{model}:{method}:eval rc={rc}")

    subprocess.run(["nvidia-smi"], text=True, stdout=(run_root / "audit" / "nvidia_smi_after.txt").open("w", encoding="utf-8"))
    summarize(run_root, runner_root, full_root)
    if failures:
        write_blocker(run_root, "正式 generation/eval 存在失败命令", failures)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
