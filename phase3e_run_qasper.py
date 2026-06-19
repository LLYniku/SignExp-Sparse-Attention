#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


RUN_ID = "phase3e_eos_standard_qasper_3model_4alg_20260619"
PYTHON_BIN = os.environ.get("PYTHON_BIN", "/tmp/retroinfer-venv-ssp/bin/python")
DATASET = "qasper"

MODELS = {
    "llama-3.1-8b": {
        "path": "/models/Llama-3.1-8B-Instruct",
        "gpu": "6",
    },
    "llama-3-8b-1048k": {
        "path": "/workspace/clusterkv/icml_paper/icml_study/server_runs/selector_outputs/phase3m1_dual_model_longbench_gpu23_20260617/model_repair/Llama-3-8B-Instruct-Gradient-1048k",
        "gpu": "6",
    },
    "qwen2.5-7b": {
        "path": "/models/Qwen2.5-7B-Instruct",
        "gpu": "7",
    },
}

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


class CommandLogger:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text("# Commands and Environment\n\n", encoding="utf-8")

    def append(self, text: str) -> None:
        with self.lock:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(text)
                if not text.endswith("\n"):
                    f.write("\n")


def run_shell(cmd: list[str], cwd: Path, env: dict[str, str], log_path: Path, command_log: CommandLogger) -> int:
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    command_log.append(
        "\n## Command\n\n"
        f"- started: `{started}`\n"
        f"- cwd: `{cwd}`\n"
        f"- CUDA_VISIBLE_DEVICES: `{env.get('CUDA_VISIBLE_DEVICES', '')}`\n"
        f"- log: `{log_path}`\n\n"
        "```bash\n"
        + " ".join(cmd)
        + "\n```\n"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_file:
        process = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=log_file, stderr=subprocess.STDOUT)
        return_code = process.wait()
    ended = time.strftime("%Y-%m-%d %H:%M:%S")
    command_log.append(f"- ended: `{ended}`\n- return_code: `{return_code}`\n")
    return return_code


def base_env(gpu: str, result_root: Path, runner_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": gpu,
            "LONGBENCH_LOCAL_ROOT": "/workspace/datasets/longbench/data",
            "RETRO_LONGBENCH_RESULT_ROOT": str(result_root),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONPATH": str(runner_root) + os.pathsep + env.get("PYTHONPATH", ""),
        }
    )
    return env


def pred_cmd(model: str, method: str, smoke: bool) -> list[str]:
    spec = METHODS[method]
    cmd = [
        PYTHON_BIN,
        "-u",
        "pred.py",
        "--task",
        DATASET,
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
    ]
    if smoke:
        cmd += ["--sample_ids", "0,1"]
    cmd += spec["extra"]
    return cmd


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


def write_basic_docs(run_root: Path, runner_root: Path) -> None:
    reports = run_root / "reports_only"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "EOS_STOP_CODE_AUDIT_zh.md").write_text(
        "\n".join(
            [
                "# EOS Stop Code Audit",
                "",
                "## 当前代码位置",
                "",
                "- `model_hub/LLM.py`: 原始 stop 逻辑只比较 `self.tokenizer.eos_token_id`。",
                "- `benchmark/longbench/pred.py`: prediction JSONL 写入 stop_on_eos、ignore_eos、generated_new_tokens、generation_stop_reason、eos_observed。",
                "",
                "## 原始问题",
                "",
                "原始 runner 不完整支持 list/tuple EOS，也没有合并 `generation_config.eos_token_id`、`config.eos_token_id` 和 `tokenizer.eos_token_id`。",
                "",
                "## 本轮修改",
                "",
                "- 新增 `collect_active_eos_ids(tokenizer, config, generation_config)`，支持 int/list/tuple/None，合并去重。",
                "- generation 每一步使用 active EOS 集合停止，不把 `</s>` 当 EOS。",
                "- 每条 prediction JSONL 写入 active EOS ids/texts、实际停止 EOS token、stop reason 和 text stop markers。",
                "",
                "## 验证方式",
                "",
                "先运行三模型 × full/signexp_shared × 2 样本 smoke，生成 `reports_only/results_tables/eos_schema_smoke.csv`；通过后再运行 qasper 全样本。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_root / "PLAN_zh.md").write_text(
        "\n".join(
            [
                "# Phase3-E Plan",
                "",
                "1. 建立隔离 Retro native runner，并保存主工程/runner git 状态。",
                "2. 修复多 EOS stop 逻辑，只在隔离 runner 中改动。",
                "3. 使用 GPU6/GPU7 做三模型 full/signexp_shared smoke。",
                "4. smoke 通过后，GPU6 顺序跑 Llama-3.1 与 Llama-1048K，GPU7 跑 Qwen2.5。",
                "5. 汇总 CSV、HTML、中文报告、命令记录和代码审计。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_root / "CODE_CHANGELOG_zh.md").write_text(
        "\n".join(
            [
                "# Code Changelog",
                "",
                "## 修改文件",
                "",
                "| 文件 | 修改目的 | 是否影响评分 | 是否影响生成 | 风险 |",
                "|---|---|---:|---:|---|",
                "| `model_hub/LLM.py` | 合并 tokenizer/config/generation_config EOS 并按集合停止 generation。 | no | yes | 改变 EOS 停止时机，是本轮目标变量。 |",
                "| `model_hub/llama.py` | 读取 Llama `GenerationConfig` 以获得标准多 EOS。 | no | yes | 仅增加 EOS 来源。 |",
                "| `model_hub/qwen.py` | 读取 Qwen `GenerationConfig` 以获得标准多 EOS。 | no | yes | 仅增加 EOS 来源。 |",
                "| `benchmark/longbench/pred.py` | 写入 active EOS、停止 token、marker、长度等 schema 字段。 | no | no | 只扩展输出字段。 |",
                "| `benchmark/longbench/config/model2path.json` | 使用本轮要求的本地模型路径，避免误用远端 HF 名称。 | no | yes | 路径选择会影响权重来源，已记录。 |",
                "| `phase3e_run_qasper.py` | 调度 smoke/full/eval 并记录命令环境。 | no | no | 调度脚本不改变模型逻辑。 |",
                "| `phase3e_summarize.py` | 生成 CSV、HTML、中文报告。 | yes | no | 使用 LongBench qasper 原始 QA F1 scorer。 |",
                "",
                "## 风险点",
                "",
                "- 是否 hard-code sample_id：否，smoke 使用 sample_ids 仅做 schema gate；正式 run 使用全样本。",
                "- 是否读取 gold answer 影响 generation：否，gold answer 只用于 eval 汇总。",
                "- 是否使用缓存或旧结果：prediction 文件存在时 pred.py 会 resume；本 run root 新建，正式结果不复用旧 run。",
                "- 是否修改评测指标：否，使用 LongBench `metrics.qa_f1_score`。",
                "- 是否改变 stop_on_eos / ignore_eos：是，本轮正式设置 `--stop_on_eos`，并修复 active EOS 集合。",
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
                "- gpu_selected: GPU6, GPU7",
                "- gpu_selection_policy: user_required_only_gpu6_gpu7",
                "- cuda_visible_devices: 每个子命令分别设置为 `6` 或 `7`，进程内使用 `cuda:0`。",
                "- reason: 本轮 goal 明确禁止 GPU0-5。",
                "",
                "完整 `nvidia-smi` 快照见 `audit/nvidia_smi_before.txt` 和 `audit/nvidia_smi_after.txt`。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def check_gpu_available(run_root: Path) -> bool:
    result = subprocess.run(["nvidia-smi"], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (run_root / "audit" / "nvidia_smi_runtime_check.txt").write_text(result.stdout, encoding="utf-8")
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
        if len(parts) >= 2 and parts[0] in {"6", "7"}:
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
    (run_root / "audit" / "nvidia_compute_apps_before_launch.txt").write_text(query.stdout, encoding="utf-8")
    (run_root / "audit" / "nvidia_gpu67_compute_apps_before_launch.txt").write_text(
        "\n".join(target_processes) + ("\n" if target_processes else ""),
        encoding="utf-8",
    )
    return bool(target_bus_ids) and not target_processes


def write_blocker(run_root: Path, title: str, details: str) -> None:
    reports = run_root / "reports_only"
    reports.mkdir(parents=True, exist_ok=True)
    text = (
        "# BLOCKER REPORT\n\n"
        f"## {title}\n\n"
        f"{details}\n\n"
        "## 已完成部分\n\n"
        "- 已建立隔离 runner。\n"
        "- 已记录前置审计快照。\n"
        "- 未改用 GPU0-5。\n\n"
        "## 下一步\n\n"
        "释放 GPU6/GPU7 或修复日志中失败命令后，可在同一 run root 安全恢复。\n"
    )
    (reports / "BLOCKER_REPORT_zh.md").write_text(text, encoding="utf-8")


def summarize(run_root: Path, runner_root: Path, smoke_root: Path, full_root: Path) -> int:
    return subprocess.call(
        [
            PYTHON_BIN,
            str(runner_root / "phase3e_summarize.py"),
            "--run-root",
            str(run_root),
            "--runner-root",
            str(runner_root),
            "--smoke-root",
            str(smoke_root),
            "--full-root",
            str(full_root),
        ],
        cwd=str(runner_root),
    )


def run_sequence(model_list: list[str], methods: list[str], result_root: Path, longbench_dir: Path, runner_root: Path, run_root: Path, command_log: CommandLogger, phase: str) -> list[str]:
    failures = []
    for model in model_list:
        gpu = MODELS[model]["gpu"]
        env = base_env(gpu, result_root, runner_root)
        for method in methods:
            log_path = run_root / "logs" / f"{phase}_{model}_{method}.log"
            rc = run_shell(pred_cmd(model, method, smoke=(phase == "smoke")), longbench_dir, env, log_path, command_log)
            if rc != 0:
                failures.append(f"{phase}:{model}:{method}:pred rc={rc}")
                continue
            if phase == "full":
                eval_log = run_root / "logs" / f"{phase}_{model}_{method}_eval.log"
                rc = run_shell(eval_cmd(model, method), longbench_dir, env, eval_log, command_log)
                if rc != 0:
                    failures.append(f"{phase}:{model}:{method}:eval rc={rc}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--runner-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    runner_root = args.runner_root.resolve()
    smoke_root = run_root / "smoke_results"
    full_root = run_root / "full_results"
    longbench_dir = runner_root / "benchmark" / "longbench"
    command_log = CommandLogger(run_root / "COMMANDS_AND_ENV_zh.md")

    write_basic_docs(run_root, runner_root)

    if not check_gpu_available(run_root):
        write_blocker(run_root, "GPU6/GPU7 不满足启动条件", "检测到已有 compute process 或 nvidia-smi 不可用；本轮按要求不改用 GPU0-5。")
        return 2

    smoke_failures = run_sequence(
        ["llama-3.1-8b", "llama-3-8b-1048k", "qwen2.5-7b"],
        ["full_attention", "signexp_shared"],
        smoke_root,
        longbench_dir,
        runner_root,
        run_root,
        command_log,
        "smoke",
    )
    summarize(run_root, runner_root, smoke_root, full_root)
    if smoke_failures:
        write_blocker(run_root, "EOS schema smoke 失败", "\n".join(f"- {item}" for item in smoke_failures))
        return 3

    failures: list[str] = []
    lock = threading.Lock()

    def worker(model_list: list[str]):
        local_failures = run_sequence(
            model_list,
            ["full_attention", "signexp_shared", "quest", "retro_est"],
            full_root,
            longbench_dir,
            runner_root,
            run_root,
            command_log,
            "full",
        )
        with lock:
            failures.extend(local_failures)

    threads = [
        threading.Thread(target=worker, args=(["llama-3.1-8b", "llama-3-8b-1048k"],), daemon=False),
        threading.Thread(target=worker, args=(["qwen2.5-7b"],), daemon=False),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    summarize(run_root, runner_root, smoke_root, full_root)
    subprocess.run(["nvidia-smi"], text=True, stdout=(run_root / "audit" / "nvidia_smi_after.txt").open("w", encoding="utf-8"))

    if failures:
        write_blocker(run_root, "正式 qasper generation/eval 存在失败命令", "\n".join(f"- {item}" for item in failures))
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
