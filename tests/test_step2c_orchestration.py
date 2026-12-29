"""CPU contract tests for Step 2C: containers, orchestrator, Slurm template, and run summary."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from scripts import analyze_token_sets, cache_sets, eval_benchmarks, inspect_cache, summarize_runs, train

REPO_ROOT = Path(__file__).resolve().parent.parent


def _usable_bash() -> str | None:
    """Return a working bash binary path if available and runnable in this environment."""
    candidates: list[str] = []
    which_bash = shutil.which("bash")
    if which_bash:
        candidates.append(which_bash)
    if os.name == "nt":
        for win_bash in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(win_bash).is_file() and win_bash not in candidates:
                candidates.append(win_bash)

    for candidate in candidates:
        # Skip WSL's System32 bash stub if it fails in a sandboxed environment.
        try:
            proc = subprocess.run(
                [candidate, "-c", "echo ok"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip() == "ok":
                return candidate
        except OSError:
            continue
    return None


def _posix_path(path: Path) -> str:
    return path.resolve().as_posix()


def test_lf_line_endings_and_shell_syntax() -> None:
    """All shell scripts, Slurm templates, and container definitions must use LF-only endings."""
    target_files = sorted(
        [
            *(REPO_ROOT / "scripts").glob("*.sh"),
            *(REPO_ROOT / "scripts").glob("*.sbatch"),
            REPO_ROOT / "containers" / "Apptainer.def",
            REPO_ROOT / "containers" / "Dockerfile",
        ]
    )
    assert len(target_files) >= 5, f"Expected scripts and container files, found: {target_files}"

    for path in target_files:
        assert path.is_file(), f"Missing expected file: {path}"
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF line ending found in {path}"
        assert b"\r" not in raw, f"CR byte found in {path}"

    gitattributes = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    for pattern in ("*.sh", "*.sbatch", "Apptainer.def", "Dockerfile"):
        assert f"{pattern} text eol=lf" in gitattributes

    bash_bin = _usable_bash()
    if bash_bin is not None:
        shell_files = [
            *(REPO_ROOT / "scripts").glob("*.sh"),
            *(REPO_ROOT / "scripts").glob("*.sbatch"),
        ]
        for path in shell_files:
            proc = subprocess.run(
                [bash_bin, "-n", _posix_path(path)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            assert proc.returncode == 0, f"bash -n failed for {path}: {proc.stderr}"


def test_container_and_slurm_contracts() -> None:
    """Verify wheel protection, environment hardening, entrypoint reset, and Slurm guards."""
    dockerfile = (REPO_ROOT / "containers" / "Dockerfile").read_text(encoding="utf-8")
    apptainer = (REPO_ROOT / "containers" / "Apptainer.def").read_text(encoding="utf-8")
    sbatch = (REPO_ROOT / "scripts" / "slurm_set_nll.sbatch").read_text(encoding="utf-8")

    for name, content in (("Dockerfile", dockerfile), ("Apptainer.def", apptainer)):
        assert "vllm/vllm-openai:v0.32.0" in content, name
        assert "v0.34.0" in content and "v0.35.0" in content, name
        assert "/tmp/base_constraints.txt" in content, name
        assert "-c /tmp/base_constraints.txt" in content, name
        assert "uv pip install --system --no-cache" in content, name
        assert "pip install --no-cache-dir -c /tmp/base_constraints.txt" in content, name
        for pkg in ("torch", "torchvision", "torchaudio", "triton", "vllm", "transformers", "huggingface-hub"):
            assert pkg in content, f"{name} missing protected package {pkg}"
        for extra_pkg in ("math-verify==0.9.0", "datasets>=3.0.0", "accelerate>=1.2.0", "pytest>=8.0.0"):
            assert extra_pkg in content, f"{name} missing install package {extra_pkg}"
        assert 'python3 -c "import torch, vllm, datasets, accelerate, math_verify"' in content, name
        for env_var in (
            "PYTHONNOUSERSITE=1",
            "TOKENIZERS_PARALLELISM=false",
            "VLLM_WORKER_MULTIPROC_METHOD=spawn",
            "VLLM_NO_USAGE_STATS=1",
            "DO_NOT_TRACK=1",
        ):
            assert env_var in content, f"{name} missing env var {env_var}"

    assert "ENTRYPOINT []" in dockerfile
    assert 'CMD ["/bin/bash"]' in dockerfile
    assert "%runscript" in apptainer
    assert 'exec "$@"' in apptainer

    for directive in (
        "#SBATCH --job-name=token-set-nll",
        "#SBATCH --gpus=1",
        "#SBATCH --cpus-per-task=8",
        "#SBATCH --mem=96G",
        "#SBATCH --time=24:00:00",
        "#SBATCH --output=logs/%x_%j.out",
        "#SBATCH --error=logs/%x_%j.err",
    ):
        assert directive in sbatch

    for required in (
        "TRITON_CACHE_DIR=",
        "TORCHINDUCTOR_CACHE_DIR=",
        "VLLM_CACHE_DIR=",
        "XDG_CACHE_HOME=",
        "trap cleanup_job_tmp EXIT",
        "OMP_NUM_THREADS=",
        "MKL_NUM_THREADS=",
        "VLLM_HOST_IP=",
        "PYTHONNOUSERSITE=1",
        "APPTAINER_TMPDIR",
        "APPTAINER_CACHEDIR",
        "HF_HUB_OFFLINE=1",
        "apptainer pull",
        "USE_CONTAINER",
        "--nv",
        "--bind",
        "ARRAY_ARMS",
        "SLURM_ARRAY_TASK_ID",
        "scripts/run_arm.sh",
    ):
        assert required in sbatch, f"slurm_set_nll.sbatch missing {required!r}"


def _extract_script_module_flags(script_text: str, module_name: str) -> list[str]:
    """Extract every --flag passed in a block invoking `-m scripts.<module_name>`."""
    # Join backslash-continued lines first so multiline commands are easy to inspect.
    joined = re.sub(r"\\\n\s*", " ", script_text)
    flags: list[str] = []

    # Match either direct invocation (`-m scripts.foo ...`) or array `cmd=( ... -m scripts.foo ... )`
    # plus conditional `cmd+=( ... )` inside the enclosing function.
    fn_pattern = re.compile(
        r"(\w+\(\)\s*\{.*?\n\})",
        flags=re.DOTALL,
    )
    matched_in_fn = False
    for fn_match in fn_pattern.finditer(joined):
        block = fn_match.group(1)
        if f"-m {module_name}" in block:
            matched_in_fn = True
            flags.extend(re.findall(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9_-]*", block))

    if not matched_in_fn:
        for line in joined.splitlines():
            if f"-m {module_name}" in line:
                flags.extend(re.findall(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9_-]*", line))

    return sorted(set(flags))


def test_run_set_nll_cli_flag_contract_static() -> None:
    """Every --flag referenced in scripts/run_set_nll.sh must be accepted by the target parser."""
    script_text = (REPO_ROOT / "scripts" / "run_set_nll.sh").read_text(encoding="utf-8")

    cache_flags = _extract_script_module_flags(script_text, "scripts.cache_sets")
    train_flags = _extract_script_module_flags(script_text, "scripts.train")
    eval_flags = _extract_script_module_flags(script_text, "scripts.eval_benchmarks")
    summary_flags = _extract_script_module_flags(script_text, "scripts.summarize_runs")

    assert cache_flags, "Failed to extract scripts.cache_sets flags from run_set_nll.sh"
    assert train_flags, "Failed to extract scripts.train flags from run_set_nll.sh"
    assert eval_flags, "Failed to extract scripts.eval_benchmarks flags from run_set_nll.sh"
    assert summary_flags, "Failed to extract scripts.summarize_runs flags from run_set_nll.sh"

    sample_values: dict[str, str | None] = {
        "--model_id": "Qwen/Qwen3-4B-Base",
        "--model_path": "outputs/set_nll_runs/Qwen3-4B-Base/sft/final",
        "--output_path": "data_cache/sets_test.pt",
        "--output_dir": "outputs/set_nll_runs/test",
        "--output_root": "outputs/set_nll_runs/test",
        "--eval_dir": "outputs/set_nll_runs/test/eval",
        "--cache_path": "data_cache/sets_test.pt",
        "--run_name": "set_nll_fs_overlap",
        "--mode": "set_nll",
        "--set_source": "fs_overlap",
        "--n_samples": "200",
        "--max_target_tokens": "1024",
        "--batch_size": "4",
        "--tau_abs": "0.05",
        "--tau_rel": "0.25",
        "--k_alt": "31",
        "--k_max": "8",
        "--seed": "42",
        "--lr": "2e-5",
        "--global_batch_size": "64",
        "--micro_batch_size": "4",
        "--epochs": "2",
        "--benchmarks": "math500,amc23,minervamath,mmlu_pro",
        "--mmlu_limit": "500",
        "--amc23_n_samples": "16",
        "--temperature": "0.6",
        "--few_shot": None,
        "--use_vllm": None,
        "--tensor_parallel_size": "1",
        "--gpu_memory_utilization": "0.90",
        "--max_model_len": "8192",
    }

    def _build_argv(flags: list[str]) -> list[str]:
        argv: list[str] = []
        for flag in flags:
            assert flag in sample_values, f"Unmapped flag {flag} in contract test"
            argv.append(flag)
            val = sample_values[flag]
            if val is not None:
                argv.append(val)
        return argv

    parsed_cache = cache_sets.parse_args(_build_argv(cache_flags))
    assert parsed_cache.n_samples == 200
    assert parsed_cache.k_alt == 31
    assert parsed_cache.k_max == 8

    parsed_train = train.parse_args(_build_argv(train_flags))
    assert parsed_train.mode == "set_nll"
    assert parsed_train.set_source == "fs_overlap"

    parsed_eval = eval_benchmarks.parse_args(_build_argv(eval_flags))
    assert parsed_eval.use_vllm is True
    assert parsed_eval.few_shot is True
    assert parsed_eval.amc23_n_samples == 16
    assert parsed_eval.max_model_len == 8192

    parsed_summary = summarize_runs.parse_args(_build_argv(summary_flags))
    assert parsed_summary.output_root == "outputs/set_nll_runs/test"

    # Also validate non-vLLM / non-few-shot / non-set baseline flag subsets.
    train_sft_flags = [f for f in train_flags if f not in {"--set_source", "--tau_abs", "--tau_rel", "--k_max"}]
    sft_argv = _build_argv(train_sft_flags)
    sft_argv[sft_argv.index("--mode") + 1] = "sft"
    assert train.parse_args(sft_argv).mode == "sft"

    eval_hf_flags = [
        f
        for f in eval_flags
        if f not in {"--few_shot", "--use_vllm", "--tensor_parallel_size", "--gpu_memory_utilization", "--max_model_len"}
    ]
    parsed_eval_hf = eval_benchmarks.parse_args(_build_argv(eval_hf_flags))
    assert parsed_eval_hf.use_vllm is False
    assert parsed_eval_hf.few_shot is False

    # Verify required env-var defaults are present in scripts/run_set_nll.sh.
    for expected_default in (
        'MODEL="${MODEL:-Qwen/Qwen3-4B-Base}"',
        'MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-100000}"',
        'MAX_TARGET_TOKENS="${MAX_TARGET_TOKENS:-1024}"',
        'K_ALT="${K_ALT:-31}"',
        'SEED="${SEED:-42}"',
        'LR="${LR:-2e-5}"',
        'GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"',
        'MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"',
        'EPOCHS="${EPOCHS:-2}"',
        'TAU_ABS="${TAU_ABS:-0.05}"',
        'TAU_REL="${TAU_REL:-0.25}"',
        'K_MAX="${K_MAX:-8}"',
        'SET_SOURCES="${SET_SOURCES:-fs_blind fs_priv fs_overlap}"',
        'RUN_NORM_SFT="${RUN_NORM_SFT:-1}"',
        'NORM_SFT_SOURCE="${NORM_SFT_SOURCE:-fs_overlap}"',
        'USE_VLLM="${USE_VLLM:-1}"',
        'TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"',
        'GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"',
        'MMLU_LIMIT="${MMLU_LIMIT:-500}"',
        'AMC23_N_SAMPLES="${AMC23_N_SAMPLES:-16}"',
        'TEMPERATURE="${TEMPERATURE:-0.6}"',
        'RESUME="${RESUME:-1}"',
        'FORCE_RERUN="${FORCE_RERUN:-0}"',
        'SKIP_BASE_EVAL="${SKIP_BASE_EVAL:-0}"',
        'SKIP_TRAIN="${SKIP_TRAIN:-0}"',
        'SKIP_EVAL="${SKIP_EVAL:-0}"',
    ):
        assert expected_default in script_text, f"Missing default {expected_default} in run_set_nll.sh"


def test_run_set_nll_embedded_eval_resume_python_check(tmp_path: Path) -> None:
    """Execute the exact embedded Python snippet inside is_eval_done against complete/partial summaries."""
    script_text = (REPO_ROOT / "scripts" / "run_set_nll.sh").read_text(encoding="utf-8")
    match = re.search(r"<<'PY'\n(.*?)\nPY\n", script_text, flags=re.DOTALL)
    assert match is not None, "Could not locate embedded Python check in scripts/run_set_nll.sh"
    snippet = match.group(1)

    complete_summary = tmp_path / "complete_summary.json"
    complete_summary.write_text(
        json.dumps({"benchmarks": {"math500": {}, "amc23": {}, "minervamath": {}, "mmlu_pro": {}}}),
        encoding="utf-8",
    )
    partial_summary = tmp_path / "partial_summary.json"
    partial_summary.write_text(
        json.dumps({"benchmarks": {"math500": {}, "amc23": {}}}),
        encoding="utf-8",
    )
    corrupt_summary = tmp_path / "corrupt_summary.json"
    corrupt_summary.write_text("{not-json", encoding="utf-8")

    benches = "math500,amc23,minervamath,mmlu_pro"
    r_ok = subprocess.run(
        [sys.executable, "-", str(complete_summary), benches],
        input=snippet,
        text=True,
        capture_output=True,
        check=False,
    )
    assert r_ok.returncode == 0

    r_partial = subprocess.run(
        [sys.executable, "-", str(partial_summary), benches],
        input=snippet,
        text=True,
        capture_output=True,
        check=False,
    )
    assert r_partial.returncode == 1

    r_corrupt = subprocess.run(
        [sys.executable, "-", str(corrupt_summary), benches],
        input=snippet,
        text=True,
        capture_output=True,
        check=False,
    )
    assert r_corrupt.returncode == 1


def test_run_set_nll_bash_dryrun_and_resume_contract(tmp_path: Path) -> None:
    """Execute scripts/run_set_nll.sh with a stub PYTHON_BIN and validate every real argv + resume skips."""
    bash_bin = _usable_bash()
    if bash_bin is None:
        pytest.skip("No runnable bash binary available in this environment.")

    trace_path = tmp_path / "invocations.jsonl"
    stub_py = tmp_path / "stub_python.py"
    stub_py.write_text(
        """
import json
import os
import sys
from pathlib import Path

trace_file = Path(os.environ["STUB_TRACE_FILE"])
args = sys.argv[1:]

# Pass inline `-` scripts (used by is_eval_done) through directly to real Python!
if args and args[0] == "-":
    code = sys.stdin.read()
    sys.argv = args
    exec(compile(code, "<stdin>", "exec"), {"__name__": "__main__"})
    sys.exit(0)

if len(args) >= 2 and args[0] == "-m":
    mod = args[1]
    mod_argv = args[2:]
    with trace_file.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"module": mod, "argv": mod_argv}) + "\\n")

    def _get(flag):
        if flag in mod_argv:
            return mod_argv[mod_argv.index(flag) + 1]
        return None

    if mod == "scripts.cache_sets":
        out = Path(_get("--output_path"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"stub-cache")
    elif mod == "scripts.train":
        out_dir = Path(_get("--output_dir"))
        (out_dir / "final").mkdir(parents=True, exist_ok=True)
        (out_dir / "final" / "config.json").write_text("{}", encoding="utf-8")
        (out_dir / "train_metrics.jsonl").write_text('{"step": 1, "loss": 1.0}\\n', encoding="utf-8")
    elif mod == "scripts.eval_benchmarks":
        eval_dir = Path(_get("--output_dir"))
        run_name = _get("--run_name")
        benches = [b.strip() for b in _get("--benchmarks").split(",") if b.strip()]
        arm_dir = eval_dir / run_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        for b in benches:
            (arm_dir / f"{b}.jsonl").write_text("{}\\n", encoding="utf-8")
        summary = {"run_name": run_name, "benchmarks": {b: {"strict_acc": 0.5} for b in benches}}
        (arm_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    sys.exit(0)

raise SystemExit(f"Unexpected stub invocation: {args!r}")
""".strip()
        + "\n",
        encoding="utf-8",
    )

    stub_wrapper = tmp_path / "stub_python.sh"
    stub_wrapper.write_bytes(
        f'#!/usr/bin/env bash\nexec "{_posix_path(Path(sys.executable))}" "{_posix_path(stub_py)}" "$@"\n'.encode(
            "utf-8"
        )
    )
    os.chmod(stub_wrapper, 0o755)

    output_root = tmp_path / "out_root"
    cache_path = tmp_path / "sets_stub.pt"

    base_env = {
        **os.environ,
        "PYTHON_BIN": _posix_path(stub_wrapper),
        "STUB_TRACE_FILE": str(trace_path),
        "MODEL": "Qwen/Qwen3-4B-Base",
        "OUTPUT_ROOT": _posix_path(output_root),
        "CACHE_PATH": _posix_path(cache_path),
        "MAX_TRAIN_SAMPLES": "200",
        "USE_VLLM": "1",
        "MAX_MODEL_LEN": "8192",
        "SET_SOURCES": "fs_blind fs_priv fs_overlap",
        "RUN_NORM_SFT": "1",
        "NORM_SFT_SOURCE": "fs_overlap",
        "RESUME": "1",
        "FORCE_RERUN": "0",
    }

    # 1) Full run: verify every captured invocation parses cleanly with the real argparse parser.
    proc1 = subprocess.run(
        [bash_bin, _posix_path(REPO_ROOT / "scripts" / "run_set_nll.sh")],
        cwd=str(REPO_ROOT),
        env=base_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc1.returncode == 0, f"run_set_nll.sh failed:\nSTDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"

    records1 = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    parsers = {
        "scripts.cache_sets": cache_sets.parse_args,
        "scripts.train": train.parse_args,
        "scripts.eval_benchmarks": eval_benchmarks.parse_args,
        "scripts.summarize_runs": summarize_runs.parse_args,
    }
    for rec in records1:
        mod = rec["module"]
        assert mod in parsers, f"Unexpected module {mod}"
        parsers[mod](rec["argv"])

    modules1 = [r["module"] for r in records1]
    assert modules1.count("scripts.cache_sets") == 1
    assert modules1.count("scripts.train") == 6  # sft, dft, 3x set_nll, norm_sft
    assert modules1.count("scripts.eval_benchmarks") == 8  # base_0shot, base_4shot, 6 trained
    assert modules1.count("scripts.summarize_runs") == 1

    eval_records1 = [r for r in records1 if r["module"] == "scripts.eval_benchmarks"]
    parsed_evals1 = [eval_benchmarks.parse_args(r["argv"]) for r in eval_records1]
    by_name = {e.run_name: e for e in parsed_evals1}
    assert by_name["base_0shot"].few_shot is False
    assert by_name["base_4shot"].few_shot is True
    assert all(e.use_vllm is True and e.max_model_len == 8192 for e in parsed_evals1)

    # 2) Resumed run: cache, all 6 trains, and all 8 evals must skip; only summarize_runs executes.
    trace_path.unlink()
    proc2 = subprocess.run(
        [bash_bin, _posix_path(REPO_ROOT / "scripts" / "run_set_nll.sh")],
        cwd=str(REPO_ROOT),
        env=base_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc2.returncode == 0, f"Resumed run failed:\n{proc2.stderr}"
    records2 = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["module"] for r in records2] == ["scripts.summarize_runs"]

    # 3) FORCE_RERUN=1 with USE_VLLM=0, SKIP_BASE_EVAL=1, RUN_NORM_SFT=0.
    trace_path.unlink()
    env3 = {
        **base_env,
        "FORCE_RERUN": "1",
        "USE_VLLM": "0",
        "SKIP_BASE_EVAL": "1",
        "RUN_NORM_SFT": "0",
        "SET_SOURCES": "fs_overlap",
    }
    proc3 = subprocess.run(
        [bash_bin, _posix_path(REPO_ROOT / "scripts" / "run_set_nll.sh")],
        cwd=str(REPO_ROOT),
        env=env3,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc3.returncode == 0, f"FORCE_RERUN failed:\n{proc3.stderr}"
    records3 = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for rec in records3:
        parsers[rec["module"]](rec["argv"])
    assert [r["module"] for r in records3].count("scripts.cache_sets") == 1
    assert [r["module"] for r in records3].count("scripts.train") == 3  # sft, dft, set_nll_fs_overlap
    eval_records3 = [
        eval_benchmarks.parse_args(r["argv"])
        for r in records3
        if r["module"] == "scripts.eval_benchmarks"
    ]
    assert [e.run_name for e in eval_records3] == ["sft", "dft", "set_nll_fs_overlap"]
    assert all(e.use_vllm is False for e in eval_records3)


def _write_eval_summary(
    eval_dir: Path,
    run_name: str,
    benchmarks: dict[str, dict[str, Any]],
    *,
    few_shot: bool = False,
) -> None:
    arm_dir = eval_dir / run_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "model_path": f"/models/{run_name}",
        "backend": "vllm",
        "few_shot": few_shot,
        "seed": 42,
        "benchmarks": benchmarks,
    }
    (arm_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_cross_arm_comparison_summary_full_and_partial(tmp_path: Path) -> None:
    """Verify cross-arm comparison_summary.{md,json} across full and partial experiment trees."""
    root = tmp_path / "exp_full"
    eval_dir = root / "eval"

    # Full multi-arm setup (base_0shot, base_4shot, sft, set_nll_fs_overlap, norm_sft_fs_overlap).
    _write_eval_summary(
        eval_dir,
        "base_0shot",
        {
            "math500": {"n_items": 500, "n_samples": 1, "strict_acc": 0.42, "lenient_acc": 0.46, "boxed_valid_rate": 0.78, "mean_gen_tokens": 320.0},
            "amc23": {
                "n_items": 40,
                "n_samples": 16,
                "strict_acc": 0.25,
                "lenient_acc": 0.28,
                "boxed_valid_rate": 0.80,
                "pass_at_k": 0.65,
                "lenient_pass_at_k": 0.70,
                "pass_at_k_curve": {"1": 0.25, "2": 0.38, "4": 0.50, "8": 0.58, "16": 0.65},
                "mean_unique_boxed": 4.25,
                "mean_gen_tokens": 410.0,
            },
            "minervamath": {"n_items": 272, "n_samples": 1, "strict_acc": 0.18, "lenient_acc": 0.20, "boxed_valid_rate": 0.74, "mean_gen_tokens": 360.0},
            "mmlu_pro": {"n_items": 500, "n_samples": 1, "strict_acc": 0.36, "lenient_acc": 0.41, "boxed_valid_rate": 0.82, "mean_gen_tokens": 220.0},
        },
        few_shot=False,
    )
    _write_eval_summary(
        eval_dir,
        "base_4shot",
        {
            "math500": {"n_items": 500, "n_samples": 1, "strict_acc": 0.56, "lenient_acc": 0.58, "boxed_valid_rate": 0.94, "mean_gen_tokens": 300.0},
            "amc23": {
                "n_items": 40,
                "n_samples": 16,
                "strict_acc": 0.35,
                "lenient_acc": 0.37,
                "boxed_valid_rate": 0.95,
                "pass_at_k": 0.75,
                "pass_at_k_curve": {"1": 0.35, "2": 0.48, "4": 0.60, "8": 0.68, "16": 0.75},
                "mean_unique_boxed": 3.80,
                "mean_gen_tokens": 390.0,
            },
            "minervamath": {"n_items": 272, "n_samples": 1, "strict_acc": 0.24, "lenient_acc": 0.25, "boxed_valid_rate": 0.92, "mean_gen_tokens": 340.0},
            "mmlu_pro": {"n_items": 500, "n_samples": 1, "strict_acc": 0.45, "lenient_acc": 0.47, "boxed_valid_rate": 0.96, "mean_gen_tokens": 210.0},
        },
        few_shot=True,
    )
    _write_eval_summary(
        eval_dir,
        "sft",
        {
            "math500": {"n_items": 500, "n_samples": 1, "strict_acc": 0.60, "lenient_acc": 0.61, "boxed_valid_rate": 0.98, "mean_gen_tokens": 295.0},
            "amc23": {
                "n_items": 40,
                "n_samples": 16,
                "strict_acc": 0.38,
                "lenient_acc": 0.39,
                "boxed_valid_rate": 0.99,
                "pass_at_k": 0.68,
                "pass_at_k_curve": {"1": 0.38, "2": 0.46, "4": 0.55, "8": 0.62, "16": 0.68},
                "mean_unique_boxed": 2.10,
                "mean_gen_tokens": 350.0,
            },
            "minervamath": {"n_items": 272, "n_samples": 1, "strict_acc": 0.26, "lenient_acc": 0.27, "boxed_valid_rate": 0.97, "mean_gen_tokens": 310.0},
            "mmlu_pro": {"n_items": 500, "n_samples": 1, "strict_acc": 0.44, "lenient_acc": 0.45, "boxed_valid_rate": 0.98, "mean_gen_tokens": 200.0},
        },
    )
    _write_eval_summary(
        eval_dir,
        "set_nll_fs_overlap",
        {
            "math500": {"n_items": 500, "n_samples": 1, "strict_acc": 0.64, "lenient_acc": 0.65, "boxed_valid_rate": 0.99, "mean_gen_tokens": 305.0},
            "amc23": {
                "n_items": 40,
                "n_samples": 16,
                "strict_acc": 0.44,
                "lenient_acc": 0.45,
                "boxed_valid_rate": 0.99,
                "pass_at_k": 0.825,
                "pass_at_k_curve": {"1": 0.44, "2": 0.57, "4": 0.69, "8": 0.77, "16": 0.825},
                "mean_unique_boxed": 3.45,
                "mean_gen_tokens": 370.0,
            },
            "minervamath": {"n_items": 272, "n_samples": 1, "strict_acc": 0.29, "lenient_acc": 0.30, "boxed_valid_rate": 0.98, "mean_gen_tokens": 330.0},
            "mmlu_pro": {"n_items": 500, "n_samples": 1, "strict_acc": 0.47, "lenient_acc": 0.48, "boxed_valid_rate": 0.99, "mean_gen_tokens": 205.0},
        },
    )

    # Matching training diagnostics for sft (non-set) and set_nll_fs_overlap (set mode).
    (root / "sft").mkdir(parents=True, exist_ok=True)
    (root / "sft" / "train_config.json").write_text(json.dumps({"mode": "sft"}), encoding="utf-8")
    (root / "sft" / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "loss": 0.85, "nll_unweighted": 0.85}) + "\n",
        encoding="utf-8",
    )

    (root / "set_nll_fs_overlap").mkdir(parents=True, exist_ok=True)
    (root / "set_nll_fs_overlap" / "train_config.json").write_text(
        json.dumps({"mode": "set_nll", "set_source": "fs_overlap", "tau_abs": 0.05, "tau_rel": 0.25, "k_max": 8}),
        encoding="utf-8",
    )
    (root / "set_nll_fs_overlap" / "set_diagnostics.json").write_text(
        json.dumps(
            {
                "set_source": "fs_overlap",
                "tau_abs": 0.05,
                "tau_rel": 0.25,
                "k_max": 8,
                "mean_set_size": 1.38,
                "singleton_frac": 0.742,
            }
        ),
        encoding="utf-8",
    )
    (root / "set_nll_fs_overlap" / "metrics.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"step": 10, "loss": 0.92, "alt_mass_share": 0.125}),
                json.dumps({"step": 100, "loss": 0.61, "alt_mass_share": 0.184}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    payload, md = summarize_runs.aggregate_experiment_runs(root)
    assert (root / "comparison_summary.md").is_file()
    assert (root / "comparison_summary.json").is_file()

    arm_names = [a["arm"] for a in payload["arms"]]
    assert arm_names == ["base_0shot", "base_4shot", "sft", "set_nll_fs_overlap"]

    # Check Markdown table contents: AMC23 avg@k / pass@k / uniq + set diagnostics + curve table.
    assert "44.0% / 82.5% / 3.45 (@16)" in md
    assert "| set_nll_fs_overlap | 64.0% / 99.0% | 44.0% / 82.5% / 3.45 (@16) | 29.0% / 98.0% | 47.0% / 99.0% | 1.38 | 74.2% | 18.4% |" in md
    assert "| base_0shot | 42.0% / 78.0% | 25.0% / 65.0% / 4.25 (@16) | 18.0% / 74.0% | 36.0% / 82.0% | — | — | — |" in md
    assert "## AMC23 pass@k Curve" in md
    assert "| Arm | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |" in md

    # Partial experiment tree (e.g., SKIP_BASE_EVAL=1, RUN_NORM_SFT=0, missing benchmark, train-only arm).
    partial_root = tmp_path / "exp_partial"
    partial_eval = partial_root / "eval"
    _write_eval_summary(
        partial_eval,
        "set_nll_fs_priv",
        {
            "math500": {"n_items": 500, "n_samples": 1, "strict_acc": 0.61, "lenient_acc": 0.62, "boxed_valid_rate": 0.97, "mean_gen_tokens": 300.0},
        },
    )
    # Use train_config.json["set_diagnostics"] + train_metrics.jsonl fallback (no set_diagnostics.json / metrics.jsonl).
    (partial_root / "set_nll_fs_priv").mkdir(parents=True, exist_ok=True)
    (partial_root / "set_nll_fs_priv" / "train_config.json").write_text(
        json.dumps(
            {
                "mode": "set_nll",
                "set_diagnostics": {"set_source": "fs_priv", "mean_set_size": 1.52, "singleton_frac": 0.68},
            }
        ),
        encoding="utf-8",
    )
    (partial_root / "set_nll_fs_priv" / "train_metrics.jsonl").write_text(
        json.dumps({"step": 50, "loss": 0.70, "alt_mass_share": 0.21}) + "\n",
        encoding="utf-8",
    )

    # Training-only arm (not yet evaluated).
    (partial_root / "dft").mkdir(parents=True, exist_ok=True)
    (partial_root / "dft" / "train_config.json").write_text(json.dumps({"mode": "dft"}), encoding="utf-8")

    # Smoke-test CLI main() entrypoint as well.
    summarize_runs.main(["--output_root", str(partial_root)])
    partial_json = json.loads((partial_root / "comparison_summary.json").read_text(encoding="utf-8"))
    partial_md = (partial_root / "comparison_summary.md").read_text(encoding="utf-8")

    assert [a["arm"] for a in partial_json["arms"]] == ["dft", "set_nll_fs_priv"]
    assert "| dft | — | — | — | — | — | — | — |" in partial_md
    assert "| set_nll_fs_priv | 61.0% / 97.0% | — | — | — | 1.52 | 68.0% | 21.0% |" in partial_md

    # Atomic summary writes must not leave stray temporary files behind.
    assert not list(root.glob("*.tmp"))
    assert not list(partial_root.glob("*.tmp"))


def test_modular_run_cache_and_run_arm_cli_contracts() -> None:
    """Validate CLI flag contracts and K_ALT=31 default for scripts/run_cache.sh and scripts/run_arm.sh."""
    cache_sh = (REPO_ROOT / "scripts" / "run_cache.sh").read_text(encoding="utf-8")
    arm_sh = (REPO_ROOT / "scripts" / "run_arm.sh").read_text(encoding="utf-8")

    assert 'K_ALT="${K_ALT:-31}"' in cache_sh
    assert "--k_alt" in cache_sh

    # Extract flags from modular scripts (run_arm.sh builds train_cmd=(...) and eval_cmd=(...)).
    def _extract_block_flags(text: str, marker: str, end_marker: str) -> list[str]:
        joined = re.sub(r"\\\n\s*", " ", text)
        start = joined.index(marker)
        end = joined.index(end_marker, start)
        return sorted(set(re.findall(r"(?<![A-Za-z0-9_-])--[a-z][a-z0-9_-]*", joined[start:end])))

    cache_flags = _extract_script_module_flags(cache_sh, "scripts.cache_sets")
    assert "--k_alt" in cache_flags
    train_flags = _extract_block_flags(arm_sh, "train_cmd=(", '"${train_cmd[@]}"')
    eval_flags = _extract_block_flags(arm_sh, "eval_cmd=(", '"${eval_cmd[@]}"')
    summary_flags = _extract_script_module_flags(arm_sh, "scripts.summarize_runs")

    sample_values: dict[str, str | None] = {
        "--model_id": "meta-llama/Llama-3.2-3B",
        "--model_path": "outputs/set_nll_runs/Llama-3.2-3B/sft/final",
        "--output_path": "data_cache/sets_Llama-3.2-3B_n100000.pt",
        "--output_dir": "outputs/set_nll_runs/Llama-3.2-3B/sft",
        "--output_root": "outputs/set_nll_runs/Llama-3.2-3B",
        "--eval_dir": "outputs/set_nll_runs/Llama-3.2-3B/eval",
        "--cache_path": "data_cache/sets_Llama-3.2-3B_n100000.pt",
        "--run_name": "set_nll_fs_overlap",
        "--mode": "set_nll",
        "--set_source": "fs_overlap",
        "--n_samples": "100000",
        "--max_target_tokens": "1024",
        "--batch_size": "4",
        "--k_alt": "31",
        "--tau_abs": "0.05",
        "--tau_rel": "0.25",
        "--k_max": "16",
        "--tau_y": "0.05",
        "--alpha_y": "0.25",
        "--prift_tau": "0.5",
        "--asft_kl_weight": "0.05",
        "--asft_chunk_tokens": "256",
        "--ref_device": "auto",
        "--seed": "42",
        "--lr": "2e-5",
        "--global_batch_size": "64",
        "--micro_batch_size": "4",
        "--epochs": "2",
        "--benchmarks": "math500,amc23,minervamath,mmlu_pro",
        "--mmlu_limit": "500",
        "--amc23_n_samples": "16",
        "--temperature": "0.6",
        "--few_shot": None,
        "--use_vllm": None,
        "--tensor_parallel_size": "1",
        "--gpu_memory_utilization": "0.90",
        "--max_model_len": "8192",
    }

    def _argv(flags: list[str]) -> list[str]:
        out: list[str] = []
        for f in flags:
            assert f in sample_values, f"Unmapped flag {f}"
            out.append(f)
            if sample_values[f] is not None:
                out.append(sample_values[f])
        return out

    assert cache_sets.parse_args(_argv(cache_flags)).k_alt == 31
    parsed_train = train.parse_args(_argv(train_flags))
    assert parsed_train.k_max == 16
    assert parsed_train.tau_y == pytest.approx(0.05)
    assert parsed_train.alpha_y == pytest.approx(0.25)
    assert parsed_train.prift_tau == pytest.approx(0.5)
    assert parsed_train.asft_kl_weight == pytest.approx(0.05)
    assert parsed_train.asft_chunk_tokens == 256
    assert parsed_train.ref_device == "auto"
    for extra_mode in ("set_kd", "prift_prob", "prift_mass", "asft"):
        mode_argv = [
            (extra_mode if prev == "--mode" else tok)
            for prev, tok in zip([None, *_argv(train_flags)[:-1]], _argv(train_flags))
        ]
        assert train.parse_args(mode_argv).mode == extra_mode
    assert eval_benchmarks.parse_args(_argv(eval_flags)).use_vllm is True
    assert summarize_runs.parse_args(_argv(summary_flags)).output_root == "outputs/set_nll_runs/Llama-3.2-3B"


def test_train_rejects_k_max_exceeding_cached_k_alt() -> None:
    """train.prepare_training_records must reject k_max > cached_k_alt + 1 instead of silently padding."""
    def _make_rec(k_alt: int) -> dict[str, Any]:
        t_len = 4
        alt_ids = torch.arange(10, 10 + k_alt, dtype=torch.int32).unsqueeze(0).expand(t_len, -1).clone()
        alt_scores = torch.full((t_len, k_alt), 0.02, dtype=torch.float16)
        max_score = torch.full((t_len,), 0.8, dtype=torch.float16)
        return {
            "prompt_zs_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "target_ids": torch.tensor([4, 5, 6, 7], dtype=torch.long),
            "fs_overlap": {
                "alt_ids": alt_ids,
                "alt_scores": alt_scores,
                "max_score": max_score,
            },
        }

    # k_alt=7 supports k_max <= 8, must reject k_max=9 or 16.
    recs_k7 = [_make_rec(k_alt=7)]
    prepared_ok, diag_ok = train.prepare_training_records(
        recs_k7, mode="set_nll", set_source="fs_overlap", k_max=8
    )
    assert len(prepared_ok) == 1
    assert prepared_ok[0]["target_s_ids"].shape == (4, 8)
    assert diag_ok is not None and diag_ok["k_max"] == 8

    with pytest.raises(ValueError, match="exceeds cached candidate capacity"):
        train.prepare_training_records(
            recs_k7, mode="set_nll", set_source="fs_overlap", k_max=16
        )

    # k_alt=31 supports sweeping k_max up to 32 from a single cache.
    recs_k31 = [_make_rec(k_alt=31)]
    prepared_32, diag_32 = train.prepare_training_records(
        recs_k31, mode="set_nll", set_source="fs_overlap", k_max=32
    )
    assert prepared_32[0]["target_s_ids"].shape == (4, 32)
    assert diag_32 is not None and diag_32["k_max"] == 32


def test_inspect_cache_stats_inline_table_compare_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify inspect_cache global histogram, inline view, per-position table, and CLI."""

    class _FakeTok:
        _vocab = {
            0: "Problem: 1+1?\nSolution:\n",
            1: "Therefore",
            2: " x",
            3: "=",
            4: "2",
            10: "Thus",
            11: "So",
            12: " y",
        }

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self._vocab.get(int(i), f"<{i}>") for i in ids)

    # Position 0 ('Therefore'): fs_overlap admits 'Thus' (0.30) and 'So' (0.15) -> |S|=3
    # Position 1 (' x'): fs_blind admits ' y' (0.25), fs_priv/fs_overlap are singletons -> |S|=1
    # Positions 2, 3 ('=', '2'): singletons across all sources -> |S|=1
    rec = {
        "prompt_zs_ids": torch.tensor([0], dtype=torch.int32),
        "target_ids": torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        "q0_probs": torch.tensor([0.45, 0.70, 0.99, 0.98], dtype=torch.float16),
        "fs_blind": {
            "alt_ids": torch.tensor([[10, 11, 12], [12, 10, 11], [10, 11, 12], [10, 11, 12]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.35, 0.20, 0.01], [0.25, 0.01, 0.01], [0.005, 0.001, 0.001], [0.005, 0.001, 0.001]], dtype=torch.float16),
            "max_score": torch.tensor([0.45, 0.70, 0.99, 0.98], dtype=torch.float16),
        },
        "fs_priv": {
            "alt_ids": torch.tensor([[10, 11, 12], [12, 10, 11], [10, 11, 12], [10, 11, 12]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.30, 0.15, 0.01], [0.02, 0.01, 0.01], [0.005, 0.001, 0.001], [0.005, 0.001, 0.001]], dtype=torch.float16),
            "max_score": torch.tensor([0.50, 0.92, 0.99, 0.98], dtype=torch.float16),
        },
        "fs_overlap": {
            "alt_ids": torch.tensor([[10, 11, 12], [12, 10, 11], [10, 11, 12], [10, 11, 12]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.30, 0.15, 0.01], [0.02, 0.01, 0.01], [0.005, 0.001, 0.001], [0.005, 0.001, 0.001]], dtype=torch.float16),
            "max_score": torch.tensor([0.45, 0.70, 0.99, 0.98], dtype=torch.float16),
        },
    }

    stats = inspect_cache.compute_cache_set_stats(
        [rec], set_source="fs_overlap", tau_abs=0.05, tau_rel=0.25, k_max=4
    )
    assert stats["total_target_tokens"] == 4
    assert stats["singleton_frac"] == pytest.approx(0.75)
    assert stats["mean_set_size"] == pytest.approx((3 + 1 + 1 + 1) / 4)
    assert stats["size_histogram"] == {"1": 3, "3": 1}

    # Capacity guard when k_max > cached_k_alt + 1 (cached k_alt=3 -> max k_max=4).
    with pytest.raises(ValueError, match="exceeds cached candidate capacity"):
        inspect_cache.compute_cache_set_stats(
            [rec], set_source="fs_overlap", k_max=8
        )

    text = inspect_cache.format_example_inspection(
        rec,
        _FakeTok(),
        idx=0,
        set_source="fs_overlap",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        compare_sources=True,
    )
    assert "[Therefore | Thus:0.30, So:0.15] x=2" in text
    assert "fs_blind=[" in text and "fs_priv=[" in text and "fs_overlap=[" in text
    # Position 1 shows up under compare_sources because fs_blind admitted ' y'.
    assert "' y':0.25" in text

    # Full CLI smoke test against a saved .pt file.
    cache_file = tmp_path / "mini_sets.pt"
    torch.save({"metadata": {"model_id": "fake/model"}, "records": [rec]}, cache_file)
    monkeypatch.setattr(inspect_cache.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: _FakeTok())

    inspect_cache.main(
        [
            "--cache_path",
            str(cache_file),
            "--set_source",
            "fs_overlap",
            "--k_max",
            "4",
            "--n_examples",
            "1",
            "--all_positions",
        ]
    )
    out = capsys.readouterr().out
    assert "=== Token Set Cache Summary ===" in out
    assert "|S|=1: 75.00%" in out
    assert "[Therefore | Thus:0.30, So:0.15] x=2" in out
    assert "(singleton)" in out


def test_analyze_token_sets_categories_and_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify token classification, vectorized category breakdown, number->number tracking, and CLI."""
    assert analyze_token_sets.classify_token_text(" 42") == "number"
    assert analyze_token_sets.classify_token_text(" +") == "math_op"
    assert analyze_token_sets.classify_token_text(" $\\") == "latex_delim"
    assert analyze_token_sets.classify_token_text("boxed") == "latex_delim"
    assert analyze_token_sets.classify_token_text(" N") == "variable"
    assert analyze_token_sets.classify_token_text(" Therefore") == "discourse_func"
    assert analyze_token_sets.classify_token_text(" calculated") == "prose_word"
    assert analyze_token_sets.classify_token_text(".\n\n") == "whitespace_punct"
    assert analyze_token_sets.classify_token_text("<|endoftext|>", is_special=True) == "eos_special"

    class _FakeTok:
        all_special_ids = [99]
        eos_token_id = 99
        _vocab = {
            1: " Therefore",
            2: "1",
            3: " N",
            4: " calculated",
            5: "=",
            10: " Thus",
            11: "4",
            12: " C",
            13: " located",
            99: "<|endoftext|>",
        }

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(self._vocab.get(int(i), f"<{i}>") for i in ids)

    # 5 tokens: ' Therefore' (discourse), '1' (number), ' N' (variable), ' calculated' (prose), '=' (math_op)
    # In fs_blind: '1' admits '4' (number->number!), ' Therefore' admits ' Thus', ' N' admits ' C', ' calculated' admits ' located'.
    # In fs_overlap: '1' is filtered to singleton (0 number->number!), others still admitted.
    rec = {
        "prompt_zs_ids": torch.tensor([1], dtype=torch.int32),
        "target_ids": torch.tensor([1, 2, 3, 4, 5], dtype=torch.int32),
        "fs_blind": {
            "alt_ids": torch.tensor([[10, 11], [11, 10], [12, 10], [13, 10], [10, 11]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.35, 0.01], [0.30, 0.01], [0.25, 0.01], [0.28, 0.01], [0.01, 0.01]], dtype=torch.float16),
            "max_score": torch.tensor([0.50, 0.50, 0.50, 0.50, 0.99], dtype=torch.float16),
        },
        "fs_overlap": {
            "alt_ids": torch.tensor([[10, 11], [11, 10], [12, 10], [13, 10], [10, 11]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.35, 0.01], [0.02, 0.01], [0.25, 0.01], [0.28, 0.01], [0.01, 0.01]], dtype=torch.float16),
            "max_score": torch.tensor([0.50, 0.80, 0.50, 0.50, 0.99], dtype=torch.float16),
        },
    }

    cache_file = tmp_path / "sets_fake.pt"
    torch.save({"metadata": {"model_id": "fake/Model-4B"}, "records": [rec]}, cache_file)
    monkeypatch.setattr(analyze_token_sets.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: _FakeTok())

    md_out = tmp_path / "analysis.md"
    js_out = tmp_path / "analysis.json"
    analyze_token_sets.main(
        [
            "--cache_paths",
            str(cache_file),
            "--sources",
            "fs_blind,fs_overlap",
            "--k_max",
            "3",
            "--markdown_out",
            str(md_out),
            "--json_out",
            str(js_out),
        ]
    )

    out = capsys.readouterr().out
    assert "# Token Set Surface Analysis" in out
    assert md_out.is_file() and js_out.is_file()
    data = json.loads(js_out.read_text(encoding="utf-8"))
    blind = data["Model-4B"]["fs_blind"]
    overlap = data["Model-4B"]["fs_overlap"]

    assert blind["number_to_number_alts"] == 1
    assert overlap["number_to_number_alts"] == 0
    assert overlap["by_y_category"]["math_op"]["non_singleton_rate"] == pytest.approx(0.0)
    assert overlap["by_y_category"]["variable"]["non_singleton_rate"] == pytest.approx(1.0)
    assert overlap["by_y_category"]["discourse_func"]["non_singleton_rate"] == pytest.approx(1.0)
    assert overlap["by_y_category"]["prose_word"]["non_singleton_rate"] == pytest.approx(1.0)


def test_eos_force_singleton_ids_prevents_eos_suppression() -> None:
    """EOS / special control tokens must stay strict singletons even if an alt has prob 0.99."""
    eos_id = 99
    rec = {
        "prompt_zs_ids": torch.tensor([1, 2], dtype=torch.int32),
        "target_ids": torch.tensor([10, 20, eos_id], dtype=torch.int32),
        "fs_blind": {
            "alt_ids": torch.tensor([[11, 12], [21, 22], [30, 31]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.40, 0.20], [0.01, 0.01], [0.99, 0.005]], dtype=torch.float16),
            "max_score": torch.tensor([0.50, 0.95, 0.99], dtype=torch.float16),
        },
    }

    # Without force_singleton_ids, alt 30 (score 0.99) would be admitted at eos_id.
    prep_unforced, _ = train.prepare_training_records(
        [rec], mode="set_nll", set_source="fs_blind", k_max=3
    )
    assert prep_unforced[0]["target_s_ids"][2].tolist() == [eos_id, 30, -1]

    # With force_singleton_ids=[eos_id], pos 0 stays multi-token while eos_id is forced singleton.
    prep_forced, diag = train.prepare_training_records(
        [rec],
        mode="set_nll",
        set_source="fs_blind",
        k_max=3,
        force_singleton_ids=[eos_id],
    )
    assert prep_forced[0]["target_s_ids"][0].tolist() == [10, 11, 12]
    assert prep_forced[0]["target_s_ids"][1].tolist() == [20, -1, -1]
    assert prep_forced[0]["target_s_ids"][2].tolist() == [eos_id, -1, -1]
    assert diag is not None and diag["force_singleton_ids"] == [eos_id]
