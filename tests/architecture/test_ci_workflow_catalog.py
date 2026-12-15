import ast
import json
import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
EXPECTED_WORKFLOWS = {
    "agent-context.yml",
    "breeze-auth-smoke.yml",
    "breeze-history-archive.yml",
    "breeze-2yr-sharded.yml",
    "breeze-targeted-backfill.yml",
    "ci.yml",
    "lightsail-maintenance-access.yml",
    "orb-historical-research.yml",
    "slow-suite-weekly.yml",
}


def test_workflow_catalog_has_only_canonical_workflows() -> None:
    discovered = {path.name for path in WORKFLOWS.glob("*.yml")}
    assert discovered == EXPECTED_WORKFLOWS


def test_lightsail_access_workflow_is_manual_and_read_only() -> None:
    path = WORKFLOWS / "lightsail-maintenance-access.yml"
    config = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(config["on"]) == {"workflow_dispatch"}
    assert config["permissions"] == {}
    job = config["jobs"]["verify"]
    assert "github.ref == 'refs/heads/main'" in job["if"]
    assert "github.repository == 'kundakarlabp/nifty_scalper_bot'" in job["if"]
    assert set(config["jobs"]) == {"verify"}
    assert job["environment"] == "lightsail-maintenance"
    assert job["permissions"] == {"id-token": "write"}

    steps = job["steps"]
    credential_steps = [step for step in steps if "uses" in step]
    assert len(credential_steps) == 1
    credentials = credential_steps[0]
    assert credentials["uses"].startswith("aws-actions/configure-aws-credentials@")
    assert re.fullmatch(r"[0-9a-f]{40}", credentials["uses"].rsplit("@", 1)[1])
    assert credentials["with"]["role-duration-seconds"] == "900"
    policy = json.loads(credentials["with"]["inline-session-policy"])
    (statement,) = policy["Statement"]
    assert statement == {
        "Effect": "Allow",
        "Action": ["lightsail:GetInstance", "ssm:DescribeInstanceInformation"],
        "Resource": "*",
        "Condition": {"StringEquals": {"aws:RequestedRegion": "ap-south-1"}},
    }
    commands = "\n".join(step.get("run", "") for step in steps)
    assert re.findall(r"\baws ([a-z-]+ [a-z-]+)", commands) == [
        "lightsail get-instance",
        "ssm describe-instance-information",
    ]


def test_job_environment_does_not_reference_unavailable_runner_context() -> None:
    for path in WORKFLOWS.glob("*.yml"):
        workflow = yaml.safe_load(path.read_text())
        for job in workflow.get("jobs", {}).values():
            for value in job.get("env", {}).values():
                assert "runner." not in str(value), path.name


def test_ci_limits_write_permission_to_successful_release_proof() -> None:
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    config = yaml.safe_load(text)

    assert config["permissions"] == {"contents": "read"}
    assert config["jobs"]["publish-main-ci-proof"]["permissions"] == {
        "contents": "write"
    }
    for name, job in config["jobs"].items():
        if name != "publish-main-ci-proof":
            assert job.get("permissions", {}).get("contents") != "write"
    assert "branches: [main]" in text
    assert "changed-code-quality:" in text
    assert "normal-test-shard:" in text
    assert "e2e-simulation:" in text
    assert "normal-test-shard" in text
    assert "TESTS_RESULT" in text
    assert "scripts/ci_test_shard.py" in text
    assert "fail-fast: false" in text
    assert "shard: [0, 1, 2, 3]" in text

    normal_suite = (
        "not slow and not simulation_component and not live_runtime_e2e "
        "and not e2e_live_sim"
    )
    e2e_suite = "simulation_component or live_runtime_e2e or e2e_live_sim"
    assert normal_suite in text
    assert e2e_suite in text


def test_ci_uses_isolated_operator_env_not_production_credentials() -> None:
    config = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    environment = config["env"]
    assert environment["NIFTYBOT_CONFIG_DIR"] == "/tmp/niftybot-ci"
    assert environment["BOT_ENV_FILE"] == (
        environment["NIFTYBOT_CONFIG_DIR"] + "/niftybot.env"
    )
    assert not environment["BOT_ENV_FILE"].startswith("/home/ubuntu")
    assert environment["ALLOW_NETWORK"] == "false"
    assert environment["ALLOW_REAL_BROKER"] == "false"


def test_ci_uses_draft_fast_gate_before_final_full_validation() -> None:
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")

    assert "types: [opened, synchronize, reopened, ready_for_review]" in text
    assert "draft-fast-check:" in text
    assert "github.event.pull_request.draft == true" in text
    assert "python scripts/agent_task.py check" in text
    assert "--no-style-fix" not in text
    assert "git diff --quiet HEAD --" in text
    assert "git --no-pager diff --no-ext-diff HEAD" in text
    assert "github.event.pull_request.draft == false" in text
    assert "final-validation:" in text
    assert "needs: [changed-code-quality, normal-test-shard, e2e-simulation]" in text


def test_draft_preflight_never_passes_uncommitted_style_fix(tmp_path) -> None:
    """Exercise the real workflow shell with deterministic formatter outcomes."""
    config = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    steps = config["jobs"]["draft-fast-check"]["steps"]
    command = next(
        step["run"]
        for step in steps
        if step.get("name") == "Run focused draft validation"
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    sample = repo / "sample.py"
    sample.write_text("VALUE=1\n", encoding="utf-8")
    subprocess.run(["git", "add", "sample.py"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI Test",
            "-c",
            "user.email=ci@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=repo,
        check=True,
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_python = bin_dir / "python"
    fake_python.write_text(
        "#!/bin/bash\n"
        'if [[ "$STYLE_DIRTY" == "yes" ]]; then\n'
        "  printf 'VALUE = 1\\n' > sample.py\n"
        "fi\n"
        'exit "$VALIDATION_EXIT"\n',
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    env = dict(os.environ, VALIDATION_BASE="origin/main")
    env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    for dirty, validation_exit, expected in (
        ("no", "0", 0),
        ("no", "7", 7),
        ("yes", "0", 1),
        ("yes", "7", 1),
    ):
        result = subprocess.run(
            ["bash", "-e", "-o", "pipefail", "-c", command],
            cwd=repo,
            env=dict(env, STYLE_DIRTY=dirty, VALIDATION_EXIT=validation_exit),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        if dirty == "yes":
            assert "+VALUE = 1" in result.stdout
            assert "apply the correction diff" in result.stdout
        else:
            assert "apply the correction diff" not in result.stdout
        subprocess.run(["git", "restore", "--", "sample.py"], cwd=repo, check=True)


def test_no_one_off_patch_or_branch_specific_ci_remains() -> None:
    combined = "\n".join(
        path.read_text(encoding="utf-8") for path in WORKFLOWS.glob("*.yml")
    )

    assert "p0-p1-runtime-hardening" not in combined
    assert "strategy-stall-production" not in combined
    assert "feat/market-aware-execution-optimisations" not in combined
    assert "git push origin HEAD:fix/" not in combined


def test_failure_classification_does_not_start_separate_ci_workflow() -> None:
    assert not (WORKFLOWS / "failure-memory-candidates.yml").exists()
    assert (ROOT / "scripts" / "agent_failure_learn.py").exists()


def test_ci_normal_test_shards_feed_final_validation_directly() -> None:
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")

    assert "name: normal-tests-${{ matrix.shard }}" in text
    assert "needs: [changed-code-quality, normal-test-shard, e2e-simulation]" in text
    assert "TESTS_RESULT: ${{ needs.normal-test-shard.result }}" in text
    assert 'test "$TESTS_RESULT" = "success"' in text
    assert "${{ strategy.job-index }}" in text
    assert "${{ strategy.job-total }}" in text


def test_final_ci_does_not_repeat_global_collection() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    slow = (WORKFLOWS / "slow-suite-weekly.yml").read_text(encoding="utf-8")

    assert "pytest tests --collect-only" not in ci
    assert "pytest tests -m slow" in slow
    assert "--import-mode=importlib" in slow


def test_quality_job_installs_python_only_when_python_changed() -> None:
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")

    assert "has_python=true" in text
    assert "has_production_python=true" in text
    assert "if: steps.changed.outputs.has_python == 'true'" in text
    assert "if: steps.changed.outputs.has_production_python == 'true'" in text


def test_active_suite_has_no_empty_placeholders_or_module_level_skips() -> None:
    """Prevent false-green test files from returning to the main CI matrix."""
    for path in (ROOT / "tests").rglob("test_*.py"):
        module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for statement in module.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert not statement.name.startswith("test_placeholder"), str(path)
                # A test whose sole body is 'assert True' is not a regression.
                body = [
                    item
                    for item in statement.body
                    if not (
                        isinstance(item, ast.Expr)
                        and isinstance(item.value, ast.Constant)
                        and isinstance(item.value.value, str)
                    )
                ]
                if len(body) == 1 and isinstance(body[0], ast.Assert):
                    literal = body[0].test
                    assert not (
                        isinstance(literal, ast.Constant) and literal.value is True
                    ), str(path)

            if isinstance(statement, ast.Expr) and isinstance(
                statement.value, ast.Call
            ):
                call = statement.value.func
                assert not (
                    isinstance(call, ast.Attribute)
                    and isinstance(call.value, ast.Name)
                    and call.value.id == "pytest"
                    and call.attr == "skip"
                ), str(path)
