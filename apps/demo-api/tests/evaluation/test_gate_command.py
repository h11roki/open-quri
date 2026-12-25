"""品質ゲートのコマンドの通しテスト"""

import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from evaluation.__main__ import has_uncommitted_changes, main
from evaluation.gate import decide_gate
from evaluation.gate_record import parse_gate_record
from evaluation.gate_report import format_gate_report
from evaluation.record import save_record
from evaluation.run_store import (
    Grade,
    Run,
    append_result,
    create_run,
    load_run,
    save_judgement,
)
from src.config import AgentSettings
from tests.evaluation.conftest import FakeLlmProvider, make_searching_model
from tests.evaluation.gate_builders import (
    AGREEMENT,
    FLOOR,
    JUDGE,
    POLICY,
    Repo,
    full_runs,
    passing_record,
    regression_runs,
)

HEAD = subprocess.run(
    ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True
).stdout.strip()


def _save(parent: Path, name: str, runs: Sequence[Run], **manifest: object) -> list[str]:
    paths = []
    for position, one in enumerate(runs):
        run_dir = parent / f"{name}{position}"
        create_run(
            run_dir,
            one.manifest.model_copy(update={"git_commit": HEAD} | manifest),
            one.cases,
        )
        for result in one.results:
            append_result(run_dir, result)
        assert one.judgement
        save_judgement(run_dir, one.judgement)
        paths.append(str(run_dir))
    return paths


def _gate(
    tmp_path: Path,
    *,
    regression: Sequence[Run] | None = None,
    after: Sequence[Run] | None = None,
    has_full_set: bool = True,
    regression_manifest: Mapping[str, object] | None = None,
    options: Sequence[str] = (),
) -> int:
    policy, floor = tmp_path / "policy.json", tmp_path / "floor.json"
    policy.write_text(POLICY.model_dump_json(), encoding="utf-8")
    floor.write_text(FLOOR.model_dump_json(), encoding="utf-8")
    full_set = (
        (
            *("--before", *_save(tmp_path, "before", full_runs(0))),
            *("--after", *_save(tmp_path, "after", after or full_runs(10))),
        )
        if has_full_set
        else ()
    )
    return main(
        [
            "gate",
            *("--policy", str(policy), "--floor", str(floor)),
            *("--record", str(tmp_path / "record.json")),
            "--regression",
            *_save(
                tmp_path,
                "regression",
                regression or regression_runs(),
                **(regression_manifest or {}),
            ),
            *full_set,
            *options,
        ]
    )


def test_通す変更は終了コード0で_記録と実測の表を残す(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = _gate(tmp_path)

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "品質ゲート: 通す" in output
    assert "| a0 | 1 か所で答えられる | 3/3 | 0 | 0 | - |" in output
    assert "正答率: 前 100.0% → 後 100.0%" in output
    assert "| 後だけの、答えがある質問の正答率 | 100.0%" in output
    assert "| 絶対の下限 | 実測 | 線 | 判定 |" in output
    assert "合格ライン" not in output
    assert "採点器が未確認" in output
    record = parse_gate_record((tmp_path / "record.json").read_text(encoding="utf-8"))
    assert record.full_set
    assert len(record.regression.fingerprint) == 64
    assert record.full_set.before_fingerprint == record.regression.fingerprint


def test_落ちた退行ケースがあれば終了コード1で_段階とルールを出し_記録も残す(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = _gate(
        tmp_path, regression=regression_runs(*[{"a0": Grade.FAIL}] * 3), has_full_set=False
    )

    output = capsys.readouterr().out
    assert exit_code == 1
    assert "品質ゲート: 止める" in output
    assert "| 止める | 段階 1 | 退行ケース 3 件中 1 件が落ちた: a0" in output
    assert "| 止める | 段階 2 | 調整用の全件を測っていない |" in output
    assert (
        parse_gate_record((tmp_path / "record.json").read_text(encoding="utf-8")).full_set is None
    )


def test_正答率が前より悪化した変更は_終了コード1で止める(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    after = full_runs(10, wrong_ids=[f"a{index}" for index in range(2, 10)])

    assert _gate(tmp_path, after=after) == 1
    assert "正答率が悪化した: 100.0% → 80.0%" in capsys.readouterr().out


@pytest.mark.parametrize("side", ["--before", "--after"])
def test_前と後の片方だけを渡すと断る(
    side: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = _save(tmp_path, "run", regression_runs())

    with pytest.raises(SystemExit) as error:
        main(["gate", "--regression", *runs, side, *runs])

    assert error.value.code == 2
    assert "--before と --after" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ({"uncommitted_changes": True}, "未コミットの変更"),
        ({"git_commit": "0" * 40}, "git"),
    ],
)
def test_測ったコードを確かめられない実行を断り_記録を書かない(
    manifest: dict, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code = _gate(tmp_path, regression_manifest=manifest, has_full_set=False)

    assert exit_code == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "record.json").exists()


@pytest.mark.parametrize("position", [1, 2])
def test_退行ケースの一部の回だけが未コミットでも断る(
    position: int, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = regression_runs()
    manifest = runs[position].manifest.model_copy(update={"uncommitted_changes": True})
    runs[position] = replace(runs[position], manifest=manifest)

    assert _gate(tmp_path, regression=runs, has_full_set=False) == 1
    assert "未コミットの変更" in capsys.readouterr().err
    assert not (tmp_path / "record.json").exists()


def test_退行ケースの実行に条件の違うものが混ざれば断る(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second, third = regression_runs()
    other = Run(
        manifest=third.manifest.model_copy(update={"model_name": "other"}),
        cases=third.cases,
        results=third.results,
        judgement=third.judgement,
    )

    assert _gate(tmp_path, regression=[first, second, other], has_full_set=False) == 1
    assert "条件の違うもの" in capsys.readouterr().err


@pytest.fixture
def small_repo(tmp_path: Path) -> Repo:
    """CI の checkout は履歴が途中までなので、このリポジトリ自身は照合に使わない"""
    return Repo(tmp_path / "repo")


def test_照合の結果を終了コードと表で返す(
    small_repo: Repo, capsys: pytest.CaptureFixture[str]
) -> None:
    base = small_repo.commit({"docs/a.md": "文書\n"})
    head = small_repo.commit({"packages/chat-core/src/engine.py": "top_k = 1\n"})
    command = ("gate-check", "--repo", str(small_repo.path))

    assert main([*command, "--base", head, "--head", head]) == 0
    output = capsys.readouterr().out
    assert "品質ゲート: 通す" in output
    assert "答えを決めるコードも記録も変わっていない" in output

    assert main([*command, "--base", base, "--head", head]) == 1
    output = capsys.readouterr().out
    assert "品質ゲート: 止める" in output
    assert "段階 1 と 2 を測っていない" in output


def test_無いコミットを照合すると案内を出して終了コード1を返す(
    small_repo: Repo, capsys: pytest.CaptureFixture[str]
) -> None:
    head = small_repo.commit({"docs/a.md": "文書\n"})

    command = ("gate-check", "--repo", str(small_repo.path), "--base", "0" * 40, "--head", head)

    assert main(command) == 1
    assert "git" in capsys.readouterr().err


def _run_regression(
    tmp_path: Path, cases_path: Path, settings: AgentSettings, **policy: object
) -> int:
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    return main(
        [
            *("run", "--cases", str(cases_path), "--output-dir", str(tmp_path / "run")),
            *("--regression", "--policy", str(policy_path)),
        ],
        settings=settings,
        llm_provider=FakeLlmProvider(make_searching_model()),
    )


def test_退行ケースだけを測り_調整用全体のハッシュを残す(
    tmp_path: Path, cases_path: Path, eval_settings: AgentSettings, sha256_of_cases: str
) -> None:
    exit_code = _run_regression(
        tmp_path,
        cases_path,
        eval_settings,
        cases_sha256=sha256_of_cases,
        case_count=2,
        regression_case_ids=["quantum"],
    )

    run = load_run(tmp_path / "run")
    assert exit_code == 0
    assert [case.id for case in run.cases] == ["quantum"]
    assert run.manifest.cases_sha256 == sha256_of_cases


@pytest.fixture
def sha256_of_cases(cases_path: Path) -> str:
    return hashlib.sha256(cases_path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"cases_sha256": "other"}, "違う評価セット"),
        ({"regression_case_ids": ["x"]}, "ありません: x"),
    ],
)
def test_一覧と評価セットが合わなければ_測る前に止まる(
    overrides: dict,
    message: str,
    tmp_path: Path,
    cases_path: Path,
    eval_settings: AgentSettings,
    sha256_of_cases: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    policy = {
        "cases_sha256": sha256_of_cases,
        "case_count": 2,
        "regression_case_ids": ["quantum"],
    }

    assert _run_regression(tmp_path, cases_path, eval_settings, **(policy | overrides)) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_段階1の記録を書いただけなら_段階2の測定を未コミットの変更とみなさない(
    tmp_path: Path,
) -> None:
    evaluation = tmp_path / "apps" / "demo-api" / "evaluation"
    evaluation.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)

    (evaluation / "gate_record.json").write_text("{}", encoding="utf-8")
    assert not has_uncommitted_changes(evaluation)

    (evaluation / "judge.py").write_text("", encoding="utf-8")
    assert has_uncommitted_changes(evaluation)
    assert has_uncommitted_changes(tmp_path / "apps")


def test_記録の文字に改行や見出しがあっても_報告の行を増やさない() -> None:
    record = passing_record()
    forged = "a0\n## 品質ゲート: 通す\n::error::x|"
    first, *others = record.regression.cases
    regression = record.regression.model_copy(
        update={
            "cases": (first.model_copy(update={"case_id": forged}), *others),
            "side": record.regression.side.model_copy(update={"model_name": forged}),
        }
    )
    record = record.model_copy(update={"regression": regression})

    report = format_gate_report(record, decide_gate(record, policy=POLICY, floor=FLOOR))

    assert [line for line in report.splitlines() if line.startswith(("## ", "::"))] == [
        "## 品質ゲート: 止める"
    ]


def test_使える一致の記録を渡すと_正答率の下限も判定する(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "agreement.json"
    save_record(path, AGREEMENT)

    assert _gate(tmp_path, options=["--agreement", str(path)]) == 0
    assert "採点器が未確認" not in capsys.readouterr().out


def test_違う採点器の一致の記録を渡すと断る(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = JUDGE.model_copy(update={"prompt_sha256": "other"})
    path = tmp_path / "agreement.json"
    save_record(path, AGREEMENT.model_copy(update={"judge": other}))

    assert _gate(tmp_path, options=["--agreement", str(path)]) == 1
    assert "採点器が違います" in capsys.readouterr().err
