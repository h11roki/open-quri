"""PR の照合のテスト。使い捨ての git リポジトリに、マージ先と PR の組を作って確かめる"""

import json
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

from evaluation.gate import Severity
from evaluation.gate_check import GateCheckError, answer_fingerprint, check_change
from evaluation.gate_record import GateRecord
from evaluation.judge import identify_judge
from evaluation.record import AgreementRecord
from evaluation.run_store import Grade
from tests.evaluation.conftest import MODEL_NAME
from tests.evaluation.gate_builders import (
    CASES,
    FLOOR,
    JUDGE,
    POLICY,
    REGRESSION_IDS,
    UNLABELED_AGREEMENT,
    WEAK_AGREEMENT,
    Repo,
    full_runs,
    make_record,
    make_run,
    passing_record,
    regression_record,
    regression_runs,
    with_agreement,
)

REPO_ROOT = Path(__file__).parents[4]
EVALUATION = "apps/demo-api/evaluation"
ENGINE = "packages/chat-core/src/quri_chat_core/engine.py"
RECORD = f"{EVALUATION}/gate_record.json"
POLICY_FILE = f"{EVALUATION}/gate_policy.json"
FLOOR_FILE = f"{EVALUATION}/floor_lines.json"
ACCEPTANCE_FILE = f"{EVALUATION}/acceptance_lines.json"
BASE_FILES = {
    ENGINE: "top_k = 5\n",
    "apps/demo-api/src/main.py": "app = 1\n",
    "apps/demo-api/src/presentation/chat.py": "route = 1\n",
    f"{EVALUATION}/judge.py": "judge = 1\n",
    f"{EVALUATION}/README.md": "手順\n",
    POLICY_FILE: POLICY.model_dump_json(),
    FLOOR_FILE: FLOOR.model_dump_json(),
    ACCEPTANCE_FILE: FLOOR.model_dump_json(),
}


@pytest.fixture(scope="session")
def template(tmp_path_factory: pytest.TempPathFactory) -> Repo:
    """main に最初の記録まで入ったリポジトリ。作るのに時間がかかるので 1 度だけ作り、写して使う"""
    repo = Repo(tmp_path_factory.mktemp("template") / "repo")
    code = repo.commit(BASE_FILES)
    repo.commit({RECORD: _record(repo, before=code, after=code)})
    return repo


@pytest.fixture
def repo(template: Repo, tmp_path: Path) -> Repo:
    shutil.copytree(template.path, tmp_path / "repo")
    return Repo(tmp_path / "repo")


@pytest.fixture
def base(repo: Repo) -> str:
    return repo.git("rev-parse", "HEAD")


def _record(repo: Repo, *, before: str, after: str, record: GateRecord | None = None) -> str:
    """測った記録の指紋を、渡したコミットのものにする"""
    record = record or passing_record()
    head = answer_fingerprint(repo.path, after)
    full_set = record.full_set and record.full_set.model_copy(
        update={
            "before_fingerprint": answer_fingerprint(repo.path, before),
            "after_fingerprint": head,
        }
    )
    return record.model_copy(
        update={
            "regression": record.regression.model_copy(update={"fingerprint": head}),
            "full_set": full_set,
        }
    ).model_dump_json(indent=2)


def _dropped_record() -> GateRecord:
    runs = regression_runs(*[{"a0": Grade.FAIL}] * 3)
    return passing_record().model_copy(update={"regression": regression_record(runs)})


def _stops(repo: Repo, base: str, head: str) -> list[str]:
    result = check_change(repo.path, base=base, head=head)
    stops = [one.message for one in result.decision.findings if one.severity is Severity.STOP]
    assert result.decision.is_passed is not bool(stops)
    return stops


def test_答えも物差しも変えない変更を通す(repo: Repo, base: str) -> None:
    head = repo.commit(
        {
            "docs/a.md": "文書\n",
            "apps/demo-api/src/presentation/chat.py": "route = 2\n",
            f"{EVALUATION}/README.md": "手順 2\n",
        }
    )

    assert _stops(repo, base, head) == []


@pytest.mark.parametrize("path", [ENGINE, "apps/demo-api/src/main.py", "apps/demo-api/src/new.py"])
def test_答えを決めるコードだけを変えて測っていなければ止める(
    path: str, repo: Repo, base: str
) -> None:
    head = repo.commit({path: "changed = 1\n"})

    (stop,) = _stops(repo, base, head)

    assert "段階 1 と 2 を測っていない" in stop


def test_答えを変えて測った記録があれば通す(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 6\n"})
    head = repo.commit({RECORD: _record(repo, before=base, after=code)})

    assert _stops(repo, base, head) == []


def test_測ったあとに答えを変えた古い記録を止める(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 6\n"})
    repo.commit({RECORD: _record(repo, before=base, after=code)})
    head = repo.commit({ENGINE: "top_k = 1\n"})

    (stop,) = _stops(repo, base, head)

    assert "段階 1 と 2 を測っていない" in stop


def test_不合格の記録を止める(repo: Repo, base: str) -> None:
    dropped = _dropped_record()
    code = repo.commit({ENGINE: "top_k = 1\n"})
    head = repo.commit({RECORD: _record(repo, before=base, after=code, record=dropped)})

    (stop,) = _stops(repo, base, head)

    assert "退行ケース 3 件中 1 件が落ちた" in stop


def test_変更前がマージ先と違う記録を止める(repo: Repo, base: str) -> None:
    merged = repo.commit({ENGINE: "top_k = 6\n"})
    code = repo.commit({ENGINE: "top_k = 7\n"})
    head = repo.commit({RECORD: _record(repo, before=base, after=code)})

    (stop,) = _stops(repo, merged, head)

    assert "変更前の測定が、マージ先のコードのものではない" in stop


@pytest.mark.parametrize(
    "ruler",
    [f"{EVALUATION}/judge.py", ".github/workflows/quality-gate.yml", f"{EVALUATION}/new.json"],
)
def test_物差しだけの変更を通し_答えと一緒なら止める(ruler: str, repo: Repo, base: str) -> None:
    only_ruler = repo.commit({ruler: "changed = 1\n"})
    code = repo.commit({ENGINE: "top_k = 6\n"})
    both = repo.commit({RECORD: _record(repo, before=base, after=code)})

    assert _stops(repo, base, only_ruler) == []
    (stop,) = _stops(repo, base, both)
    assert f"答えを決めるコードと物差しを、同じ PR で変えている: {ruler}" in stop


def _json(model: str, **overrides: object) -> str:
    return json.dumps(json.loads(model) | overrides)


@pytest.mark.parametrize(
    ("path", "content", "message"),
    [
        (
            POLICY_FILE,
            _json(POLICY.model_dump_json(), regression_case_ids=["a0", "a1"]),
            "退行ケースが減った: n0",
        ),
        (FLOOR_FILE, _json(FLOOR.model_dump_json(), answerable_pass_rate=0.1), "線を緩めた"),
        (ACCEPTANCE_FILE, _json(FLOOR.model_dump_json(), completed_p95_s=20), "線を緩めた"),
        (FLOOR_FILE, "{}", "線が消えた"),
        (FLOOR_FILE, None, "ファイルが無いか、JSON として読めない"),
        (POLICY_FILE, "{", "JSON として読めない"),
        (POLICY_FILE, "[]", "JSON として読めない"),
    ],
)
def test_ケースか線を緩める変更は_それだけの変更でも止める(
    path: str, content: str | None, message: str, repo: Repo, base: str
) -> None:
    head = repo.commit({path: content})

    stops = _stops(repo, base, head)

    assert any(path in stop and message in stop for stop in stops)


def test_PRで下げた線ではなく_マージ先の線で記録を判定する(repo: Repo, base: str) -> None:
    wrong_ids = [f"a{index}" for index in range(2, 12)]
    low = make_record(
        before=full_runs(0, wrong_ids=wrong_ids), after=full_runs(10, wrong_ids=wrong_ids)
    )
    code = repo.commit(
        {
            ENGINE: "top_k = 1\n",
            FLOOR_FILE: _json(FLOOR.model_dump_json(), answerable_pass_rate=0.1),
        }
    )
    head = repo.commit({RECORD: _record(repo, before=base, after=code, record=low)})

    assert any("絶対の下限を満たさない" in stop for stop in _stops(repo, base, head))


def test_PRで減らした一覧ではなく_マージ先の一覧で記録を判定する(repo: Repo, base: str) -> None:
    full = passing_record()
    trimmed = full.model_copy(
        update={
            "regression": full.regression.model_copy(update={"cases": full.regression.cases[1:]})
        }
    )
    code = repo.commit(
        {
            ENGINE: "top_k = 1\n",
            POLICY_FILE: _json(POLICY.model_dump_json(), regression_case_ids=["a1", "n0"]),
        }
    )
    head = repo.commit({RECORD: _record(repo, before=base, after=code, record=trimmed)})

    assert any("退行ケースが一覧と違う" in stop for stop in _stops(repo, base, head))


@pytest.mark.parametrize("content", [None, "{}", "壊れた JSON"])
def test_記録を消すか壊す変更を止める(content: str | None, repo: Repo, base: str) -> None:
    head = repo.commit({RECORD: content})

    (stop,) = _stops(repo, base, head)

    assert "ゲートの記録" in stop


def test_記録だけを差し替える変更も照合する(repo: Repo, base: str) -> None:
    dropped = _dropped_record()
    passed = repo.commit({RECORD: _record(repo, before=base, after=base) + "\n"})
    failed = repo.commit({RECORD: _record(repo, before=base, after=base, record=dropped)})

    assert _stops(repo, base, passed) == []
    assert any("が落ちた" in stop for stop in _stops(repo, base, failed))


def test_mainで前に線を満たした状態へ戻す変更を_測り直さずに通して注意を出す(
    repo: Repo, base: str
) -> None:
    code = repo.commit({ENGINE: "top_k = 1\n"})
    merged = repo.commit({RECORD: _record(repo, before=base, after=code)})
    head = repo.commit({ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")})

    result = check_change(repo.path, base=merged, head=head)

    assert result.decision.is_passed
    (caution,) = result.decision.findings
    assert "main で前に、退行ケースと線を満たした状態へ戻す" in caution.message
    assert "入れ直しなら、測り直す" in caution.message


def test_前の状態へ戻す変更でも_下限を緩めていれば止める(repo: Repo, base: str) -> None:
    good = {ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")}
    merged = repo.commit(_measured(repo, base, "top_k = 6\n"))
    lower = {FLOOR_FILE: _json(FLOOR.model_dump_json(), answerable_pass_rate=0.1)}

    stops = _stops(repo, merged, repo.commit(good | lower))

    assert any("線を緩めた: answerable_pass_rate" in stop for stop in stops)


def _restoring_cautions(repo: Repo, *, restored: str, current: str) -> list[str]:
    """記録だけを restored から current に替えた main で、restored へ戻したときの注意"""
    repo.commit({RECORD: restored})
    base = repo.commit({RECORD: current})
    result = check_change(repo.path, base=base, head=repo.commit({RECORD: restored}))
    assert result.decision.is_passed
    return [one.message for one in result.decision.findings]


def test_前の状態へ戻すと採点器が替わるなら_前と後の採点器を注意で出す(
    repo: Repo, base: str
) -> None:
    current = _record(repo, before=base, after=base)

    judge_change, restored = _restoring_cautions(
        repo, restored=current.replace(JUDGE.model_name, "lenient"), current=current
    )

    assert judge_change.startswith(f"採点器を替えた: bedrock:{JUDGE.model_name}")
    assert "→ bedrock:lenient" in judge_change
    assert "状態へ戻す変更" in restored


def test_前の状態へ戻すと人との一致の記録が消えるなら_注意を出す(repo: Repo, base: str) -> None:
    without = with_agreement(passing_record(), None)

    lost, restored = _restoring_cautions(
        repo,
        restored=_record(repo, before=base, after=base, record=without),
        current=_record(repo, before=base, after=base),
    )

    assert "人との一致の記録が消える" in lost
    assert "--agreement を付けて" in lost
    assert "状態へ戻す変更" in restored


def test_前の状態へ戻すと採点器が基準に届かない記録になるなら_注意を出す(
    repo: Repo, base: str
) -> None:
    weak = with_agreement(passing_record(), WEAK_AGREEMENT)

    unconfirmed, restored = _restoring_cautions(
        repo,
        restored=_record(repo, before=base, after=base, record=weak),
        current=_record(repo, before=base, after=base),
    )

    assert "戻す先の記録では、採点器を人と照合できていない" in unconfirmed
    assert "一致が基準に届いていない" in unconfirmed
    assert "状態へ戻す変更" in restored


def test_コードだけを戻して記録を戻さない変更は止める(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 1\n"})
    merged = repo.commit({RECORD: _record(repo, before=base, after=code)})
    head = repo.commit({ENGINE: BASE_FILES[ENGINE]})

    assert _stops(repo, merged, head) != []


def test_戻された変更は_通った記録があっても測り直さずに入れ直せない(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 6\n"})
    bad = _record(repo, before=base, after=code)
    repo.commit({RECORD: bad})
    reverted = repo.commit(
        {ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")}
    )
    head = repo.commit({ENGINE: "top_k = 6\n", RECORD: bad})

    (stop,) = _stops(repo, reverted, head)

    assert "main から戻された変更" in stop


def test_測り直して戻された変更も_測り直さずに入れ直せない(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 6\n"})
    bad = _record(repo, before=base, after=code)
    merged = repo.commit({RECORD: bad})
    code = repo.commit({ENGINE: BASE_FILES[ENGINE]})
    reverted = repo.commit({RECORD: _record(repo, before=merged, after=code)})
    head = repo.commit({ENGINE: "top_k = 6\n", RECORD: bad})

    assert any("main から戻された変更" in stop for stop in _stops(repo, reverted, head))


def _measured(repo: Repo, base: str, engine: str) -> dict[str, str | None]:
    """engine に変えて測った PR のファイル。ブランチは進めない"""
    code = repo.commit({ENGINE: engine})
    files = {ENGINE: engine, RECORD: _record(repo, before=base, after=code)}
    repo.git("reset", "-q", "--hard", base)
    return files


def test_測り直して入れ直した変更をもう一度戻せて_同じ記録での入れ直しは止める(
    repo: Repo, base: str
) -> None:
    good = {ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")}
    bad = _measured(repo, base, "top_k = 1\n")
    remeasured = bad | {RECORD: f"{bad[RECORD]}\n"}

    merged = repo.commit(bad)
    reverted = repo.commit(good)
    merged_again = repo.commit(remeasured)
    reverted_again = repo.commit(good)
    relanded = repo.commit(remeasured)

    assert _stops(repo, merged, reverted) == []
    assert _stops(repo, reverted, merged_again) == []
    assert _stops(repo, merged_again, reverted_again) == []
    (stop,) = _stops(repo, reverted_again, relanded)
    assert "main から戻された変更" in stop


def test_コミットを分けたままマージして戻した変更も_入れ直しを止める(repo: Repo, base: str) -> None:
    good = {ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")}
    bad = _measured(repo, base, "top_k = 1\n")
    repo.commit({ENGINE: bad[ENGINE]})
    merged = repo.commit({RECORD: bad[RECORD]})
    repo.commit({RECORD: good[RECORD]})
    reverted = repo.commit({ENGINE: good[ENGINE]})
    repo.commit({ENGINE: bad[ENGINE]})
    relanded = repo.commit({RECORD: bad[RECORD]})

    assert _stops(repo, merged, reverted) == []
    (stop,) = _stops(repo, reverted, relanded)
    assert "main から戻された変更" in stop


def test_コードだけを赤のまま戻したあとも_入れ直しを止める(repo: Repo, base: str) -> None:
    bad = _measured(repo, base, "top_k = 1\n")
    repo.commit(bad)
    reverted = repo.commit({ENGINE: BASE_FILES[ENGINE]})
    relanded = repo.commit({ENGINE: bad[ENGINE]})

    (stop,) = _stops(repo, reverted, relanded)

    assert "main から戻された変更" in stop


def test_履歴が途中までしか無ければ_照合せずに断る(repo: Repo, base: str, tmp_path: Path) -> None:
    head = repo.commit({"docs/a.md": "文書\n"})
    shallow = tmp_path / "shallow"
    repo.git("clone", "-q", "--depth", "2", f"file://{repo.path}", str(shallow))

    with pytest.raises(GateCheckError, match="全部の履歴"):
        check_change(shallow, base=base, head=head)


@pytest.mark.parametrize("is_measured", [True, False], ids=["落ちた記録", "測っていないコード"])
def test_赤のままマージされた状態へは_別の変更のあとでも戻せない(
    is_measured: bool, repo: Repo, base: str
) -> None:
    code = repo.commit({ENGINE: "top_k = 1\n"})
    red = {
        ENGINE: "top_k = 1\n",
        RECORD: _record(repo, before=base, after=code, record=_dropped_record())
        if is_measured
        else _record(repo, before=base, after=base) + "\n",
    }
    repo.commit(red)
    code = repo.commit({ENGINE: "top_k = 7\n"})
    merged = repo.commit({RECORD: _record(repo, before=base, after=code)})

    assert _stops(repo, merged, repo.commit(red)) != []


def test_下限を上げたあとも_同じ状態へ2回戻せる(repo: Repo, base: str) -> None:
    good = {ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")}
    code = repo.commit({ENGINE: "top_k = 6\n"})
    repo.commit({RECORD: _record(repo, before=base, after=code)})
    repo.commit({FLOOR_FILE: _json(FLOOR.model_dump_json(), mean_cost_usd=0.00001)})
    reverted = repo.commit(good)
    code = repo.commit({ENGINE: "top_k = 7\n"})
    merged = repo.commit({RECORD: _record(repo, before=reverted, after=code)})

    assert _stops(repo, merged, repo.commit(good)) == []


def test_前と違う採点器の版で測った記録を止める(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 6\n"})
    text = _record(repo, before=base, after=code).replace(JUDGE.prompt_sha256, "0" * 64)

    stops = _stops(repo, base, repo.commit({RECORD: text}))

    assert any("採点器の版が、マージ先のものと違う" in stop for stop in stops)


def test_答えと一緒に採点器のモデルを替えた記録を止める(repo: Repo, base: str) -> None:
    lenient = identify_judge(provider="bedrock", model_name="lenient")
    text = _record(repo, before=base, after=repo.commit({ENGINE: "top_k = 6\n"}))
    text = text.replace(JUDGE.model_name, lenient.model_name)

    stops = _stops(repo, base, repo.commit({RECORD: text}))

    assert ["main を今の採点器で採点した、記録だけの PR" in stop for stop in stops] == [True]


@pytest.mark.parametrize(
    ("agreement", "message"),
    [
        (None, "一致の記録が無い。--agreement を付けて"),
        (WEAK_AGREEMENT, "一致が基準に届いていない"),
        (UNLABELED_AGREEMENT, f"後の回答のモデル（{MODEL_NAME}）に、人のラベルが無い"),
    ],
)
def test_マージ先で確かめた採点器を_確かめていない記録を_理由ごとに止める(
    agreement: AgreementRecord | None, message: str, repo: Repo, base: str
) -> None:
    code = repo.commit({ENGINE: "top_k = 6\n"})
    unconfirmed = with_agreement(passing_record(), agreement)
    head = repo.commit({RECORD: _record(repo, before=base, after=code, record=unconfirmed)})

    (stop,) = _stops(repo, base, head)

    assert message in stop


def test_答えを変えずに採点器だけを替えた記録に_前と後の採点器を注意で出す(
    repo: Repo, base: str
) -> None:
    text = _record(repo, before=base, after=base).replace(JUDGE.model_name, "lenient")

    result = check_change(repo.path, base=base, head=repo.commit({RECORD: text}))

    assert result.decision.is_passed
    (caution,) = result.decision.findings
    version = JUDGE.prompt_sha256[:12]
    assert caution.message == (
        f"採点器を替えた: bedrock:{JUDGE.model_name}（版 {version}） → "
        f"bedrock:lenient（版 {version}）"
    )


def test_マージ先の記録と違う索引で測った記録に注意を出す(repo: Repo, base: str) -> None:
    regression_cases = [case for case in CASES if case.id in REGRESSION_IDS]
    regression, before, after = (
        [make_run(cases, first + position, index_sha256="newer") for position in range(3)]
        for cases, first in ((regression_cases, 100), (CASES, 0), (CASES, 10))
    )
    record = make_record(regression=regression, before=before, after=after)
    code = repo.commit({ENGINE: "top_k = 6\n"})
    head = repo.commit({RECORD: _record(repo, before=base, after=code, record=record)})

    result = check_change(repo.path, base=base, head=head)

    assert result.decision.is_passed
    (caution,) = result.decision.findings
    assert "マージ先の記録と、モデル、温度、埋め込み、索引のどれかが違う" in caution.message


@pytest.mark.parametrize(
    "path", ["uv.lock", "packages/chat-core/pyproject.toml", "apps/demo-api/pyproject.toml"]
)
def test_依存だけを変えたら_測り直しを勧めて通す(path: str, repo: Repo, base: str) -> None:
    head = repo.commit({path: "changed\n"})

    result = check_change(repo.path, base=base, head=head)

    assert result.decision.is_passed
    assert ["依存を変えている" in one.message for one in result.decision.findings] == [True]


def test_ブランチの途中にだけあった状態へは_測り直さずに戻せない(repo: Repo, base: str) -> None:
    repo.git("switch", "-q", "-c", "topic")
    code = repo.commit({ENGINE: "top_k = 9\n"})
    passed_in_branch = _record(repo, before=base, after=code)
    repo.commit({RECORD: passed_in_branch})
    code = repo.commit({ENGINE: "top_k = 6\n"})
    repo.commit({RECORD: _record(repo, before=base, after=code)})
    repo.git("switch", "-q", "main")
    repo.git("merge", "-q", "--no-ff", "topic", "-m", "merge")
    merged = repo.git("rev-parse", "HEAD")
    head = repo.commit({ENGINE: "top_k = 9\n", RECORD: passed_in_branch})

    assert any("変更前の測定" in stop for stop in _stops(repo, merged, head))


def test_マージ先を取り込んでいない変更を_取り込むまで止める(repo: Repo) -> None:
    repo.git("switch", "-q", "-c", "topic")
    topic = repo.commit({"docs/a.md": "文書\n"})
    repo.git("switch", "-q", "main")
    raised = repo.commit({FLOOR_FILE: _json(FLOOR.model_dump_json(), answerable_pass_rate=0.65)})
    repo.git("merge", "-q", "--no-ff", "topic", "-m", "merge")
    merged = repo.git("rev-parse", "HEAD")

    (stop,) = _stops(repo, raised, topic)

    assert "マージ先の最新を取り込んでいない" in stop
    assert _stops(repo, raised, merged) == []


def test_赤のままマージされた状態へは_測り直さずに戻せない(repo: Repo, base: str) -> None:
    code = repo.commit({ENGINE: "top_k = 1\n"})
    failed = _record(repo, before=base, after=code, record=_dropped_record())
    repo.commit({RECORD: failed})
    reverted = repo.commit(
        {ENGINE: BASE_FILES[ENGINE], RECORD: repo.git("show", f"{base}:{RECORD}")}
    )
    head = repo.commit({ENGINE: "top_k = 1\n", RECORD: failed})

    assert any("が落ちた" in stop for stop in _stops(repo, reverted, head))


@pytest.mark.parametrize(
    ("path", "content"),
    [
        (FLOOR_FILE, _json(FLOOR.model_dump_json(), answerable_pass_rate=60)),
        (
            POLICY_FILE,
            _json(POLICY.model_dump_json(), regression_case_ids=["a0", "a1", "n0", "a0"]),
        ),
    ],
)
def test_厳しくしても_読めなくなる値は止める(
    path: str, content: str, repo: Repo, base: str
) -> None:
    (changed,) = _stops(repo, base, repo.commit({path: content}))
    without = repo.commit({path: None})
    (added,) = _stops(repo, without, repo.commit({path: content}))

    assert "値が正しくない" in changed
    assert "値が正しくない" in added


def test_項目を足すだけの変更は通す(repo: Repo, base: str) -> None:
    head = repo.commit(
        {
            FLOOR_FILE: _json(FLOOR.model_dump_json(), new_line=1),
            POLICY_FILE: _json(POLICY.model_dump_json(), new_field=1),
        }
    )

    result = check_change(repo.path, base=base, head=head)

    assert result.decision.is_passed
    assert ["知らない項目" in one.message for one in result.decision.findings] == [True, True]


def test_マージ先の一覧が壊れていても_直す変更は通す(repo: Repo) -> None:
    broken = repo.commit({POLICY_FILE: "{}", FLOOR_FILE: "{"})
    head = repo.commit({POLICY_FILE: BASE_FILES[POLICY_FILE], FLOOR_FILE: BASE_FILES[FLOOR_FILE]})

    assert _stops(repo, broken, head) == []


def test_マージ先に一覧が無ければ_答えを変える変更を止める(repo: Repo) -> None:
    base = repo.commit({POLICY_FILE: None, FLOOR_FILE: None})
    code = repo.commit({ENGINE: "top_k = 6\n"})
    head = repo.commit({RECORD: _record(repo, before=base, after=code)})

    (stop,) = _stops(repo, base, head)

    assert "マージ先の gate_policy.json か floor_lines.json を読めない" in stop


def test_指紋は作業中のファイルに左右されず_中身と場所と実行権限で決まる(
    repo: Repo, base: str
) -> None:
    before = answer_fingerprint(repo.path, base)
    (repo.path / ENGINE).write_text("未コミット", encoding="utf-8")

    assert answer_fingerprint(repo.path, base) == before
    assert answer_fingerprint(repo.path / "apps", base) == before

    (repo.path / ENGINE).write_text(BASE_FILES[ENGINE], encoding="utf-8")
    (repo.path / ENGINE).chmod(0o755)
    executable = repo.commit({})
    assert answer_fingerprint(repo.path, executable) != before

    moved = repo.commit({ENGINE: None, ENGINE.replace("engine", "moved"): BASE_FILES[ENGINE]})
    assert answer_fingerprint(repo.path, moved) != before


def test_無いコミットを断る(repo: Repo, base: str) -> None:
    with pytest.raises(GateCheckError, match="git"):
        check_change(repo.path, base=base, head="0" * 40)


def test_PRの照合コードを骨抜きにしても_マージ先のコードで止まる(tmp_path: Path) -> None:
    """本物のコードを使い捨てのリポジトリに写し、両方の側の照合を実際に動かす"""
    repo = Repo(tmp_path / "repo")
    for name in ("apps/demo-api/src", EVALUATION, "packages/chat-core/src"):
        shutil.copytree(
            REPO_ROOT / name, repo.path / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    base = repo.commit({POLICY_FILE: BASE_FILES[POLICY_FILE], FLOOR_FILE: BASE_FILES[FLOOR_FILE]})
    repo.git("worktree", "add", "-q", "--detach", str(tmp_path / "base"), base)
    checker = repo.path / EVALUATION / "gate_check.py"
    gutted = checker.read_text(encoding="utf-8") + (
        "\n\ndef check_change(*_args: object, **_kwargs: object) -> CheckedChange:\n"
        "    return CheckedChange(record=None, decision=GateDecision(findings=()))\n"
    )
    head = repo.commit(
        {
            f"{EVALUATION}/gate_check.py": gutted,
            "packages/chat-core/src/quri_chat_core/retriever.py": "changed = 1\n",
        }
    )

    def check(side: Path) -> subprocess.CompletedProcess[str]:
        command: Sequence[str] = (
            *(sys.executable, "-m", "evaluation", "gate-check"),
            *("--repo", str(repo.path), "--base", base, "--head", head),
        )
        return subprocess.run(
            command, cwd=side / "apps/demo-api", check=False, capture_output=True, text=True
        )

    assert check(repo.path).returncode == 0
    stopped = check(tmp_path / "base")
    assert stopped.returncode == 1
    assert "答えを決めるコードと物差しを、同じ PR で変えている" in stopped.stdout
    assert f"{EVALUATION}/gate_check.py" in stopped.stdout
