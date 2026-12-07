"""Тесты reqeval: авторский пример, эталонный пример из статьи, форматы и ошибки входа."""
import csv
import json
import random
from pathlib import Path

import pytest

import reqeval

EX = Path(__file__).resolve().parent.parent / "examples"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_author_example_matches_expected_output():
    """Авторский пример: выход совпадает с посчитанным вручную author_expected.json."""
    report = reqeval.main([str(EX / "author_requirements.json"), str(EX / "author_truth.json"),
                           str(EX / "author_run1.json"), str(EX / "author_run2.json")])
    expected = load(EX / "author_expected.json")
    assert report["runs"][0]["found"] == expected["runs"][0]["found"]
    for got, exp in zip(report["runs"], expected["runs"]):
        for key in ("recall", "precision", "f1"):
            assert got[key] == pytest.approx(exp[key])
    assert report["summary"]["stability"] == pytest.approx(expected["summary"]["stability"])


def test_csv_input_gives_same_result_as_json(tmp_path):
    """Те же данные в CSV (списки требований через точку с запятой) дают тот же результат."""
    def to_csv(src, dst):
        rows = load(src)
        with open(dst, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: ";".join(v) if isinstance(v, list) else v for k, v in r.items()})
    names = ["author_requirements", "author_truth", "author_run1"]
    for n in names:
        to_csv(EX / f"{n}.json", tmp_path / f"{n}.csv")
    a = reqeval.main([str(EX / f"{n}.json") for n in names])
    b = reqeval.main([str(tmp_path / f"{n}.csv") for n in names])
    assert a["runs"] == b["runs"]


def test_auto_match_by_requirement_and_keyword():
    """Пустое поле matches: сопоставление по общему требованию и слову типа дефекта."""
    truth = [{"id": "D1", "type": "ambiguous", "req_ids": ["R2"]}]
    assert reqeval.auto_match({"req_ids": ["R2"], "text": "Неоднозначная формулировка"}, truth) == "D1"
    assert reqeval.auto_match({"req_ids": ["R3"], "text": "Неоднозначная формулировка"}, truth) is None
    assert reqeval.auto_match({"req_ids": ["R2"], "text": "Опечатка"}, truth) is None


def test_unknown_requirement_in_truth_is_rejected(tmp_path):
    (tmp_path / "r.json").write_text('[{"id": "R1", "text": "x"}]', encoding="utf-8")
    (tmp_path / "t.json").write_text('[{"id": "D1", "type": "ambiguous", "req_ids": ["R9"]}]', encoding="utf-8")
    (tmp_path / "f.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        reqeval.main([str(tmp_path / n) for n in ("r.json", "t.json", "f.json")])


@pytest.mark.parametrize("size", [1, 50, 2000])
def test_variable_size_input(tmp_path, size):
    """Входные файлы произвольного размера: найдено ровно столько, сколько размечено."""
    rnd = random.Random(size)
    reqs = [{"id": f"R{i}", "text": "t"} for i in range(size)]
    truth = [{"id": f"D{i}", "type": rnd.choice(list(reqeval.TYPE_WORDS)), "req_ids": [f"R{i}"]} for i in range(size)]
    hit = [d for d in truth if rnd.random() < 0.5]
    run = [{"id": f"F{i}", "req_ids": d["req_ids"], "text": "", "matches": d["id"]} for i, d in enumerate(hit)]
    for name, data in (("r", reqs), ("t", truth), ("f", run)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    report = reqeval.main([str(tmp_path / n) for n in ("r.json", "t.json", "f.json")])
    assert report["runs"][0]["recall"] == pytest.approx(len(hit) / size)
