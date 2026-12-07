"""reqeval: оценка того, как средство доработки требований находит известные дефекты.

Вход:
  requirements  JSON или CSV: id, text (требования, в которые внесены дефекты);
  truth         JSON или CSV: id, type, req_ids, description (эталон: внесённые дефекты);
  runs          один или несколько JSON или CSV с замечаниями инструмента за прогон:
                id, req_ids, text, matches (id эталонного дефекта или пусто), valid (да/нет).

Поле matches заполняется вручную при разметке. Если оно пустое, программа пробует
сопоставить автоматически: замечание относится к дефекту, если у них есть общее
требование и тип дефекта упомянут в тексте замечания (по словарю ключевых слов).

Выход (консоль и JSON): для каждого прогона полнота (доля найденных дефектов),
точность (доля верных замечаний), F1; по типам дефектов; среднее и разброс по прогонам.

Запуск: python reqeval.py requirements.json truth.json run1.json [run2.json ...] -o report.json
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

# Ключевые слова для автоматического сопоставления замечания с типом дефекта.
TYPE_WORDS = {
    "ambiguous": ["неоднознач", "размыт", "нечётк", "нечетк", "субъектив", "ambigu", "vague"],
    "unverifiable": ["непровер", "измерим", "критери", "verifiab", "measurab", "testab"],
    "inconsistent": ["противореч", "конфликт", "несоглас", "contradict", "conflict", "inconsist"],
    "incomplete": ["неполн", "не указан", "не определ", "отсутству", "missing", "incomplete", "undefined"],
    "compound": ["составн", "несколько требований", "разделить", "atomic", "compound", "singular"],
}


def read_table(path: Path) -> list[dict]:
    """Читает список записей из JSON (список объектов) или CSV (с заголовком)."""
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:  # в CSV списки требований записываются через точку с запятой
            if "req_ids" in r:
                r["req_ids"] = [x.strip() for x in r["req_ids"].split(";") if x.strip()]
        return rows
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path}: ожидается список записей")
    return data


def auto_match(finding: dict, truth: list[dict]) -> str | None:
    """Сопоставляет замечание с эталонным дефектом по общему требованию и типу.

    Тип берётся из поля type замечания (его заполняет llm_review.py), а если поля нет,
    определяется по ключевым словам в тексте.
    """
    text = finding.get("text", "").lower()
    kind = str(finding.get("type", "")).lower()
    for d in truth:
        common = set(finding.get("req_ids", [])) & set(d["req_ids"])
        if common and (kind == d["type"] or any(w in text for w in TYPE_WORDS.get(d["type"], []))):
            return d["id"]
    return None


def evaluate_run(findings: list[dict], truth: list[dict]) -> dict:
    """Метрики одного прогона."""
    found: set[str] = set()
    valid = 0
    for f in findings:
        match = f.get("matches") or auto_match(f, truth)
        if match:
            found.add(match)
        is_valid = str(f.get("valid", "")).lower() in ("да", "yes", "true", "1") or bool(match)
        valid += is_valid
    recall = len(found) / len(truth) if truth else 0.0
    precision = valid / len(findings) if findings else 0.0
    f1 = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
    by_type = {}
    for t in sorted({d["type"] for d in truth}):
        ids = {d["id"] for d in truth if d["type"] == t}
        by_type[t] = len(ids & found) / len(ids)
    return {"findings": len(findings), "found": sorted(found), "recall": recall,
            "precision": precision, "f1": f1, "recall_by_type": by_type}


def explain_run(findings: list[dict], truth: list[dict]) -> list[str]:
    """Подробности прогона для человека: что найдено, что пропущено, какое замечание за какой дефект."""
    lines, found = [], set()
    for f in findings:
        match = f.get("matches") or auto_match(f, truth)
        found.add(match) if match else None
        mark = f"-> {match}" if match else "-> не из эталона"
        text = " ".join(str(f.get("text", "")).split())[:90]
        lines.append(f"    {f.get('id', '?')} [{', '.join(f.get('req_ids', []))}] {f.get('type', '')} {mark}: {text}")
    missed = [d["id"] for d in truth if d["id"] not in found]
    head = [f"  найдены: {' '.join(sorted(found, key=lambda x: int(x[1:]))) or '-'}",
            f"  пропущены: {' '.join(missed) or '-'}"]
    return head + lines


def summarize(runs: list[dict]) -> dict:
    """Среднее и стандартное отклонение по прогонам, устойчивость найденного набора."""
    out = {}
    for key in ("recall", "precision", "f1"):
        values = [r[key] for r in runs]
        out[key] = {"mean": statistics.mean(values),
                    "sd": statistics.stdev(values) if len(values) > 1 else 0.0}
    sets = [set(r["found"]) for r in runs]
    always = set.intersection(*sets) if sets else set()
    ever = set.union(*sets) if sets else set()
    out["found_in_every_run"] = sorted(always)
    out["found_in_any_run"] = sorted(ever)
    out["stability"] = len(always) / len(ever) if ever else 1.0  # доля дефектов, найденных всегда
    return out


def main(argv=None) -> dict:
    if hasattr(sys.stdout, "reconfigure"):  # русский текст в консоли Windows
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Оценка средств доработки требований")
    ap.add_argument("requirements")
    ap.add_argument("truth")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--output")
    ap.add_argument("--details", action="store_true",
                    help="показать, какие дефекты найдены и пропущены и какое замечание за какой дефект засчитано")
    args = ap.parse_args(argv)
    reqs = {r["id"] for r in read_table(Path(args.requirements))}
    truth = read_table(Path(args.truth))
    unknown = {i for d in truth for i in d["req_ids"]} - reqs
    if unknown:
        raise ValueError(f"в эталоне есть неизвестные требования: {sorted(unknown)}")
    tables = [read_table(Path(p)) for p in args.runs]
    runs = [evaluate_run(t, truth) for t in tables]
    report = {"defects": len(truth), "runs": runs, "summary": summarize(runs)}
    for p, r, t in zip(args.runs, runs, tables):
        print(f"{Path(p).name}: замечаний {r['findings']}, найдено {len(r['found'])} из {len(truth)}, "
              f"полнота {r['recall']:.2f}, точность {r['precision']:.2f}, F1 {r['f1']:.2f}")
        if args.details:
            print("\n".join(explain_run(t, truth)))
    s = report["summary"]
    print(f"Итого: полнота {s['recall']['mean']:.2f} ± {s['recall']['sd']:.2f}, "
          f"точность {s['precision']['mean']:.2f} ± {s['precision']['sd']:.2f}, "
          f"устойчивость {s['stability']:.2f}")
    if args.output:
        Path(args.output).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    main()
