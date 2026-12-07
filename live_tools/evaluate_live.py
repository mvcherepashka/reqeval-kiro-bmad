"""Метрики запусков настоящих Kiro и BMAD Method (Claude Haiku 4.5, ручные запуски).

Вход:  <инструмент>_live_<N>.json — замечания запуска (JSON из ответа инструмента);
       manual_matches.json — ручная проверка сопоставления (исправления к автоматическому);
       ../experiment/spotter_truth.json — эталон.
Выход: live_summary.json — по каждому запуску и в среднем полнота и точность в двух вариантах:
       «авто» (то же правило, что в имитациях) и «ручная» (после проверки человеком).
Запуск: python evaluate_live.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reqeval"))
import reqeval  # noqa: E402

TOOLS = {"kiro": "Kiro", "bmad": "BMAD Method"}


def evaluate(findings, truth, overrides):
    found_auto, found_manual, v_auto, v_manual = set(), set(), 0, 0
    for f in findings:
        auto = reqeval.auto_match(f, truth)
        manual = overrides[f["id"]] if f["id"] in overrides else auto
        if auto:
            found_auto.add(auto)
            v_auto += 1
        if manual:
            found_manual.add(manual)
            v_manual += 1
    n, m = len(findings), len(truth)
    return {"findings": n,
            "auto": {"found": sorted(found_auto), "recall": len(found_auto) / m, "precision": v_auto / n},
            "manual": {"found": sorted(found_manual), "recall": len(found_manual) / m, "precision": v_manual / n}}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    truth = reqeval.read_table(HERE.parent / "experiment" / "spotter_truth.json")
    manual = json.loads((HERE / "manual_matches.json").read_text(encoding="utf-8"))
    out = {"model": "Claude Haiku 4.5", "tools": {}}
    for key, name in TOOLS.items():
        files = sorted((p for p in HERE.glob(f"{key}_live_*.json") if re.fullmatch(rf"{key}_live_\d+\.json", p.name)),
                       key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        runs = []
        for p in files:
            n = p.stem.rsplit("_", 1)[1]
            r = evaluate(json.loads(p.read_text(encoding="utf-8")), truth, manual.get(f"{key}_{n}", {}))
            r["run"] = int(n)
            runs.append(r)
            print(f"{name} {n}: замечаний {r['findings']}, полнота авто {r['auto']['recall']:.2f} / "
                  f"ручн. {r['manual']['recall']:.2f}, точность авто {r['auto']['precision']:.2f} / "
                  f"ручн. {r['manual']['precision']:.2f}")
        summary = {}
        for kind in ("auto", "manual"):
            summary[kind] = {m: {"mean": float(np.mean([r[kind][m] for r in runs])),
                                 "sd": float(np.std([r[kind][m] for r in runs], ddof=1))}
                             for m in ("recall", "precision")}
            sets = [set(r[kind]["found"]) for r in runs]
            summary[kind]["found_by_defect"] = {d["id"]: sum(d["id"] in s for s in sets) for d in truth}
        summary["findings_mean"] = float(np.mean([r["findings"] for r in runs]))
        out["tools"][key] = {"runs": runs, "summary": summary}
        s = summary["manual"]
        print(f"  {name}: {len(runs)} запусков; ручная полнота {s['recall']['mean']:.2f} ± {s['recall']['sd']:.2f}, "
              f"точность {s['precision']['mean']:.2f} ± {s['precision']['sd']:.2f}")
    k, b = ([r["manual"]["recall"] for r in out["tools"][t]["runs"]] for t in ("kiro", "bmad"))
    p = float(stats.mannwhitneyu(k, b, alternative="two-sided").pvalue)
    out["mann_whitney_recall_manual"] = {"p": p}
    print(f"Манн–Уитни (ручная полнота, Kiro и BMAD): p = {p:.3f}")
    (HERE / "live_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
