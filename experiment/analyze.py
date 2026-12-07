"""Статистическая обработка прогонов и графики.

Вход:  runs/<подход>_<номер>.json и *_meta.json (их создаёт ../reqeval/llm_review.py),
       spotter_truth.json (эталон).
Выход: analysis.json — все числа: метрики прогонов, средние с бутстреп-интервалами,
       результаты проверки гипотез, частоты обнаружения дефектов, ресурсы;
       figures/*.png — графики для отчёта и тезисов.

Что проверяется (уровень значимости 0,05):
  H0-1: распределения полноты (точности, F1, числа замечаний) у трёх подходов одинаковы —
        критерий Краскела–Уоллиса; при отклонении — попарный критерий Манна–Уитни
        с поправкой Холма на множественные сравнения; величина эффекта — дельта Клиффа.
  H0-2: для отдельного дефекта доля прогонов, в которых он найден, у двух подходов одинакова —
        точный критерий Фишера (прогоны независимы) с поправкой Холма по 12 дефектам.
Прогоны разных подходов независимы (новый разговор с моделью), поэтому применяются
критерии для независимых выборок; распределения метрик дискретны и не обязаны быть
нормальными, поэтому критерии непараметрические.

Запуск: python analyze.py [папка с подпапкой runs]
"""
from __future__ import annotations

import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reqeval"))
import reqeval  # noqa: E402

# Папка с прогонами: по умолчанию эта (прогоны работы); другую можно передать аргументом:
# python analyze.py ../colab_runs
BASE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE
RUNS = BASE / "runs"
FIG = BASE / "figures"
APPROACHES = {"plain": "Простой запрос", "bmad": "Подход BMAD", "kiro": "Подход Kiro"}
SHORT = {"plain": "Простой", "bmad": "BMAD", "kiro": "Kiro", "kiro2x": "2× проверка"}
COLORS = {"plain": "#9e9e9e", "bmad": "#4a7bb7", "kiro": "#d9822b", "kiro2x": "#7b4fa8"}
SOURCES = {}  # подход -> (папка, префикс файлов), если прогоны лежат не в runs/
TYPES = {"ambiguous": "неоднозначность", "unverifiable": "непроверяемость", "inconsistent": "противоречие",
         "incomplete": "неполнота", "compound": "составное"}
METRICS = {"recall": "Полнота", "precision": "Точность", "f1": "F1", "findings": "Замечаний"}
ALPHA = 0.05
SEED = 2026


def run_files(approach: str) -> list[Path]:
    folder, prefix = SOURCES.get(approach, ("runs", approach))
    folder = RUNS if folder == "runs" else BASE / folder
    files = [p for p in folder.glob(f"{prefix}_*.json") if re.fullmatch(rf"{prefix}_\d+\.json", p.name)]
    return sorted(files, key=lambda p: int(p.stem.split("_")[1]))


def holm(pvalues: list[float]) -> list[float]:
    """Поправка Холма–Бонферрони: скорректированные p-значения в исходном порядке."""
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


def cliffs_delta(a, b) -> float:
    """Дельта Клиффа: P(a > b) − P(a < b); |δ| < 0,147 — пренебрежимо, < 0,33 — мало, < 0,474 — средне."""
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b)))


def bootstrap_ci(values, n=10000, level=0.95) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    v = np.asarray(values, dtype=float)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def mean_pairwise_jaccard(sets: list[set]) -> float:
    """Средний индекс Жаккара между всеми парами прогонов (не убывает с ростом числа прогонов,
    в отличие от доли «найдено всегда / найдено хоть раз»)."""
    vals = [len(a & b) / len(a | b) if a | b else 1.0 for a, b in combinations(sets, 2)]
    return float(np.mean(vals)) if vals else 1.0


def load():
    truth = reqeval.read_table(HERE / "spotter_truth.json")
    data = {}
    for key in APPROACHES:
        runs = []
        for p in run_files(key):
            r = reqeval.evaluate_run(reqeval.read_table(p), truth)
            meta_p = p.with_name(p.stem + "_meta.json")
            r["meta"] = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
            r["run"] = int(p.stem.split("_")[1])
            runs.append(r)
        data[key] = runs
    return truth, data


def analyze(truth, data) -> dict:
    out = {"alpha": ALPHA, "defects": len(truth), "approaches": {}, "tests": {}, "defect_detection": {}}
    keys = [k for k in APPROACHES if data[k]]

    # 1. Описательная статистика
    for k in keys:
        runs = data[k]
        a = {"runs": len(runs), "model": sorted({r["meta"].get("model", "?") for r in runs})}
        for m in METRICS:
            v = [r[m] for r in runs]
            a[m] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                    "median": float(np.median(v)), "ci95": bootstrap_ci(v), "values": v}
        sets = [set(r["found"]) for r in runs]
        always, ever = set.intersection(*sets), set.union(*sets)
        a["stability_all_any"] = len(always) / len(ever) if ever else 1.0
        a["stability_pairwise_jaccard"] = mean_pairwise_jaccard(sets)
        a["recall_by_type"] = {t: float(np.mean([r["recall_by_type"].get(t, 0.0) for r in runs])) for t in TYPES}
        a["recall_union"] = len(ever) / len(truth)  # если объединить замечания всех прогонов
        # Ресурсы (токены и чистое время записываются начиная с прогона 4)
        with_tokens = [r["meta"] for r in runs if "prompt_tokens" in r["meta"]]
        a["resources"] = {
            "requests_per_run": int(np.median([m.get("requests", 0) for m in with_tokens])) if with_tokens else None,
            "runs_with_tokens": len(with_tokens),
            "prompt_tokens_mean": float(np.mean([m["prompt_tokens"] for m in with_tokens])) if with_tokens else None,
            "completion_tokens_mean": float(np.mean([m["completion_tokens"] for m in with_tokens])) if with_tokens else None,
            "api_seconds_mean": float(np.mean([m["api_seconds"] for m in with_tokens])) if with_tokens else None,
            "findings_to_review_mean": a["findings"]["mean"],
        }
        out["approaches"][k] = a

    # 2. H0-1: метрики прогонов не различаются
    for m in METRICS:
        groups = [data[k] and [r[m] for r in data[k]] for k in keys]
        if len(keys) < 2 or min(len(g) for g in groups) < 2:
            continue
        test = {}
        if len(keys) >= 3:
            try:
                h, p = stats.kruskal(*groups)
            except ValueError:  # все значения одинаковы (например, в режиме --dry-run): различий нет
                h, p = 0.0, 1.0
            test["kruskal_wallis"] = {"H": float(h), "p": float(p), "reject_H0": bool(p < ALPHA)}
        pairs = list(combinations(keys, 2))
        raw = [float(np.nan_to_num(stats.mannwhitneyu([r[m] for r in data[a]], [r[m] for r in data[b]],
                                                      alternative="two-sided").pvalue, nan=1.0))
               for a, b in pairs]
        test["pairwise_mann_whitney_holm"] = [
            {"pair": f"{a} vs {b}", "p": p, "p_holm": ph, "reject_H0": bool(ph < ALPHA),
             "cliffs_delta": cliffs_delta([r[m] for r in data[a]], [r[m] for r in data[b]])}
            for (a, b), p, ph in zip(pairs, raw, holm(raw))]
        out["tests"][m] = test

    # 3. H0-2: частота обнаружения каждого дефекта
    for d in truth:
        out["defect_detection"][d["id"]] = {
            "type": d["type"], "req_ids": d["req_ids"],
            "found": {k: sum(d["id"] in r["found"] for r in data[k]) for k in keys},
            "runs": {k: len(data[k]) for k in keys}}
    fisher = {}
    for a, b in combinations(keys, 2):
        rows, raw = [], []
        for did, info in out["defect_detection"].items():
            fa, fb, na, nb = info["found"][a], info["found"][b], info["runs"][a], info["runs"][b]
            p = float(stats.fisher_exact([[fa, na - fa], [fb, nb - fb]]).pvalue)
            rows.append({"defect": did, a: f"{fa}/{na}", b: f"{fb}/{nb}", "p": p})
            raw.append(p)
        for row, ph in zip(rows, holm(raw)):
            row["p_holm"], row["reject_H0"] = ph, bool(ph < ALPHA)
        fisher[f"{a} vs {b}"] = rows
    out["tests"]["defect_fisher_holm"] = fisher
    return out


# --- Графики -----------------------------------------------------------------

def plots(truth, data, res) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12})
    FIG.mkdir(exist_ok=True)
    keys = [k for k in APPROACHES if data[k]]
    comma = lambda v: f"{v:.1f}".replace(".", ",")  # noqa: E731
    saved = []

    def finish(fig, ax, name):
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = FIG / name
        fig.savefig(path, dpi=300)
        plt.close(fig)
        saved.append(path)

    # 1. Средние метрики с 95 % бутстреп-интервалами
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x, w = np.arange(3), 0.8 / len(keys)
    for i, k in enumerate(keys):
        a = res["approaches"][k]
        means = [a[m]["mean"] for m in ("recall", "precision", "f1")]
        err = np.array([[a[m]["mean"] - a[m]["ci95"][0], a[m]["ci95"][1] - a[m]["mean"]]
                        for m in ("recall", "precision", "f1")]).T
        ax.bar(x + (i - (len(keys) - 1) / 2) * w, means, w, yerr=err, capsize=3, label=APPROACHES[k], color=COLORS[k],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(x, ["Полнота", "Точность", "F1"])
    ax.set_ylim(0, 1.05)
    ax.set_yticks(np.linspace(0, 1, 6), [comma(v) for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", lw=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(keys), loc="upper center", frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.15))
    finish(fig, ax, "metrics_ci.png")

    # 2. Диаграммы размаха по прогонам
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.8), sharey=True)
    for ax, m in zip(axes, ("recall", "precision", "f1")):
        vals = [[r[m] for r in data[k]] for k in keys]
        bp = ax.boxplot(vals, patch_artist=True, widths=0.6, showfliers=False, medianprops={"color": "black"})
        for patch, k in zip(bp["boxes"], keys):
            patch.set_facecolor(COLORS[k])
        rng = np.random.default_rng(SEED)
        for i, v in enumerate(vals, 1):
            ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "k.", ms=3)
        ax.set_xticks(range(1, len(keys) + 1), [SHORT[k] for k in keys], fontsize=9, rotation=20)
        ax.set_title(METRICS[m], fontsize=12)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", lw=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(np.linspace(0, 1, 6), [comma(v) for v in np.linspace(0, 1, 6)])
    fig.tight_layout()
    fig.savefig(FIG / "boxplots.png", dpi=300)
    plt.close(fig)
    saved.append(FIG / "boxplots.png")

    # 3. Тепловая карта: в какой доле прогонов найден каждый дефект
    ids = [d["id"] for d in truth]
    mat = np.array([[res["defect_detection"][i]["found"][k] / res["defect_detection"][i]["runs"][k]
                     for i in ids] for k in keys])
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(mat):
        n = res["defect_detection"][ids[c]]["runs"][keys[r]]
        ax.text(c, r, f"{round(v * n)}/{n}", ha="center", va="center", fontsize=8.5,
                color="white" if v > 0.6 else "black")
    ax.set_xticks(range(len(ids)), [f"{i}\n{TYPES[d['type']][:6]}." for i, d in zip(ids, truth)], fontsize=8.5)
    ax.set_yticks(range(len(keys)), [APPROACHES[k] for k in keys], fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, ticks=np.linspace(0, 1, 6))
    cb.ax.set_yticklabels([comma(v) for v in np.linspace(0, 1, 6)])
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "defect_heatmap.png", dpi=300)
    plt.close(fig)
    saved.append(FIG / "defect_heatmap.png")

    # 4. Полнота по типам дефектов
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    x = np.arange(len(TYPES))
    for i, k in enumerate(keys):
        ax.bar(x + (i - (len(keys) - 1) / 2) * w, [res["approaches"][k]["recall_by_type"][t] for t in TYPES], w,
               label=APPROACHES[k], color=COLORS[k], edgecolor="black", linewidth=0.4)
    ax.set_xticks(x, ["неоднознач-\nность", "непроверя-\nемость", "противо-\nречие", "неполнота",
                      "составное\nтребование"])
    ax.set_ylabel("Средняя полнота")
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.linspace(0, 1, 6), [comma(v) for v in np.linspace(0, 1, 6)])
    ax.grid(axis="y", lw=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(keys), loc="upper center", frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 1.17))
    finish(fig, ax, "recall_by_type.png")
    return saved


def report(res) -> None:
    print(f"Дефектов в эталоне: {res['defects']}, уровень значимости {res['alpha']}")
    for k, a in res["approaches"].items():
        r = a["resources"]
        print(f"\n{APPROACHES[k]}: прогонов {a['runs']}")
        for m, name in METRICS.items():
            print(f"  {name:<10} {a[m]['mean']:.3f} ± {a[m]['sd']:.3f}  (95% ДИ {a[m]['ci95'][0]:.3f}–{a[m]['ci95'][1]:.3f})")
        print(f"  устойчивость: всегда/хоть раз {a['stability_all_any']:.2f}, "
              f"средний Жаккар между прогонами {a['stability_pairwise_jaccard']:.2f}; "
              f"полнота объединения прогонов {a['recall_union']:.2f}")
        if r["runs_with_tokens"]:
            print(f"  ресурсы ({r['runs_with_tokens']} прогонов): запросов {r['requests_per_run']}, "
                  f"токенов {r['prompt_tokens_mean']:.0f} + {r['completion_tokens_mean']:.0f}, "
                  f"время модели {r['api_seconds_mean']:.1f} с")
    print()
    for m, t in res["tests"].items():
        if m == "defect_fisher_holm":
            continue
        kw = t.get("kruskal_wallis")
        if kw:
            print(f"{METRICS[m]}: Краскел–Уоллис H = {kw['H']:.2f}, p = {kw['p']:.4f}"
                  f"{' — различие значимо' if kw['reject_H0'] else ''}")
        for pw in t["pairwise_mann_whitney_holm"]:
            print(f"    {pw['pair']}: p (Холм) = {pw['p_holm']:.4f}, δ Клиффа = {pw['cliffs_delta']:+.2f}"
                  f"{' *' if pw['reject_H0'] else ''}")
    print("\nДефекты, на которых подходы различаются значимо (Фишер, Холм):")
    any_sig = False
    for pair, rows in res["tests"]["defect_fisher_holm"].items():
        for row in rows:
            if row["reject_H0"]:
                any_sig = True
                print(f"  {pair}: {row['defect']} {row}")
    if not any_sig:
        print("  нет")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    truth, data = load()
    res = analyze(truth, data)
    (BASE / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    report(res)
    for p in plots(truth, data, res):
        print("график:", p)


if __name__ == "__main__":
    main()
