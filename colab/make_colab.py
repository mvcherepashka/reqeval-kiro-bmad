"""Собирает блокнот Google Colab и архив проекта для него.

Выход (в этой папке):
  reqeval_colab.ipynb   — блокнот: установка, ключи, тесты, контрольные примеры, анализ, новые прогоны;
  reqeval_project.zip   — программы и данные (reqeval/, experiment/) без ключей и временных файлов.

В Colab: открыть блокнот (Файл → Загрузить блокнот), выполнить ячейки по порядку;
в ячейке загрузки выбрать reqeval_project.zip.
Запуск: python make_colab.py
"""
import zipfile
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SKIP_NAMES = {".env", "api_keys.py", "out.json", "runs_4_10.log", "runs_kiro_v2.log", "протокол.txt", "make_results.py", ".env.example"}
SKIP_DIRS = {"__pycache__", ".pytest_cache", "dry_run", "figures", ".venv", "runs_kiro_v1", "kiro_v1"}


def build_zip() -> Path:
    out = HERE / "reqeval_project.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("reqeval", "experiment"):
            for p in sorted((ROOT / folder).rglob("*")):
                rel = p.relative_to(ROOT)
                if p.is_dir() or p.name in SKIP_NAMES or SKIP_DIRS & set(rel.parts) or p.suffix == ".pyc":
                    continue
                z.write(p, rel.as_posix())
    return out


MD, CODE = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    MD("""# Оценка средств проверки требований на основе LLM (Kiro, BMAD Method)

Работа 4 по курсу «Методы тестирования программного обеспечения». Автор: М.В. Федоров.

Блокнот воспроизводит эксперимент из отчёта:

1. **Установка** зависимостей.
2. **Загрузка проекта** (`reqeval_project.zip`: программы `reqeval/` и данные `experiment/`).
3. **Ключи API** по стандартной схеме курса: файл `api_keys.py`, переменные окружения важнее, иначе `getpass`.
4. **Модульные тесты** программ (23 теста, без сети).
5. **Контрольный пример**: авторский, результат посчитан вручную — выход программы сверяется с ним.
6. **Статистическая обработка сохранённых прогонов работы** (по 10 прогонов трёх подходов): средние с бутстреп-интервалами, критерии Краскела–Уоллиса, Манна–Уитни (поправка Холма), точный критерий Фишера по дефектам, графики. Все числа — в `analysis.json`.
7. **Новые прогоны** на своём ключе (по желанию) — пишутся в отдельную папку `colab_runs`, сохранённые прогоны работы не затрагиваются.

Объект тестирования — 20 требований к системе Spotter (голосовой помощник пилота автосимулятора Assetto Corsa) с 12 внесёнными дефектами пяти типов по ISO/IEC/IEEE 29148; эталон — `experiment/spotter_truth.json`."""),
    MD("## 1. Установка"),
    CODE("%pip install -q scipy matplotlib pytest httpx langchain-gigachat"),
    MD("## 2. Загрузка проекта\nВ Colab выберите файл `reqeval_project.zip`. При локальном запуске (блокнот лежит в папке `Доклад/colab`) загрузка не нужна."),
    CODE("""import os, sys, zipfile, pathlib

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    ROOT = pathlib.Path("/content/reqeval_project")
    if not (ROOT / "reqeval").exists():
        from google.colab import files
        uploaded = files.upload()                      # выбрать reqeval_project.zip
        zipfile.ZipFile(next(iter(uploaded))).extractall(ROOT)
else:
    ROOT = pathlib.Path.cwd().parent                   # папка Доклад
os.chdir(ROOT / "reqeval")
sys.path.insert(0, str(ROOT / "reqeval"))
print("Рабочая папка:", os.getcwd())
print(sorted(p.name for p in (ROOT / "experiment").iterdir())[:12], "...")"""),
    MD("""## 3. Ключи API

Стандартная схема курса: ключи хранятся в отдельном файле `api_keys.py` (имя только такое) со словарём `API_KEYS`; переменные окружения имеют приоритет; если ключа нет, он запрашивается через `getpass`. Образец со всеми именами ключей — `reqeval/api_keys.example.py`.

Где брать ключи:

| Провайдер | Имя ключа | Где получить |
|---|---|---|
| Groq (использован в работе, модель `openai/gpt-oss-120b`) | `GROQ_API_KEY` | https://console.groq.com/keys |
| Google Gemini | `GOOGLE_API_KEY` | https://aistudio.google.com/apikey |
| YandexGPT | `YANDEX_API_KEY`, `YANDEX_FOLDER_ID` | https://yandex.cloud/ru/docs/foundation-models/quickstart/yandexgpt |
| Sber GigaChat | `GIGACHAT_CREDENTIALS` | https://developers.sber.ru/studio/ |
| xAI Grok | `XAI_API_KEY` | https://console.x.ai/ |
| Alibaba Qwen | `DASHSCOPE_API_KEY` | https://bailian.console.alibabacloud.com/ |
| OpenRouter | `OPENROUTER_API_KEY` | https://openrouter.ai/keys |

Ключ нужен только для раздела 7 (новые прогоны). Разделы 4–6 работают без ключа."""),
    CODE('''import os
from getpass import getpass

# Локальные ключи читаются из api_keys.py (НАЗВАНИЕ ТОЛЬКО ТАКОЕ); переменные окружения имеют приоритет.
try:
    from api_keys import API_KEYS as _LOCAL_API_KEYS
except ImportError:
    _LOCAL_API_KEYS = {}
_api_keys = dict(_LOCAL_API_KEYS)

def get_api_key(name):
    key = os.environ.get(name) or _api_keys.get(name)
    if not key:
        key = getpass(f"Введите {name}: ").strip()
        if not key:
            raise ValueError(f"Не задан ключ {name}")
        _api_keys[name] = key
    return key

import llm_review
PROVIDER = "groq"                  # groq, gemini, yandex, gigachat, grok, qwen, openrouter, anthropic
MODEL = "openai/gpt-oss-120b"      # пусто — модель провайдера по умолчанию (llm_review.PROVIDERS)
print({k: (v[2], v[3]) for k, v in llm_review.PROVIDERS.items()})'''),
    MD("## 4. Модульные тесты\nОжидается `23 passed`: проверяются алгоритм оценки, разбор ответов модели, ключи и провайдеры (без обращения к сети)."),
    CODE("!python -m pytest -q tests"),
    MD("## 5. Контрольные примеры\n**Авторский пример** (глава 3 отчёта): 5 требований, 3 дефекта, 2 прогона; ожидается полнота 0,67/0,67, точность 0,75/1,00, устойчивость 0,33."),
    CODE('''import json, reqeval
rep = reqeval.main(["examples/author_requirements.json", "examples/author_truth.json",
                    "examples/author_run1.json", "examples/author_run2.json"])
expected = json.loads(open("examples/author_expected.json", encoding="utf-8").read())
def close(a, b):
    if isinstance(a, dict): return all(close(a[k], b[k]) for k in b)
    if isinstance(a, list): return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float): return abs(a - b) < 1e-3
    return a == b
print("Совпадает с эталонным выходом:", close(rep, expected))'''),
    MD("## 6. Статистическая обработка прогонов работы\nСохранённые прогоны: `experiment/runs/<подход>_<номер>.json` (замечания), `*_raw.txt` (полный разговор с моделью), `*_meta.json` (модель, время, токены)."),
    CODE("!python ../experiment/analyze.py"),
    CODE('''from IPython.display import Image, display
for name in ("metrics_ci", "boxplots", "defect_heatmap", "recall_by_type"):
    display(Image(filename=str(ROOT / "experiment" / "figures" / f"{name}.png"), width=720))'''),
    MD("## 7. Новые прогоны на своём ключе (по желанию)\nПрогоны пишутся в `colab_runs/`, затем обрабатываются тем же скриптом. В работе было 10 прогонов на подход; для быстрой проверки достаточно 2."),
    CODE('''RUNS = 2
key_name = llm_review.PROVIDERS[PROVIDER][2]
os.environ[key_name] = get_api_key(key_name)
if PROVIDER == "yandex":
    os.environ["YANDEX_FOLDER_ID"] = get_api_key("YANDEX_FOLDER_ID")
model_arg = f"--model {MODEL}" if MODEL else ""
!python llm_review.py --provider {PROVIDER} {model_arg} --runs {RUNS} --out ../colab_runs'''),
    CODE('''!python ../experiment/analyze.py ../colab_runs
for name in ("metrics_ci", "defect_heatmap"):
    display(Image(filename=str(ROOT / "colab_runs" / "figures" / f"{name}.png"), width=720))'''),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"}, "colab": {"provenance": []}})

if __name__ == "__main__":
    nbf.write(nb, HERE / "reqeval_colab.ipynb")
    print(HERE / "reqeval_colab.ipynb")
    print(build_zip())
