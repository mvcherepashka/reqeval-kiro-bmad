"""llm_review: проверка требований языковой моделью через API и подсчёт метрик программой reqeval.

Сравниваются три подхода к доработке требований на одной и той же модели:
  plain  простой запрос: «найди дефекты в требованиях»;
  bmad   подход BMAD Method: модель работает в роли аналитика по контрольному списку;
  kiro   подход Kiro: сначала каждое требование переписывается в нотации EARS,
         затем требования и их EARS-запись анализируются на противоречия, неоднозначности и пропуски.
Kiro и BMAD Method здесь не запускаются: воспроизводится их способ работы с моделью,
чтобы эксперимент мог повторить любой человек со своим ключом API.

Ключи (по схеме курса): файл api_keys.py рядом с программой (образец: api_keys.example.py) со словарём
API_KEYS; переменные окружения важнее файла; если ключа нет нигде, он запрашивается через getpass.
Провайдер выбирается переменной LLM_PROVIDER (или ключом --provider): groq, gemini, yandex, qwen, grok,
openrouter, gigachat, anthropic — тогда адрес API, имя ключа и модель по умолчанию берутся из PROVIDERS.

Настройки без провайдера: файл .env рядом с программой (образец: .env.example)
или переменные окружения с теми же именами (они важнее файла):
  LLM_API_KEY      ключ API (не нужен с ключом --dry-run);
  LLM_MODEL        модель, например llama-3.3-70b-versatile (Groq) или google/gemma-4-31b-it:free (OpenRouter);
  LLM_BASE_URL     адрес API, по умолчанию https://openrouter.ai/api/v1 (OpenRouter);
  LLM_PROTOCOL     openai (OpenRouter, OpenAI, DeepSeek, Ollama и др.) или anthropic;
  LLM_TEMPERATURE  температура выборки, по умолчанию 0.7.
  LLM_MAX_TOKENS   предел длины ответа, по умолчанию 4096 (бесплатный Groq считает его в лимит 8000 токенов в минуту).

Запуск (из папки reqeval):
  python llm_review.py --list-free                      список бесплатных моделей OpenRouter
  python llm_review.py --list-models                    модели, доступные по ключу у провайдера LLM_BASE_URL
  python llm_review.py --runs 3                         эксперимент: 3 прогона каждого подхода
  python llm_review.py --runs 3 --dry-run               то же без сети, на встроенной заглушке модели
  python llm_review.py --start 4 --runs 7               добавить прогоны 4–10 к уже сделанным 1–3
  python llm_review.py --show                           результаты сохранённых прогонов подробно (без сети)
Результат: ../experiment/runs/<подход>_<номер>.json (замечания), *_raw.txt (ответы модели),
           *_meta.json (модель, время), ../experiment/<подход>_report.json (метрики reqeval).
С ключом --dry-run всё пишется в ../experiment/dry_run/, настоящие прогоны не затрагиваются.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import reqeval

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent / "experiment"
APPROACHES = ("plain", "bmad", "kiro")
TYPES = ("ambiguous", "unverifiable", "inconsistent", "incomplete", "compound")
REQ_ID = re.compile(r"\b(?:FR|NFR|C|R)\d+\b")  # R1, R2… — номера в маленьком примере (examples/author_*)
# Своё имя программы в запросах: защита Cloudflare (Groq и др.) отвечает 403 «error code: 1010»
# на стандартное имя Python-urllib.
USER_AGENT = "llm-review/1.0 (reqeval)"

# --- Тексты запросов ---------------------------------------------------------

TASK_INTRO = "Ниже требования к программе Spotter — голосовому помощнику для пилота в автосимуляторе Assetto Corsa."
TASK_CHECK = ("Проверь их качество: найди неоднозначные, непроверяемые, противоречивые, "
              "неполные и составные требования. Для каждой найденной проблемы укажи номер требования "
              "(или несколько), в чём проблема и как её исправить. Не переписывай требования целиком.")
TASK = f"{TASK_INTRO} {TASK_CHECK}"

ANSWER_FORMAT = (
    "Ответь только JSON без пояснений вокруг, по-русски, в таком виде:\n"
    '{"findings": [{"req_ids": ["FR1"], "type": "ambiguous", '
    '"text": "в чём проблема", "fix": "как исправить"}]}\n'
    "Поле type — одно из: ambiguous (неоднозначность), unverifiable (непроверяемость), "
    "inconsistent (противоречие между требованиями), incomplete (неполнота), "
    "compound (составное требование), other (прочее). Одна проблема — одна запись.")

BMAD_ROLE = (
    "Ты — бизнес-аналитик команды разработки (роль Analyst в методике BMAD Method). "
    "Ты проверяешь документ требований перед передачей его менеджеру продукта и архитектору. "
    "Работай строго по контрольному списку и проверь каждое требование по каждому пункту:\n"
    "1. Однозначность: нет ли слов, которые разные люди поймут по-разному (быстро, удобно, при необходимости).\n"
    "2. Проверяемость: можно ли написать тест, есть ли число, порог, единица измерения.\n"
    "3. Согласованность: не противоречит ли требование другим (сравни пороги, сроки, режимы).\n"
    "4. Полнота: что произойдёт в краевых случаях и при сбоях, всё ли определено, нет ли «будет определено позже».\n"
    "5. Атомарность: не описывает ли одно требование несколько независимых функций.\n"
    "Делай допущения явными и не придумывай проблем, которых нет в тексте.")

KIRO_EARS = (
    "Ты работаешь как среда разработки от спецификации (spec-driven development, подход Kiro). "
    "Перепиши каждое требование в нотации EARS (Easy Approach to Requirements Syntax): "
    "«КОГДА <событие>, СИСТЕМА ДОЛЖНА <реакция>», «ПОКА <состояние>, …», «ЕСЛИ <нежелательное событие>, "
    "ТО СИСТЕМА ДОЛЖНА …», «СИСТЕМА ДОЛЖНА …». Для каждого требования дай одну или несколько "
    "EARS-строк с его номером. Если требование нельзя записать в EARS без догадок, так и отметь и "
    "напиши, каких сведений не хватает. Ответь списком строк вида «FR1: …».")

KIRO_ANALYZE = (
    "Теперь проанализируй требования перед переходом к проектированию, как функция анализа "
    "требований в Kiro: найди логические противоречия, неоднозначности, конфликтующие ограничения "
    "и пропуски. Используй исходный текст и свою EARS-запись: места, которые не удалось записать "
    "в EARS, указывают на проблемы.")


def requirements_text(reqs: list[dict]) -> str:
    return "\n".join(f"{r['id']}. {r['text']}" for r in reqs)


def conversation(approach: str, reqs: list[dict]) -> list[list[dict]]:
    """Шаги разговора с моделью: список сообщений для каждого запроса (у kiro их два)."""
    body = f"{TASK}\n\nТребования:\n{requirements_text(reqs)}"
    if approach == "plain":
        return [[{"role": "user", "content": f"{body}\n\n{ANSWER_FORMAT}"}]]
    if approach == "bmad":
        return [[{"role": "system", "content": BMAD_ROLE},
                 {"role": "user", "content": f"{body}\n\n{ANSWER_FORMAT}"}]]
    if approach == "kiro":
        # Шаг 1 — только требования и запись в EARS. Задание «найди дефекты» сюда не входит:
        # получив его сразу, модель отвечает на него и пропускает EARS-запись.
        first = [{"role": "system", "content": KIRO_EARS},
                 {"role": "user", "content": f"{TASK_INTRO}\n\nТребования:\n{requirements_text(reqs)}"}]
        second = [{"role": "user", "content": f"{KIRO_ANALYZE}\n\n{TASK_CHECK}\n\n{ANSWER_FORMAT}"}]
        return [first, second]
    raise ValueError(f"неизвестный подход: {approach}")


# --- Настройки из файла .env -------------------------------------------------

def load_env_file(path: Path = HERE / ".env") -> list[str]:
    """Читает строки ИМЯ=значение из файла .env в переменные окружения.

    Пустые строки и строки с # пропускаются, кавычки вокруг значения снимаются.
    Уже заданные переменные окружения не перезаписываются: они важнее файла.
    Файл .env в git не попадает (.gitignore), образец без ключа — .env.example.
    """
    loaded = []
    if not path.exists():
        return loaded
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = (part.strip() for part in line.split("=", 1))
        value = value.strip('"').strip("'")
        if name and value and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded


# --- Ключи и провайдеры (схема курса: api_keys.py, окружение главнее, иначе getpass) ---

# Откуда брать ключи (ссылки для api_keys.example.py и отчёта):
#   groq       https://console.groq.com/keys                      (бесплатный тариф)
#   gemini     https://aistudio.google.com/apikey                 (бесплатный тариф)
#   yandex     https://yandex.cloud/ru/docs/foundation-models/    (API-ключ сервисного аккаунта + id каталога)
#   qwen       https://bailian.console.alibabacloud.com/          (DashScope, международный регион)
#   grok       https://console.x.ai/                              (xAI)
#   openrouter https://openrouter.ai/keys                          (есть бесплатные модели)
#   gigachat   https://developers.sber.ru/studio/                 (ключ авторизации, scope GIGACHAT_API_PERS)
#   anthropic  https://console.anthropic.com/settings/keys
PROVIDERS = {
    #  имя: (протокол, адрес API, имя ключа в API_KEYS, модель по умолчанию)
    "groq": ("openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "gemini": ("openai", "https://generativelanguage.googleapis.com/v1beta/openai", "GOOGLE_API_KEY",
               "gemini-2.5-flash"),
    "yandex": ("openai", "https://llm.api.cloud.yandex.net/v1", "YANDEX_API_KEY", "yandexgpt/latest"),
    "qwen": ("openai", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY",
             "qwen-plus"),
    "grok": ("openai", "https://api.x.ai/v1", "XAI_API_KEY", "grok-3-mini"),
    "openrouter": ("openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "openai/gpt-oss-120b:free"),
    "gigachat": ("gigachat", "", "GIGACHAT_CREDENTIALS", "GigaChat-2-Max"),
    "anthropic": ("anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", "claude-haiku-4-5"),
}


def local_api_keys() -> dict:
    """Словарь API_KEYS из файла api_keys.py рядом с программой (имя файла — только такое)."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        from api_keys import API_KEYS  # type: ignore
    except ImportError:
        return {}
    return dict(API_KEYS)


def get_api_key(name: str, ask: bool = True) -> str:
    """Ключ: переменная окружения → api_keys.py → ввод через getpass (ключ нигде не сохраняется)."""
    key = os.environ.get(name) or local_api_keys().get(name, "")
    if not key and ask and sys.stdin and sys.stdin.isatty():
        key = getpass.getpass(f"Введите {name}: ").strip()
        if key:
            os.environ[name] = key  # только на время работы программы
    return key


# --- Обращение к API ---------------------------------------------------------

def settings(dry_run: bool) -> dict:
    provider = os.environ.get("LLM_PROVIDER", "").lower()
    if provider:
        if provider not in PROVIDERS:
            raise SystemExit(f"LLM_PROVIDER должен быть одним из: {', '.join(PROVIDERS)}")
        protocol, base_url, key_name, model = PROVIDERS[provider]
        s = {"provider": provider, "protocol": protocol,
             "base_url": base_url,
             "model": os.environ.get("LLM_MODEL", model),
             "key": "" if dry_run else get_api_key(key_name),
             "temperature": float(os.environ.get("LLM_TEMPERATURE", "0.7"))}
        if provider == "yandex":  # модель YandexGPT задаётся вместе с каталогом облака
            folder = get_api_key("YANDEX_FOLDER_ID")
            if folder and not s["model"].startswith("gpt://"):
                s["model"] = f"gpt://{folder}/{s['model']}"
        if dry_run:
            s.update(model="dry-run", key="")
        elif not s["key"]:
            raise SystemExit(f"нет ключа {key_name}: впишите его в api_keys.py или в переменную окружения")
        return s
    s = {"provider": "", "protocol": os.environ.get("LLM_PROTOCOL", "openai").lower(),
         "base_url": os.environ.get("LLM_BASE_URL", "").rstrip("/"),
         "model": os.environ.get("LLM_MODEL", ""),
         "key": os.environ.get("LLM_API_KEY", ""),
         "temperature": float(os.environ.get("LLM_TEMPERATURE", "0.7"))}
    if not s["base_url"]:
        s["base_url"] = "https://api.anthropic.com/v1" if s["protocol"] == "anthropic" else "https://openrouter.ai/api/v1"
    if dry_run:
        s.update(model="dry-run", key="")
    elif not s["model"]:
        raise SystemExit("задайте модель: $env:LLM_MODEL = \"...\" (список бесплатных: --list-free)")
    elif not s["key"] and "localhost" not in s["base_url"] and "127.0.0.1" not in s["base_url"]:
        raise SystemExit("задайте ключ: $env:LLM_API_KEY = \"...\" (ключ не сохраняется в файлы)")
    if s["key"] and not (s["key"].isascii() and " " not in s["key"]):
        raise SystemExit("в ключе LLM_API_KEY есть русские буквы или пробелы: скопируйте ключ заново целиком")
    if s["protocol"] not in ("openai", "anthropic", "gigachat"):
        raise SystemExit("LLM_PROTOCOL должен быть openai или anthropic")
    return s


def post_json(url: str, payload: dict, headers: dict, attempts: int = 5, wait_s: float = 10.0) -> dict:
    """POST с повтором при перегрузке (429), ошибке сервера (5xx) и обрыве связи."""
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(1, attempts + 1):
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                            "User-Agent": USER_AGENT, **headers})
        try:
            t0 = time.perf_counter()
            with urllib.request.urlopen(req, timeout=300) as resp:
                reply = json.loads(resp.read().decode("utf-8"))
            if isinstance(reply, dict):
                reply["_seconds"] = time.perf_counter() - t0  # время удачного запроса, без ожиданий
            return reply
        except urllib.error.HTTPError as e:
            text = e.read().decode("utf-8", errors="replace")[:300]
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == attempts:
                raise RuntimeError(f"API ответил {e.code}: {text}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == attempts:
                raise RuntimeError(f"нет связи с API: {e}") from e
        print(f"  повтор через {wait_s * attempt:.0f} с (попытка {attempt} из {attempts})", flush=True)
        time.sleep(wait_s * attempt)
    raise AssertionError("недостижимо")


# Учёт ресурсов текущего прогона: токены и чистое время ответа модели (без ожиданий при повторах).
USAGE = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "api_seconds": 0.0}


def _count(reply: dict, seconds: float) -> None:
    u = reply.get("usage") or {}
    USAGE["requests"] += 1
    USAGE["prompt_tokens"] += int(u.get("prompt_tokens", u.get("input_tokens", 0)) or 0)
    USAGE["completion_tokens"] += int(u.get("completion_tokens", u.get("output_tokens", 0)) or 0)
    USAGE["api_seconds"] += seconds


def chat_gigachat(s: dict, messages: list[dict]) -> str:
    """GigaChat через langchain-gigachat, как в стандартном файле подключения курса
    (pip install langchain-gigachat). Сертификат НУЦ Минцифры обычно не установлен,
    поэтому проверка сертификата отключается, как в примерах Сбера."""
    from langchain_gigachat import GigaChat  # type: ignore
    llm = GigaChat(credentials=s["key"], scope=os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
                   model=s["model"], temperature=s["temperature"], verify_ssl_certs=False, timeout=300)
    started = time.perf_counter()
    reply = llm.invoke([(m["role"] if m["role"] != "assistant" else "ai", m["content"]) for m in messages])
    usage = (reply.response_metadata or {}).get("token_usage") or {}
    _count({"usage": usage}, time.perf_counter() - started)
    return reply.content or ""


def chat(s: dict, messages: list[dict]) -> str:
    """Один запрос к модели, возвращает текст ответа."""
    if s["protocol"] == "gigachat":
        return chat_gigachat(s, messages)
    if s["protocol"] == "anthropic":
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        payload = {"model": s["model"], "max_tokens": 4096, "temperature": s["temperature"],
                   "messages": [m for m in messages if m["role"] != "system"]}
        if system:
            payload["system"] = system
        reply = post_json(f"{s['base_url']}/messages", payload,
                          {"x-api-key": s["key"], "anthropic-version": "2023-06-01"})
        _count(reply, reply.pop("_seconds", 0.0))
        return "".join(part.get("text", "") for part in reply.get("content", []))
    payload = {"model": s["model"], "temperature": s["temperature"], "max_tokens": int(os.environ.get("LLM_MAX_TOKENS", "4096")), "messages": messages}
    headers = {"Authorization": f"Bearer {s['key']}"} if s["key"] else {}
    reply = post_json(f"{s['base_url']}/chat/completions", payload, headers)
    _count(reply, reply.pop("_seconds", 0.0))
    if "choices" not in reply:
        raise RuntimeError(f"неожиданный ответ API: {json.dumps(reply, ensure_ascii=False)[:300]}")
    return reply["choices"][0]["message"]["content"] or ""


def fake_chat(messages: list[dict]) -> str:
    """Заглушка модели для --dry-run: словарная проверка без сети (как простой анализатор «запахов»)."""
    last = messages[-1]["content"]
    if "JSON" not in last:
        return "EARS-запись пропущена в режиме --dry-run."
    reqs = re.findall(r"^((?:FR|NFR|C)\d+)\. (.*)$", "\n".join(m["content"] for m in messages), re.M)
    rules = [("ambiguous", r"быстр|удобн|понятн|при необходимости|достаточн|по возможности"),
             ("unverifiable", r"заметн|существенн|хорош|надёжн"),
             ("incomplete", r"позднее|позже|и т\. ?д|уточня"),
             ("compound", r" а также |, а кроме того")]
    findings = [{"req_ids": [rid], "type": t, "text": f"признак «{t}» по словарю", "fix": "уточнить"}
                for rid, text in reqs for t, pat in rules if re.search(pat, text, re.I)]
    return json.dumps({"findings": findings}, ensure_ascii=False)


def parse_findings(text: str, known_ids: set[str]) -> list[dict]:
    """Извлекает замечания из ответа модели: JSON может быть в блоке ```json или среди текста."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidate = fence.group(1) if fence else text
    start = min([i for i in (candidate.find("{"), candidate.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("в ответе модели нет JSON")
    data, _ = json.JSONDecoder().raw_decode(candidate[start:])
    items = data.get("findings", []) if isinstance(data, dict) else data
    out = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        raw_ids = item.get("req_ids") or item.get("requirements") or []
        ids = REQ_ID.findall(" ".join(map(str, raw_ids if isinstance(raw_ids, list) else [raw_ids])))
        ids = [i for i in dict.fromkeys(ids) if i in known_ids]
        kind = str(item.get("type", "other")).strip().lower()
        text_part = " ".join(str(item.get(k, "")) for k in ("text", "fix")).strip()
        out.append({"id": f"F{len(out) + 1}", "req_ids": ids, "type": kind if kind in TYPES else "other",
                    "text": text_part, "matches": "", "valid": ""})
    return out


HINTS = ("Подсказка: 401 — неверный ключ (проверьте LLM_API_KEY в .env); 404 — нет такой модели или адреса "
         "(список: --list-models); 403 — сервис не пускает из этой сети; 429 — исчерпан лимит, попробуйте позже.")


# --- Эксперимент -------------------------------------------------------------

def run_once(s: dict, approach: str, reqs: list[dict], dry_run: bool,
             attempts: int = 3) -> tuple[list[dict], str, float, int]:
    """Один прогон подхода: замечания, полный журнал разговора, время в секундах и число попыток.

    Если ответ модели не удалось разобрать (оборванный или испорченный JSON), разговор
    начинается заново, до attempts раз; журнал содержит все попытки.
    """
    started = time.perf_counter()
    USAGE.update(requests=0, prompt_tokens=0, completion_tokens=0, api_seconds=0.0)
    log = []
    for attempt in range(1, attempts + 1):
        history: list[dict] = []
        for step in conversation(approach, reqs):
            history += step
            answer = fake_chat(history) if dry_run else chat(s, history)
            history.append({"role": "assistant", "content": answer})
            log += [f"### {m['role']}\n{m['content']}" for m in step] + [f"### assistant\n{answer}"]
        try:
            findings = parse_findings(history[-1]["content"], {r["id"] for r in reqs})
            return findings, "\n\n".join(log), time.perf_counter() - started, attempt
        except ValueError as e:  # json.JSONDecodeError тоже ValueError
            if attempt == attempts:
                raise ValueError(f"ответ модели не разобран после {attempts} попыток: {e}") from e
            print(f"  ответ не разобран ({e}), попытка {attempt + 1} из {attempts}", flush=True)
            log.append(f"### попытка {attempt} не разобрана: {e}")
    raise AssertionError("недостижимо")


def run_files(out_dir: Path, approach: str) -> list[Path]:
    """Файлы замечаний всех прогонов подхода по порядку номеров (plain_1.json … plain_10.json)."""
    files = [p for p in out_dir.glob(f"{approach}_*.json") if re.fullmatch(rf"{approach}_\d+\.json", p.name)]
    return sorted(files, key=lambda p: int(p.stem.split("_")[1]))


def experiment(runs: int, approaches: list[str], dry_run: bool, folder: Path = EXPERIMENT,
               start: int = 1, out: Path | None = None,
               requirements: Path | None = None, truth: Path | None = None) -> dict:
    """Прогоны с номерами start … start+runs-1. Подходы чередуются по раундам (plain, bmad, kiro,
    затем снова), чтобы при обрыве (например, дневной лимит провайдера) у всех подходов осталось
    поровну прогонов, а время суток одинаково влияло на все подходы."""
    s = settings(dry_run)
    req_path = Path(requirements) if requirements else folder / "spotter_requirements.json"
    truth_path = Path(truth) if truth else folder / "spotter_truth.json"
    reqs = reqeval.read_table(req_path)
    # проверочный режим не затирает настоящие прогоны; --out пишет прогоны в отдельную папку
    root = Path(out) if out else (folder / "dry_run" if dry_run else folder)
    out_dir = root / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    last = start + runs - 1
    for k in range(start, last + 1):
        for approach in approaches:
            print(f"{approach}, прогон {k} (до {last}): модель {s['model']}…", flush=True)
            findings, log, seconds, tries = run_once(s, approach, reqs, dry_run)
            stem = out_dir / f"{approach}_{k}"
            stem.with_name(stem.name + ".json").write_text(json.dumps(findings, ensure_ascii=False, indent=2), "utf-8")
            stem.with_name(stem.name + "_raw.txt").write_text(log, "utf-8")
            meta = {"approach": approach, "run": k, "provider": s.get("provider", ""), "model": s["model"],
                    "protocol": s["protocol"],
                    "base_url": s["base_url"], "temperature": s["temperature"], "seconds": round(seconds, 1), "attempts": tries,
                    "findings": len(findings), "date": datetime.now().isoformat(timespec="seconds"),
                    "requests": USAGE["requests"], "prompt_tokens": USAGE["prompt_tokens"],
                    "completion_tokens": USAGE["completion_tokens"], "api_seconds": round(USAGE["api_seconds"], 1)}
            stem.with_name(stem.name + "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
            print(f"  замечаний: {len(findings)}, {seconds:.0f} с (модель {USAGE['api_seconds']:.0f} с, "
                  f"токенов {USAGE['prompt_tokens']}+{USAGE['completion_tokens']})", flush=True)
    reports = {}
    for approach in approaches:
        files = [str(p) for p in run_files(out_dir, approach)]
        reports[approach] = reqeval.main([str(req_path), str(truth_path),
                                          *files, "-o", str(root / f"{approach}_report.json")])
    return reports


def list_free() -> list[str]:
    """Бесплатные текстовые модели OpenRouter (нулевая цена запроса и ответа).

    Маршрутизатор openrouter/free не показывается: он каждый раз выбирает случайную модель,
    а для сравнения подходов модель должна быть одна и та же.
    """
    req = urllib.request.Request("https://openrouter.ai/api/v1/models", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        models = json.loads(resp.read().decode("utf-8"))["data"]

    def is_free_text(m: dict) -> bool:
        price = m.get("pricing", {})
        outputs = m.get("architecture", {}).get("output_modalities", ["text"])
        return (str(price.get("prompt")) == "0" and str(price.get("completion")) == "0"
                and set(outputs) == {"text"} and m["id"] != "openrouter/free")

    free = sorted(m["id"] for m in models if is_free_text(m))
    for mid in free:
        print(mid)
    return free


def list_models() -> list[str]:
    """Модели, доступные по ключу у провайдера из LLM_BASE_URL (запрос GET <адрес>/models)."""
    s = settings(dry_run=True)
    s["key"] = get_api_key(PROVIDERS[s["provider"]][2]) if s.get("provider") else os.environ.get("LLM_API_KEY", "")
    if s.get("provider") and not s["key"]:
        raise SystemExit(f"нет ключа {PROVIDERS[s['provider']][2]}: впишите его в api_keys.py или в переменную окружения")
    headers = ({"x-api-key": s["key"], "anthropic-version": "2023-06-01"} if s["protocol"] == "anthropic"
               else {"Authorization": f"Bearer {s['key']}"})
    req = urllib.request.Request(f"{s['base_url']}/models", headers={"User-Agent": USER_AGENT, **headers})
    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"API ответил {e.code}: {e.read().decode('utf-8', errors='replace')[:300]}") from e
    with resp:
        ids = sorted(m["id"] for m in json.loads(resp.read().decode("utf-8")).get("data", []))
    for mid in ids:
        print(mid)
    return ids


def show_results(approaches: list[str], folder: Path = EXPERIMENT) -> None:
    """Результаты сохранённых прогонов: эталон, затем по каждому подходу найденные и пропущенные
    дефекты и сопоставление замечаний. Модель не вызывается, ключ не нужен."""
    truth = reqeval.read_table(folder / "spotter_truth.json")
    print("Эталон: какие дефекты внесены в требования (модели он не показывается)")
    for d in truth:
        print(f"  {d['id']:>3} {d['type']:<13} {', '.join(d['req_ids']):<10} {d['description']}")
    for approach in approaches:
        files = run_files(folder / "runs", approach)
        if not files:
            print(f"\n{approach}: прогонов нет")
            continue
        meta = json.loads(files[0].with_name(files[0].stem + "_meta.json").read_text(encoding="utf-8"))
        print(f"\n=== {approach} (модель {meta.get('model', '?')}) ===")
        reqeval.main([str(folder / "spotter_requirements.json"), str(folder / "spotter_truth.json"),
                      *map(str, files), "--details"])


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Проверка требований языковой моделью через API")
    ap.add_argument("--runs", type=int, default=3, help="прогонов каждого подхода (по умолчанию 3)")
    ap.add_argument("--start", type=int, default=1,
                    help="номер первого прогона: --start 4 --runs 7 добавляет прогоны 4–10 к уже сделанным")
    ap.add_argument("--approaches", nargs="+", choices=APPROACHES, default=list(APPROACHES))
    ap.add_argument("--dry-run", action="store_true", help="без сети: заглушка модели для проверки программы")
    ap.add_argument("--provider", choices=list(PROVIDERS),
                    help="провайдер LLM (то же, что переменная LLM_PROVIDER); ключ — из api_keys.py")
    ap.add_argument("--model", help="модель (то же, что LLM_MODEL)")
    ap.add_argument("--requirements", help="файл требований (по умолчанию ../experiment/spotter_requirements.json)")
    ap.add_argument("--truth", help="эталон дефектов (по умолчанию ../experiment/spotter_truth.json)")
    ap.add_argument("--out", help="папка для новых прогонов и отчётов (по умолчанию ../experiment); "
                                  "сохранённые прогоны работы при этом не затрагиваются")
    ap.add_argument("--list-free", action="store_true", help="показать бесплатные модели OpenRouter")
    ap.add_argument("--list-models", action="store_true", help="показать модели, доступные по ключу (LLM_BASE_URL)")
    ap.add_argument("--show", action="store_true",
                    help="показать результаты уже сделанных прогонов (без модели и без ключа)")
    args = ap.parse_args(argv)
    if args.show:
        show_results(args.approaches)
        return
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        os.environ["LLM_MODEL"] = args.model
    # .env хранит настройки режима без провайдера; с провайдером ключи берутся из api_keys.py
    loaded = [] if os.environ.get("LLM_PROVIDER") else load_env_file()
    if loaded:
        print(f"Из файла .env взяты: {', '.join(loaded)}")
    try:
        if args.list_free:
            list_free()
        elif args.list_models:
            list_models()
        else:
            experiment(args.runs, args.approaches, args.dry_run, start=args.start, out=args.out,
                       requirements=args.requirements, truth=args.truth)
            print("Готово. Файлы прогонов: ../experiment/runs, метрики: ../experiment/<подход>_report.json")
    except SystemExit as e:  # нет ключа или модели: подсказка уже в тексте
        print(f"Ошибка: {e}")
    except (RuntimeError, ValueError, OSError) as e:  # ответ API, разбор ответа, сеть
        print(f"Ошибка: {e}")
        print(HINTS)


if __name__ == "__main__":
    main()
