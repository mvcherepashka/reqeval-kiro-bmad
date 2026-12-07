"""Тесты llm_review.py без обращения к сети: ответы API подменяются заглушкой."""
import io
import json
import shutil
import urllib.error
from pathlib import Path

import pytest

import llm_review
import reqeval

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiment"
KNOWN = {"FR1", "FR7", "NFR1", "NFR3"}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def fake_urlopen(replies, sent):
    """urlopen, который запоминает запросы и по очереди выдаёт заготовленные ответы."""
    def opener(req, timeout=None):
        sent.append({"url": req.full_url, "headers": dict(req.header_items()),
                     "body": json.loads(req.data.decode("utf-8"))})
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse(json.dumps(reply).encode("utf-8"))
    return opener


def openai_reply(text):
    return {"choices": [{"message": {"content": text}}]}


def test_parse_findings_from_fenced_json_keeps_only_known_ids():
    text = ('Вот результат:\n```json\n{"findings": [{"req_ids": ["FR1", "FR99"], "type": "Ambiguous", '
            '"text": "слово «быстро»", "fix": "указать 1 с"}, {"req_ids": "NFR3", "type": "стиль", "text": "x"}]}\n```')
    findings = llm_review.parse_findings(text, KNOWN)
    assert findings == [
        {"id": "F1", "req_ids": ["FR1"], "type": "ambiguous", "text": "слово «быстро» указать 1 с", "matches": "", "valid": ""},
        {"id": "F2", "req_ids": ["NFR3"], "type": "other", "text": "x", "matches": "", "valid": ""},
    ]


def test_parse_findings_accepts_plain_list_and_rejects_text_without_json():
    assert llm_review.parse_findings('[{"req_ids": ["FR7"], "type": "compound", "text": "две функции"}]',
                                     KNOWN)[0]["req_ids"] == ["FR7"]
    with pytest.raises(ValueError, match="нет JSON"):
        llm_review.parse_findings("дефектов не найдено", KNOWN)


def test_conversation_shapes_of_three_approaches():
    reqs = [{"id": "FR1", "text": "Система должна работать быстро."}]
    plain, = llm_review.conversation("plain", reqs)
    bmad, = llm_review.conversation("bmad", reqs)
    kiro = llm_review.conversation("kiro", reqs)
    assert [m["role"] for m in plain] == ["user"] and "FR1. Система" in plain[0]["content"]
    assert bmad[0]["role"] == "system" and "Analyst" in bmad[0]["content"]
    assert len(kiro) == 2 and "EARS" in kiro[0][0]["content"] and "JSON" in kiro[1][0]["content"]
    assert "JSON" not in kiro[0][1]["content"]  # первый шаг Kiro — только запись в EARS
    # задание «найди дефекты» — только на втором шаге, иначе модель пропускает EARS
    assert llm_review.TASK_CHECK not in kiro[0][1]["content"] and "FR1. Система" in kiro[0][1]["content"]
    assert llm_review.TASK_CHECK in kiro[1][0]["content"]
    # простой запрос и BMAD получают прежний текст задания целиком
    assert llm_review.TASK in plain[0]["content"] and llm_review.TASK in bmad[1]["content"]
    assert llm_review.TASK.startswith("Ниже требования") and llm_review.TASK.endswith("целиком.")


def test_openai_protocol_request(monkeypatch):
    sent = []
    monkeypatch.setattr(llm_review.urllib.request, "urlopen", fake_urlopen([openai_reply("ответ")], sent))
    s = {"protocol": "openai", "base_url": "https://openrouter.ai/api/v1", "model": "m:free", "key": "k",
         "temperature": 0.7}
    assert llm_review.chat(s, [{"role": "user", "content": "привет"}]) == "ответ"
    assert sent[0]["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert sent[0]["headers"]["Authorization"] == "Bearer k"
    assert sent[0]["headers"]["User-agent"].startswith("llm-review")  # иначе Cloudflare отвечает 403
    assert sent[0]["body"]["model"] == "m:free" and sent[0]["body"]["messages"][0]["content"] == "привет"


def test_anthropic_protocol_moves_system_prompt(monkeypatch):
    sent = []
    reply = {"content": [{"type": "text", "text": "ок"}]}
    monkeypatch.setattr(llm_review.urllib.request, "urlopen", fake_urlopen([reply], sent))
    s = {"protocol": "anthropic", "base_url": "https://api.anthropic.com/v1", "model": "claude", "key": "k",
         "temperature": 0.7}
    out = llm_review.chat(s, [{"role": "system", "content": "роль"}, {"role": "user", "content": "вопрос"}])
    assert out == "ок"
    assert sent[0]["url"].endswith("/messages") and sent[0]["headers"]["X-api-key"] == "k"
    assert sent[0]["body"]["system"] == "роль" and [m["role"] for m in sent[0]["body"]["messages"]] == ["user"]


def test_retry_after_rate_limit(monkeypatch):
    sent = []
    busy = urllib.error.HTTPError("u", 429, "Too Many Requests", {}, io.BytesIO(b"rate limited"))
    monkeypatch.setattr(llm_review.urllib.request, "urlopen", fake_urlopen([busy, openai_reply("ok")], sent))
    monkeypatch.setattr(llm_review.time, "sleep", lambda s: None)
    s = {"protocol": "openai", "base_url": "http://x", "model": "m", "key": "k", "temperature": 0.7}
    assert llm_review.chat(s, [{"role": "user", "content": "q"}]) == "ok" and len(sent) == 2


def test_client_error_is_not_retried(monkeypatch):
    bad_key = urllib.error.HTTPError("u", 401, "Unauthorized", {}, io.BytesIO(b"invalid key"))
    monkeypatch.setattr(llm_review.urllib.request, "urlopen", fake_urlopen([bad_key], []))
    s = {"protocol": "openai", "base_url": "http://x", "model": "m", "key": "k", "temperature": 0.7}
    with pytest.raises(RuntimeError, match="401"):
        llm_review.chat(s, [{"role": "user", "content": "q"}])


def test_settings_require_model_and_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_MODEL", "m:free")
    with pytest.raises(SystemExit, match="ключ"):
        llm_review.settings(dry_run=False)
    assert llm_review.settings(dry_run=True)["model"] == "dry-run"


def test_dry_run_experiment_writes_runs_and_reports(tmp_path):
    for name in ("spotter_requirements.json", "spotter_truth.json"):
        shutil.copy(EXPERIMENT / name, tmp_path / name)
    reports = llm_review.experiment(2, ["plain", "kiro"], dry_run=True, folder=tmp_path)
    runs = tmp_path / "dry_run" / "runs"
    assert sorted(p.name for p in runs.glob("*_1*")) == ["kiro_1.json", "kiro_1_meta.json", "kiro_1_raw.txt",
                                                         "plain_1.json", "plain_1_meta.json", "plain_1_raw.txt"]
    assert not (tmp_path / "runs").exists()  # настоящие прогоны не затронуты
    assert reports["plain"]["summary"]["recall"]["mean"] > 0
    assert "EARS" in (runs / "kiro_1_raw.txt").read_text(encoding="utf-8")


def test_auto_match_uses_type_field():
    truth = [{"id": "D1", "type": "ambiguous", "req_ids": ["NFR1"], "description": ""}]
    assert reqeval.auto_match({"req_ids": ["NFR1"], "type": "ambiguous", "text": "без ключевых слов"}, truth) == "D1"
    assert reqeval.auto_match({"req_ids": ["NFR1"], "type": "compound", "text": "без ключевых слов"}, truth) is None


def test_env_file_is_read_but_does_not_override_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# комментарий\nLLM_MODEL="m:free"\nLLM_API_KEY=from_file\n\nLLM_TEMPERATURE=\nБЕЗ_ЗНАКА\n',
                   encoding="utf-8")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_TEMPERATURE", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "from_environment")
    assert llm_review.load_env_file(env) == ["LLM_MODEL"]
    assert llm_review.os.environ["LLM_MODEL"] == "m:free"          # кавычки сняты
    assert llm_review.os.environ["LLM_API_KEY"] == "from_environment"  # окружение важнее файла
    assert "LLM_TEMPERATURE" not in llm_review.os.environ           # пустое значение не задаётся
    assert llm_review.load_env_file(tmp_path / "нет.env") == []


def test_broken_answer_is_retried(monkeypatch):
    answers = iter(['{"findings": [{"req_ids": ["FR1"], "type": "ambig', '{"findings": []}'])
    monkeypatch.setattr(llm_review, "chat", lambda s, history: next(answers))
    reqs = [{"id": "FR1", "text": "x"}]
    findings, log, seconds, tries = llm_review.run_once({}, "plain", reqs, dry_run=False)
    assert findings == [] and tries == 2 and "не разобрана" in log


def test_show_results_prints_found_missed_and_matches(tmp_path, capsys):
    for name in ("spotter_requirements.json", "spotter_truth.json"):
        shutil.copy(EXPERIMENT / name, tmp_path / name)
    (tmp_path / "runs").mkdir()
    finding = {"id": "F1", "req_ids": ["FR13", "NFR1"], "type": "inconsistent", "text": "3 с против 1 с"}
    (tmp_path / "runs" / "plain_1.json").write_text(json.dumps([finding]), encoding="utf-8")
    (tmp_path / "runs" / "plain_1_meta.json").write_text('{"model": "m"}', encoding="utf-8")
    llm_review.show_results(["plain", "kiro"], folder=tmp_path)
    out = capsys.readouterr().out
    assert "найдены: D11" in out and "пропущены: D1 D2" in out and "-> D11" in out
    assert "kiro: прогонов нет" in out


def test_provider_settings_use_api_keys_file(monkeypatch, tmp_path):
    """Провайдер берёт адрес и модель из PROVIDERS, ключ — из api_keys.py; окружение важнее файла."""
    monkeypatch.setattr(llm_review, "local_api_keys", lambda: {"GOOGLE_API_KEY": "file-key"})
    for name in ("GOOGLE_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    s = llm_review.settings(dry_run=False)
    assert s["key"] == "file-key"
    assert s["base_url"].startswith("https://generativelanguage.googleapis.com")
    assert s["model"] == llm_review.PROVIDERS["gemini"][3]
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key")
    assert llm_review.settings(dry_run=False)["key"] == "env-key"


def test_provider_without_key_stops(monkeypatch):
    monkeypatch.setattr(llm_review, "local_api_keys", lambda: {})
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "grok")
    monkeypatch.setattr("sys.stdin", None)  # не спрашивать ключ в тестах
    with pytest.raises(SystemExit):
        llm_review.settings(dry_run=False)


def test_yandex_model_includes_folder(monkeypatch):
    monkeypatch.setattr(llm_review, "local_api_keys",
                        lambda: {"YANDEX_API_KEY": "k", "YANDEX_FOLDER_ID": "b1folder"})
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "yandex")
    assert llm_review.settings(dry_run=False)["model"] == "gpt://b1folder/yandexgpt/latest"
