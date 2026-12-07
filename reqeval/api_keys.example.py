"""Образец файла ключей для llm_review.py (схема курса МТПО).

Скопируйте этот файл в api_keys.py (имя — только такое) в той же папке и впишите свои ключи.
Файл api_keys.py в git не попадает. Переменные окружения с теми же именами важнее файла;
если ключа нет нигде, программа спросит его через getpass и никуда не сохранит.

Запуск с выбранным провайдером:
    python llm_review.py --provider gemini --runs 10
    python llm_review.py --provider groq --model openai/gpt-oss-120b --runs 10

Где взять ключи:
    GROQ_API_KEY          https://console.groq.com/keys  (бесплатный тариф; в работе использована
                          модель openai/gpt-oss-120b)
    GOOGLE_API_KEY        https://aistudio.google.com/apikey  (Gemini, бесплатный тариф)
    YANDEX_API_KEY        https://yandex.cloud/ru/docs/foundation-models/quickstart/yandexgpt
    YANDEX_FOLDER_ID      идентификатор каталога Yandex Cloud (нужен вместе с ключом YandexGPT)
    DASHSCOPE_API_KEY     https://bailian.console.alibabacloud.com/  (Qwen, международный регион)
    XAI_API_KEY           https://console.x.ai/  (Grok)
    OPENROUTER_API_KEY    https://openrouter.ai/keys  (есть бесплатные модели)
    GIGACHAT_CREDENTIALS  https://developers.sber.ru/studio/  (ключ авторизации; нужен пакет
                          langchain-gigachat: pip install langchain-gigachat)
    ANTHROPIC_API_KEY     https://console.anthropic.com/settings/keys
"""

API_KEYS = {
    "GROQ_API_KEY": "",
    "GOOGLE_API_KEY": "",
    "YANDEX_API_KEY": "",
    "YANDEX_FOLDER_ID": "",
    "DASHSCOPE_API_KEY": "",
    "XAI_API_KEY": "",
    "OPENROUTER_API_KEY": "",
    "GIGACHAT_CREDENTIALS": "",
    "ANTHROPIC_API_KEY": "",
}
