# Edit this file only. Copy EXACT model IDs from each provider's console/playground.
# API keys are read from environment variables (never hard-code them).

PROVIDERS = {
    "groq":       {"base_url": "https://api.groq.com/openai/v1",                          "key_env": "GROQ_API_KEY"},
    "gemini":     {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "key_env": "GEMINI_API_KEY"},
    "cohere":     {"base_url": "https://api.cohere.ai/compatibility/v1",                   "key_env": "COHERE_API_KEY"},
    "mistral":    {"base_url": "https://api.mistral.ai/v1",                               "key_env": "MISTRAL_API_KEY"},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1",                            "key_env": "OPENROUTER_API_KEY"},
}

# delay = seconds to wait after every call (keeps you under requests-per-minute limits)
GENERATORS = {
    "weak":   {"provider": "groq", "model": "openai/gpt-oss-20b",  "delay": 3},
    "medium": {"provider": "groq", "model": "qwen/qwen3.8-27b",    "delay": 3},   # verify ID
    "strong": {"provider": "groq", "model": "openai/gpt-oss-120b", "delay": 3},
}
# TODO: confirm tier order on a public leaderboard and cite it in your report.

JUDGES = {
    # Judge 1: Google. Verified working from Sweden.
    "gemini": {"provider": "gemini", "model": "gemini-3.5-flash-lite", "delay": 7},
    # Judge 2 (add later once you have a Cohere trial key): different developer again.
     "cohere": {"provider": "cohere", "model": "command-a-03-2025", "delay": 4},  # verify ID
}

# Creates paraphrase / minor error / info removal / major error versions.
# Not a judge, so it can't favour its own text. You must manually check a sample (see README note in run.py).
MODIFIER = {"provider": "groq", "model": "openai/gpt-oss-120b", "delay": 3}

N_QUESTIONS = 30      # one-day budget: 30 q x 3 tiers x 5 versions = 450 texts, x3 judges = 1350 calls
SEED = 42
