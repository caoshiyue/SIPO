

import os


API_CONFIGS = {
    "openai": {
        "base_url": "https://openai.com/v1",
        "api_keys": [
            os.getenv("OPENAI_API_KEY", "EMPTY"),
        ],
    },
    "local": {
        "base_url": "http://127.0.0.1:8000/v1",
        "api_keys": ["EMPTY"],
    },
    "remote": {
        "base_url": "http://127.0.0.1:8000/v1",
        "api_keys": ["EMPTY"],
    },
}

