import requests
from config import MODEL_CONFIG_MAP, TEMPERATURE, MAX_TOKENS

def call_llm(prompt: str, model: str, temperature: float = TEMPERATURE, max_tokens: int = MAX_TOKENS) -> str:
    """
    Call an LLM using the appropriate API endpoint and key based on the model name.
    """
    config = MODEL_CONFIG_MAP.get(model)
    if not config:
        raise ValueError(f"Unknown model: {model}. Available models: {list(MODEL_CONFIG_MAP.keys())}")
    
    headers = {
        "Authorization": f"Bearer {config['api_key']}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    try:
        response = requests.post(f"{config['base_url']}/chat/completions", headers=headers, json=payload)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        print(f"API call failed for model {model}: {e}")
        return ""