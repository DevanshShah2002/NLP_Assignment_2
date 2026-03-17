import os
from dotenv import load_dotenv

load_dotenv()

# LLAMA 70B
LLAMA70B_API_KEY = os.getenv("LLAMA70B_API_KEY")
LLAMA70B_BASE_URL = os.getenv("LLAMA70B_BASE_URL")
LLAMA70B_MODEL = os.getenv("LLAMA70B_MODEL", "Llama-3.1-70B-Instruct-custom")

# LLAMA 8B
LLAMA8B_API_KEY = os.getenv("LLAMA8B_API_KEY")
LLAMA8B_BASE_URL = os.getenv("LLAMA8B_BASE_URL", "http://149.165.173.247:8888/v1")
LLAMA8B_MODEL = os.getenv("LLAMA8B_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# QWEN
QWEN_API_KEY = os.getenv("QWEN_API_KEY")
QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "http://149.165.171.140:8888/v1")
QWEN_MODEL = os.getenv("QWEN_MODEL", "Qwen/Qwen3-8B")

# Generation
TEMPERATURE = float(os.getenv("TEMPERATURE", 0.7))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", 2048))

# Debate
N_ROUNDS = int(os.getenv("N_ROUNDS", 5))
ADAPTIVE_STOPPING = os.getenv("ADAPTIVE_STOPPING", "True").lower() == "true"

# Model config map
MODEL_CONFIG_MAP = {
    LLAMA70B_MODEL: {"base_url": LLAMA70B_BASE_URL, "api_key": LLAMA70B_API_KEY},
    LLAMA8B_MODEL: {"base_url": LLAMA8B_BASE_URL, "api_key": LLAMA8B_API_KEY},
    QWEN_MODEL: {"base_url": QWEN_BASE_URL, "api_key": QWEN_API_KEY},
}