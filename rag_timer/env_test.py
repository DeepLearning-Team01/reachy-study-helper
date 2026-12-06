import os

from dotenv import load_dotenv

load_dotenv(dotenv_path="./.env")

base_url = os.getenv("WSL2_OLLAMA_BASE_URL")

print(base_url)

device = os.getenv("FAST_WHISPER_MODEL_DEVICE")
print(device)

print(type(device))