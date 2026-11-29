import os
from dotenv import load_dotenv
from google import genai

load_dotenv()  # .env 파일을 읽어 옴
client = genai.Client(api_key=os.getenv("LLM_API_KEY"))  # Gemini 로그인
MODEL = os.getenv("LLM_MODEL")  # gemini-2.5-flash (팀원 모두 모델 통일)


def ask_llm(question, image=None): # 질문 보내면 Gemini의 답 돌려줌. 사진은 선택사항 (필수 X)
    contents = [question]
    if image is not None:
        contents.append(image)
    response = client.models.generate_content(model=MODEL, contents=contents)
    return response.text