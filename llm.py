import os
import time  # 잠깐 쉬기(sleep)용
import httpx2  # Gemini SDK가 인터넷 요청에 쓰는 도구 (시간 초과 에러 확인용)
from dotenv import load_dotenv
from google import genai
from google.genai import errors  # Gemini 에러 종류 모음

load_dotenv()  # .env 파일을 읽어 옴
client = genai.Client(api_key=os.getenv("LLM_API_KEY"), http_options={"timeout": 15000})  # 15초 안에 답이 없으면 끊음
MODEL = os.getenv("LLM_MODEL")  # .env에 적힌 모델 (현재 gemini-3.5-flash-lite)
FALLBACK_MODELS = [m for m in ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"] if m != MODEL]  # 메인과 다른 모델만 예비로 사용

# 질문을 보내면 Gemini의 답을 돌려줌. 사진·음성은 선택 사항
def ask_llm(question, image=None):
    contents = [question]
    if image is not None:
        contents.append(image)

    for attempt in range(3):  # 메인 모델로 최대 3번 시도
        try:
            response = client.models.generate_content(model=MODEL, contents=contents)
            return response.text
        except errors.APIError as e:
            if e.code in (429, 504):  # 오늘 무료 횟수를 다 썼거나, 서버가 제한 시간 안에 처리하지 못함
                print(f"메인 모델을 쓸 수 없습니다({e.code}). 예비 모델로 전환합니다.")
                break
            if e.code != 503:
                raise
            print(f"Gemini 혼잡(503). 다시 시도 ({attempt + 1}/3)")
            if attempt < 2:
                time.sleep(3)
        except httpx2.TimeoutException:
            print("Gemini 응답이 15초를 넘었습니다. 예비 모델로 전환합니다.")
            break

    # 메인 모델이 실패하면 예비 모델을 순서대로 시도
    for model in FALLBACK_MODELS:
        try:
            print(f"예비 모델({model})로 질문을 수행합니다.")
            response = client.models.generate_content(model=model, contents=contents)
            return response.text
        except (errors.APIError, httpx2.TimeoutException) as e:
            print(f"{model} 실패: {str(e)[:60]}")
    raise RuntimeError("모든 Gemini 모델이 응답하지 않았습니다.")