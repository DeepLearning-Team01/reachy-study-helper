import os
from dotenv import load_dotenv
from google import genai
import time  # sleep
from google.genai import errors  # Gemini 에러 종류 리스트

load_dotenv()  # .env 파일을 읽어 옴
client = genai.Client(api_key=os.getenv("LLM_API_KEY"))  # Gemini 로그인
MODEL = os.getenv("LLM_MODEL")  # gemini-3.6-flash (팀원 모두 모델 통일)
FALLBACK_MODEL = "gemini-3.5-flash-lite"  # 3.6이 계속 막힐 때 쓰는 예비 모델

def ask_llm(question, image=None): # 질문 보내면 Gemini의 답 돌려줌. 사진은 선택사항 (필수 X)
    contents = [question]
    if image is not None:
        contents.append(image)
        
    for attempt in range(3):  # 3.6 모델로 최대 3번 시도
        try:
            response = client.models.generate_content(model=MODEL, contents=contents)
            return response.text  # 성공하면 바로 답 돌려주고 끝
        except errors.APIError as e:
            if e.code != 503: #503이 아닌 에러(키 오류 등)는 바로 에러
                raise
            print(f"Gemini 혼잡(503). 다시시도 ({attempt + 1}/3)")
            if attempt < 2: # 마지막 시도 뒤엔 안 쉬고 바로 예비 모델로
                time.sleep(3)
                
    # 3번 다 503일시 → 예비 모델로 1번 더
    print(f"메인 모델이 계속 혼잡해서 예비 모델({FALLBACK_MODEL})로 질문 수행")
    response = client.models.generate_content(model=FALLBACK_MODEL, contents=contents)
    return response.text
        