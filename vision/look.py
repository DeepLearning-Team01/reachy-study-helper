# look.py
# [사진] look 도구가 부르는 함수. 사진을 찍어 질문과 함께 Gemini에 보내 답을 받음

from google.genai import types
from llm import ask_llm
from vision.camera import take_photo  # camera.py의 찍기 함수를 가져옴

# 사진을 볼 때 지킬 규칙
LOOK_RULE = (
    "사진에서 사용자가 보여 주는 물건이나 문제에만 집중해서 한두 문장으로 답해. "
    "사람의 얼굴, 외모, 안경, 옷차림, 배경은 질문에서 묻지 않으면 말하지 마.\n\n질문: "
)


def look_and_answer(question):
    photo = take_photo() # 1. camera로 사진 찍기
    image = types.Part.from_bytes(data=photo, mime_type="image/jpeg")  # 2. Gemini가 읽는 형식으로 포장
    return ask_llm(LOOK_RULE + question, image) # 3. 질문이랑 같이 Gemini에 보내 답 받기


# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    answer = look_and_answer("내가 손에 들고 있는 게 뭐야?")
    print(answer)