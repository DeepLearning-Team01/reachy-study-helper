# look.py
# [사진] look 도구가 부르는 함수. 사진을 찍어 질문과 함께 Gemini에 보내 답을 받음
  
from google.genai import types  # 사진을 Gemini 형식으로 바꿀 때 씀
from llm import ask_llm  # 팀 공용 Gemini 질문 함수 (503이면 알아서 다시 물어봄)
from vision.camera import take_photo  # 웹캠으로 사진 찍는 함수


# 웹캠으로 사진 찍고, 그 사진을 보고 질문에 답하게 함
def look_and_answer(question):
    photo = take_photo()
    image = types.Part.from_bytes(data=photo, mime_type="image/jpeg")  # 사진 데이터를 JPEG 형식으로 지정해 Gemini 입력으로 변환
    return ask_llm(question, image)


# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    answer = look_and_answer("사진에 뭐가 보이는지 한두 문장으로 짧게 말해 줘.")
    print(answer)