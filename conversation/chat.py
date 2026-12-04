from google.genai import types
from llm import ask_llm
from conversation.stt import to_ogg

# 딥러닝메이트의 역할과 답변 규칙
ROLE = "너는 대학생의 공부를 도와주는 로봇 '딥러닝메이트'야. 소리 내어 읽을 답이니까 한국어 두 문장 이내로 짧게 답하고, 기호나 목록은 쓰지 마."

# 사용자가 한 말(글자)에 대한 딥러닝메이트의 답을 돌려줌
def reply(text):
    return ask_llm(ROLE + "\n\n사용자: " + text)

# 녹음을 Gemini에 보내 듣고 바로 답하게 함 (받아 적기와 답 만들기를 한 번에 처리)
def reply_to_voice(audio):
    sound = types.Part.from_bytes(data=to_ogg(audio), mime_type="audio/ogg")
    return ask_llm(ROLE + "\n\n사용자가 음성으로 질문했어. 듣고 바로 답해.", sound)

# 이 파일만 따로 실행했을 때 답변이 잘 나오는지 확인하는 부분
if __name__ == "__main__":
    print(reply("오늘 딥러닝 공부 도와줘"))