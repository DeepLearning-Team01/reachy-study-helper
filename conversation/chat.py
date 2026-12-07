# chat.py
# [대화 2순위(예비)] 녹음을 Gemini에 보내 들은 문장과 답을 한 번에 받음


from google.genai import types
from llm import ask_llm
from conversation.stt import to_ogg

# 딥러닝메이트의 역할과 답변 규칙
ROLE = "너는 대학생의 공부를 도와주는 로봇 '딥러닝메이트'야. 소리 내어 읽을 답이니까 한국어 두 문장 이내로 짧게 답하고, 기호나 목록은 쓰지 마."

# 사용자가 한 말(글자)에 대한 딥러닝메이트의 답을 돌려줌
def reply(text):
    return ask_llm(ROLE + "\n\n사용자: " + text)

# 녹음을 Gemini에 보내 듣고 바로 답하게 함 (받아 적기와 답 만들기를 한 번에 처리)
def reply_to_voice(audio):  # 들은 문장과 답을 한 번의 호출로 받음
    sound = types.Part.from_bytes(data=to_ogg(audio), mime_type="audio/ogg")
    text = ask_llm(ROLE + "\n\n사용자가 음성으로 질문했어. 첫 줄에는 들은 질문을 그대로 적고, 둘째 줄부터 답해.", sound)
    heard, _, answer = text.partition("\n")  # 첫 줄과 나머지로 나눔
    if not answer.strip():  # 형식이 다르면 전체를 답으로 사용
        return "", text
    return heard.strip(), answer.strip()





# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    print(reply("오늘 딥러닝 공부 도와줘"))