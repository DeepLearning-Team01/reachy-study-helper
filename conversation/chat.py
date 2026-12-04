from llm import ask_llm

# 리치미니의 역할과 답변 규칙
ROLE = "너는 대학생의 공부를 도와주는 로봇 '딥러닝메이트'야. 소리 내어 읽을 답이니까 한국어 두 문장 이내로 짧게 답하고, 기호나 목록은 쓰지 마."
# 사용자가 한 말에 대한 리치미니의 답을 돌려줌
def reply(text):
    return ask_llm(ROLE + "\n\n사용자: " + text)

# 이 파일만 따로 실행했을 때 답변이 잘 나오는지 확인하는 부분
if __name__ == "__main__":
    print(reply("오늘 딥러닝 공부 도와줘"))