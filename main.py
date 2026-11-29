# 실행 시작점: 듣기 → 생각 → 감정 표현 → 말하기를 반복 (기능 완성되면 여기서 하나씩 부름)
from llm import ask_llm


def main():
    print(ask_llm("안녕? 한 문장으로 인사해 줘"))  # 지금은 Gemini 연결 테스트용


if __name__ == "__main__":
    main()