# stt.py
# [대화 2순위(예비)] 녹음을 OGG로 압축함


import io  # 파일을 디스크에 저장하지 않고 메모리에서 다룸
import soundfile as sf  # 소리를 압축 파일 형식으로 저장
from google.genai import types
from llm import ask_llm
from conversation.mic import record_until_enter, SAMPLE_RATE

# 녹음한 소리 데이터를 OGG(Opus) 압축 파일 데이터로 바꿈 (WAV보다 약 9배 작음)
def to_ogg(audio):
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="OGG", subtype="OPUS")
    return buffer.getvalue()

# 녹음한 소리를 Gemini로 받아 적어 글자로 돌려줌
def speech_to_text(audio):
    data = to_ogg(audio)
    print(f"보내는 음성 크기: {len(data) // 1000} KB")
    sound = types.Part.from_bytes(data=data, mime_type="audio/ogg")
    return ask_llm("이 음성을 한국어로 그대로 받아 적어 줘. 받아 적은 문장만 출력해.", sound)





# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    audio = record_until_enter()
    print("인식된 문장:", speech_to_text(audio))