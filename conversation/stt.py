import io
import wave
from google.genai import types
from llm import ask_llm
from conversation.mic import record, SAMPLE_RATE

# 녹음한 소리 데이터를 WAV 파일 데이터로 바꿈
def to_wav(audio):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as f:
        f.setnchannels(1)  # 모노(채널 1개)
        f.setsampwidth(2)  # int16 = 소리 한 칸에 2바이트
        f.setframerate(SAMPLE_RATE)  # 1초에 16000번
        f.writeframes(audio.tobytes())
    return buffer.getvalue()

# 녹음한 소리를 Gemini로 받아 적어 글자로 돌려줌
def speech_to_text(audio):
    sound = types.Part.from_bytes(data=to_wav(audio), mime_type="audio/wav")
    return ask_llm("이 음성을 한국어로 그대로 받아 적어 줘. 받아 적은 문장만 출력해.", sound)

# 이 파일만 따로 실행했을 때 음성 인식이 잘 되는지 확인하는 부분
if __name__ == "__main__":
    audio = record(5)
    print("인식된 문장:", speech_to_text(audio))