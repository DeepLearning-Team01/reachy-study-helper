import io
import os
import wave
import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from google import genai

load_dotenv()  # .env 파일을 읽어 옴
# 음성 설정은 v1beta 주소에서만 지원되어 TTS용 연결을 따로 만듦
client = genai.Client(api_key=os.getenv("LLM_API_KEY"), http_options={"api_version": "v1beta"})

TTS_MODEL = "gemini-3.8-flash-tts"

# 글자를 Gemini로 읽어 WAV 소리 데이터로 돌려줌
def text_to_speech(text):
    text = text.replace("딥러닝메이트", "딥, 러닝메이트")  # 이름을 읽을 때 '딥' 뒤에서 한 박자 쉬게 함
    response = client.models.generate_content(
        model=TTS_MODEL,
        contents=text,
        config={
            "response_modalities": ["AUDIO"],  # 답을 글자 대신 소리로 받음
            "speech_config": {"voice_config": {"voice": "Kore"}},  # 목소리 종류
        },
    )
    return response.candidates[0].content.parts[0].inline_data.data

# WAV 소리 데이터를 스피커로 재생
def play_wav(data):
    with wave.open(io.BytesIO(data), "rb") as f:
        rate = f.getframerate()  # 1초에 몇 번 측정한 소리인지
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    sd.play(audio, rate)
    sd.wait()

# 이 파일만 따로 실행했을 때 소리가 잘 나오는지 확인하는 부분
if __name__ == "__main__":
        play_wav(text_to_speech("안녕하세요, 저는 딥러닝메이트입니다."))