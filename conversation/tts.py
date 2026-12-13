# tts.py
# [대화 2순위(예비)] 답을 목소리로 읽음. Lite TTS -> 3.8 TTS -> 윈도우 기본 목소리 순서


import io
import os
import queue
import re
import threading
import time
import wave
import numpy as np
import pyttsx3 # 예비 윈도우용
import sounddevice as sd
from dotenv import load_dotenv
from google import genai
from google.genai import errors

load_dotenv()  # .env 파일을 읽어 옴
# 음성 설정은 v1beta 주소에서만 지원되어 TTS용 연결을 따로 만듦
client = genai.Client(api_key=os.getenv("LLM_API_KEY"), http_options={"api_version": "v1beta"})

TTS_MODEL = "gemini-3.8-flash-lite-tts"
FALLBACK_TTS_MODEL = "gemini-3.8-flash-tts"

# 지정한 모델로 음성을 만들어 WAV 소리 데이터로 돌려줌
def make_speech(model, text):
    response = client.models.generate_content(
        model=model,
        contents=text,
        config={
            "response_modalities": ["AUDIO"],  # 답을 글자 대신 소리로 받음
            "speech_config": {"voice_config": {"voice": "Kore"}},  # 목소리 종류
        },
    )
    return response.candidates[0].content.parts[0].inline_data.data

# 글자를 음성으로 바꿈. 503이면 3번까지 다시 시도하고, 429나 계속 실패하면 예비 모델 사용
def text_to_speech(text):
    text = text.replace("딥러닝메이트", "딥, 러닝메이트")  # 이름을 읽을 때 '딥' 뒤에서 한 박자 쉬게 함
    for attempt in range(3):
        try:
            return make_speech(TTS_MODEL, text)
        except errors.APIError as e:
            if e.code == 429:  # 오늘 무료 사용 횟수를 다 씀
                print("오늘 TTS 무료 사용량을 다 써서 예비 모델로 전환합니다.")
                break
            if e.code != 503:
                raise
            print(f"TTS 서버가 혼잡합니다(503). 다시 시도합니다 ({attempt + 1}/3)")
            if attempt < 2:
                time.sleep(3)
    print(f"예비 모델({FALLBACK_TTS_MODEL})로 음성을 생성합니다.")
    return make_speech(FALLBACK_TTS_MODEL, text)

# WAV 소리 데이터를 스피커로 재생
def play_wav(data):
    with wave.open(io.BytesIO(data), "rb") as f:
        rate = f.getframerate()  # 1초에 몇 번 측정한 소리인지
        audio = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    sd.play(audio, rate)
    sd.wait()

# 인터넷 없이 Windows 한국어 목소리로 바로 읽어 줌
def speak_offline(text):
    engine = pyttsx3.init()
    for voice in engine.getProperty("voices"):
        if "Korean" in voice.name:  # 한국어 목소리를 찾아서 사용
            engine.setProperty("voice", voice.id)
    engine.say(text)
    engine.runAndWait()
    engine.stop()

# 글자를 마침표·물음표·느낌표 기준으로 문장별로 나눔
def split_sentences(text):
    parts = re.split(r"(?<=[.?!])\s+", text.strip())
    return [part for part in parts if part]

# 문장마다 음성을 만들어 대기열에 넣고, 만들어진 순서대로 재생함
def speak(text):
    sentences = split_sentences(text)
    audio_queue = queue.Queue()  # 만들어진 음성이 쌓이는 곳

    # 뒤에서 문장마다 음성을 만들어 대기열에 넣음. 끝나면 None을, 실패하면 오류를 넣음
    def make_all():
        for sentence in sentences:
            try:
                audio_queue.put(text_to_speech(sentence))
            except Exception as e:
                audio_queue.put(e)
                return
        audio_queue.put(None)

    threading.Thread(target=make_all, daemon=True).start()

    start = time.time()
    played = 0  # 재생을 마친 문장 수
    while True:
        item = audio_queue.get()  # 다음 음성이 만들어질 때까지 기다림
        if item is None:
            break
        if isinstance(item, Exception):  # 실패하면 남은 문장을 Windows 목소리로 읽음
            print(f"Gemini 음성 생성에 실패해 Windows 목소리로 읽습니다. ({str(item)[:60]})")
            speak_offline(" ".join(sentences[played:]))
            break
        if played == 0:
            print(f"소리 시작까지: {time.time() - start:.1f}초")
        play_wav(item)
        played += 1





# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    speak_offline("안녕하세요, 저는 딥러닝메이트입니다.")