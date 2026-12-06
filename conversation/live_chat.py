import asyncio
import os
import time

import sounddevice as sd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("LLM_API_KEY"), http_options={"api_version": "v1beta"})

MODEL = "gemini-3.8-live"
IN_RATE = 16000  # 마이크로 보내는 소리의 초당 측정 횟수
OUT_RATE = 24000  # 모델이 보내 주는 소리의 초당 측정 횟수
CHUNK = 1024  # 한 번에 보내는 소리 조각 크기
LISTEN_LIMIT = 15  # once 방식에서 엔터 후 듣기를 유지하는 최대 시간(초)

CONFIG = {
    "response_modalities": ["AUDIO"],  # 답을 소리로 받음
    "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": "Kore"}}},
    "input_audio_transcription": {},  # 내가 한 말을 글자로도 받음
    "output_audio_transcription": {},  # 모델이 한 말을 글자로도 받음
    "system_instruction": "너는 대학생의 공부를 도와주는 로봇 '딥러닝메이트'야. 한국어로 두 문장 이내로 짧게 답해.",
}

# .env의 VOICE_TURN: button은 엔터로 말 시작·끝, once는 엔터로 말 시작(끝은 자동), 없으면 항상 자동
VOICE_TURN = os.getenv("VOICE_TURN")
PUSH_TO_TALK = VOICE_TURN == "button"
ENTER_ONCE = VOICE_TURN == "once"

if PUSH_TO_TALK:  # 자동 말 감지를 끄고 말 시작·끝을 직접 알림
    CONFIG["realtime_input_config"] = {"automatic_activity_detection": {"disabled": True}}

state = {"mute_until": 0.0, "talking": False, "listening": False, "listen_start": 0.0}


# 마이크 소리를 조각내어 모델에 보냄
async def send_mic(session, loop):
    queue = asyncio.Queue()

    def on_audio(indata, frames, time, status):
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    with sd.RawInputStream(samplerate=IN_RATE, channels=1, dtype="int16", blocksize=CHUNK, callback=on_audio):
        while True:
            chunk = await queue.get()
            if (PUSH_TO_TALK or ENTER_ONCE) and not state["listening"]:
                continue  # 엔터를 누른 동안에만 소리를 보냄
            if ENTER_ONCE and time.time() - state["listen_start"] > LISTEN_LIMIT:
                state["listening"] = False
                print("듣기 시간이 지났습니다. 엔터를 눌러 다시 시작하세요.")
                continue
            if time.time() < state["mute_until"]:
                continue  # 로봇이 말하는 동안에는 마이크 소리를 보내지 않음
            await session.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000"))


# 엔터를 누를 때마다 말하기 시작과 끝을 모델에 알림 (button 방식)
async def push_to_talk(session):
    while True:
        await asyncio.to_thread(input, "엔터를 누르면 말하기를 시작합니다.")
        state["listening"] = True
        await session.send_realtime_input(activity_start=types.ActivityStart())
        await asyncio.to_thread(input, "말씀 후 엔터를 누르세요.")
        state["listening"] = False
        await session.send_realtime_input(activity_end=types.ActivityEnd())

# 엔터를 누르면 듣기를 시작함 (once 방식)
async def enter_to_listen():
    while True:
        await asyncio.to_thread(input, "엔터를 누르면 듣기를 시작합니다.")
        state["listening"] = True
        state["listen_start"] = time.time()
        print("듣고 있습니다. 말씀하세요.")
        while state["listening"]:
            await asyncio.sleep(0.2)  # 듣기가 끝날 때까지 기다림
        while state["talking"] or time.time() < state["mute_until"]:
            await asyncio.sleep(0.2)  # 로봇의 답이 끝날 때까지 기다림


# 모델이 보내 주는 소리와 글자를 받아 재생하고 출력함
async def receive(session):
    with sd.RawOutputStream(samplerate=OUT_RATE, channels=1, dtype="int16") as speaker:
        while True:
            async for response in session.receive():
                content = response.server_content
                if content is None:
                    continue
                if content.interrupted:
                    print("(끼어들기)")
                if content.input_transcription and content.input_transcription.text:
                    print("나:", content.input_transcription.text)
                if content.output_transcription and content.output_transcription.text:
                    if not state["talking"]:
                        print("딥러닝메이트: ", end="")
                        state["talking"] = True
                    print(content.output_transcription.text, end="", flush=True)
                if content.turn_complete and state["talking"]:
                    print()
                    state["talking"] = False
                if content.model_turn:
                    for part in content.model_turn.parts:
                        if part.inline_data:
                            await asyncio.to_thread(speaker.write, part.inline_data.data)
                            state["mute_until"] = time.time() + 1.0
                            if ENTER_ONCE:
                                state["listening"] = False  # 답이 시작되면 듣기를 닫음


async def main():
    loop = asyncio.get_running_loop()
    async with client.aio.live.connect(model=MODEL, config=CONFIG) as session:
        if PUSH_TO_TALK:
            print("버튼 방식으로 대화를 시작합니다. (종료: Ctrl+C)")
        elif ENTER_ONCE:
            print("엔터 한 번 방식으로 대화를 시작합니다. (종료: Ctrl+C)")
        else:
            print("대화를 시작합니다. 말씀하세요. (종료: Ctrl+C)")
        tasks = [send_mic(session, loop), receive(session)]
        if PUSH_TO_TALK:
            tasks.append(push_to_talk(session))
        if ENTER_ONCE:
            tasks.append(enter_to_listen())
        await asyncio.gather(*tasks)


# [단독 실행 테스트] 이 파일만 실행할 때 동작 확인
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("대화를 종료합니다.")