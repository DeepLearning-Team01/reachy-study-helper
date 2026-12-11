# camera.py
# [사진] 노트북 카메라로 사진 한 장을 찍음

import os

import cv2  # 웹캠 도구 (opencv)

WARMUP_FRAMES = 5  # 카메라를 켠 직후 어두운 사진을 버리는 장 수


# 웹캠으로 사진 1장 찍어서 JPEG 데이터로 돌려줌
def take_photo():
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY  # 윈도우는 DSHOW 방식이 더 빨리 켜짐
    cam = cv2.VideoCapture(0, backend)  # 0번 카메라(노트북 기본 웹캠) 켜기
    for _ in range(WARMUP_FRAMES):
        cam.read()  # 밝기가 맞춰지기 전의 사진은 버림
    ok, frame = cam.read()  # 사진 1장 찍기. ok = 성공여부, frame = 사진
    cam.release()  # 카메라 끄기 (안 끄면 다른 프로그램이 못 씀)
    if not ok:
        raise RuntimeError("웹캠으로 사진을 촬영하지 못 했어요")
    ok, jpg = cv2.imencode(".jpg", frame)  # 사진을 JPEG 형식으로 압축
    return jpg.tobytes()  # Gemini에 보낼 수 있게 바이트(데이터 덩어리)로


# 이 파일을 직접 실행할 때만 돌아가는 테스트
if __name__ == "__main__":
    photo = take_photo()
    print(f"사진이 촬영되었습니다. 크기: {len(photo)} 바이트")