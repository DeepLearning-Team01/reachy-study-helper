import time
import cv2

# Windows 기본 카메라 앱과 동일한 MSMF 백엔드로 열기
cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
print("테스트 시작")
start = time.time()
while time.time() - start < 2.0:  # 2초 동안 계속 촬영(스트리밍) 유지
    ret, frame = cap.read()

cap.release()
print("테스트 완료")