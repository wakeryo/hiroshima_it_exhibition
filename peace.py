import cv2
import mediapipe as mp
import time
import os
import math
import subprocess
import numpy as np

#各機能を短い変数に変換。
#ちなみにmp.solutions.hands→手、指の検知　mp.solutions.face_mesh→顔の細かい点の検知
#mp.solutions.drawing_utils→検出点や線を描画
mp_hands = mp.solutions.hands
mp_face_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

#撮影した写真の保存先
save_dir = "photos"
os.makedirs(save_dir, exist_ok=True)

#ラズパイカメラ起動用コマンド
#cv2.VideoCapture(0)ではなく、rpicam-vidでカメラ映像を取得する
cmd = [
    "rpicam-vid",
    "-t", "0",
    "--codec", "mjpeg",
    "--width", "640",
    "--height", "480",
    "--framerate", "30",
    "--nopreview",
    "-o", "-"
]

#rpicam-vidをPython側から起動する
process = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL
)

#rpicam-vidから流れてくる映像データを一時的にためる変数
buffer = b""

#最後に撮影した時間を記録する変数
last_shot_time = 0
#次の撮影まで何秒空けるか？
cooldown = 3

#距離を測る関数を定義している。この後にdistanceを呼び出すと距離を測る
def distance(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)

#「指が立っているか判定する関数」を定義している
#hand_landmarks＝検出した手のランドマークすべて
def is_finger_up(hand_landmarks, tip_id, pip_id):
    #指を縦に出している前提。第二関節と第1関節の上下関係のみ診断
    return hand_landmarks.landmark[tip_id].y < hand_landmarks.landmark[pip_id].y


def is_peace(hand_landmarks):
    #ランドマーク間の距離を計測
    index_up = is_finger_up(hand_landmarks, 8, 6)
    middle_up = is_finger_up(hand_landmarks, 12, 10)
    ring_up = is_finger_up(hand_landmarks, 16, 14)
    pinky_up = is_finger_up(hand_landmarks, 20, 18)

    return index_up and middle_up and not ring_up and not pinky_up


def is_smile(face_landmarks):
    lm = face_landmarks.landmark

    # 口の左右
    mouth_left = lm[61]
    mouth_right = lm[291]

    # 上唇・下唇
    upper_lip = lm[13]
    lower_lip = lm[14]

    # 顔の横幅目安
    face_left = lm[234]
    face_right = lm[454]

    mouth_width = distance(mouth_left, mouth_right)
    mouth_open = distance(upper_lip, lower_lip)
    face_width = distance(face_left, face_right)

    mouth_width_ratio = mouth_width / face_width
    mouth_open_ratio = mouth_open / face_width

    # 数値は甘め
    return mouth_width_ratio > 0.38 and mouth_open_ratio > 0.015


#MediaPipeの検知機能を準備
with mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands, mp_face_mesh.FaceMesh(
    max_num_faces=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as face_mesh:

    #while trueの中の処理すべてが走っている
    #条件が「正」となるときは繰り返し処理を行う
    while True:
        #rpicam-vidから映像データを少しずつ受け取る
        data = process.stdout.read(4096)
        if not data:
            break

        buffer += data

        #MJPEGの中からJPEG画像1枚分を探す
        #JPEGは開始が ff d8、終了が ff d9
        start = buffer.find(b"\xff\xd8")
        end = buffer.find(b"\xff\xd9")

        #画像1枚分がまだ揃っていない場合は次のデータを待つ
        if start == -1 or end == -1 or end <= start:
            continue

        #JPEG画像1枚分を取り出す
        jpg = buffer[start:end + 2]
        buffer = buffer[end + 2:]

        #JPEGデータをOpenCVで扱える画像に変換する
        frame = cv2.imdecode(
            np.frombuffer(jpg, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if frame is None:
            continue

        #カメラを反転。見えやすい形にしている。上下反転であれば0、上下左右反転であれば-1を入れればOK
        frame = cv2.flip(frame, 1)

        #カメラ画像をMediaPipeが読める色形式に変換している
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        #MediaPipeに画像を渡して、手と顔を検出
        #例）hands.process(rgb)で手を探してhand_resultに入れる
        hand_result = hands.process(rgb)
        face_result = face_mesh.process(rgb)

        #毎フレーム最初に判定結果をリセット。しなければ一度ピースを○にしてしまうとリセットされない
        peace_detected = False
        smile_detected = False

        #hand_result.～でオブジェクトの中身にアクセスする。
        # この場合だとhand_resultの中のmulti_hand_landmarksを取り出しにかかっている
        #multi_hand_landmarksはMediaPipe側の仕様名
        if hand_result.multi_hand_landmarks:
            for hand_landmarks in hand_result.multi_hand_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                #描画判定＋ピースの判定
                if is_peace(hand_landmarks):
                    peace_detected = True

        if face_result.multi_face_landmarks:
            for face_landmarks in face_result.multi_face_landmarks:
                # 顔の線も出したい場合はコメント解除
                # mp_draw.draw_landmarks(frame, face_landmarks, mp_face_mesh.FACEMESH_CONTOURS)

                if is_smile(face_landmarks):
                    smile_detected = True

        #判定OKのときの位置と文字色、サイズ
        if peace_detected:
            cv2.putText(frame, "PEACE OK", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if smile_detected:
            cv2.putText(frame, "SMILE OK", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if peace_detected and smile_detected:
            cv2.putText(frame, "SHOT!", (30, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

            now = time.time()

            if now - last_shot_time > cooldown:
                filename = f"{save_dir}/peace_smile_{int(now)}.jpg"
                cv2.imwrite(filename, frame)
                print(f"撮影しました: {filename}")
                last_shot_time = now

        cv2.imshow("peace smile camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

#rpicam-vidを終了
process.terminate()
cv2.destroyAllWindows()