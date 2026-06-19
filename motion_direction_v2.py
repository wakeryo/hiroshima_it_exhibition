import cv2
import mediapipe as mp
import time
import os
import math

#各機能を短い変数に変換
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

#撮影した写真の保存先
save_dir = "photos"
os.makedirs(save_dir, exist_ok=True)

#カメラ起動＋最初の時間入れる
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1200)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
last_shot_time = 0
cooldown = 3  

#ポーズ検知。左右どちらのポーズも同じである。
def finger_up(hand_landmarks, tip_id, pip_id):
    #指を縦に出している前提。第二関節と第1関節の上下関係のみ診断
    return hand_landmarks.landmark[tip_id].y <= hand_landmarks.landmark[pip_id].y

def is_pose(hand_landmarks):
    #ランドマーク間の距離を計測
    index_up = finger_up(hand_landmarks, 8, 6)
    middle_up = finger_up(hand_landmarks, 12, 10)
    ring_up = finger_up(hand_landmarks, 16, 14)
    pinky_up = finger_up(hand_landmarks, 20, 18)
    return index_up and middle_up and not ring_up and not pinky_up 

#顔検知部分
def face_identificcation(face_landmarks):
    lm = face_landmarks.landmark
    #額・鼻・口が識別できるのかをジャッジ
    forehead = lm[168]
    nose = lm[4]
    mouth = lm[14]

    return {
        "forehead_y": forehead.y,
        "nose_y": nose.y,
        "mouth_y": mouth.y,
        "center_x": nose.x,
        "center_y": nose.y
    }


#MediaPipeの検知機能を準備
with mp_hands.Hands(
    max_num_hands=8,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
    ) as hands,mp_face_mesh.FaceMesh(
    max_num_faces=4,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as face_mesh:

    while True:
        #カメラで何かをとらえ続けている限り以下の処理を行う。
        ret, frame= cap.read()
        if not ret:
            break
        
        #カメラを反転。見えやすい形にしている。上下反転であれば０、上下左右反転であれば-1を入れればOK
        frame = cv2.flip(frame, 1)
        #カメラ画像をMediaPipeが読める色形式に変換
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        #MediaPipeに画像を渡して、手を検出
        #例）ここですでに右手・左手のジャッジは終わっている
        hand_results = hands.process(rgb)
        face_results = face_mesh.process(rgb)
        
        #毎フレーム最初に判定結果をリセット。
        pose_detected_right = False
        pose_detected_left = False
        face_line_detected = False
        right_hand = None
        left_hand = None
        face_168_y = None

        #hand_result.～でオブジェクトの中身にアクセスする。
        if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
            #zip→複数のイテラブル（リスト、タプル、セットなど）から要素を取り出し、対応する要素をペアとしてまとめるために使用
            #本件の場合だと、landmarks→写っている手のランドマーク情報。handedness→右手か左手かの情報。
            for hand_landmarks, handedness in zip(
                    hand_results.multi_hand_landmarks, 
                    hand_results.multi_handedness
                ):

                #オブジェクト内で右手と左手を定義。分類結果の1個目を取り出す処理
                hand_label = handedness.classification[0].label
                
                #左右手の人差し指の先のランドマーク取得
                if hand_label == "Right":
                    right_hand = hand_landmarks
                    if is_pose(hand_landmarks):
                        pose_detected_right = True

                if hand_label == "Left":
                    left_hand = hand_landmarks
                    if is_pose(hand_landmarks):
                        pose_detected_left = True

                if right_hand is not None:
                    right_index_tip_y = right_hand.landmark[8].y

                if left_hand is not None:
                    left_index_tip_y = left_hand.landmark[8].y
                
                #額の高さを定義。（ポーズ判定用）
                if face_results.multi_face_landmarks:
                    face_landmarks = face_results.multi_face_landmarks[0]
                    face_168_y = face_landmarks.landmark[168].y
                
#----------------------以下複数人判別開発部分-------------------------------
                #顔を検出。額・鼻・口が認識でき・手が顔のる人間のみ検出
                if face_results.multi_face_landmarks:
                    for face_landmarks in face_results.multi_face_landmarks:
                        if face_identificcation(face_landmarks):
                            for face_landmarks, face_no in zip(
                            face_landmarks.multi_hand_landmarks, 
                            face_landmarks.multi_face_no
                        ):

                #顔検出した内容と左右の手のランドマーク情報の紐づけ


                #手を検出。
                if hand_results.multi_hand_landmarks and hand_results.multi_handedness:
                    for hand_landmarks, handedness in zip(
                                hand_results.multi_hand_landmarks, 
                                hand_results.multi_handedness
                            ):
#------------------------------------------------------------------------
                #左右どちらかの手が額より上の方にある場合true
                if face_168_y is not None:
                    if right_hand is not None:
                        right_index_tip_y = right_hand.landmark[8].y
                        if right_index_tip_y < face_168_y:
                            face_line_detected = True

                    if left_hand is not None:
                        left_index_tip_y = left_hand.landmark[8].y
                        if left_index_tip_y < face_168_y:
                            face_line_detected = True

        #デバック用
        #if pose_detected_right and pose_detected_left:
        #    cv2.putText(frame, "pose OK", (30, 50),
        #               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        #if face_line_detected:
        #    cv2.putText(frame, "line OK", (30, 50),
        #                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        #判定OKのときの位置と文字色、サイズ
        if pose_detected_right and pose_detected_left and face_line_detected:
            cv2.putText(frame, "All OK", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            now = time.time()

            if now - last_shot_time > cooldown:
                filename = f"{save_dir}/pose_smile_{int(now)}.jpg"
                cv2.imwrite(filename, frame)
                print(f"撮影しました: {filename}")
                last_shot_time = now

        cv2.imshow("pose smile camera", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()