import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose

def detect_behavior(frame):
    with mp_pose.Pose(static_image_mode=False) as pose:
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)

        if results.pose_landmarks:
            nose = results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            left_eye = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_EYE]
            left_shoulder = results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]

            # Rough head-down detection (sleeping)
            if nose.y > left_shoulder.y:
                return "sleeping"

            # Head turned away (distracted)
            if abs(nose.x - left_eye.x) > 0.05:
                return "distracted"

    return "attentive"
