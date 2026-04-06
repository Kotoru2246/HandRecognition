#!/usr/bin/env python
# -*- coding: utf-8 -*-
try:
    import csv
    import copy
    import argparse
    from email.mime import image
    import itertools
    from collections import Counter
    from collections import deque
    import os
    import sys

    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")

    try:
        import cv2 as cv
        import numpy as np
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except ImportError as e:
        print(f"Missing required module: {e}")
        print("Please ensure you have installed the required packages:")
        print("pip install opencv-python mediapipe tensorflow")
        print("Or run the script with the Python executable where these are installed.")
        input("Press Enter to exit...")
        sys.exit(1)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    sys.path.append(script_dir)

    from utils import CvFpsCalc
    from model import KeyPointClassifier
    from model import PointHistoryClassifier
except Exception as e:
    print(f"Import error: {e}")
    import traceback
    traceback.print_exc()
    input("Press Enter to exit...")
    sys.exit(1)


def callback(result, timestamp):
    global results
    results = result


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", help='cap width', type=int, default=960)
    parser.add_argument("---height", help='cap height', type=int, default=540)

    parser.add_argument('--use_static_image_mode', action='store_true')
    parser.add_argument("--min_detection_confidence",
                        help='min_detection_confidence',
                        type=float,
                        default=0.1)
    parser.add_argument("--min_tracking_confidence",
                        help='min_tracking_confidence',
                        type=float,
                        default=0.1)

    args = parser.parse_args()

    return args


def main():
    print("Script started")
    global timestamp
    timestamp = 0  # in milliseconds

    # Argument parsing #################################################################
    args = get_args()

    cap_device = args.device
    cap_width = args.width
    cap_height = args.height

    use_static_image_mode = args.use_static_image_mode
    min_detection_confidence = args.min_detection_confidence
    min_tracking_confidence = args.min_tracking_confidence

    use_brect = True

    # Camera preparation ###############################################################
    cap = cv.VideoCapture(cap_device)
    if not cap.isOpened():
        print("Cannot open camera")
        input("Press Enter to exit...")
        return
    cap.set(cv.CAP_PROP_FRAME_WIDTH, cap_width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, cap_height)

    # Model load #############################################################
    base_options = python.BaseOptions(model_asset_path=os.path.join(script_dir, 'hand_landmarker.task'))
    if use_static_image_mode:
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        hands = vision.HandLandmarker.create_from_options(options)
    else:
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        hands = vision.HandLandmarker.create_from_options(options)

    keypoint_classifier = KeyPointClassifier()

    point_history_classifier = PointHistoryClassifier()

    # Read labels ###########################################################
    def reader(path):
        labels = []
        try:
            with open(path, encoding='utf-8-sig') as f:
                labels = [row[0] for row in csv.reader(f) if row]
        except Exception as e:
            print(f"Warning: failed to read label file {path}: {e}")
        return labels

    keypoint_label_path = os.path.join(script_dir, 'model/keypoint_classifier/keypoint_classifier_label.csv')
    point_history_label_path = os.path.join(script_dir, 'model/point_history_classifier/point_history_classifier_label.csv')

    # load raw labels (preserve blank rows as "Unknown")
    keypoint_classifier_labels = reader(keypoint_label_path)
    point_history_classifier_labels = reader(point_history_label_path)

    # Debug: show label counts
    print(f"DEBUG: keypoint labels count = {len(keypoint_classifier_labels)}")
    print(f"DEBUG: point-history labels count = {len(point_history_classifier_labels)}")

    # Align labels to match model outputs
    def align_labels(labels, expected_count, which):
        if expected_count is None:
            print(f"DEBUG: {which} model class count unknown; leaving {len(labels)} labels as-is")
            return labels
        if len(labels) < expected_count:
            missing = expected_count - len(labels)
            labels.extend([f"Unknown_{i}" for i in range(len(labels), expected_count)])
            print(f"INFO: padded {which} labels with {missing} Unknown entries to match model output {expected_count}")
        elif len(labels) > expected_count:
            print(f"WARNING: {which} label file has {len(labels)} entries but model expects {expected_count}; trimming extra labels")
            labels = labels[:expected_count]
        return labels

    # Get and align keypoint and point-history label counts
    kp_class_count = keypoint_classifier.output_details[0]['shape'][-1]
    ph_class_count = point_history_classifier.output_details[0]['shape'][-1]

    keypoint_classifier_labels = align_labels(keypoint_classifier_labels, kp_class_count, "keypoint")
    point_history_classifier_labels = align_labels(point_history_classifier_labels, ph_class_count, "point-history")

    # FPS Measurement ########################################################
    cvFpsCalc = CvFpsCalc(buffer_len=10)

    # Coordinate history #################################################################
    history_length = 16
    point_history = deque(maxlen=history_length)
    
    # NEW: Store history of all 21 landmarks (each entry is a list of 21 [x,y] points)
    landmark_history = deque(maxlen=history_length)

    # Finger gesture history ################################################
    finger_gesture_history = deque(maxlen=history_length)

    #  ########################################################################
    mode = 0
    number = -1  # ADD THIS LINE

    while True:
        fps = cvFpsCalc.get()

        try:
            # Process Key (ESC: end)
            key = cv.waitKey(10)
            if key == 27:  # ESC
                break
            number, mode = select_mode(key, mode, number)  # CHANGE THIS LINE

            # Camera capture
            ret, image = cap.read()
            if not ret:
                break
            image = cv.flip(image, 1)  # Mirror display
            debug_image = copy.deepcopy(image)

            # Detection implementation
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
            if use_static_image_mode:
                results = hands.detect(mp_image)
            else:
                results = hands.detect_for_video(mp_image, timestamp)
                timestamp += 33  # ~30 fps

            # If no hands, keep history and continue
            if not results.hand_landmarks:
                point_history.append([0, 0])
                debug_image = draw_point_history(debug_image, point_history)
                debug_image = draw_info(debug_image, fps, mode, number)
                cv.imshow('Hand Gesture Recognition', debug_image)
                continue

            # Process each detected hand
            for hand_landmarks, handedness in zip(results.hand_landmarks, results.handedness):
                brect = calc_bounding_rect(debug_image, hand_landmarks)
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)

                # safe guards
                if not landmark_list:
                    print("DEBUG: empty landmark_list for detected hand")
                    continue

                # Store all 21 landmarks in history for movement tracking
                landmark_history.append(landmark_list)

                pre_processed_landmark_list = pre_process_landmark(landmark_list)
                pre_processed_point_history_list = pre_process_point_history(debug_image, point_history)
                
                # NEW: Preprocess the full landmark history (all 21 points over time)
                pre_processed_landmark_history = pre_process_landmark_history(debug_image, landmark_history)

                logging_csv(number, mode, pre_processed_landmark_list, pre_processed_landmark_history)

                hand_sign_id = keypoint_classifier(pre_processed_landmark_list)
                if hand_sign_id == 2 and len(landmark_list) > 8:
                    point_history.append(landmark_list[8])
                else:
                    point_history.append([0, 0])

                finger_gesture_id = 0
                if len(pre_processed_point_history_list) == (history_length * 2):
                    finger_gesture_id = point_history_classifier(pre_processed_point_history_list)

                finger_gesture_history.append(finger_gesture_id)
                most_common_fg_id = Counter(finger_gesture_history).most_common()

                # bounds-checked labels (support numpy scalar types)
                hand_label = ""
                try:
                    hand_index = int(hand_sign_id)
                    if 0 <= hand_index < len(keypoint_classifier_labels):
                        hand_label = keypoint_classifier_labels[hand_index]
                    else:
                        print(f"DEBUG: hand_sign_id={hand_sign_id} out of range (labels {len(keypoint_classifier_labels)})")
                except Exception as e:
                    print(f"DEBUG: invalid hand_sign_id value: {hand_sign_id} ({e})")
                    hand_label = ""

                fg_label = ""
                if most_common_fg_id:
                    try:
                        fg_index = int(most_common_fg_id[0][0])
                        if 0 <= fg_index < len(point_history_classifier_labels):
                            fg_label = point_history_classifier_labels[fg_index]
                        else:
                            print(f"DEBUG: finger-gesture index={fg_index} out of range (labels {len(point_history_classifier_labels)})")
                    except Exception as e:
                        print(f"DEBUG: invalid finger-gesture index value: {most_common_fg_id[0][0]} ({e})")
                        fg_label = ""

                debug_image = draw_bounding_rect(use_brect, debug_image, brect)
                debug_image = draw_landmarks(debug_image, landmark_list)
                debug_image = draw_info_text(debug_image, brect, handedness, hand_label, fg_label)

            # final drawing per-frame
            debug_image = draw_point_history(debug_image, point_history)
            debug_image = draw_info(debug_image, fps, mode, number)
            cv.imshow('Hand Gesture Recognition', debug_image)

        except Exception as e:
            import traceback
            print("FRAME PROCESSING EXCEPTION:", e)
            traceback.print_exc()
            try:
                print("DEBUG: keypoint labels count =", len(keypoint_classifier_labels))
                print("DEBUG: point-history labels count =", len(point_history_classifier_labels))
                print("DEBUG: finger_gesture_history len =", len(finger_gesture_history))
            except Exception:
                pass
            input("Press Enter to exit...")
            break

    cap.release()
    cv.destroyAllWindows()


def select_mode(key, mode, current_number=-1):
    number = current_number  # Keep previous number by default
    
    # Uppercase letters only: 'A' - 'Z' => 0..25
    if 65 <= key <= 90:
        number = key - 65
    # Digits: '0' - '9' => 26..35
    if 48 <= key <= 57:
        number = key - 48 + 26
    # Clear number with spacebar
    if key == 32:  # SPACE
        number = -1
    # Mode keys: lowercase only
    if key == ord('n'):
        mode = 0
        number = -1  # Also clear number when exiting logging mode
    if key == ord('k'):
        mode = 1
    if key == ord('h'):
        mode = 2
    return number, mode


def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_array = np.empty((0, 2), int)

    for _, landmark in enumerate(landmarks):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)

        landmark_point = [np.array((landmark_x, landmark_y))]

        landmark_array = np.append(landmark_array, landmark_point, axis=0)

    x, y, w, h = cv.boundingRect(landmark_array)

    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    # Keypoint
    for _, landmark in enumerate(landmarks):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        # landmark_z = landmark.z

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]

        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    # Convert to a one-dimensional list
    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))

    # Normalization
    max_value = max(list(map(abs, temp_landmark_list)))

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list


def pre_process_point_history(image, point_history):
    image_width, image_height = image.shape[1], image.shape[0]

    temp_point_history = copy.deepcopy(point_history)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, point in enumerate(temp_point_history):
        if index == 0:
            base_x, base_y = point[0], point[1]

        temp_point_history[index][0] = (temp_point_history[index][0] -
                                        base_x) / image_width
        temp_point_history[index][1] = (temp_point_history[index][1] -
                                        base_y) / image_height

    # Convert to a one-dimensional list
    temp_point_history = list(
        itertools.chain.from_iterable(temp_point_history))

    return temp_point_history


def pre_process_landmark_history(image, landmark_history):
    """
    Preprocess the history of all 21 landmarks over multiple frames.
    Returns a flattened list: history_length * 21 points * 2 coords = history_length * 42 values
    """
    if not landmark_history or len(landmark_history) == 0:
        return []
    
    image_width, image_height = image.shape[1], image.shape[0]
    
    temp_history = copy.deepcopy(list(landmark_history))
    
    # Use the first frame's wrist (landmark 0) as the base reference
    base_x, base_y = 0, 0
    if temp_history and len(temp_history[0]) > 0:
        base_x, base_y = temp_history[0][0][0], temp_history[0][0][1]
    
    result = []
    for frame_landmarks in temp_history:
        for point in frame_landmarks:
            # Convert to relative coordinates normalized by image size
            rel_x = (point[0] - base_x) / image_width
            rel_y = (point[1] - base_y) / image_height
            result.extend([rel_x, rel_y])
    
    return result
def logging_csv(number, mode, landmark_list, landmark_history_list):
    if mode == 0:
        return
    # Mode 1: keypoint logging (preprocessed 21 landmarks - single frame)
    if mode == 1 and (0 <= number <= 35):
        csv_path = os.path.join(script_dir, 'model/keypoint_classifier/keypoint.csv')
        try:
            with open(csv_path, 'a', newline="") as f:
                writer = csv.writer(f)
                writer.writerow([number, *landmark_list])
        except PermissionError:
            print(f"Permission denied: Unable to write to {csv_path}.")
    
    # Mode 2: point-history logging — log movement of all 21 landmarks over time
    if mode == 2 and (0 <= number <= 35):
        csv_path = os.path.join(script_dir, 'model/point_history_classifier/point_history.csv')
        try:
            with open(csv_path, 'a', newline="") as f:
                writer = csv.writer(f)
                # landmark_history_list contains: history_length * 21 * 2 values
                # e.g., 16 frames * 21 points * 2 coords = 672 values
                if landmark_history_list and len(landmark_history_list) > 0:
                    writer.writerow([number, *landmark_history_list])
                else:
                    print("DEBUG: landmark_history_list is empty, skipping write")
        except PermissionError:
            print(f"Permission denied: Unable to write to {csv_path}.")
    return


def draw_landmarks(image, landmark_point):
    # Only draw the full hand skeleton when we have all 21 landmarks
    if len(landmark_point) >= 21:
        # Thumb 
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[3]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[3]), tuple(landmark_point[4]),
                (255, 255, 255), 2)

        # Index finger
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[6]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[6]), tuple(landmark_point[7]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[7]), tuple(landmark_point[8]),
                (255, 255, 255), 2)

        # Middle finger
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[10]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[10]), tuple(landmark_point[11]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[11]), tuple(landmark_point[12]),
                (255, 255, 255), 2)

        # Ring finger
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[14]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[14]), tuple(landmark_point[15]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[15]), tuple(landmark_point[16]),
                (255, 255, 255), 2)

        # Little finger
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[18]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[18]), tuple(landmark_point[19]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[19]), tuple(landmark_point[20]),
                (255, 255, 255), 2)

        # Palm
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[0]), tuple(landmark_point[1]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[1]), tuple(landmark_point[2]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[2]), tuple(landmark_point[5]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[5]), tuple(landmark_point[9]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[9]), tuple(landmark_point[13]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[13]), tuple(landmark_point[17]),
                (255, 255, 255), 2)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (0, 0, 0), 6)
        cv.line(image, tuple(landmark_point[17]), tuple(landmark_point[0]),
                (255, 255, 255), 2)

    # Key Points (draw any available points safely)
    for index, landmark in enumerate(landmark_point):
        if index == 0:  # 手首1
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 1:  # 手首2
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 2:  # 親指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 3:  # 親指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 4:  # 親指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 5:  # 人差指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 6:  # 人差指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 7:  # 人差指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 8:  # 人差指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 9:  # 中指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 10:  # 中指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 11:  # 中指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 12:  # 中指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 13:  # 薬指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 14:  # 薬指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 15:  # 薬指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 16:  # 薬指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)
        if index == 17:  # 小指：付け根
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 18:  # 小指：第2関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 19:  # 小指：第1関節
            cv.circle(image, (landmark[0], landmark[1]), 5, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 5, (0, 0, 0), 1)
        if index == 20:  # 小指：指先
            cv.circle(image, (landmark[0], landmark[1]), 8, (255, 255, 255),
                      -1)
            cv.circle(image, (landmark[0], landmark[1]), 8, (0, 0, 0), 1)

    return image


def draw_bounding_rect(use_brect, image, brect):
    if use_brect:
        # Outer rectangle
        cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[3]),
                     (0, 0, 0), 1)

    return image


def draw_info_text(image, brect, handedness, hand_sign_text,
                   finger_gesture_text):
    cv.rectangle(image, (brect[0], brect[1]), (brect[2], brect[1] - 22),
                 (0, 0, 0), -1)

    handedness_label = "Right" if handedness[0].category_name == "Left" else "Left"
    info_text = handedness_label
    if hand_sign_text != "":
        info_text = info_text + ':' + hand_sign_text
    cv.putText(image, info_text, (brect[0] + 5, brect[1] - 4),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv.LINE_AA)

    if finger_gesture_text != "":
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4, cv.LINE_AA)
        cv.putText(image, "Finger Gesture:" + finger_gesture_text, (10, 60),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                   cv.LINE_AA)

    return image


def draw_point_history(image, point_history):
    for index, point in enumerate(point_history):
        if point[0] != 0 and point[1] != 0:
            cv.circle(image, (point[0], point[1]), 1 + int(index / 2),
                      (152, 251, 152), 2)

    return image


def draw_info(image, fps, mode, number):
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(image, "FPS:" + str(fps), (10, 30), cv.FONT_HERSHEY_SIMPLEX,
               1.0, (255, 255, 255), 2, cv.LINE_AA)

    mode_string = ['Logging Key Point', 'Logging Point History']
    if 1 <= mode <= 2:
        cv.putText(image, "MODE:" + mode_string[mode - 1], (10, 90),
                   cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                   cv.LINE_AA)
        if 0 <= number <= 35:
            cv.putText(image, "NUM:" + str(number), (10, 110),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                       cv.LINE_AA)
    return image


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
