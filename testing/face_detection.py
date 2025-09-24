from cvzone.FaceDetectionModule import FaceDetector
import cv2

# Use camera index 1 (your working camera) instead of 0
cap = cv2.VideoCapture(1)  # Changed from 0 to 1

# Initialize face detector
detector = FaceDetector()

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Face detection started! Press 'q' to quit.")

while True:
    success, img = cap.read()
    if not success:
        print("Failed to grab frame")
        break

    # Detect faces
    img, bboxs = detector.findFaces(img)

    # If faces detected, draw a small circle at the center of the first face
    if bboxs:
        center = bboxs[0]["center"]
        cv2.circle(img, center, 5, (255, 0, 255), cv2.FILLED)

    # Show the live camera feed
    cv2.imshow("Face Detection", img)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera and close windows
cap.release()
cv2.destroyAllWindows()