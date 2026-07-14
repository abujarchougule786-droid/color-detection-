import cv2
import numpy as np

cap = cv2.VideoCapture(0)

colors = {

    "Red": (
        np.array([0,120,70]),
        np.array([10,255,255]),
        (0,0,255)       # Red Box
    ),

    "Green": (
        np.array([40,40,40]),
        np.array([80,255,255]),
        (0,255,0)       # Green Box
    ),

    "Blue": (
        np.array([100,150,0]),
        np.array([140,255,255]),
        (255,0,0)       # Blue Box
    ),

    "Yellow": (
        np.array([20,100,100]),
        np.array([35,255,255]),
        (0,255,255)     # Yellow Box
    )
}

while True:

    ret, frame = cap.read()

    if not ret:
        break

    hsv = cv2.cvtColor(frame,
                       cv2.COLOR_BGR2HSV)

    for name, (lower, upper, box_color) in colors.items():

        mask = cv2.inRange(
            hsv,
            lower,
            upper
        )

        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area > 1000:

                x, y, w, h = cv2.boundingRect(cnt)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+w, y+h),
                    box_color,
                    3
                )

                cv2.putText(
                    frame,
                    name,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    box_color,
                    2
                )

    cv2.imshow(
        "Color Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()