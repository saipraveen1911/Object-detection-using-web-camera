# Object-detection-using-web-camera:

## Aim:

To access the laptop camera, capture an image, and detect objects using YOLOv8.

## Software Requirements:

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps:

* Open Jupyter Notebook using Anaconda.
* Access your laptop camera using OpenCV.
* Wait for 5 seconds and capture an image.
* Display the captured image.
* Apply YOLOv8 object detection.
* Display the detected image with bounding boxes and labels.

## Algorithm:

```
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## Student Task:

* Capture your own image using the laptop camera.
* Detect the objects present in the image.
* Display the final output.
* Perform the experiment with 3 different scenes.

## Program:

## Developed By: SAI PRAVEEN C

## Reg No: 212225230239

## CODE:

```
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
```

```
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
from IPython.display import clear_output
```

```
model = YOLO("yolov8m.pt")
```

```
cap = cv2.VideoCapture(0)
```

```

if not cap.isOpened():
    print("Error: Could not open webcam.")
else:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        # Perform object detection
        results = model(
            frame,
            conf=0.60,       
            verbose=False
        )

        # Draw bounding boxes and labels
        annotated_frame = results[0].plot()

        # Convert BGR to RGB for Matplotlib
        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        # Display in Jupyter
        clear_output(wait=True)
        plt.figure(figsize=(10, 8))
        plt.imshow(annotated_frame)
        plt.title("Real-Time Object Detection")
        plt.axis("off")
        plt.show()

# Release webcam
cap.release()
cv2.destroyAllWindows()
```

## Output:

<img width="794" height="613" alt="image" src="https://github.com/user-attachments/assets/d71ff45b-c1dc-4751-9ea0-7d7b6834e396" />

## Result: 

Thus the Object Detection Using Web camera was successfully completed
