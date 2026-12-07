# EXP-12 - PROJECT: FACE DETECTION WITH HAAR CASCADES

## Aim

To implement image processing and object detection techniques using Python and OpenCV, including ROI Segmentation using Bitwise AND, Handwriting Detection using Contours, and Object Detection with Labels using the MobileNet-SSD pretrained model.

---

## Software Required

- Anaconda
- Jupyter Notebook
- Python
- OpenCV (`cv2`)
- NumPy
- Matplotlib
- MobileNet-SSD pretrained model files

---

## Developed By

- **Name:** SHRIVARSHAN P G
- **Register No:** 212225240146

---

## Experiments Performed

### I) ROI Segmentation in an Image Using Bitwise AND

#### Aim

To extract and segment a specific Region of Interest (ROI) from an image using the Bitwise AND operation in OpenCV.

#### Algorithm

**Step 1:** Import the necessary libraries: OpenCV, NumPy, and Matplotlib.

**Step 2:** Read the input image using `cv2.imread()` and convert it from BGR to RGB format.

**Step 3:** Display the original image using Matplotlib.

**Step 4:** Define the Region of Interest (ROI) using suitable image coordinates.

**Step 5:** Create a blank mask using `np.zeros_like()` with the same dimensions as the original image.

**Step 6:** Place the selected ROI onto the mask.

**Step 7:** Perform the Bitwise AND operation using `cv2.bitwise_and()` to extract the selected region.

**Step 8:** Convert the segmented image into RGB format and display the final output.

---

### II) Handwriting Detection in an Image

#### Aim

To detect handwriting regions in an image using image preprocessing, Canny Edge Detection, and contour detection techniques in OpenCV.

#### Algorithm

**Step 1:** Import the necessary libraries: OpenCV, NumPy, and Matplotlib.

**Step 2:** Read the input image and convert it from BGR to RGB format for display.

**Step 3:** Convert the original image into grayscale using `cv2.cvtColor()`.

**Step 4:** Apply Gaussian Blur using `cv2.GaussianBlur()` to reduce image noise.

**Step 5:** Apply Canny Edge Detection using `cv2.Canny()` to identify edges.

**Step 6:** Find the external contours in the edge-detected image using `cv2.findContours()`.

**Step 7:** Filter the detected contours based on their area, keeping contours with an area greater than 50.

**Step 8:** Calculate the bounding rectangles using `cv2.boundingRect()`.

**Step 9:** Draw green bounding boxes around the detected regions using `cv2.rectangle()`.

**Step 10:** Display the final handwriting detection result using Matplotlib.

---

### III) Object Detection with Labels in an Image Using MobileNet-SSD

#### Aim

To detect objects in an image and identify them using class labels with the pretrained MobileNet-SSD model in OpenCV.

#### Algorithm

**Step 1:** Import the necessary libraries: OpenCV, NumPy, and Matplotlib.

**Step 2:** Download and place the MobileNet-SSD configuration file (`deploy.prototxt`) and pretrained weights file (`mobilenet_iter_73000.caffemodel`) in the project folder.

**Step 3:** Load the pretrained MobileNet-SSD model using `cv2.dnn.readNetFromCaffe()`.

**Step 4:** Define the class labels for the objects supported by the model.

**Step 5:** Read the input image using `cv2.imread()` and obtain its height and width.

**Step 6:** Create a blob from the input image using `cv2.dnn.blobFromImage()` with the required input size of 300 × 300.

**Step 7:** Set the input blob to the neural network and perform forward propagation using `net.forward()`.

**Step 8:** Extract the confidence score and class index for each detected object.

**Step 9:** Filter the detected objects using a confidence threshold greater than 0.5.

**Step 10:** Calculate the bounding box coordinates and draw rectangles around the detected objects.

**Step 11:** Display the object labels and final detection results using Matplotlib.

---

## Program

The complete implementation is available in the Jupyter Notebook:

`Ex 12.ipynb`

```python
## EXP-12 - Face Detection with Haar Cascades
## Designed By : VISHWAJITH P
## Register No : 212225220122

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('sv.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 3: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 4: Perform bitwise conjunction using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)

# Step 5: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('sv.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

# Step 4: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)

# Display Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

# Step 5: Find contours in the edged image
contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Step 6: Filter contours based on area and draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)

        # Draw bounding rectangle
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

# Step 7: Display Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set the config file and weights
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Step 2: Load the pretrained DNN model
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 3: Create class labels
class_labels = {
    0: 'background',
    1: 'aeroplane',
    2: 'bicycle',
    3: 'bird',
    4: 'boat',
    5: 'bottle',
    6: 'bus',
    7: 'car',
    8: 'cat',
    9: 'chair',
    10: 'cow',
    11: 'diningtable',
    12: 'dog',
    13: 'horse',
    14: 'motorbike',
    15: 'person',
    16: 'pottedplant',
    17: 'sheep',
    18: 'sofa',
    19: 'train',
    20: 'tvmonitor'
}

# Step 4: Read the image
image = cv2.imread('gp.jpeg')
(h, w) = image.shape[:2]

# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 5: Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image,
    0.007843,
    (300, 300),
    127.5
)

# Step 6: Set the model input and perform detection
net.setInput(blob)
detections = net.forward()

# Step 7: Process detection results
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array(
            [w, h, w, h]
        )

        (startX, startY, endX, endY) = box.astype("int")

        # Step 8: Draw rectangles and labels
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Step 9: Display the image
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

### Required Input Files

- `sv.jpeg` – Input image
- `deploy.prototxt` – MobileNet-SSD configuration file
- `mobilenet_iter_73000.caffemodel` – Pretrained model weights

### MobileNet-SSD Reference

[MobileNet-SSD GitHub Repository](https://github.com/chuanqi305/MobileNet-SSD)

---

## Output

### I) Input Image 

<img width="647" height="412" alt="image" src="https://github.com/user-attachments/assets/e16f671b-882a-4ced-9be6-14054417256f" />


### II) ROI Segmentation Using Bitwise AND

<img width="670" height="425" alt="image" src="https://github.com/user-attachments/assets/24375f22-42ad-43d7-ae8d-d3e486ee344b" />


### III) Handwriting Detection

<img width="655" height="417" alt="image" src="https://github.com/user-attachments/assets/8da9d32f-c132-4b71-82af-cd7a54c5acf6" />


### IV) Object Detection Using MobileNet-SSD

<img width="657" height="507" alt="image" src="https://github.com/user-attachments/assets/d9ca0ff0-d6cc-405e-b548-5fc6ae06af68" />


### V) Canny Edge Detection

<img width="667" height="425" alt="image" src="https://github.com/user-attachments/assets/9570c2ee-e80f-4f02-aea4-910a1c8248c6" />



---

## Result

Thus, the image processing and object detection experiments were implemented using Python and OpenCV. ROI Segmentation was performed using the Bitwise AND operation, handwriting regions were identified using contour detection, and objects were detected with class labels using the pretrained MobileNet-SSD model.

---

**Platform:** Anaconda + Jupyter Notebook****
