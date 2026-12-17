from ultralytics import YOLO
from bbox import draw_boxes
import cv2
import numpy as np


model = YOLO(r'C:\Users\LENOVO\Downloads\Al Moiz Industries Data\Learning Billet Project\Project initaial phase\Annotated Zips And Batches\Tracking and Counting\Training weights\best.pt')
Source_Video_Path = r"C:\Users\LENOVO\Downloads\Al Moiz Industries Data\Learning Billet Project\Project initaial phase\Videos\fast_discarded.mp4"
cap = cv2.VideoCapture(Source_Video_Path)

Points = [(150, 160), (543, 320), (525, 360), (125, 200)] # for 640 x 480
pts = np.array(Points, dtype=np.int32)
poly_pts = pts.reshape((-1, 1, 2))
x, y, w, h = cv2.boundingRect(pts)

while True:
    ret, image = cap.read()
    if not ret:
        break
    # Clip bounding box to frame size so slicing never mismatches
    img_h, img_w = image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)

    # Build mask once per frame size (or move outside loop if frame size is fixed)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    masked = cv2.bitwise_and(image, image, mask=mask)
    cropped = masked[y1:y2, x1:x2].copy()

    result = model(cropped)[0]
    for box in result.boxes:
        xyxy = list(map(int, box.xyxy[0]))
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        cropped = draw_boxes(cropped, xyxy, label)

    # Paste ONLY inside the polygon so outside black pixels don't erase the frame
    roi_mask = mask[y1:y2, x1:x2] > 0
    image[y1:y2, x1:x2][roi_mask] = cropped[roi_mask]

    # Draw the actual 4-point ROI instead of the old cv2.rectangle
    cv2.polylines(image, [poly_pts], isClosed=True, color=(255, 0, 255), thickness=3)

    image = cv2.resize(image, (480, 640))
    cv2.imshow('Original', image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

def image(model, Image_path):
    image = cv2.imread(Image_path)

    Points = [(150, 160), (543, 320),(525, 360),(125, 200)]
    pts = np.array(Points, dtype=np.int32)
    # 1. Mask only your 4-point parallelogram
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    masked = cv2.bitwise_and(image, image, mask=mask)

        # 2. Derive the tight crop directly from Points (x=250, y=200, w=251, h=151)
    x, y, w, h = cv2.boundingRect(pts)
    cropped = masked[y:y + h, x:x + w].copy()
    img_copy = image.copy()
    
    result = model(img_copy)[0]
    
    cv2.rectangle(image, (10, 120), (600, 340), (255, 0, 255), 5)  # (y,x) format

    for box in result.boxes:
            xyxy = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id, "nothing "]
            cropped = draw_boxes(cropped, xyxy, label)

    # image[120:340, 0:610] = cropped

    image = cv2.resize(image, (480, 640))
    cropped = cv2.resize(cropped, (480, 300))

    cv2.imshow('Cropped:', cropped)
    cv2.imshow('Original', image)
    cv2.waitKey()
    cv2.destroyAllWindows()
# image(model, Image_path)
def Show_Dimensions():
    # cap = cv2.VideoCapture(r'C:\Users\LENOVO\Downloads\Al Moiz Industries Data\Learning Billet Project\Project initaial phase\Videos\1202 (1).mp4')
    # width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # cap.release()

    # 2. Load your picture
    img = cv2.imread(r'C:\Users\LENOVO\Downloads\Al Moiz Industries Data\Learning Billet Project\Project initaial phase\Images For Annotation\f_000010.jpg')

    # 3. Resize the picture to match the video's (width, height)
    resized_img = cv2.resize(img, (640, 480))

    # 4. Save in your desired format (e.g., .jpg or .png)
    cv2.imwrite(r'C:\Users\LENOVO\Downloads\Al Moiz Industries Data\Learning Billet Project\Project initaial phase\Videos\f_000010.jpg', resized_img)
    print(f"Saved image")

# Show_Dimensions()