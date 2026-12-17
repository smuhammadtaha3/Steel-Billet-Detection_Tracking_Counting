import cv2

def draw_boxes(image, box, label):
    image_with_boxes = image.copy()
    xmin, ymin, xmax, ymax =  map(int, box)
    color = (255,0,255)
    cv2.rectangle(image_with_boxes, (xmin, ymin), (xmax, ymax), color, 2)

    cv2.putText(
        image_with_boxes,
        label,
        (xmin,ymin-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA
    )
    return image_with_boxes