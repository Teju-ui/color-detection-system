import cv2
import numpy as np

def draw_bounding_boxes(frame, mask, color_name, color_bgr):
    """Find contours in the mask and draw bounding boxes on the frame."""
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:  # Threshold to filter out small noise
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color_bgr, 2)
            cv2.putText(frame, color_name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color_bgr, 2)
    return frame

def main():
    # Initialize webcam (0 is usually the default camera)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Press 'q' to exit the application.")

    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read a frame from the webcam.")
            break

        # Convert the frame from BGR to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # ---------------------------------------------------------------------
        # Define color ranges in HSV
        # Note: OpenCV HSV ranges are H: 0-179, S: 0-255, V: 0-255
        # ---------------------------------------------------------------------
        
        # Red has two ranges as it wraps around 0/180
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])

        # Green range
        lower_green = np.array([40, 70, 70])
        upper_green = np.array([90, 255, 255])

        # Blue range
        lower_blue = np.array([100, 150, 0])
        upper_blue = np.array([140, 255, 255])

        # ---------------------------------------------------------------------
        # Create masks for each color
        # ---------------------------------------------------------------------
        
        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_red = mask_red1 + mask_red2
        
        mask_green = cv2.inRange(hsv, lower_green, upper_green)
        mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)

        # ---------------------------------------------------------------------
        # Clean up masks with morphological operations (erosion/dilation)
        # ---------------------------------------------------------------------
        kernel = np.ones((5, 5), "uint8")
        
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)
        
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
        
        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
        mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_CLOSE, kernel)

        # ---------------------------------------------------------------------
        # Draw bounding boxes on the original frame
        # ---------------------------------------------------------------------
        frame = draw_bounding_boxes(frame, mask_red, "Red", (0, 0, 255))
        frame = draw_bounding_boxes(frame, mask_green, "Green", (0, 255, 0))
        frame = draw_bounding_boxes(frame, mask_blue, "Blue", (255, 0, 0))

        # ---------------------------------------------------------------------
        # Display the windows
        # ---------------------------------------------------------------------
        cv2.imshow('Color Detection (Original)', frame)
        cv2.imshow('Red Mask', mask_red)
        cv2.imshow('Green Mask', mask_green)
        cv2.imshow('Blue Mask', mask_blue)

        # Check for the 'q' key to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources when completely done
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
