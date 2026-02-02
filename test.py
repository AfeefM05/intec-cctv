import cv2

def test_cam(index):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"Index {index}: FAILED to open")
        return
    
    ret, frame = cap.read()
    if ret:
        print(f"Index {index}: SUCCESS - Frame size {frame.shape}")
    else:
        print(f"Index {index}: OPENED but returned NO FRAME (Busy?)")
    cap.release()

print("Testing available cameras...")
for i in range(5):  # Check indices 0 to 4
    test_cam(i)