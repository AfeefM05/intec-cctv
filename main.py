import cv2
import time
from VideoSource import VideoSource
from FaceTrackerSystem import FaceTrackerSystem
from Logger import Logger

def main():
    # 1. Setup
    # Change source=1 if using USB webcam, 0 for laptop cam
    cam = VideoSource(source=1) 
    
    # New Face-Only System
    face_sys = FaceTrackerSystem()
    logger = Logger()

    # Monitors active faces for Exit logic
    # { "User_1": last_seen_timestamp }
    active_users = {}
    EXIT_TIMEOUT = 3.0 # Seconds before logging exit

    print("[System] Running Face-Only Monitor. Press 'q' to quit.")

    try:
        while True:
            frame = cam.read()
            if frame is None: continue

            # 2. Process Frame
            # Returns list of {id, bbox, score}
            results = face_sys.process_frame(frame)

            current_frame_users = set()

            # 3. Draw & Logic
            for person in results:
                uid = person['id']
                bbox = person['bbox']
                
                current_frame_users.add(uid)
                active_users[uid] = time.time()
                
                # Log Entry (If not already active or recently logged)
                logger.log(uid, "ENTRY")

                # Draw Blue Box for Face
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 100, 0), 2)
                
                # Draw ID Tag
                label = f"{uid} ({int(person['score']*100)}%)"
                cv2.rectangle(frame, (bbox[0], bbox[1]-25), (bbox[0]+150, bbox[1]), (255, 100, 0), -1)
                cv2.putText(frame, label, (bbox[0]+5, bbox[1]-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # 4. Exit Logic
            # Check who hasn't been seen in 3 seconds
            keys_to_remove = []
            for uid, last_seen in active_users.items():
                if uid not in current_frame_users:
                    if (time.time() - last_seen) > EXIT_TIMEOUT:
                        logger.log(uid, "EXIT")
                        keys_to_remove.append(uid)
            
            for k in keys_to_remove:
                del active_users[k]

            # 5. Display
            cv2.imshow("Face Monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()