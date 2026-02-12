import csv
from sklearn.neighbors import KNeighborsClassifier
import cv2
import pickle
import numpy as np
import os
import time
from datetime import datetime

# Initialize camera and model
video = cv2.VideoCapture(0)
facedetect = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load background image
bg_img = cv2.imread('background1.png')  # Load the background image
bg_img = cv2.resize(bg_img, (1280, 720))  # Resize to match the display window

# Load face recognition data
with open('data/names.pkl', 'rb') as f:
    LABELS = pickle.load(f)

with open('data/faces_data.pkl', 'rb') as f:
    FACES = pickle.load(f)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(FACES, LABELS)

# Aadhaar input for validation
def validate_aadhaar(aadhaar):
    try:
        with open("data/voter_data.csv", "r") as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                if row[1] == aadhaar:
                    return True
    except FileNotFoundError:
        print("Voter data file not found.")
        return False
    return False

aadhaar = input("Enter your Aadhaar number: ")

if not validate_aadhaar(aadhaar):
    print("Invalid Aadhaar number or not registered.")
    exit()
    
# Display voting options
print("\n✅ Aadhaar verified successfully!")
print("\nChoose your vote:")
print("1. BJP")
print("2. Congress")
print("3. AAP")
print("4. NOTA")

# Map votes to parties
vote_mapping = {
    ord('1'): "BJP",
    ord('2'): "Congress",
    ord('3'): "AAP",
    ord('4'): "NOTA"
}

COL_NAMES = ['NAME', 'AADHAAR', 'VOTE', 'DATE', 'TIME']

def check_if_exists(value):
    try:
        with open("Votes.csv", "r") as csvfile:
            reader = csv.reader(csvfile)
            for row in reader:
                if row and row[0] == value:
                    return True
    except FileNotFoundError:
        pass
    return False

# Display frame with background image (Wider Face Frame on the LEFT)
while True:
    ret, frame = video.read()

    if not ret:
        break

    # Resize the face frame to make it wider
    frame_width, frame_height = 500, 400  # **Wider frame dimensions**
    frame = cv2.resize(frame, (frame_width, frame_height))

    # Position the frame on the LEFT side
    x_offset = 50  # X position (left side)
    y_offset = (bg_img.shape[0] - frame_height) // 2  # Center vertically

    # Overlay the face frame onto the background image
    bg_with_frame = bg_img.copy()
    bg_with_frame[y_offset:y_offset + frame_height, x_offset:x_offset + frame_width] = frame

    # Face detection and recognition
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = facedetect.detectMultiScale(gray, 1.3, 5)

    output = None
    for (x, y, w, h) in faces:
        crop_img = frame[y:y + h, x:x + w]
        
        # Resize to match the model input size
        resized_img = cv2.resize(crop_img, (50, 50)).flatten().reshape(1, -1)
        output = knn.predict(resized_img)

        ts = time.time()
        date = datetime.fromtimestamp(ts).strftime("%d-%m-%Y")
        timestamp = datetime.fromtimestamp(ts).strftime("%H:%M-%S")

        # Display face recognition result
        cv2.rectangle(bg_with_frame, 
                    (x_offset + x, y_offset + y), 
                    (x_offset + x + w, y_offset + y + h), 
                    (50, 50, 255), 2)

        cv2.putText(bg_with_frame, str(output[0]), 
                    (x_offset + x, y_offset + y - 15), 
                    cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 1)

    cv2.imshow('Voting System', bg_with_frame)

    k = cv2.waitKey(1)

    if output is not None:
        voter_exist = check_if_exists(output[0])
        if voter_exist:
            print("❌ YOU HAVE ALREADY VOTED")
            break

        if k == ord('1'):
            vote = "BJP"
        elif k == ord('2'):
            vote = "CONGRESS"
        elif k == ord('3'):
            vote = "AAP"
        elif k == ord('4'):
            vote = "NOTA"
        else:
            continue

        print("✅ YOUR VOTE HAS BEEN RECORDED")
        with open("Votes.csv", "a") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([output[0], aadhaar, vote, date, timestamp])

        print("✅ THANK YOU FOR PARTICIPATING")
        break

video.release()
cv2.destroyAllWindows()
