import cv2
# Import OpenCV for computer vision

# link xml path for face detection
face_cap = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

video_capture = cv2.VideoCapture(0)
# Initialize webcam live video 

while True:
    ret, video_data = video_capture.read()
    #   store the frame live video to video_data
    
    
    if not ret:
        break
    # this will break if no frame added.
    
    
    col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)
    # this code helps to convert the color of the background to detect the face ,
    # change the color into Black and white
    
    
    
    # Parameter For face detection
    faces = face_cap.detectMultiScale(
        col,    # input gray scale 
        scaleFactor = 1.1,   # how much image size reduce in scale 10%
        minNeighbors = 5,    # At list 5 clue to detect the face
        minSize = (30,30)     # face smaller than 30*30 pixel are ignored.
    )
    
    
    # this loop is to draw rectangle for each face detection
    for (x, y, w, h) in faces:
        cv2.rectangle(video_data, (x, y), (x+w, y+h), (0, 250, 0), 2)
        # Draw rectangle: (x,y) is top-left corner, (x+w,y+h) is bottom-right corner,
        # (0,255,0) is green color, 2 is thickness
    
    cv2.imshow("Video_Live", video_data)
    # Display the processed frame with face detection rectangles
    # in a window titled "video_live"
    
    if cv2.waitKey(10) == ord("q"):
        break
    # after 10 millisecond of e press the video will end 
    
video_capture.release()
# this helps to release webcam for other app to use camera

cv2.destroyAllWindows()
# end OpenCV