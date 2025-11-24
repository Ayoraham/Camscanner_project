import numpy as np
import cv2 as cv
import pytesseract as pyte
import matplotlib.pyplot as plt
def paper_detection(img:np.ndarray):
	global paper_shape
	if len(img.shape) > 2:
		img = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
	# Convert to binary
	_,thres = cv.threshold(img,0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
    # Find contours
	contours,hierachy = cv.findContours(thres,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)
    # Sort contours
	contours = sorted(contours,key=cv.contourArea,reverse=True)
	max_area = 0
	for contour in contours:
		area = cv.contourArea(contour)
		if area > 500:
			perimeter = cv.arcLength(contour,True)
			approx = cv.approxPolyDP(contour,0.02*perimeter,True)
			if area>max_area and len(approx)==4:
				paper_shape = approx
				max_area = area
	img_contour = cv.drawContours(cv.cvtColor(img,cv.COLOR_GRAY2BGR),[paper_shape],-1,(0,255,0),2)  
	return(img_contour)

def pre_process(img:np.ndarray) -> np.ndarray:
    gray = cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray,(5,5),0)
    clahe = cv.createCLAHE(clipLimit=2,tileGridSize=(8,8))
    enhanced = clahe.apply(blurred)
    return enhanced

def warp_zoom(img:np.ndarray) -> np.ndarray:
    from imutils.perspective import four_point_transform
    warped = four_point_transform(img,paper_shape.reshape(4,2))
    return warped

def threshold(img:np.ndarray) -> np.ndarray:
    win_name = "Threshold"
    def do_nothing(x):
        pass
    cv.namedWindow(win_name)
    cv.createTrackbar("thres",win_name,0,255,do_nothing)
    while True:
        thres = cv.getTrackbarPos("thres",win_name)
        _,thres_img = cv.threshold(img,thres,255,cv.THRESH_BINARY)
        cv.imshow(win_name,thres_img)
        key = cv.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    cv.destroyWindow(win_name)
    return(thres_img)

def adaptive_thresholding(img:np.ndarray) -> np.ndarray:
	win_name = "Adaptive Thresholding"
	def do_nothing(x):
		pass
	cv.namedWindow(win_name)
	cv.createTrackbar("C_track",win_name,0,255,do_nothing)
	while True:
		C_track = cv.getTrackbarPos("C_track",win_name)
		adaptive_thres = cv.adaptiveThreshold(img,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,cv.THRESH_BINARY,21,C=C_track-25)
		cv.imshow(win_name,adaptive_thres)
		key = cv.waitKey(1) & 0xFF
		if key == ord('q'):
			break
	cv.destroyWindow(win_name)
	return(adaptive_thres)

def extract_text(img):
	text= pyte.image_to_string(img)
	return(text)

def show(img: np.ndarray, title: str = "show") -> None:
    cv.imshow(title, img)
    cv.waitKey(0)
    cv.destroyAllWindows()

# Execution Pipeline
img_path = "images/ungrouped/case_1.jpg"
img = cv.imread(img_path)
if img is None:
	raise FileNotFoundError(f"Image not found at:{img_path}")

# Preprocess
img_preprocessed = pre_process(img)

# Detect Paper contour
try:
	contour_img = paper_detection(img_preprocessed)
	show(contour_img,"Detected Paper Contour")
except NameError:
	raise RuntimeError("No valid 4-point contour found in the image")

# Warped
warped = warp_zoom(img_preprocessed)
warped = cv.resize(warped,None,fx=0.5,fy=0.5)

# Adaptive thresholding
binary = adaptive_thresholding(warped)
show(binary)
# Extract and text
text = extract_text(binary)
print(text)