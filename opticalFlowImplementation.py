import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import cv2 as cv

Gy = [[-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]]

Gx = [[-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]]

# calculating image gradients
def compute_I(old_image):
    x,y = old_image.shape
    Ix = np.zeros([x, y])
    Iy = np.zeros([x, y])

    for i in range(1, x-1):
        for j in range(1, y-1):
            Ix[i][j] = np.sum(old_image[i-1:i+2, j-1:j+2]*Gx)/8 # the sum of the weights is 8, so this is the change for one pixel
            Iy[i][j] = np.sum(old_image[i-1:i+2, j-1:j+2]*Gy)/8
    return Ix, Iy

def loss(vec, A, It): # minimize gives the unknown vector first
    dx, dy = vec
    loss = np.mean((A[:, 0]* dx + A[:, 1] * dy + It)**2) # -> [(Ix11.dx + Iy11.dy + It11)**2]
    return loss


def compute_gradient(old_image, new_image, x, y):
    # x is the row and y is the column of the point
    # we take only 5x5 pixels around it - enough for the 3x3 window and much faster than the whole image
    # float, because with uint8 a negative difference turns into a big positive number
    old = old_image[x-2:x+3, y-2:y+3].astype(float)
    new = new_image[x-2:x+3, y-2:y+3].astype(float)
    It = new - old
    Ix, Iy = compute_I(old)

    Ix_window = Ix[1:4, 1:4]
    Iy_window = Iy[1:4, 1:4]
    It_window = It[1:4, 1:4]

    '''
    we get the image gradients - Ix and Iy 
    the formula is Ix.dx + Iy.dy + It = 0
    we use matrixes to represent this equation and we want to find the 

    [[Ix11 Iy11],         [It11,   
    [Ix12 Iy12], * [dx, = It12
                    dy]      ...]
                    
    ....]
    we want to solve the optimization task to find those dx, dy, so the eij vectors are the least e11 := (Ix11.dx + Iy11.dy + It11)**2 ..  and we find the sum we want to be the smallest
    
    '''
    v = np.zeros(2)
    A = np.column_stack([Ix_window.flatten(), Iy_window.flatten()])
    I = It_window.flatten()
    return minimize(loss, v, args=(A, I)).x # dx, dy

if __name__ == "__main__":
    # python opticalFlowImplementation.py my_video.mp4
    video = sys.argv[1] if len(sys.argv) > 1 else "https://www.bogotobogo.com/python/OpenCV_Python/images/mean_shift_tracking/slow_traffic_small.mp4"
    cap = cv.VideoCapture(video)

    flag, frame = cap.read()
    if not flag:
        sys.exit("The video can not be opened: " + video)
    old_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # the point that we follow - the best corner which is not at the edge of the frame
    mask = np.zeros_like(old_frame)
    mask[10:-10, 10:-10] = 255
    corner = cv.goodFeaturesToTrack(old_frame, 1, 0.01, 10, mask=mask)
    if corner is None:
        sys.exit("There is no corner to follow in the first frame")
    y, x = corner.reshape(-1, 2)[0]

    while True:
        flag, frame = cap.read()
        if not flag:
            break
        new_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        dx, dy = compute_gradient(old_frame, new_frame, int(round(x)), int(round(y)))

        # dx moves the column and dy moves the row
        x = np.clip(x + dy, 2, old_frame.shape[0] - 3)
        y = np.clip(y + dx, 2, old_frame.shape[1] - 3)
        cv.circle(frame, (int(round(y)), int(round(x))), 4, (0, 0, 255), 2)
        cv.imshow("frame", frame)
        if cv.waitKey(30) == 27: # Esc
            break
        old_frame = new_frame

    cap.release()
    cv.destroyAllWindows()
