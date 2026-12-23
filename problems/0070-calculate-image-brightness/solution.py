import numpy as np
def calculate_brightness(img):
    if img == [] or (len(img)==1 and len(img[0]) !=1 ):
        return -1
    
    for i in img:
        if len(img[0]) != len(i):
            return -1
    
    
    # Write your code here
    size = len(img)* len(img[0])
    avg_brightness = np.sum(img) / size
    return avg_brightness