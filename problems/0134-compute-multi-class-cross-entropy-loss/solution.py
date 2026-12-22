import numpy as np

def compute_cross_entropy_loss(predicted_probs: np.ndarray, true_labels: np.ndarray, epsilon = 1e-15) -> float:
    # Your code here
    
    L = np.array([])
    
    for y, p in zip(true_labels, predicted_probs):
        for y_i, p_i in zip(y,p):
            if y_i!= 0:
                if p_i == 0:
                    p_i = epsilon 
                L = np.append(L, y_i*np.log(p_i))
            
                

    return round(-np.mean(L),4).tolist()