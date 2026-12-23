# np.maximum работает как max() питоновская. Использовать ее!

# np.max() работает по другому, возвращает максимум из массива по оси

import numpy as np

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    b = np.ones((X.shape[0], 1))
    X = np.hstack([b, X])
    w = np.zeros([X.shape[1]])
    # def sigmoid(z):
    
    loss_list = np.array([])

    for _ in range(iterations):
        
        z = X @ w
        y_p = list(map(lambda z: 1/(1+np.exp(-z)) if z>=0 else np.exp(z)/(1 + np.exp(z)), z))  # кастомная сигмоида
        
        w -= learning_rate * X.T @ (y_p - y)
        
        loss = 0
        
        for z_i, y_i in zip(z, y):
            loss += np.maximum(z_i, 0) - z_i*y_i + np.log(1 + np.exp(-np.abs(z_i)))
            
            
        loss_list = np.append(loss_list, loss)
        # print(loss_list)
        
        
             
    return (np.round(w,4).tolist(), np.round(loss_list,4).tolist())