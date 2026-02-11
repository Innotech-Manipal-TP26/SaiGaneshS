
import numpy as np
import time
# LOOP VERSION (SLOW)
class LinearRegressionLoop:
    
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.k = 0
        self.b = 0
        
    def predict(self, X):
        return self.k * X + self.b
    
    def fit(self, X, y):
        n = len(y)
        
        for _ in range(self.epochs):
            y_pred = self.predict(X)
            
            dk = 0
            db = 0
            
            for i in range(n):
                dk += (y_pred[i] - y[i]) * X[i]
                db += (y_pred[i] - y[i])
            
            dk = (2/n) * dk
            db = (2/n) * db
            
            self.k -= self.learning_rate * dk
            self.b -= self.learning_rate * db
# VECTORIZED VERSION (FAST)
class LinearRegressionVectorized:
    
    def __init__(self, learning_rate=0.01, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.k = 0
        self.b = 0
        
    def predict(self, X):
        return self.k * X + self.b
    
    def fit(self, X, y):
        n = len(y)
        
        for _ in range(self.epochs):
            y_pred = self.predict(X)
            
            dk = (2/n) * np.dot((y_pred - y), X)
            db = (2/n) * np.sum(y_pred - y)
            
            self.k -= self.learning_rate * dk
            self.b -= self.learning_rate * db
# CREATE LARGE DATASET
X = np.random.rand(100000)
y = 3 * X + 2 + np.random.randn(100000)
# TIMING LOOP VERSION
start = time.time()
model_loop = LinearRegressionLoop()
model_loop.fit(X, y)
end = time.time()

print("Loop version time:", end - start)
# TIMING VECTORIZED VERSION
start = time.time()
model_vec = LinearRegressionVectorized()
model_vec.fit(X, y)
end = time.time()

print("Vectorized version time:", end - start)
