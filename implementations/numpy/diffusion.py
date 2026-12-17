import numpy as np

def predict(params, x, t, noise):
    w, u, b, v, c = params
    h = np.tanh(w*x + u*t + b)
    error = v*h + c - noise
    g = 2*error
    d = g*v*(1-h*h)
    return error**2, np.array([d*x, d*t, d, g*h, g])

if __name__ == '__main__':
    rng = np.random.default_rng(5)
    retained = np.cumprod(1-np.linspace(.005,.1,100))
    params = rng.normal(size=5)*.2
    print("hand calculation", predict([1,-.49,0,2,0], .49, 1, -1))
    for i in range(1500):
        index = rng.integers(100)
        a = retained[index]
        x0, eps = rng.choice([-1., 1.]), rng.normal()
        xt = np.sqrt(a)*x0 + np.sqrt(1-a)*eps
        loss, grad = predict(params, xt, (index+1)/100, eps)
        params -= .005*grad
    print("fitted parameters", params)
