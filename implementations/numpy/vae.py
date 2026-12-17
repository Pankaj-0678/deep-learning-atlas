import numpy as np

def objective(parameters, epsilon=-.25, target=1.):
    mu, s, w = parameters
    sigma = np.exp(s/2)
    z = mu + sigma*epsilon
    r = w*z - target
    loss = (r*r + mu*mu + np.exp(s) - 1 - s)/2
    return loss, np.array([w*r + mu, (w*r*sigma*epsilon + np.exp(s)-1)/2, r*z])

if __name__ == "__main__":
    params = np.array([.5, 0., 2.])
    loss, grad = objective(params)
    numeric = [(objective(params+h)[0]-objective(params-h)[0])/2e-5
               for h in np.eye(3)*1e-5]
    np.testing.assert_allclose(grad, numeric, atol=1e-8)
    print(loss, grad, numeric)
