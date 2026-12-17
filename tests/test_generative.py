from pathlib import Path
import runpy
import numpy as np
import pytest

folder=Path(__file__).resolve().parents[1]/"implementations"/"numpy"

def demo(name):
    return runpy.run_path(str(folder/f"{name}.py"))

def finite(fn, p):
    return np.array([(fn(p+step)-fn(p-step))/2e-5 for step in np.eye(p.size)*1e-5])

def test_convolution():
    f = demo("convolution")["evaluate"]
    params = np.array([1.,3.,2.,0.,2.,4.,-1.,1.,-1.,1.,0.])
    def objective(p):
        return f(p[:6].reshape(2,3),p[6:10].reshape(2,2),p[-1])
    loss,(dx,dk,db)=objective(params)
    assert loss==8.5
    np.testing.assert_allclose(np.r_[dx.ravel(),dk.ravel(),db],finite(lambda p:objective(p)[0],params),atol=1e-8)

@pytest.mark.parametrize("op,grad",[(np.max,[1.,0.]),(np.mean,[.5,.5])])
def test_pooling(op,grad):
    np.testing.assert_allclose(finite(op,np.array([4.,1.])),grad,atol=1e-8)

def test_gaussian_encoder():
    f=demo("vae")["objective"]
    p=np.array([.4,-.3,1.8])
    np.testing.assert_allclose(finite(lambda x:f(x)[0],p),f(p)[1],atol=1e-8)

def test_denoiser():
    f=demo("diffusion")["predict"]
    p=np.array([.7,.2,-.1,1.5,.1])
    def objective(x):
        return f(x,.49,.3,-1)
    np.testing.assert_allclose(finite(lambda x:objective(x)[0],p),objective(p)[1],atol=1e-8)

def test_posterior_and_endpoint():
    f=demo("reverse")["step"]
    rng=np.random.default_rng(1)
    x0, eps, eta=rng.normal(size=(3,5))
    for A,a in [(1.,.99),(.8,.5),(.04,.7)]:
        xt=np.sqrt(A*a)*x0+np.sqrt(1-A*a)*eps
        ddpm,ddim=f(xt,A,a,eps,eta)
        expected=(np.sqrt(A)*(1-a)*x0+np.sqrt(a)*(1-A)*xt)/(1-A*a)
        var=(1-a)*(1-A)/(1-A*a)
        np.testing.assert_allclose(ddpm,expected+np.sqrt(var)*eta)
        np.testing.assert_allclose(ddim,np.sqrt(A)*x0+np.sqrt(1-A)*eps)

@pytest.mark.parametrize("name",["autoencoder","gan","language","evaluation","patches"])
def test_numpy_examples(name):
    with np.errstate(over="raise",invalid="raise"):
        demo(name)
