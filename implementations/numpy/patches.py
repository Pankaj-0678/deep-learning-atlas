import numpy as np
image = np.arange(16).reshape(4,4)
# Split each axis into patch index and index inside patch.
patches = image.reshape(2,2,2,2).transpose(0,2,1,3).reshape(4,4)
E = np.array([[.25,-1],[.25,1],[.25,-1],[.25,1]])
print("rows", patches, "embeddings", patches @ E)
G = np.zeros((4,2))
G[0] = [4,1]
print("weight gradient", patches.T @ G)
print("image gradient", (G @ E.T).reshape(2,2,2,2).transpose(0,2,1,3).reshape(4,4))
