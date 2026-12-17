---
module: 22
order: 1
title: "Learning to compress by reconstruction"
summary: "Give a network less room than it needs to copy its input, then inspect what survives."
prerequisites: ["backprop"]
objectives: ["Build a one-number code","Backpropagate through an encoder and decoder"]
quiz: [{"question":"A decoder predicts [4, 6] for target [3, 6] from a scalar code. Its weights are [2, 3]. What is the code gradient for half squared error?","options":["1","3","2"],"answer":2,"hint":"Weight the residuals by the decoder slopes.","explanation":"Only the first coordinate has residual 1. Its slope is 2. A residual alone gives the gradient at the output, one step too early."}]
---

## Which information should a code keep?

Imagine recording two thermometers in adjacent rooms. Both tend to rise together. If the measurements are $[19,21]$, one could send their average 20 and let the receiver output $[20,20]$. We save a number but lose the difference. If temperature differences are the signal we care about, small reconstruction error can still hide an important failure.

An **encoder** maps the observed vector to a shorter, hidden or latent code. A **decoder** maps that code back to the original space. Use the original observation as the target. This creates an automatic teaching signal without hand labels. The narrowest layer is a bottleneck. With a wide code a sufficiently flexible network may learn a trivial identity.

## Follow one example

Use a two-entry column $x=(2,4)^T$, an encoder row $A=(0.5,0.5)$ and a decoder column $B=(1,0.5)^T$. Leave out offsets to isolate compression. The one-entry code is $z=Ax=3$. Decoding gives $y=Bz=(3,1.5)^T$. Define residual $e=y-x=(1,-2.5)^T$. Then

$$
L=\tfrac12 e^Te=(1+6.25)/2=3.625.
$$

The factor of one half cancels the two from differentiating a square. With the target held fixed, the derivative arriving at $y$ is $e$. Each decoder weight scales the same code. Multiply each residual by that code to get $\nabla_B L=ez=(3,-7.5)^T$.

At the code, both output paths meet. Their slopes are the two decoder weights. Add $1(1)+0.5(-2.5)=-0.25$. A small increase in the code helps the second prediction more than it hurts the first. Finally multiply this signal by each encoder input to obtain $\nabla_A L=-0.25x^T=(-0.5,-1)$. Calculate both gradients before changing either matrix.

## What makes a representation useful?

Train on several examples. Compare the errors on unseen pairs against predicting the training mean. Try swapping the two sensor columns in the test set to expose dependence on their ordering. For a denoising autoencoder add a random disturbance to the encoder input while keeping the clean target. If the target is corrupted too, the incentive to remove that disturbance disappears.

Reconstruction alone never says how likely any code is. Multiplying $A$ by ten and dividing $B$ by ten leaves every reconstruction intact while changing the scale of the latent space. To draw plausible codes for new samples we need a distribution over codes. That is the motivation for a variational autoencoder.
