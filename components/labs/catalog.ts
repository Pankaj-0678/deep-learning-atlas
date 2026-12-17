export const labs: { id: number; title: string; summary: string }[] = [
  {
    id: 23,
    title: "Gradients across a batch",
    summary: "Follow two output paths to one shared weight and check how unequal batches should combine.",
  },
  {
    id: 24,
    title: "Slope and curvature",
    summary: "Rotate a slice through a saddle or a minimum and compare the true loss with two Taylor approximations.",
  },
  {
    id: 5,
    title: "Backpropagation",
    summary:
      "Trace a prediction into a loss, then follow its derivatives back to each weight.",
  },
  {
    id: 9,
    title: "Recurrent memory",
    summary:
      "Change the weather report and inspect what a tiny recurrent network remembers.",
  },
  {
    id: 10,
    title: "Backpropagation through time",
    summary: "Separate immediate and future contributions to a shared weight.",
  },
  {
    id: 14,
    title: "Scaled dot-product attention",
    summary:
      "Edit a sentence, mask future tokens and trace a gradient through an attention map.",
  },
  {
    id: 11,
    title: "LSTM cell",
    summary:
      "Trace the contributions of each gate to memory and its derivatives.",
  },
  {
    id: 12,
    title: "Gated recurrent units",
    summary: "Compare memory retention and reset in one scalar cell.",
  },
  {
    id: 15,
    title: "Multi-head attention",
    summary: "Give two heads different priorities and combine their outputs.",
  },
  {
    id: 1,
    title: "Vectors and matrices",
    summary: "Move a vector, project it onto another, then apply a matrix.",
  },
  {
    id: 2,
    title: "Derivative playground",
    summary:
      "Bring two sample points together to watch a secant approach the tangent.",
  },
  {
    id: 3,
    title: "Gradient descent",
    summary:
      "Compare three optimizers and test when a learning rate starts to diverge.",
  },
  {
    id: 6,
    title: "Activation functions",
    summary: "Compare two nonlinearities and see how slopes compound at depth.",
  },
  {
    id: 7,
    title: "Convolution",
    summary:
      "Step a filter across an editable image and accumulate overlapping gradients.",
  },
  {
    id: 8,
    title: "Word embeddings",
    summary:
      "Train two-dimensional vectors on eight word pairs and inspect their neighbors.",
  },
  {
    id: 13,
    title: "Tokenization",
    summary: "Build a vocabulary by changing the order of pair merges.",
  },
  {
    id: 17,
    title: "Positional encoding",
    summary:
      "Compare frequency pairs and rotate two features through a position-dependent angle.",
  },
  {
    id: 18,
    title: "Language model sampling",
    summary: "Adjust logits, temperature and truncation, then draw a token.",
  },
  {
    id: 19,
    title: "Autoencoder latent space",
    summary:
      "Compress colors, interpolate their codes and measure the lost information.",
  },
  {
    id: 20,
    title: "Diffusion playground",
    summary:
      "Compare a noisy path with stochastic DDPM and deterministic DDIM updates.",
  },
  {
    id: 21,
    title: "Two-dimensional diffusion",
    summary:
      "Fit a small denoiser and inspect its field over a two-cluster distribution.",
  },
  {
    id: 16,
    title: "Transformer architecture",
    summary:
      "Trace a three-token decoder through each stage and backpropagate its loss.",
  },
  {
    id: 22,
    title: "Architecture comparison",
    summary:
      "Estimate parameter counts, arithmetic, activation memory and sequential dependencies.",
  },
  {
    id: 4,
    title: "Neural network playground",
    summary:
      "Train an XOR classifier and inspect layers, loss and the decision boundary.",
  },
].sort((a, b) => a.id - b.id);
