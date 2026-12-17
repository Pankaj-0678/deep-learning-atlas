// Extra context appears both on the project page and in the generated notebook.
export const projects = [
  {
    id: 'fit-line', title: 'Linear regression from scratch', lesson: 'regression',
    goal: 'Estimate a fixed packing delay and a travel rate. Can the fitted line beat a constant delivery estimate beyond the distances it saw in training?',
    data: 'Original synthetic kilometre and minute pairs are embedded in the script. Six rides fit the line, two choose a step size and two longer trips test extrapolation. Use standard Python 3.10+ on a CPU.',
    steps: [
      'Read each pair as distance x and time y. Use a single prediction wx + b. Before fitting, estimate b from the difference between the first two receipts and the change in distance.',
      'Minimize mean squared error. Each residual e contributes 2ex to the slope derivative and 2e to the bias derivative before averaging. Check a single row by hand.',
      'Initialize both numbers to zero. Train for 400 full-batch updates at each of three learning rates. Compare validation errors using the same starting values.',
      'Freeze the candidate with the smallest validation loss. For the test rides compare its errors with always quoting the training mean. Record whether each error is early or late.'
    ],
    metric: 'Report the square root of the average squared error in minutes. A smaller value wins on these two rides. Two points cannot establish reliable performance on a new city.',
    debug: 'If training oscillates, divide the step size by ten and inspect the first five errors. A growing error after a tiny step suggests a reversed sign or an omitted average.',
    challenge: 'Fit the same receipts while holding the delay at zero. Predict which distances will suffer most. Extend the generator with rain and fit a separate coefficient using fresh validation and test sets.'
  },
  {
    id: 'classify-weather', title: 'Binary classification from scratch', lesson: 'logistic',
    goal: 'Turn two weather readings into the probability of a gust. Select a decision threshold when missing a gust costs twice as much as a false alarm.',
    data: 'The original seeded generator samples 200 artificial wind and pressure measurements and binary labels. This toy exercise uses standard Python 3.10+ on a CPU. It has no real forecasting use.',
    steps: [
      'Inspect the generator. Measurements already lie between −1 and 1. Keep the first 140 observations for training, next 30 for validation and last 30 for testing.',
      'Combine wind and pressure with two weights and one bias. Use sigmoid for a probability. Minimize mean binary cross-entropy using a stable expression for large scores.',
      'Compute each score derivative as probability minus label. Multiply by the two features and a constant one for the bias. Average before each of 300 updates.',
      'Evaluate four thresholds on validation data. Choose the lowest cost, breaking ties toward the smaller threshold. Apply that choice once on the test set.'
    ],
    metric: 'Report accuracy and the separate error counts. Compute cost as false alarms plus twice the misses. The most accurate decision rule can be more expensive.',
    debug: 'Increasing wind should generally raise the learned score in this generator. If the signs look reversed, check feature order, the definition of class one and the direction of descent.',
    challenge: 'Calculate the cost of always predicting zero on validation data. Then raise the cost of missing a gust and predict the direction of the threshold change before rerunning selection.'
  },
  {
    id: 'learn-xor', title: 'Train an XOR neural network', lesson: 'backprop',
    goal: 'Learn a two-switch alarm without supplying the hidden features. Trace the complete gradient of a nonlinear classifier.',
    data: 'The four original binary input pairs exhaust the XOR truth table. This is a fitting experiment with no unseen examples. Install NumPy on Python 3.10+ and run on a CPU.',
    steps: [
      'Read the input as a 2 × 4 matrix with one switch pair per column. The single target row contains one for disagreeing switches.',
      'Initialize four hidden units with distinct seeded weights. Apply tanh to the first affine layer. A second affine layer produces one logit per pair. Compute the mean binary cross-entropy.',
      'Send (probabilities − targets) / 4 through the output weights and multiply by 1 − h² for the hidden activation. Sum the bias gradients across examples and check all four parameter shapes.',
      'Train by simultaneous updates for 1,000 steps. Compare every probability with 0.5 and write out the predicted truth table. Check that the two negative corners remain below threshold.'
    ],
    metric: 'Record the final log loss and the fraction of four labels recovered. Exact classification and high confidence are different goals. This experiment says nothing about generalization to other inputs.',
    debug: 'A flat prediction near 0.5 can indicate identical hidden units. Check for all-zero initialization and confirm that the first matrix receives gradients before updating the second.',
    challenge: 'Remove tanh and its derivative. Explain why the model loses the ability to separate XOR. Restore the activation and compare widths 1, 2 and 4 over five random seeds.'
  },
  {
    id: 'read-digits', title: 'Recognize handwritten digits', lesson: 'softmax',
    goal: 'Train a ten-way classifier from scratch, select a checkpoint and use its mistakes to investigate which digits look alike.',
    data: 'E. Alpaydin and C. Kaynak (1998), Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, https://doi.org/10.24432/C50P49 (CC BY 4.0). Use Python 3.10+, NumPy and scikit-learn on a CPU. The script rescales and resplits the 1,797 images bundled by scikit-learn from the original test subset.',
    steps: [
      'Each 8 × 8 image counts ink coverage from 0 to 16. Divide by 16 and flatten to a column of 64 values. A fixed permutation assigns 1,200 images to training, 300 to validation and 297 to testing.',
      'Use ten rows of weights and ten biases to produce one score per class. Normalize within each image. Subtract the largest score first to avoid overflow.',
      'Minimize mean cross-entropy over shuffled batches of 40. For each batch subtract one at each target position, divide by batch size and form the weight and bias gradients.',
      'Keep a copy of the lowest validation-loss parameters across 12 epochs. Use the highest test score per column as the predicted digit. Inspect the first wrong image alongside its predicted and true labels.'
    ],
    metric: 'Report test accuracy and count each true–predicted pair in a confusion matrix. The diagonal counts correct decisions. This local split may share writers and cannot be compared directly with the original writer-separated benchmark.',
    debug: 'If every image receives similar probabilities, verify that each column sums to one. If the confusion matrix contains fewer than 297 observations, check accumulation for repeated indices.',
    challenge: 'Find the largest off-diagonal count. Divide each row by its total to account for class frequency. Compare against a hidden layer using validation data and reserve a fresh holdout for the final comparison.'
  },
  {
    id: 'scalar-engine', title: 'Build a miniature autograd engine', lesson: 'autograd',
    goal: 'Teach a scalar program to differentiate its own calculation graph and fit a shared parameter. Verify that every path contributes.',
    data: 'The original objective squares the difference between tanh(2w + w) and 0.5. There is one scalar observation and no external dataset. Use standard Python 3.10+ on a CPU.',
    steps: [
      'A Python class defines how each Value object stores a number and its incoming edges. The special methods for addition and multiplication let ordinary operators construct new nodes. Store one local derivative per edge.',
      'Walk backward through parents using a function that calls itself. Record a node after its parents and visit each node only once. A set remembers which nodes have already been seen.',
      'Clear old gradients and seed the loss with one. Traverse the recorded order in reverse. Multiply by each local derivative and add to each parent, including both edges of a square.',
      'Compare the derivative at w = 0.1 against a central difference. Rebuild the graph for each of 40 gradient updates and inspect the prediction against the target.'
    ],
    metric: 'Record the absolute difference between the engine derivative and the numerical estimate. With ordinary double precision a gap below 0.000001 is a useful check here. Measure final squared error separately.',
    debug: 'If the square derivative is half the expected value, check whether a set of edges discarded duplicate parents. Deduplicate node visits while preserving every edge. Deep chains may exceed Python’s recursion limit.',
    challenge: 'Change the shared expression to w × w + w and derive its derivative by hand. Add an exponential node, test its local rate, then replace the recursive traversal with an explicit stack.'
  },
  {
    id: 'descent-race', title: 'Simulate gradient descent', lesson: 'optimization',
    goal: 'Predict which learning rates approach the minimum, which oscillate and which move farther away. Test those predictions using a text plot.',
    data: 'An original scalar quadratic has minimum 3. No files or datasets are needed. Use standard Python 3.10+ on a CPU.',
    steps: [
      'Start at 5 and set the curvature c to one. The loss is c(w − 3)² / 2. Differentiate it to get c(w − 3). Record the initial value before updating.',
      'With zero momentum the gap multiplies by 1 − rate × c after every step. Sort the five candidate rates into shrinking, alternating and growing paths before running the file.',
      'Simulate 20 steps per rate and inspect every second point. A vertical bar marks the optimum, an asterisk marks the iterate and an exclamation mark means the point lies outside the displayed range.',
      'Try momentum at rate 0.2. This simulator adds the gradient to 0.8 times the prior velocity without averaging. Compare the first hit on the target neighborhood with the final distance.'
    ],
    metric: 'Record first entry within 0.01 of the minimum, root mean squared distance over the full path and final loss. A path can enter the target neighborhood and then leave it.',
    debug: 'At rate 1 and curvature 1, plain descent should arrive in one update. If it misses, check the factor one half in the loss and the sign of the update.',
    challenge: 'Double curvature and derive the new range of stable positive rates. Add a second coordinate with a much smaller curvature and compare how quickly each coordinate converges.'
  }
].map(project => ({ ...project, difficulty: 'Beginner' }))
