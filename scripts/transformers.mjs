export const projects = [
  {
    "id": "align",
    "title": "Build an attention lookup from scratch",
    "lesson": "attention",
    "goal": "Retrieve a changing price by color, even after the rows of a record are rearranged. Derive a trainable query projection without automatic differentiation.",
    "data": "Python 3.11 and NumPy on CPU. The script generates 64 original synthetic records of three prices in [−1, 1) with a fixed seed. No external dataset or license is required. Use the first 48 records for training and reserve 16 for testing.",
    "steps": [
      "Assign red, blue and green the rows of a three-dimensional identity matrix. Each query asks for one color. The values vary by record, so memorizing one price per color cannot solve the task.",
      "Start a 3 × 3 query projection at zero. Dot its rows with the keys, divide by the square root of three and apply row softmax. The initial attention is uniform. Each prediction is therefore the average of a record’s three prices.",
      "Calculate half the mean squared difference from the canonical order. Backpropagate through the weighted sum and row softmax. Center each incoming row by its probability-weighted mean, then multiply by its probabilities.",
      "Check one query-weight derivative using symmetric perturbations. Train for 500 full-batch steps with learning rate 1.5. Test on unseen prices after jointly reordering the keys and their corresponding values."
    ],
    "metric": "Compare held-out half mean squared error with a uniform baseline on the same test records. Check the printed first retrieval and verify that reordering records leaves predictions unchanged. Softmax can approach an exact lookup without producing exact zeros.",
    "debug": "If predictions change after a joint permutation, inspect both key and value indexing. If all rows stay uniform, verify that each query has its own target row and that the gradient is averaged exactly once.",
    "challenge": "Add a fourth color and repeat the test over every permutation. Then deliberately shuffle only the values and explain why the invariance test should fail.",
    "difficulty": "Advanced"
  },
  {
    "id": "encoder",
    "title": "Write a Transformer encoder from scratch",
    "lesson": "transformer",
    "goal": "Use a trainable summary token to decide whether the first and last symbols of a binary message agree.",
    "data": "Python 3.11 and CPU PyTorch. The program enumerates all 32 five-bit strings. These original synthetic examples require no external license. Hold out the four strings whose middle three bits equal 101.",
    "steps": [
      "Label each sequence 1 if its endpoints agree and 0 otherwise. Both labels occur in the held-out split. Verify the split before optimizing.",
      "Prepend token 2, the summary slot. Add learned absolute positions to every token so the encoder can distinguish endpoints from distractors.",
      "Project each row to a query, key and value using a packed linear layer. Compare all positions with all others and read the values without a causal mask. Add the projected context and a nonlinear feedforward residual.",
      "Classify only the summary row. Minimize two-class cross-entropy on 28 strings with 250 AdamW updates. Disable gradient recording for evaluation and inspect the summary attention row for every unseen string."
    ],
    "metric": "Compare four held-out guesses against their labels. One error changes accuracy by 25 percentage points. Use this tiny split as a diagnostic, and inspect how strongly the summary reads endpoint positions.",
    "debug": "If the classifier stays near chance, verify that the sequence axis is normalized and that token 2 is the first slot. Reading only the summary with a causal mask prevents it from seeing any bits.",
    "challenge": "Replace learned positions with zeros. Find two strings with identical counts of zeros and ones but opposite labels. Explain why a position-free summary cannot distinguish this pair.",
    "difficulty": "Advanced"
  },
  {
    "id": "decoder",
    "title": "Write a causal Transformer decoder",
    "lesson": "transformer",
    "goal": "Predict a repeating five-note melody, then detect information leaks by changing the future and comparing earlier predictions.",
    "data": "Python 3.11 and CPU PyTorch. Five original synthetic seven-note sequences advance by two around a five-note scale. No external license applies. Starting notes 0 through 3 form the training set. Reserve the start at 4.",
    "steps": [
      "Shift each melody by one note to obtain six input and target positions. A prefix of three notes should predict the fourth without reading it.",
      "Implement separate query, key and value projections. Replace scores strictly above the diagonal by negative infinity before the row softmax. Add projection and feedforward residuals.",
      "Compute cross-entropy across the five possible notes at each position. Flatten batch and time together in both logits and targets and train for 120 AdamW steps.",
      "Change only the last three input notes. Assert that the first three output distributions remain unchanged. Then start with just the held-out note and append six greedy predictions."
    ],
    "metric": "Compare predictions with the true prefix supplied against free-running generation on the same melody. Locate the first difference. A model can have a small training loss and still mishandle a new starting position.",
    "debug": "If the invariance assertion fails, check the triangular mask and the softmax axis. If only generation fails, inspect the final time index and whether earlier sampling mistakes are entering later prefixes.",
    "challenge": "Change the interval from two to three. Remove the mask and identify the first position where the leak test fails. Restore the mask before evaluating generation.",
    "difficulty": "Advanced"
  },
  {
    "id": "mini-gpt",
    "title": "Train a miniature GPT-style model",
    "lesson": "transformer-gradients",
    "goal": "Train a character-level decoder on a copy language, then separate next-token prediction quality from exact copying.",
    "data": "Python 3.11 and CPU PyTorch. The script generates 64 synthetic messages of the form ^abc=abc$ using all three-letter words over a–d. No outside text or license is required. Every seventh complete message is held out.",
    "steps": [
      "Treat each character as one token. The caret starts a message and the dollar sign ends it. Pair the first eight characters with the last eight so the model predicts the next symbol.",
      "Add token and position vectors. Stack two pre-normalized blocks, each with four causal heads, a feedforward expansion and residual connections. Tie the output projection to the input embedding table.",
      "Minimize mean next-character cross-entropy using AdamW. Clip the total gradient norm to one before each step. The default CPU run uses width 32 for 140 updates. For a larger experiment call main(full=True) with width 64, three blocks and 400 updates.",
      "Evaluate complete held-out messages. Then supply only the prefix through the equals sign and generate four symbols. Require the copied word and stop symbol to be exactly correct."
    ],
    "metric": "Exponentiate mean held-out cross-entropy to get perplexity. Also inspect exact-copy accuracy. The initial three letters are difficult to predict from a start symbol alone, so perfect copying can coexist with nonzero language modeling loss.",
    "debug": "Check for overlapping records before shifting. If perplexity is high while copying is accurate, separately measure positions after the equals sign. If generation repeats one character, inspect the shift and tied projection.",
    "challenge": "Change the rule to reversal. Train a matched model with a separate output matrix and compare exact-match counts over several seeds. Include the parameter-count change.",
    "difficulty": "Advanced"
  },
  {
    "id": "masked-lm",
    "title": "Recover a hidden symbol from both sides",
    "lesson": "transformer",
    "goal": "Train a masked language model on a synthetic symbol grammar and measure how much information the right context supplies.",
    "data": "Python 3.11 and CPU PyTorch. The script enumerates all 256 combinations of four symbols with values 0–3. This original synthetic data has no external licensing dependency. Equal outer symbols identify the 64 held-out examples.",
    "steps": [
      "Place a hidden fifth symbol between the two inner symbols. Its correct value is the sum of its immediate neighbors modulo four. Keep the answer separate and insert mask ID 4 into every input.",
      "Add learned positions and pass the sequence through two bidirectional encoder layers. The hidden position can read its left and right neighbors. Predict one of four classes from that row alone.",
      "Use cross-entropy only at the missing position. Train the 192 examples for 180 full-batch AdamW updates. The same inner clue pairs appear in training and evaluation with different distractors.",
      "Measure accuracy on the held-out examples. Replace the right clue by a second mask at evaluation time and recompute accuracy without changing the targets."
    ],
    "metric": "Compare full-context accuracy with the right clue removed. Given the remaining input, all four answers occur equally often in this test split. Any deterministic predictor using only those inputs must score one quarter.",
    "debug": "If performance stays perfect without the right clue, confirm the original answer is absent from every input. If neither model learns, check that the readout uses the middle position and that no triangular mask blocks the right neighbor.",
    "challenge": "Create a second split holding out an entire pair of inner clues. Distinguish robustness to new distractors from generalization to unseen combinations.",
    "difficulty": "Advanced"
  }
]
