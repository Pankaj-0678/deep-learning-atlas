// Match complete statements, never fixed line numbers. Each row records the
// variables to inspect immediately AFTER execution, in source order.
const recurrent = [
  [
    "a = Wxh @ x + Whh @ previous + bh",
    "a",
    "Combine input and memory",
    "Two 1 × 1 products meet at the same sum. At step one the memory is zero, so only 0.5 × 1 and the bias contribute. Later, the same recurrent weight acts on different states.",
  ],
  [
    "h = np.tanh(a)",
    "h",
    "Bound the hidden state",
    "Apply tanh to each entry. A score of 0.5 becomes about 0.4621. Keeping this column lets the reverse pass recover the local slope as 1 − h².",
  ],
  [
    "scores = Why @ h + by",
    "scores",
    "Read out two class scores",
    "The 2 × 1 readout maps one memory value to a 2 × 1 column of logits. Opposite weights turn positive memory into evidence for class zero over class one.",
  ],
  [
    "shifted = scores - scores.max()",
    "shifted",
    "Shift before exponentiating",
    "Subtracting one maximum from both scores preserves their gap. Every exponential is now at most one and at least one equals one. Subtracting a different value per class would change the forecast.",
  ],
  [
    "mass = np.exp(shifted)",
    "mass",
    "Convert differences into ratios",
    "A logit gap of one gives a ratio of exp(1) between the two masses. These positive weights still need to sum to one before we can read them as probabilities.",
  ],
  [
    "probabilities = mass / mass.sum()",
    "probabilities",
    "Normalize the forecast",
    "Divide a 2 × 1 column by its scalar total. The first forecast assigns about 0.716 to class zero, but the first target is class one. A confident mistake will contribute a large loss.",
  ],
  [
    "loss += np.log(mass.sum()) - shifted[target, 0]",
    "loss",
    "Charge for each prediction",
    "Taking −log of the target probability turns division into subtraction. Using the shifted score directly avoids taking log of an underflowed probability. The running sum reaches about 3.22887 after three steps.",
  ],
  [
    "previous = h",
    "previous",
    "Carry memory forward",
    "The next score reads this 1 × 1 state. Resetting it here would erase the prefix. The cache retains each earlier state for computing the effect of a shared parameter.",
  ],
];

const guides = {
  "backprop-pure-python": [
    [
      "z = w * x + b",
      "z",
      "Calibrate the reading",
      "Each extra unit of input adds w to the score. For x = 2 this gives 0.5 × 2 + 0 = 1. Increasing w by 0.01 raises z by 0.02.",
    ],
    [
      "h = max(z, 0)",
      "h",
      "Open or close the gate",
      "A positive score passes through with slope one. For a negative score the output stays zero even if the score changes slightly.",
    ],
    [
      "prediction = u * h + c",
      "prediction",
      "Read out a prediction",
      "The hidden unit contributes 3 × 1 and the output offset removes one. Skipping c would give a different error and different gradients.",
    ],
    [
      "error = prediction - target",
      "error",
      "Keep the sign",
      "A positive residual means the prediction overshot. Its sign determines which way the output should move.",
    ],
    [
      "loss = .5 * error**2",
      "loss",
      "Measure the mistake",
      "Half the squared residual is 0.5 on the first pass. The factor of two from differentiating the square will cancel the half.",
    ],
    [
      "dy = error",
      "dy",
      "Start the return pass",
      "The derivative of half the squared error with respect to the prediction is the signed error. Seeding dy with the loss itself would lose the direction.",
    ],
    [
      "du, dc = dy * h, dy",
      "du dc",
      "Split at the readout",
      "Nudging u changes the prediction at rate h, while nudging c changes it at rate one. Both sensitivities use the same incoming dy.",
    ],
    [
      "dh = u * dy",
      "dh",
      "Return to the hidden unit",
      "The current output weight amplifies a change in h threefold. Updating u before this line would mix two versions of the network.",
    ],
    [
      "dz = dh if z > 0 else 0.",
      "dz",
      "Differentiate the gate",
      "Pass dh through an open gate. This implementation chooses slope zero at the corner, where there is no unique derivative.",
    ],
    [
      "dw, db = dz * x, dz",
      "dw db",
      "Reach the first parameters",
      "A change in w acts through x = 2. The incoming 3 gives dw = 6, while the offset receives db = 3. Subtracting 0.01 times these rates gives w = 0.44 and b = −0.03.",
    ],
  ],
  "backprop-numpy": [
    [
      "z = w @ x + b",
      "z",
      "Apply the same map to B columns",
      "Multiplying (1 × 1) by (1 × B) produces one score per example. NumPy copies the bias across columns. The supplied batch has B = 1.",
    ],
    [
      "h = np.maximum(z, 0)",
      "h",
      "Gate each entry",
      "The maximum acts independently on every score. Reducing across the batch with max would merge different examples.",
    ],
    [
      "prediction = u @ h + c",
      "prediction",
      "Predict a row of readings",
      "One weight row times B hidden columns gives a 1 × B prediction. Keep the targets in the same layout to avoid cross-example broadcasting.",
    ],
    [
      "error = prediction - target",
      "error",
      "Measure signed residuals",
      "For each column, subtract that column’s reference reading. Squaring first would forget whether the prediction needs to increase or decrease.",
    ],
    [
      "loss = 0.5 * np.mean(error ** 2)",
      "loss",
      "Reduce to one objective",
      "Square before averaging. Two opposite errors could have zero mean even though both predictions were wrong.",
    ],
    [
      "dy = error / error.size",
      "dy",
      "Differentiate the mean once",
      "Each prediction contributes its residual divided by the number of prediction entries. Taking another mean downstream would make gradients too small by a factor of B.",
    ],
    [
      "du = dy @ h.T",
      "du",
      "Pair sensitivities with features",
      "The touching B axes sum the B contributions. The 1 × 1 result belongs to one shared output weight, even when the batch grows.",
    ],
    [
      "dc = dy.sum(axis=1, keepdims=True)",
      "dc",
      "Undo bias copying",
      "Add across examples and preserve the column axis. Dropping that axis can silently spread a bias update across features in a wider layer.",
    ],
    [
      "dh = u.T @ dy",
      "dh",
      "Return to activation space",
      "Transpose the output map to gather all uses of each activation. With one unit the transpose looks unchanged. With several units it determines which output sensitivities reach each input.",
    ],
    [
      "dz = dh * (z > 0)",
      "dz",
      "Block inactive examples",
      "The Boolean mask multiplies matching entries of dh. Matrix multiplication would mix examples. At zero the chosen slope is zero.",
    ],
    [
      "dw = dz @ x.T",
      "dw",
      "Gather a shared weight gradient",
      "For each example multiply its score sensitivity by its own input. Sum these products over columns. The first example contributes 3 × 2 = 6.",
    ],
    [
      "db = dz.sum(axis=1, keepdims=True)",
      "db",
      "Collect the offset gradient",
      "A unit change in the bias moves every preactivation by one. Sum their signed derivatives, including zeros from closed gates.",
    ],
  ],
  "rnn-numpy": recurrent,
  "bptt-numpy": [
    ...recurrent,
    [
      "dh_next = np.zeros_like(bh)",
      "dh_next",
      "Set the terminal condition",
      "There is no loss after step three. Initialize its incoming future contribution to zero with the same shape as a hidden column.",
    ],
    [
      "dy = probabilities.copy()",
      "dy",
      "Keep the forecast intact",
      "Start with a 2 × 1 copy. Mutating the cached probabilities would replace a distribution used for prediction with a signed derivative.",
    ],
    [
      "dy[target] -= 1",
      "dy",
      "Differentiate the step loss",
      "The derivative of log-sum-exp gives the forecast. Subtract one at the observed class for the target logit. The two components must sum to zero. Reverse traversal starts at target one.",
    ],
    [
      "dWhy += dy @ h.T",
      "dWhy",
      "Accumulate readout weights",
      "The outer product pairs every class derivative with every hidden feature. Here (2 × 1)(1 × 1) gives 2 × 1. Assignment would retain only the earliest step.",
    ],
    [
      "dby += dy",
      "dby",
      "Accumulate class offsets",
      "Every score reads its own bias with local rate one. Each of the two running totals includes one contribution per visited time.",
    ],
    [
      "dh = Why.T @ dy + dh_next",
      "dh",
      "Merge two routes to the loss",
      "The 1 × 2 transpose combines both class sensitivities into one immediate rate. Add the 1 × 1 signal from later states. Omitting it makes early memory blind to later mistakes.",
    ],
    [
      "da = (1 - h ** 2) * dh",
      "da",
      "Pass through tanh",
      "Multiply the total sensitivity element by element by 1 − h². Near either saturation limit this factor is small, even when the readout made a large error.",
    ],
    [
      "dWxh += da @ x.T",
      "dWxh",
      "Collect input weight effects",
      "The local slope of the score with respect to its input weight is x. The middle input equals −1, reversing the sign of that contribution.",
    ],
    [
      "dWhh += da @ previous.T",
      "dWhh",
      "Collect recurrent weight effects",
      "Pair the current score derivative with the state that entered this step. The first step adds exactly zero because h₀ was zero. Using the current h would invent a nonzero path.",
    ],
    [
      "dbh += da",
      "dbh",
      "Collect the hidden offset",
      "The same bias shifts all three scores. A single nudge therefore changes all three, so their sensitivities add. This objective sums losses without averaging.",
    ],
    [
      "dh_next = Whh.T @ da",
      "dh_next",
      "Carry the gradient one step earlier",
      "A change in the previous state is multiplied by 0.8 going forward. The transpose sends the current score sensitivity back along that edge. Replace this buffer each step because da already includes the future. Adding again would count it twice.",
    ],
  ],
  "attention-numpy": [
    [
      "q, k, v = x @ wq, x @ wk, x @ wv",
      "q k v",
      "Give each row three jobs",
      "Three 3 × 2 arrays share an input. Identity projections start them equal, but queries ask, keys determine matches and values supply content.",
    ],
    [
      "scale = np.sqrt(k.shape[1])",
      "scale",
      "Scale by key width",
      "Two products enter each dot product. Under independent, centered, unit-variance components their sum has variance two. Dividing by √2 restores variance one.",
    ],
    [
      "logits = q @ k.T / scale",
      "logits",
      "Compare every pair",
      "Each of three queries meets three keys. The first row has scores [1, 0, 1] divided by √2. Transposing Q instead would compare features.",
    ],
    [
      "mass = np.exp(logits - logits.max(axis=1, keepdims=True))",
      "mass",
      "Stabilize each row",
      "Subtract a separate maximum per query. Keeping the singleton axis makes the three offsets a 3 × 1 column. Future keys would contribute zero mass under the optional causal mask.",
    ],
    [
      "p = mass / mass.sum(axis=1, keepdims=True)",
      "p",
      "Divide a fixed budget",
      "Each row shares probability one across keys. Raising one score changes every probability in that row. Normalizing columns would instead force queries to compete.",
    ],
    [
      "out = p @ v",
      "out",
      "Mix content",
      "A 3 × 3 mixing matrix times 3 × 2 values produces 3 × 2 outputs. Only the first and last values contribute to the first output coordinate.",
    ],
    [
      "loss = out[0, 0]",
      "loss",
      "Select a scalar probe",
      "Trace the first output coordinate directly, about 0.802. The later training loop multiplies its derivatives by this probe to minimize half its square.",
    ],
    [
      "dout[0, 0] = 1",
      "dout",
      "Seed one coordinate",
      "The probe changes one for one with the selected entry. Every other output has zero upstream derivative, even though several input rows will receive credit.",
    ],
    [
      "dv = p.T @ dout",
      "dv",
      "Return through the content path",
      "Sum across queries using the same mixing weights. With one active query the first column of dV reproduces its attention row.",
    ],
    [
      "dp = dout @ v.T",
      "dp",
      "Price each probability",
      "Dot each output sensitivity with each value. The first row [1, 0, 1] gives the rates if probabilities could move independently.",
    ],
    [
      "ds = p * (dp - (p * dp).sum(axis=1, keepdims=True))",
      "ds",
      "Respect the row sum",
      "Subtract the probability-weighted mean rate before multiplying by p. Every score row now sums to zero in the gradient because shifting all its scores equally changes nothing.",
    ],
    [
      "dq = ds @ k / scale",
      "dq",
      "Return through queries",
      "Each query row gathers key vectors weighted by its signed score derivatives. Divide by √2 again for the forward scaling. Only the first query matters here.",
    ],
    [
      "dk = ds.T @ q / scale",
      "dk",
      "Return through keys",
      "A key serves every query, so sum down a column of the score gradient. Multiple keys can matter even with only one active query.",
    ],
    [
      "dx = dq @ wq.T + dk @ wk.T + dv @ wv.T",
      "dx",
      "Reunite the three paths",
      "Each 3 × 2 branch returns to the same input rows. Add all three contributions before updating an embedding. Even identical initial projections have distinct derivatives.",
    ],
    [
      "grads = [x.T @ g for g in (dq, dk, dv)]",
      "grads",
      "Collect projection gradients",
      "Each (2 × 3)(3 × 2) product sums over token positions, giving one 2 × 2 gradient per shared projection in query, key, value order.",
    ],
  ],
  "batched-dense-numpy": [
    [
      "z = w @ inputs + b",
      "z",
      "Reuse three detectors",
      "The 3 × 2 weights read all three columns, then each row receives its own offset. Negative entries will close their gates.",
    ],
    [
      "h = np.maximum(z, 0.)",
      "h",
      "Keep active scores",
      "Compare the first hidden row across examples. The second example receives a zero activation, so its output error cannot reach the first detector.",
    ],
    [
      "error = prediction - targets",
      "error",
      "Compare two outputs per example",
      "Each column holds two signed errors. Opposite requests can cancel when both outputs depend on the same hidden feature.",
    ],
    [
      "loss = .5 * np.mean(error ** 2)",
      "loss",
      "Count six residuals",
      "Five errors have magnitude one and one has magnitude two. Half of (5 + 4) / 6 gives 0.75.",
    ],
    [
      "dy = error / error.size",
      "dy",
      "Seed the reverse pass",
      "Every output receives its signed error divided by six. Dividing by the three examples alone would double all derivatives.",
    ],
    [
      "du = dy @ h.T",
      "du",
      "Collect readout weight gradients",
      "The 2 × 3 errors meet the transposed hidden batch across the three examples. Each output pairs with each hidden feature.",
    ],
    [
      "dc = dy.sum(axis=1, keepdims=True)",
      "dc",
      "Undo the readout offset",
      "Sum the columns into a 2 × 1 bias gradient. The second output errors sum to zero, although every one is nonzero.",
    ],
    [
      "dh = u.T @ dy",
      "dh",
      "Combine output requests",
      "For the first hidden unit and first example the paths contribute 1/6 and −1/6. Its zero sensitivity comes from cancellation before the gate.",
    ],
    [
      "dz = dh * (z > 0.)",
      "dz",
      "Block closed gates",
      "The first unit in the second example has a nonzero incoming derivative, but its score was negative. Compare dH with dZ to distinguish blocking from cancellation.",
    ],
    [
      "dw = dz @ inputs.T",
      "dw",
      "Sum over examples",
      "Only the third column contributes to the top left entry. Its sensitivity 3/6 times input 2 gives 1. A column-wise average here would divide twice.",
    ],
    [
      "db = dz.sum(axis=1, keepdims=True)",
      "db",
      "Collect hidden biases",
      "Sum each row across examples. Three hidden units require a 3 × 1 result, even when examples outnumber units.",
    ],
    [
      "dx = w.T @ dz",
      "dx",
      "Return to the sensors",
      "A 2 × 3 transpose gathers the effects of all three hidden units on each sensor. The example axis stays intact. These sensitivities can train an earlier layer.",
    ],
  ],
  "embeddings-numpy": [
    [
      "S = np.eye(len(E))[ids]",
      "S",
      "Make lookup visible",
      "Each selector row picks one table row. IDs [1, 0, 1] put a one in the second column twice. Real lookups avoid allocating this dense matrix.",
    ],
    [
      "dE = np.zeros_like(E)",
      "dE",
      "Start a gradient table",
      "Each parameter needs a matching derivative slot. Allocate one 3 × 2 table, even though only two distinct tokens occur.",
    ],
    [
      "np.add.at(dE, ids, G)",
      "dE",
      "Add repeated visits",
      "Row one receives [2, −1] + [−0.5, 4] = [1.5, 3]. Row two stays zero. Buffered advanced indexing with += can lose a repeated contribution.",
    ],
  ],
};

export function guideFor(key, source) {
  if (!guides[key]) return;
  const lines = source.split("\n").map((s) => s.trim());
  return guides[key].map(([statement, variables, title, explanation]) => {
    const index = lines.indexOf(statement);
    if (index < 0 || index !== lines.lastIndexOf(statement)) {
      throw Error(key + " needs one guide anchor for " + statement);
    }
    // Recurrent loops visit three time steps in the first evaluation.
    const loop = key === "rnn-numpy" || key === "bptt-numpy";
    const reverse =
      key === "bptt-numpy" &&
      index > lines.indexOf("dh_next = np.zeros_like(bh)");
    const steps =
      !loop || statement.startsWith("dh_next = np.zeros")
        ? []
        : reverse
          ? [3, 2, 1]
          : [1, 2, 3];
    return {
      line: index + 1,
      variables: variables.split(" "),
      title,
      explanation,
      steps,
    };
  });
}
