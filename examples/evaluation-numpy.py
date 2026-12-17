import numpy as np
# Illustrative validation scores, four faults in 100 shifts.
truth = np.arange(100) < 4
scores = np.array([.9, .8, .7, .3, .8, .7, .6]+[.1]*93)
for threshold in (.2,.5,.75,.95):
    alert = scores >= threshold
    tp = np.sum(truth & alert)
    fp = np.sum(~truth & alert)
    fn = np.sum(truth & ~alert)
    print(threshold, "TP, FP, FN", tp, fp, fn, "F1", 2*tp/(2*tp+fp+fn),
          "cost", 10*fn+fp)
