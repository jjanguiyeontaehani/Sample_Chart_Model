"""Print the tag (from argv) with the lowest mean early-stopping val loss over the folds it has (selection on val only)."""
import json, os, sys, numpy as np
R = os.path.join(os.path.dirname(__file__), '..', 'pooled', 'runs')
def val(t):
    v = [min(json.load(open(os.path.join(R, t, f'f{f}.json')))['info']['tf']['val_hist'])
         for f in range(3) if os.path.exists(os.path.join(R, t, f'f{f}.json'))]
    return np.mean(v) if v else np.inf
print(min(sys.argv[1:], key=val))
