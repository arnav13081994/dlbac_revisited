"""Self-check of the threshold of scripts/false_grants.py (the paper's false-grant table): on a hand-made example the share of wrong grants at a fixed share of correct grants is the one computed by hand. usage: python -I tests/test_false_grants.py"""
import sys
import numpy as np
sys.path.insert(0, "scripts"); import false_grants as G
# 20 positives: floor(0.05 * 20) = 1, so t is the 2nd smallest positive score, 0.60 (the lowest positive, 0.30, is the one that stays denied)
pos = np.r_[0.30, 0.60 + 0.01 * np.arange(19)]; s_fit = np.r_[pos, np.linspace(0, 0.5, 10)]; y_fit = np.r_[np.ones(20), np.zeros(10)]
s_ev, y_ev = np.array([0.1, 0.2, 0.6, 0.7, 0.8, 0.3, 0.4, 0.5, 0.0, 0.65, 0.59, 0.6, 0.9, 0.95]), np.r_[np.zeros(10), np.ones(4)]
fpr, tpr = G.wrong_grants(s_fit, y_fit, s_ev, y_ev, 0.95); assert (fpr, tpr) == (0.4, 0.75), (fpr, tpr)  # negatives >= 0.60: 0.6, 0.7, 0.8, 0.65 = 4 of 10; positives >= 0.60: 0.6, 0.9, 0.95 = 3 of 4
# 100 positives at 0.99: floor(0.01 * 100) = 1, t = 0.01; a negative at 0.005 is denied, the other three are granted
fpr, tpr = G.wrong_grants(np.arange(100) / 100, np.ones(100), np.array([0.005, 0.01, 0.02, 0.5, 0.5]), np.r_[0, 0, 0, 0, 1], 0.99); assert (fpr, tpr) == (0.75, 1.0), (fpr, tpr)
# a stricter target must not lower the wrong grants
assert G.wrong_grants(s_fit, y_fit, s_ev, y_ev, 0.99)[0] >= G.wrong_grants(s_fit, y_fit, s_ev, y_ev, 0.5)[0]
print("false grants selfcheck OK")
