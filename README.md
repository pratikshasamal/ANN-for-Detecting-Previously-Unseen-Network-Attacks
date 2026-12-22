# ANN-for-Detecting-Previously-Unseen-Network-Attacks
A backpropagation MLP classifies known network traffic. A Fuzzy ARTMAP network (written from scratch in NumPy) checks every record first. Records that match no learned category are reported as Unfamiliar, and an analyst can label them so ART learns a new category. The MLP is never retrained.
