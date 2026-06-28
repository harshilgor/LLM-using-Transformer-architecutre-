"""
Shared model hyperparameters for the language model stack.
"""

EMBED_DIM = 1024
NUM_HEADS = 16
HEAD_DIM = EMBED_DIM // NUM_HEADS
MLP_HIDDEN_DIM = 4 * EMBED_DIM
NUM_LAYERS = 4
MAX_SEQ_LEN = 4096
ROPE_BASE = 10000.0
RMS_NORM_EPS = 1e-6
