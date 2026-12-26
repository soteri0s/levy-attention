"""Load rev1_lib and eval_uncertainty without torch (only numpy/scipy parts are used)."""
import os, sys, types
import scipy.stats, scipy.optimize  # import before stubbing torch
from unittest import mock
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
for name in ("torch", "torch.nn", "torch.nn.functional"):
    sys.modules.setdefault(name, mock.MagicMock())
class _M:  # base class stand-in for nn.Module
    pass
sys.modules["torch.nn"].Module = _M
class _T: pass
sys.modules["torch"].Tensor = _T
sys.modules["torch"].nn = sys.modules["torch.nn"]
ll = types.ModuleType("levy_layer")
ll.LevyTimeAttention = ll.SoftmaxTimeAttention = _M
ll._inv_z_given_pos = lambda *a, **k: None
sys.modules["levy_layer"] = ll
import rev1_lib as L
import eval_uncertainty as EU
