"""CNN prediction of close price using Step 2 scores.

This module demonstrates building a simple 1D CNN from scratch (NumPy only)
that predicts close prices using factor scores produced in ``step2.py``.
If the expected score files are missing the script falls back to synthetic
random data so that it can still run in a limited environment.
"""

from __future__ import annotations

import argparse
import glob
import os
import pickle
from typing import Dict, List, Tuple
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data loading utilities
# ---------------------------------------------------------------------------

def _load_score_pickles(score_dir: str) -> Dict[str, pd.DataFrame]:
    """Load factor scores dumped by :mod:`step2`.

    Parameters
    ----------
    score_dir: str
        Directory containing ``score_*.pickle`` files produced by ``step2``.

    Returns
    -------
    dict
        Mapping from factor name to a DataFrame indexed by date whose columns
        are symbols.
    """
    pickles = sorted(glob.glob(os.path.join(score_dir, "score_*_*.pickle")))
    if not pickles:
        raise FileNotFoundError(f"No score_*.pickle found in {score_dir}")

    tmp: Dict[str, List[pd.Series]] = {}
    dates: List[pd.Timestamp] = []
    for fn in pickles:
        dt_str = os.path.basename(fn).split("_")[-1].replace(".pickle", "")
        dates.append(pd.to_datetime(dt_str))
        with open(fn, "rb") as f:
            data = pickle.load(f)
        for name, (_, score_ser) in data.items():
            tmp.setdefault(name, []).append(score_ser)

    score_dfs: Dict[str, pd.DataFrame] = {}
    for name, lst in tmp.items():
        score_dfs[name] = pd.DataFrame(lst, index=dates).sort_index()
    return score_dfs


def _load_close_prices(close_csv: str) -> pd.DataFrame:
    """Load close prices from a CSV file."""
    df = pd.read_csv(close_csv, index_col=0)
    df.index = pd.to_datetime(df.index)
    return df


# ---------------------------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------------------------

def build_samples(
    score_dfs: Dict[str, pd.DataFrame],
    close_df: pd.DataFrame,
    window: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct learning samples.

    Each sample consists of ``window`` days of factor scores (one channel per
    factor) and the close price on the prediction date.
    """
    factor_names = list(score_dfs.keys())
    dates = score_dfs[factor_names[0]].index
    symbols = score_dfs[factor_names[0]].columns

    factor_arrays = [score_dfs[name].loc[dates, symbols].values for name in factor_names]
    stacked = np.stack(factor_arrays, axis=0)

    windows = sliding_window_view(stacked, window_shape=window, axis=1)
    windows = windows[:, :-1]  
    windows = np.transpose(windows, (1, 2, 0, 3))

    targets = close_df.loc[dates[window:], symbols].values

    invalid = np.isnan(windows).any(axis=(2, 3)) | np.isnan(targets)
    X = windows[~invalid]
    Y = targets[~invalid]

    return X.reshape(-1, len(factor_names), window), Y.reshape(-1, 1)


class SimpleCNN:
    def __init__(self, num_channels:int, window:int,
                 num_filters:int=64, kernel_size:int=5,
                 hidden:int=128, lr:float=1e-3, weight_decay:float=1e-5,
                 a:float=0.3, dtype=np.float32):
        self.num_channels, self.window = num_channels, window
        self.num_filters, self.kernel_size = num_filters, kernel_size
        self.hidden, self.lr, self.weight_decay, self.dtype = hidden, lr, weight_decay, dtype
        self.a = a

        limit = np.sqrt(6 / (num_channels * kernel_size + num_filters))
        gain_denom = (1.0 + self.a**2)
        bound_conv = np.sqrt(6.0 / (gain_denom * (num_channels * kernel_size)))
        self.conv_w = np.random.uniform(-bound_conv, bound_conv,
                        (num_filters, num_channels, kernel_size)).astype(dtype)
        self.conv_b = np.full(num_filters, 1e-2, dtype=dtype)

        out_len = window - kernel_size + 1
        flat_dim = num_filters * out_len

        limit = np.sqrt(6 / (flat_dim + hidden))
        flat_dim = num_filters * (window - kernel_size + 1)
        bound_fc1 = np.sqrt(6.0 / (gain_denom * flat_dim))
        self.fc1_w = np.random.uniform(-bound_fc1, bound_fc1,
                        (flat_dim, hidden)).astype(dtype)
        self.fc1_b = np.full(hidden, 0.1, dtype=dtype)
        limit = np.sqrt(6 / (hidden + 1))
        self.fc2_w = np.random.uniform(-limit, limit, (hidden, 1)).astype(dtype)
        self.fc2_b = np.zeros(1, dtype=dtype)

        self.t = 0
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8
        self.m = {k: np.zeros_like(v) for k, v in {
            'conv_w': self.conv_w, 'conv_b': self.conv_b,
            'fc1_w': self.fc1_w, 'fc1_b': self.fc1_b,
            'fc2_w': self.fc2_w, 'fc2_b': self.fc2_b}.items()}
        self.v = {k: np.zeros_like(val) for k, val in self.m.items()}

        self.debug = True          # 是否打印
        self.print_every = 100     # 每多少个 batch 打印一次
        self._step = 0             # 累计 batch 计数

    def _layernorm(self, x, eps=1e-5):  # x: (B, D)
        mu = x.mean(axis=1, keepdims=True)
        sd = x.std(axis=1, keepdims=True)
        return (x - mu) / (sd + eps)
    
    def forward(self, x):
        x = x.astype(self.dtype, copy=False)
        B, C, W = x.shape
        s = 2 #Stride#
        Xw = np.lib.stride_tricks.sliding_window_view(x, window_shape=self.kernel_size, axis=2)
        Xw = Xw[:, :, ::s, :]
        conv = np.einsum('fck,bcwk->bfw', self.conv_w, Xw, optimize=True) + self.conv_b[None,:,None]
        relu = np.where(conv > 0, conv, self.a*conv)
        flat = relu.reshape(B, -1)
        flat = self._layernorm(flat)
        h_pre = flat @ self.fc1_w + self.fc1_b
        h = np.where(h_pre > 0, h_pre, self.a*h_pre)
        out = h @ self.fc2_w + self.fc2_b
        return Xw, conv, relu, flat, h_pre, h, out

    def _adamw(self, name, param, grad):
        if name.endswith('_w'):
            param *= (1.0 - self.lr * self.weight_decay)
        m, v = self.m[name], self.v[name]
        m[:] = self.beta1*m + (1-self.beta1)*grad
        v[:] = self.beta2*v + (1-self.beta2)*(grad*grad)
        m_hat = m / (1 - self.beta1**self.t)
        v_hat = v / (1 - self.beta2**self.t)
        param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def backward(self, x, y, cache):
        Xw, conv, relu, flat, h_pre, h, pred = cache
        B = x.shape[0]

        self._step += 1
        if self.debug and (self._step % self.print_every == 0):
            pos_conv = float((conv > 0).mean())   # 卷积前激活>0的比例
            pos_fc1  = float((h_pre > 0).mean())  # FC1前激活>0的比例
            print(f"[step {self._step}] pos_conv={pos_conv:.1%}, pos_fc1={pos_fc1:.1%}")
            
        err = pred - y
        loss = float(np.mean(err*err))
        g_out = (2.0/B) * err

        g_fc2_w = h.T @ g_out
        g_fc2_b = g_out.sum(axis=0)
        g_h = g_out @ self.fc2_w.T

        g_h_pre = g_h * np.where(h_pre > 0, 1.0, self.a)

        g_fc1_w = flat.T @ g_h_pre
        g_fc1_b = g_h_pre.sum(axis=0)
        g_flat = g_h_pre @ self.fc1_w.T

        g_relu = g_flat.reshape(relu.shape)
        g_conv = g_relu * np.where(conv > 0, 1.0, self.a)
        g_conv_b = g_conv.sum(axis=(0,2))
        g_conv_w = np.einsum('bfw,bcwk->fck', g_conv, Xw, optimize=True)

        self.t += 1
        self._adamw('fc2_w', self.fc2_w, g_fc2_w); self._adamw('fc2_b', self.fc2_b, g_fc2_b)
        self._adamw('fc1_w', self.fc1_w, g_fc1_w); self._adamw('fc1_b', self.fc1_b, g_fc1_b)
        self._adamw('conv_w', self.conv_w, g_conv_w); self._adamw('conv_b', self.conv_b, g_conv_b)
        return loss

    def predict(self, x):
        return self.forward(x)[-1]

# ---------------------------------------------------------------------------
# Training helper
# ---------------------------------------------------------------------------

def train(
    model,
    X_tr, Y_tr, X_va, Y_va,
    max_epochs=50,
    batch_size=32768,
    patience=3,
    min_delta=0.005,
    lr_decay=0.5,
    max_decays=3,
    rng=None
):
    rng = rng or np.random.default_rng()

    def save_state(m):
        names = ["conv_w","conv_b","fc1_w","fc1_b","fc2_w","fc2_b"]
        return {k: getattr(m, k).copy() for k in names}

    def load_state(m, state):
        for k, v in state.items():
            getattr(m, k)[:] = v

    n = len(X_tr)
    best_val = float("inf")
    best_state = None
    no_improve = 0
    decays = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        idx = rng.permutation(n) 
        losses = []

        for i in range(0, n, batch_size):
            j = idx[i:i+batch_size]
            xb, yb = X_tr[j], Y_tr[j]
            cache = model.forward(xb)
            loss = model.backward(xb, yb, cache)
            losses.append(loss)

        train_loss = float(np.mean(losses))
        yv = model.predict(X_va)
        val_loss = float(np.mean((yv - Y_va) ** 2))
        history.append((train_loss, val_loss))

        print(f"epoch {epoch:>2}: train_loss={train_loss:.6f}  val_loss={val_loss:.6f}  lr={model.lr:g}")

        improved = val_loss < best_val * (1 - min_delta)
        if improved or best_state is None:
            best_val = val_loss
            best_state = save_state(model)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                if decays < max_decays:
                    model.lr *= lr_decay
                    decays += 1
                    no_improve = 0 
                    print(f"↘ reduce lr to {model.lr:g}")
                else:
                    print("Early stop. Restoring best weights.")
                    load_state(model, best_state)
                    break

    if best_state is not None:
        load_state(model, best_state)

    return history, best_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN on step2 scores")
    parser.add_argument("--score-dir",
                        default="/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/tmp",
                        help="Directory containing step2 score pickles")
    parser.add_argument("--close",
                        default="/Users/zym/Desktop/tmp_file_transfer/bar-daily-2024-3-31/close_last.csv",
                        help="CSV file of close prices")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()

    if os.path.exists(args.score_dir) and glob.glob(os.path.join(args.score_dir, "score_*_*.pickle")):
        score_dfs = _load_score_pickles(args.score_dir)
        close_df = _load_close_prices(args.close)
    else:
        print("Score files not found. Using synthetic random data.")
        dates = pd.date_range("2020-01-01", periods=30)
        symbols = ["AAA", "BBB", "CCC"]
        rng = np.random.default_rng(0)
        score_dfs = {
            f"factor{i}": pd.DataFrame(rng.normal(size=(len(dates), len(symbols))),
                                       index=dates, columns=symbols)
            for i in range(3)
        }
        close_df = pd.DataFrame(10 + rng.normal(size=(len(dates), len(symbols))),
                                 index=dates, columns=symbols)

    X, Y = build_samples(score_dfs, close_df, window=args.window)
    if X.size == 0:
        raise RuntimeError("No training samples were generated")


    N = len(X)
    i_tr = int(N*0.7); i_va = int(N*0.85)
    X_tr_raw, Y_tr_raw = X[:i_tr], Y[:i_tr]
    X_va_raw, Y_va_raw = X[i_tr:i_va], Y[i_tr:i_va]
    X_te_raw, Y_te_raw = X[i_va:], Y[i_va:]

    X_mean = X_tr_raw.mean(axis=(0,2), keepdims=True)
    X_std  = X_tr_raw.std(axis=(0,2), keepdims=True) + 1e-8
    Y_mean = Y_tr_raw.mean(axis=0, keepdims=True)
    Y_std  = Y_tr_raw.std(axis=0, keepdims=True) + 1e-8

    X_tr = (X_tr_raw - X_mean) / X_std
    X_va = (X_va_raw - X_mean) / X_std
    X_te = (X_te_raw - X_mean) / X_std

    Yn_tr = (Y_tr_raw - Y_mean) / Y_std
    Yn_va = (Y_va_raw - Y_mean) / Y_std
    Yn_te = (Y_te_raw - Y_mean) / Y_std

    model = SimpleCNN(num_channels=X.shape[1], window=X.shape[2],
                    num_filters=64, kernel_size=5, hidden=128,
                    lr=1e-3, weight_decay=1e-5, a=0.3)
    
    hist, best_val = train(
        model, X_tr, Yn_tr, X_va, Yn_va,
        max_epochs=50, batch_size=32768,
        patience=3, min_delta=0.005, lr_decay=0.5, max_decays=3
    )

    def predict_denorm(model, X_raw):
        Xn = (X_raw - X_mean) / X_std
        y_n = model.predict(Xn)
        return y_n * Y_std + Y_mean

    preds = predict_denorm(model, X[:5]).ravel()
    print("Sample predictions:")
    for p, t in zip(preds, Y[:5].ravel()):
        print(f"pred={p:.4f}, target={t:.4f}")


if __name__ == "__main__":
    main()