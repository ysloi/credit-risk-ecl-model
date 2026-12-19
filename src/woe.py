"""Weight-of-Evidence binning with monotonic merging, and a scorer that
applies stored bins to new data."""
import numpy as np
import pandas as pd

EPS = 0.5  # smoothing count to avoid log(0)


def _woe_table(bin_ids: pd.Series, y: pd.Series) -> pd.DataFrame:
    t = pd.crosstab(bin_ids, y)
    t = t.reindex(columns=[0, 1], fill_value=0)
    t.columns = ["good", "bad"]
    good_tot, bad_tot = t["good"].sum(), t["bad"].sum()
    dg = (t["good"] + EPS) / (good_tot + EPS * len(t))
    db = (t["bad"] + EPS) / (bad_tot + EPS * len(t))
    t["n"] = t["good"] + t["bad"]
    t["bad_rate"] = t["bad"] / t["n"]
    t["woe"] = np.log(dg / db)          # >0 = safer than average
    t["iv"] = (dg - db) * t["woe"]
    return t


class NumericBinner:
    def __init__(self, name, n_bins=10, min_share=0.03):
        self.name, self.n_bins, self.min_share = name, n_bins, min_share

    def fit(self, x: pd.Series, y: pd.Series):
        x = x.astype(float)
        edges = np.unique(np.nanquantile(x, np.linspace(0, 1, self.n_bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        # Merge adjacent bins until bad rate is monotonic in x.
        while len(edges) > 3:
            ids = pd.cut(x, edges, labels=False, include_lowest=True)
            t = _woe_table(ids[x.notna()], y[x.notna()]).sort_index()
            br = t["bad_rate"].values
            rho = np.corrcoef(np.arange(len(br)), br)[0, 1]
            direction = 1.0 if not np.isfinite(rho) or rho == 0 else np.sign(rho)
            diffs = np.diff(br) * direction
            small = (t["n"] / t["n"].sum()).values < self.min_share
            if (diffs >= 0).all() and not small.any():
                break
            # merge the worst offending boundary
            j = int(np.argmin(diffs)) if (diffs < 0).any() else int(np.argmax(small[1:]))
            edges = np.delete(edges, j + 1)
        self.edges = edges
        ids = self._ids(x)
        self.table = _woe_table(ids, y)
        self.woe_map = self.table["woe"].to_dict()
        self.iv = self.table["iv"].sum()
        return self

    def _ids(self, x):
        ids = pd.cut(x.astype(float), self.edges, labels=False, include_lowest=True)
        return ids.fillna(-1).astype(int)          # -1 = missing bin

    def transform(self, x):
        return self._ids(x).map(self.woe_map).fillna(0.0).astype(float)

    def labels(self):
        out = {}
        for i in range(len(self.edges) - 1):
            out[i] = f"({self.edges[i]:.4g}, {self.edges[i+1]:.4g}]"
        out[-1] = "Missing"
        return out


class CategoricalBinner:
    def __init__(self, name, min_share=0.01):
        self.name, self.min_share = name, min_share

    def fit(self, x: pd.Series, y: pd.Series):
        x = x.fillna("Missing").astype(str)
        share = x.value_counts(normalize=True)
        self.keep = set(share[share >= self.min_share].index)
        self.table = _woe_table(self._group(x), y)
        self.woe_map = self.table["woe"].to_dict()
        self.iv = self.table["iv"].sum()
        return self

    def _group(self, x):
        x = x.fillna("Missing").astype(str)
        return x.where(x.isin(self.keep), "Other")

    def transform(self, x):
        return self._group(x).map(self.woe_map).fillna(0.0).astype(float)

    def labels(self):
        return {k: k for k in self.woe_map}


def fit_binners(df, y, numeric, categorical):
    binners = {}
    for c in numeric:
        binners[c] = NumericBinner(c).fit(df[c], y)
    for c in categorical:
        binners[c] = CategoricalBinner(c).fit(df[c], y)
    return binners


def woe_transform(df, binners, cols):
    return pd.DataFrame({c: binners[c].transform(df[c]) for c in cols}, index=df.index)
