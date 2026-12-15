"""Step 2 - Featurisation: turn SMILES text into numbers.

* ~210 RDKit physico-chemical descriptors (molecular weight, logP, TPSA, ring counts, ...)
* 128-bit folded Morgan (ECFP4) fingerprint = presence of chemical sub-structures

Some descriptors fail or return inf/NaN/huge values for exotic molecules (metal
complexes, huge polymers). Those are converted to NaN and imputed later in the
preprocessing pipeline (so imputation statistics come from the training set only).
"""
import numpy as np
import pandas as pd
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem, DataStructs

from config import DATA_PROCESSED, N_MORGAN_BITS, MORGAN_RADIUS

RDLogger.DisableLog("rdApp.*")
DESC_NAMES = [n for n, _ in Descriptors.descList]
FP_NAMES = [f"fp_{i}" for i in range(N_MORGAN_BITS)]
FEATURE_NAMES = DESC_NAMES + FP_NAMES


def featurize_one(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [np.nan] * len(FEATURE_NAMES)
    vals = []
    for _, fn in Descriptors.descList:
        try:
            vals.append(float(fn(mol)))
        except Exception:
            vals.append(np.nan)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, MORGAN_RADIUS, nBits=N_MORGAN_BITS)
    arr = np.zeros((N_MORGAN_BITS,), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return vals + arr.tolist()


def featurize(smiles_list, processes=None):
    if len(smiles_list) > 200:
        with Pool(processes) as pool:
            rows = pool.map(featurize_one, smiles_list, chunksize=200)
    else:
        rows = [featurize_one(s) for s in smiles_list]
    X = pd.DataFrame(rows, columns=FEATURE_NAMES, dtype="float64")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.mask(X.abs() > 1e10)          # absurd descriptor values -> missing
    return X


if __name__ == "__main__":
    df = pd.read_csv(DATA_PROCESSED / "clean_smiles.csv")
    X = featurize(df["smiles"].tolist())
    X["label"] = df["label"].values
    X.insert(0, "smiles", df["smiles"].values)
    X.to_pickle(DATA_PROCESSED / "features.pkl")
    print("features:", X.shape, "missing cells:", int(X[FEATURE_NAMES].isna().sum().sum()))
