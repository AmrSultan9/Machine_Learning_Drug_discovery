"""Step 1 - Data cleaning of the raw MoleculeNet HIV dataset.

Raw file: smiles, activity (CI / CM / CA), HIV_active (0/1)

Problems handled here:
  * invalid / unparsable SMILES strings (RDKit cannot build a molecule)
  * salts, counter-ions and multi-fragment records -> keep the largest fragment
  * the same molecule written with different SMILES -> canonicalise, then remove duplicates
  * duplicates with conflicting labels -> keep the "active" label (conservative for screening)
  * trivial 'molecules' with fewer than 3 heavy atoms (not drug-like)
  * categorical target text (CI/CM/CA) -> binary label (encoding)
"""
import json
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from config import DATA_RAW, DATA_PROCESSED, REPORTS

RDLogger.DisableLog("rdApp.*")
_chooser = rdMolStandardize.LargestFragmentChooser()


def standardise(smiles):
    """Return canonical SMILES of the largest fragment, or None if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        mol = _chooser.choose(mol)
    except Exception:
        return None
    if mol is None or mol.GetNumHeavyAtoms() < 3:
        return None
    return Chem.MolToSmiles(mol)


def clean_dataset(raw: pd.DataFrame):
    log = {"raw_rows": int(len(raw))}
    df = raw.copy()

    # target encoding: CI = confirmed inactive (0); CM / CA = confirmed (moderately) active (1)
    df["label"] = df["activity"].isin(["CM", "CA"]).astype(int)
    assert (df["label"] == df["HIV_active"]).all()

    # missing values in the raw columns
    log["missing_cells_raw"] = int(df[["smiles", "activity"]].isna().sum().sum())
    df = df.dropna(subset=["smiles", "activity"])

    df["canon"] = df["smiles"].map(standardise)
    log["invalid_or_trivial_smiles_removed"] = int(df["canon"].isna().sum())
    df = df.dropna(subset=["canon"])

    log["rows_changed_by_salt_stripping_or_canonicalisation"] = int((df["canon"] != df["smiles"]).sum())

    # duplicates (identical canonical structure)
    dup_mask = df.duplicated("canon", keep=False)
    conflict = df[dup_mask].groupby("canon")["label"].nunique()
    log["duplicate_structures_groups"] = int(df[dup_mask]["canon"].nunique())
    log["duplicate_rows_removed"] = int(df.duplicated("canon").sum())
    log["duplicate_groups_with_conflicting_labels"] = int((conflict > 1).sum())
    df = (df.sort_values("label", ascending=False)       # active first -> kept
            .drop_duplicates("canon", keep="first")
            .sort_index())

    out = df[["canon", "label"]].rename(columns={"canon": "smiles"}).reset_index(drop=True)
    log["clean_rows"] = int(len(out))
    log["active"] = int(out["label"].sum())
    log["inactive"] = int((out["label"] == 0).sum())
    log["active_percent"] = round(100 * out["label"].mean(), 3)
    return out, log


if __name__ == "__main__":
    raw = pd.read_csv(DATA_RAW)
    clean, log = clean_dataset(raw)
    clean.to_csv(DATA_PROCESSED / "clean_smiles.csv", index=False)
    (REPORTS / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
