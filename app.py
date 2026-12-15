"""Bonus GUI - predict whether a molecule is likely HIV-active.

Run:  streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import streamlit as st
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, Descriptors

from data_cleaning import standardise
from features import featurize

RDLogger.DisableLog("rdApp.*")
st.set_page_config(page_title="HIV Drug Discovery Screener", page_icon="💊", layout="centered")

EXAMPLES = {
    # Real molecules from the held-out TEST split of the HIV dataset (label known from the lab screen)
    "AZT-like nucleoside prodrug (lab: ACTIVE)": "Cc1cn(C2CC(N=[N+]=[N-])C(COC(=O)CCCCCCCCCCCF)O2)c(=O)[nH]c1=O",
    "Sulfonated azo-dye (lab: ACTIVE)": "O=S(=O)(O)c1cc(N=Nc2cc(S(=O)(=O)O)c3cccnc3c2O)ccc1C=Cc1ccc(N=Nc2cc(S(=O)(=O)O)c3cccnc3c2O)cc1S(=O)(=O)O",
    "Rifamycin derivative (lab: inactive)": "COC1C=COC2(C)Oc3c(C)c(O)c4c(O)c(c(C=NN5CCCCCCCC5)c(O)c4c3C2=O)NC(=O)C(C)=CC=CC(C)C(O)C(C)C(O)C(C)C(OC(C)=O)C1C",
    "Small amino-acid derivative (lab: inactive)": "NC(CCCNCc1ccccc1O)C(=O)O",
    "Aspirin (not in the screen)": "CC(=O)Oc1ccccc1C(=O)O",
}


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "models" / "final_model.joblib")


bundle = load_model()
pipe, thr, name = bundle["pipeline"], bundle["threshold"], bundle["model_name"]
method = bundle["score_method"]

st.title("💊 HIV Drug-Discovery Screener")
st.caption(f"Final model: **{name}**  ·  trained on ~41k molecules (MoleculeNet HIV)  ·  decision threshold {thr:.2f}")
st.write("Enter a molecule as a **SMILES** string (or pick an example) and the model predicts whether it is "
         "likely to inhibit HIV replication (*active*) or not (*inactive*). This is a computational screening "
         "aid for ranking candidates, not a medical result.")

choice = st.selectbox("Example molecules", ["(type my own)"] + list(EXAMPLES))
default = EXAMPLES.get(choice, "")
smiles = st.text_input("SMILES", value=default, placeholder="e.g. CC(=O)Oc1ccccc1C(=O)O")

if st.button("Predict", type="primary") and smiles.strip():
    canon = standardise(smiles.strip())
    if canon is None:
        st.error("That is not a valid molecule (RDKit could not parse the SMILES, or it has < 3 heavy atoms).")
    else:
        X = featurize([canon])
        if method == "predict_proba":
            score = float(pipe.predict_proba(X)[0, 1])
        else:
            score = float(pipe.decision_function(X)[0])
        active = score >= thr
        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(Draw.MolToImage(Chem.MolFromSmiles(canon), size=(350, 280)))
        with c2:
            if active:
                st.success("### Predicted: ACTIVE")
            else:
                st.info("### Predicted: INACTIVE")
            label = "Activity probability" if method == "predict_proba" else "Decision score"
            st.metric(label, f"{score:.1%}" if method == "predict_proba" else f"{score:.3f}")
            if method == "predict_proba":
                st.progress(min(max(score, 0.0), 1.0))
            m = Chem.MolFromSmiles(canon)
            st.write(f"Mol. weight: **{Descriptors.MolWt(m):.1f}**  ·  logP: **{Descriptors.MolLogP(m):.2f}**  "
                     f"·  TPSA: **{Descriptors.TPSA(m):.1f}**")
        st.caption(f"Standardised SMILES: `{canon}`")
        st.warning("Only ~3.5 % of compounds in the training data are active, so even a good model produces "
                   "false positives. Use it to prioritise lab tests, not to replace them.")
