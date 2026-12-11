"""Run ONCE with internet access:  python fetch_data.py
Downloads STRING + UniProt data for the seed protein, saves every raw response
with today's date under data/ppi_casp3/, and pre-computes all 21 alignments.
After this, the Streamlit page needs no network access."""
from ppi_pipeline import (DATA_DIR, SEED, all_conservation, retrieve_network_string,
                          retrieve_ppi_string, save_family_json, select_proteins)
import json

DATA_DIR.mkdir(parents=True, exist_ok=True)
partners = retrieve_ppi_string(SEED)
print(f"{len(partners)} partners at score >= 0.7")
chosen, families = select_proteins(SEED, partners)
print(f"Selected {len(chosen)} proteins: {chosen}")
if len(chosen) < 21:
    print("WARNING: fewer than 21 proteins qualified - raise `limit` in retrieve_ppi_string")
save_family_json(chosen, families)
net = retrieve_network_string(chosen)
print(f"Network: {len(net)} edges")
fam_json = json.loads((DATA_DIR / "families.json").read_text())
print(all_conservation(fam_json).round(3))  # computes and caches every MSA
print("Done. Data in", DATA_DIR)
