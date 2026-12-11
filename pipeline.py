"""Pipeline: STRING/UniProt retrieval -> multiple sequence alignment -> conservation
-> network centralities.  Seed protein: CASP3 (matric digit 4).

Network access is only needed by the retrieval functions (run once through
fetch_data.py).  Everything the Streamlit page needs is read from DATA_DIR.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from datetime import date
from itertools import combinations
from pathlib import Path

import networkx as nx
import pandas as pd

SEED = "CASP3"
STRING_URL = "https://string-db.org/api/json/"
UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/search"
CALLER = "msa_ppi_course_app"
CUTOFF = 0.7
SPECIES = {  # name -> NCBI taxon id
    "human": 9606, "mouse": 10090, "rat": 10116, "bovine": 9913,
    "chicken": 9031, "xenopus": 8355, "zebrafish": 7955, "fly": 7227,
}
TAXON_TO_SPECIES = {v: k for k, v in SPECIES.items()}
MAX_HUMAN_LEN = 1000
MIN_SPECIES = 3
N_PARTNERS = 20

DATA_DIR = Path(os.environ.get("PPI_DATA_DIR", Path(__file__).parent / "data" / "ppi_casp3"))


# --------------------------------------------------------------------------- #
# Disk cache helpers (every raw response is stored with its retrieval date)
# --------------------------------------------------------------------------- #
def _save_raw(name: str, content: str, data_dir: Path = None) -> Path:
    data_dir = Path(data_dir or DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{name}_{date.today().isoformat()}.txt"
    path.write_text(content, encoding="utf-8")
    return path


def _latest(name: str, data_dir: Path = None) -> Path | None:
    files = sorted(Path(data_dir or DATA_DIR).glob(f"{name}_*.txt"))
    return files[-1] if files else None


def _get(url: str, params: dict) -> str:
    import requests  # imported here: not needed once data is cached
    time.sleep(1)  # be polite to the API: one request per second
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    return r.text


# --------------------------------------------------------------------------- #
# Task 1 - get the data
# --------------------------------------------------------------------------- #
def retrieve_ppi_string(target_protein: str, data_dir: Path = None, limit: int = 100) -> pd.DataFrame:
    """Human STRING partners of target_protein with combined score >= 0.7,
    highest score first (ties keep the order STRING returns)."""
    text = _get(STRING_URL + "interaction_partners", {
        "identifiers": target_protein, "species": 9606,
        "required_score": int(CUTOFF * 1000), "limit": limit, "caller_identity": CALLER})
    _save_raw(f"string_partners_{target_protein}", text, data_dir)
    return _partners_from_json(text)


def _partners_from_json(text: str) -> pd.DataFrame:
    df = pd.DataFrame(json.loads(text))
    df = df[df["score"] >= CUTOFF]
    return df.sort_values("score", ascending=False, kind="stable").reset_index(drop=True)


def parse_fasta(text: str) -> list[dict]:
    """UniProt FASTA -> list of dicts (accession, entry, taxon, gene, sequence)."""
    out = []
    for block in text.split(">")[1:]:
        header, *lines = block.strip().split("\n")
        m = re.match(r"\w+\|(\w+)\|(\S+)", header)
        ox = re.search(r"OX=(\d+)", header)
        gn = re.search(r"GN=(\S+)", header)
        if not (m and ox):
            continue
        out.append({"accession": m.group(1), "entry": m.group(2), "taxon": int(ox.group(1)),
                    "gene": gn.group(1) if gn else "", "sequence": "".join(lines)})
    return out


def _same_gene(found: str, wanted: str) -> bool:
    """Case-insensitive gene-name match; Xenopus laevis homeologs (casp3.L/.S) count."""
    found = re.sub(r"\.[LS]$", "", found, flags=re.I)
    return found.lower() == wanted.lower()


def family_from_fasta(text: str, gene: str) -> dict[str, dict]:
    """species name -> entry, first reviewed hit per species with the same gene name."""
    fam = {}
    for rec in parse_fasta(text):
        sp = TAXON_TO_SPECIES.get(rec["taxon"])
        if sp and sp not in fam and _same_gene(rec["gene"], gene):
            fam[sp] = rec
    return fam


def retrieve_uniprot_family(gene: str, data_dir: Path = None) -> dict[str, dict]:
    taxa = " OR ".join(f"organism_id:{t}" for t in SPECIES.values())
    text = _get(UNIPROT_URL, {
        "query": f"(gene:{gene}) AND (reviewed:true) AND ({taxa})",
        "format": "fasta", "size": 50})
    _save_raw(f"uniprot_{gene}", text, data_dir)
    return family_from_fasta(text, gene)


def qualifies(family: dict) -> bool:
    return (len(family) >= MIN_SPECIES and "human" in family
            and len(family["human"]["sequence"]) <= MAX_HUMAN_LEN)


def select_proteins(seed: str, partners: pd.DataFrame, data_dir: Path = None):
    """Seed + first 20 qualifying partners (in STRING order) and their families."""
    families = {seed: retrieve_uniprot_family(seed, data_dir)}
    chosen = [seed]
    for name in partners["preferredName_B"].drop_duplicates():
        if len(chosen) == N_PARTNERS + 1:
            break
        if name == seed:
            continue
        fam = retrieve_uniprot_family(name, data_dir)
        if qualifies(fam):
            chosen.append(name)
            families[name] = fam
    return chosen, families


def retrieve_network_string(proteins: list[str], data_dir: Path = None) -> pd.DataFrame:
    text = _get(STRING_URL + "network", {
        "identifiers": "\r".join(proteins), "species": 9606,
        "required_score": int(CUTOFF * 1000), "caller_identity": CALLER})
    _save_raw("string_network", text, data_dir)
    return _network_from_json(text, proteins)


def _network_from_json(text: str, proteins: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(json.loads(text))
    df = df[df["preferredName_A"].isin(proteins) & df["preferredName_B"].isin(proteins)]
    df = df[df["score"] >= CUTOFF]
    # STRING can list a pair in both directions: keep each undirected pair once
    key = df.apply(lambda r: tuple(sorted((r["preferredName_A"], r["preferredName_B"]))), axis=1)
    return df.loc[~key.duplicated()].reset_index(drop=True)


def save_family_json(chosen, families, data_dir: Path = None):
    data_dir = Path(data_dir or DATA_DIR)
    payload = {"retrieved": date.today().isoformat(), "seed": chosen[0], "proteins": chosen,
               "families": {p: {sp: rec for sp, rec in families[p].items()} for p in chosen}}
    (data_dir / "families.json").write_text(json.dumps(payload, indent=1))


def load_cached(data_dir: Path = None):
    """Read everything the app needs from disk (no network)."""
    data_dir = Path(data_dir or DATA_DIR)
    fam = json.loads((data_dir / "families.json").read_text())
    net_file = _latest("string_network", data_dir)
    network = _network_from_json(net_file.read_text(), fam["proteins"])
    return fam, network, net_file.stem.split("_")[-1]


# --------------------------------------------------------------------------- #
# Task 2 - alignment and conservation (own aligner, no external alignment library)
# --------------------------------------------------------------------------- #
_AA = "ARNDCQEGHILKMFPSTWYV"
_B62 = """
 4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0
-1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3
-2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3
-2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3
 0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
-1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2
-1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2
 0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3
-2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3
-1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3
-1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1
-1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2
-1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1
-2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1
-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2
 1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2
 0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0
-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3
-2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1
 0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4
"""
_ROWS = [list(map(int, r.split())) for r in _B62.strip().splitlines()]
BLOSUM62 = {(a, b): _ROWS[i][j] for i, a in enumerate(_AA) for j, b in enumerate(_AA)}
GAP_PENALTY = -8  # linear gap cost per residue


def _sub(a: str, b: str) -> int:
    return BLOSUM62.get((a, b), -1)  # unknown letters (X, U ...) score -1


def pairwise_align(s1: str, s2: str, gap: int = GAP_PENALTY):
    """Needleman-Wunsch global alignment (BLOSUM62, linear gap). Returns (score, a1, a2)."""
    n, m = len(s1), len(s2)
    prev = [j * gap for j in range(m + 1)]
    trace = [bytearray(m + 1) for _ in range(n + 1)]  # 0 diag, 1 up, 2 left
    for j in range(1, m + 1):
        trace[0][j] = 2
    for i in range(1, n + 1):
        cur = [i * gap] + [0] * m
        trace[i][0] = 1
        a = s1[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1] + _sub(a, s2[j - 1])
            u = prev[j] + gap
            l = cur[j - 1] + gap
            if d >= u and d >= l:
                cur[j], trace[i][j] = d, 0
            elif u >= l:
                cur[j], trace[i][j] = u, 1
            else:
                cur[j], trace[i][j] = l, 2
        prev = cur
    a1, a2, i, j = [], [], n, m
    while i > 0 or j > 0:
        t = trace[i][j]
        if i > 0 and j > 0 and t == 0:
            a1.append(s1[i - 1]); a2.append(s2[j - 1]); i -= 1; j -= 1
        elif i > 0 and (j == 0 or t == 1):
            a1.append(s1[i - 1]); a2.append("-"); i -= 1
        else:
            a1.append("-"); a2.append(s2[j - 1]); j -= 1
    return prev[m], "".join(reversed(a1)), "".join(reversed(a2))


def build_msa(sequences: list[str]) -> list[str]:
    """Centre-star MSA: pick the sequence with the highest total pairwise score as
    centre, align every other sequence to it, merge with 'once a gap, always a gap'.
    Returns aligned strings in input order, all of equal length."""
    n = len(sequences)
    if n == 0:
        return []
    if n == 1:
        return list(sequences)
    pair = {}
    totals = [0] * n
    for i, j in combinations(range(n), 2):
        sc, a, b = pairwise_align(sequences[i], sequences[j])
        pair[(i, j)] = (a, b)
        totals[i] += sc
        totals[j] += sc
    c = max(range(n), key=lambda k: totals[k])
    L = len(sequences[c])

    # centre-vs-other alignments, oriented as (centre_row, other_row)
    aln = {}
    for k in range(n):
        if k == c:
            continue
        aln[k] = pair[(c, k)] if (c, k) in pair else pair[(k, c)][::-1]

    # insertions of each sequence before centre residue p (p = L means trailing)
    ins = {}
    for k, (crow, orow) in aln.items():
        d, pos, cur = {}, 0, []
        for ch_c, ch_o in zip(crow, orow):
            if ch_c == "-":
                cur.append(ch_o)
            else:
                if cur:
                    d[pos] = "".join(cur); cur = []
                pos += 1
        if cur:
            d[L] = "".join(cur)
        ins[k] = d
    width = [max((len(ins[k].get(p, "")) for k in ins), default=0) for p in range(L + 1)]

    out = [None] * n
    for k in range(n):
        if k == c:
            parts = ["-" * width[p] + (sequences[c][p] if p < L else "") for p in range(L + 1)]
        else:
            orow_res = [ch_o for ch_c, ch_o in zip(*aln[k]) if ch_c != "-"]
            parts = [ins[k].get(p, "").ljust(width[p], "-") + (orow_res[p] if p < L else "")
                     for p in range(L + 1)]
        out[k] = "".join(parts)
    return out


def sp_score(alignment: list[str], match: int = 2, mismatch: int = -1, gap: int = -2) -> int:
    """Sum-of-pairs score. Gap-vs-residue = gap, gap-vs-gap = 0."""
    total = 0
    for col in zip(*alignment):
        for x, y in combinations(col, 2):
            if x == "-" and y == "-":
                continue
            if x == "-" or y == "-":
                total += gap
            else:
                total += match if x == y else mismatch
    return total


def column_entropy(column) -> float:
    """Shannon entropy (bits) of one column, gaps ignored."""
    res = [c for c in column if c != "-"]
    if not res:
        return 0.0
    n = len(res)
    return -sum((res.count(a) / n) * math.log2(res.count(a) / n) for a in set(res))


def conserved_columns(alignment: list[str], max_gap: float = 0.5) -> list[int]:
    n = len(alignment)
    return [i for i, col in enumerate(zip(*alignment)) if col.count("-") / n <= max_gap]


def column_conservation(alignment: list[str]) -> list[float | None]:
    """log2(20) - entropy per column (None for columns with > 50% gaps)."""
    keep = set(conserved_columns(alignment))
    return [math.log2(20) - column_entropy(col) if i in keep else None
            for i, col in enumerate(zip(*alignment))]


def conservation_score(alignment: list[str]) -> float:
    vals = [v for v in column_conservation(alignment) if v is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def msa_cached(sequences: list[str], data_dir: Path = None) -> list[str]:
    """build_msa with a disk cache keyed by the sequences, so each family is aligned once."""
    data_dir = Path(data_dir or DATA_DIR)
    key = hashlib.sha1("|".join(sequences).encode()).hexdigest()[:16]
    path = data_dir / "msa_cache" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    msa = build_msa(sequences)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(msa))
    return msa


def family_alignment(family: dict, data_dir: Path = None):
    """-> (labels, aligned sequences) for one family."""
    labels = [f"{sp}|{rec['entry']}" for sp, rec in family.items()]
    seqs = [rec["sequence"] for rec in family.values()]
    return labels, msa_cached(seqs, data_dir)


def all_conservation(fam_json: dict, data_dir: Path = None) -> pd.Series:
    return pd.Series({p: conservation_score(family_alignment(fam_json["families"][p], data_dir)[1])
                      for p in fam_json["proteins"]}, name="conservation")


# --------------------------------------------------------------------------- #
# Task 3 - network analysis
# --------------------------------------------------------------------------- #
def generate_network(dataframe: pd.DataFrame, proteins: list[str] = None) -> nx.Graph:
    G = nx.Graph()
    if proteins:
        G.add_nodes_from(proteins)
    for _, r in dataframe.iterrows():
        G.add_edge(r["preferredName_A"], r["preferredName_B"], weight=float(r["score"]))
    return G


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Degree, betweenness, closeness, eigenvector, PageRank (unweighted, normalised)."""
    G = network_graph
    try:
        eig = nx.eigenvector_centrality(G, max_iter=1000)
    except nx.PowerIterationFailureConvergence:
        eig = nx.eigenvector_centrality_numpy(G)
    return pd.DataFrame({
        "Degree": nx.degree_centrality(G),
        "Betweenness": nx.betweenness_centrality(G),
        "Closeness": nx.closeness_centrality(G),
        "Eigenvector": eig,
        "PageRank": nx.pagerank(G),
    })
