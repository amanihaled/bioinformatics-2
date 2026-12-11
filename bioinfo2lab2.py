import streamlit as st

from Bio import Entrez
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

Entrez.email = "batrisyiaamani@graduate.utm.my"

st.set_page_config(page_title="Bioinformatics Labs", layout="wide")
st.title('Lab 2 - BATRISYIA AMANI BINTI KHAIRUN HALED')


#LAB1
def retrieve_data(id):
    """Retrieve the protein record for the given ID."""
    handle = Entrez.efetch(db='protein', id=id, rettype='fasta', retmode='text')
    record = SeqIO.read(handle, 'fasta')
    handle.close()
    return record


def get_basic_analysis(sequence):
    seq_analysis = ProteinAnalysis(str(sequence))
    return {
        "length": len(sequence),
        "composition": seq_analysis.count_amino_acids(),
        "molecular_weight": seq_analysis.molecular_weight(),
        "isoelectric_point": seq_analysis.isoelectric_point(),
    }


def render_lab1():
    id = st.text_input('Enter Uniprot ID')
    retrieve = st.button('Retrieve')

    if retrieve:
        if id != "":
            try:
                #FOR LAB2 USAGE
                st.session_state["lab1_record"] = retrieve_data(id)
            except Exception as e:
                st.session_state.pop("lab1_record", None)
                st.error(f"Could not retrieve '{id}': {e}")
        else:
            st.warning('Please enter Uniprot ID')

    record = st.session_state.get("lab1_record")
    if record is not None:
        st.subheader("Basic Information")
        st.write("**Name:**", record.name)
        st.write("**Description:**", record.description)
        st.text_area("Sequence", str(record.seq), height=150)

        result = get_basic_analysis(record.seq)

        st.subheader("Basic Analysis")
        col1, col2, col3 = st.columns(3)
        col1.metric("Length (aa)", result["length"])
        col2.metric("Molecular weight (Da)", f"{result['molecular_weight']:.2f}")
        col3.metric("Isoelectric point", f"{result['isoelectric_point']:.2f}")

        st.subheader("Amino Acid Composition")
        st.bar_chart(result["composition"])


#LAB2
DIAG, UP, LEFT, STOP = 1, 2, 3, 0
ARROWS = {DIAG: "&#8598;", UP: "&#8593;", LEFT: "&#8592;", STOP: ""}


def clean_sequence(text):
    """Remove FASTA header lines, whitespace and digits; uppercase the rest."""
    lines = [l for l in text.splitlines() if not l.startswith(">")]
    return "".join(ch for ch in "".join(lines) if ch.isalpha()).upper()


def align(seq1, seq2, mode, match, mismatch, gap):
    """
    Needleman-Wunsch (mode='global') or Smith-Waterman (mode='local').

    Returns a dict with the score matrix, pointer matrix, the traceback path
    (list of (i, j) cells from the end of the alignment back to its start),
    the two aligned sequences and the final score.

    Tie-breaking during traceback: diagonal > up > left.
    For local alignment, the first cell holding the maximum score is used.
    """
    n, m = len(seq1), len(seq2)
    H = [[0] * (m + 1) for _ in range(n + 1)]
    P = [[STOP] * (m + 1) for _ in range(n + 1)]
    is_global = mode == "global"

    # Initialisation
    if is_global:
        for i in range(1, n + 1):
            H[i][0] = i * gap
            P[i][0] = UP
        for j in range(1, m + 1):
            H[0][j] = j * gap
            P[0][j] = LEFT

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if seq1[i - 1] == seq2[j - 1] else mismatch
            diag = H[i - 1][j - 1] + s
            up = H[i - 1][j] + gap
            left = H[i][j - 1] + gap

            best = max(diag, up, left)
            if not is_global and best <= 0:
                H[i][j] = 0
                P[i][j] = STOP
                continue

            H[i][j] = best
            if best == diag:
                P[i][j] = DIAG
            elif best == up:
                P[i][j] = UP
            else:
                P[i][j] = LEFT

    if is_global:
        i, j = n, m
    else:
        i, j, top = 0, 0, 0
        for a in range(n + 1):
            for b in range(m + 1):
                if H[a][b] > top:
                    top, i, j = H[a][b], a, b
    score = H[i][j]

    path = [(i, j)]
    a1, a2 = [], []
    while True:
        p = P[i][j]
        if p == STOP:
            break
        if p == DIAG:
            a1.append(seq1[i - 1])
            a2.append(seq2[j - 1])
            i, j = i - 1, j - 1
        elif p == UP:
            a1.append(seq1[i - 1])
            a2.append("-")
            i -= 1
        else:
            a1.append("-")
            a2.append(seq2[j - 1])
            j -= 1
        path.append((i, j))

    return {
        "H": H,
        "P": P,
        "path": path,
        "aligned1": "".join(reversed(a1)),
        "aligned2": "".join(reversed(a2)),
        "score": score,
    }


def matrix_html(seq1, seq2, H, P, path):
    """Render the score matrix as an HTML table with the traceback path highlighted."""
    on_path = set(path)
    start, end = path[0], path[-1]
    th = "padding:4px 8px;text-align:center;font-weight:bold;opacity:.75;"
    td = "padding:4px 8px;text-align:center;border:1px solid rgba(128,128,128,.35);"

    rows = ["<tr><th style='%s'></th><th style='%s'>-</th>%s</tr>" % (
        th, th, "".join("<th style='%s'>%s</th>" % (th, c) for c in seq2))]
    for i in range(len(seq1) + 1):
        label = "-" if i == 0 else seq1[i - 1]
        cells = ["<th style='%s'>%s</th>" % (th, label)]
        for j in range(len(seq2) + 1):
            style = td
            if (i, j) in on_path:
                style += "background:rgba(41,181,232,.55);font-weight:bold;"
            if (i, j) == start:
                style += "outline:2px solid #fdd835;"
            elif (i, j) == end:
                style += "outline:2px solid #43a047;"
            cells.append("<td style='%s'><span style='opacity:.6'>%s</span> %d</td>"
                         % (style, ARROWS[P[i][j]], H[i][j]))
        rows.append("<tr>%s</tr>" % "".join(cells))
    return ("<div style='overflow:auto;max-height:600px'>"
            "<table style='border-collapse:collapse;font-family:monospace'>%s</table></div>"
            % "".join(rows))


def midline(a1, a2):
    return "".join("|" if x == y and x != "-" else " " for x, y in zip(a1, a2))


def render_alignment_text(a1, a2, width=60):
    mid = midline(a1, a2)
    blocks = []
    for k in range(0, len(a1), width):
        blocks.append("Seq1  " + a1[k:k + width])
        blocks.append("      " + mid[k:k + width])
        blocks.append("Seq2  " + a2[k:k + width])
        blocks.append("")
    return "\n".join(blocks)


def render_lab2():
    st.write("Pairwise sequence alignment using **Needleman-Wunsch** (global) and "
             "**Smith-Waterman** (local), implemented without any alignment library.")

    #FROM LAB1
    record = st.session_state.get("lab1_record")
    if record is not None:
        c1, c2, _ = st.columns([1, 1, 3])
        if c1.button("Use Lab 1 sequence as Sequence 1"):
            st.session_state["seq1_input"] = str(record.seq)
        if c2.button("Use Lab 1 sequence as Sequence 2"):
            st.session_state["seq2_input"] = str(record.seq)

    col_a, col_b = st.columns(2)
    seq1_raw = col_a.text_area("Sequence 1", key="seq1_input", height=120,
                               placeholder="e.g. GATTACA (FASTA format accepted)")
    seq2_raw = col_b.text_area("Sequence 2", key="seq2_input", height=120,
                               placeholder="e.g. GCATGCU (FASTA format accepted)")

    mode_label = st.radio("Alignment type", ["Global (Needleman-Wunsch)", "Local (Smith-Waterman)"],
                          horizontal=True)
    mode = "global" if mode_label.startswith("Global") else "local"

    s1, s2, s3 = st.columns(3)
    match = s1.number_input("Score for match", value=1, step=1)
    mismatch = s2.number_input("Score for mismatch", value=-1, step=1)
    gap = s3.number_input("Score for gap", value=-2, step=1)

    if not st.button("Align", type="primary"):
        return

    seq1, seq2 = clean_sequence(seq1_raw), clean_sequence(seq2_raw)
    if not seq1 or not seq2:
        st.warning("Please enter both sequences.")
        return
    if len(seq1) * len(seq2) > 250_000:
        st.warning("Sequences are too long for this demo (limit: about 500 x 500).")
        return

    res = align(seq1, seq2, mode, match, mismatch, gap)

    st.subheader("Alignment Score")
    st.metric("Score", res["score"])

    st.subheader("Aligned Sequences")
    a1, a2 = res["aligned1"], res["aligned2"]
    if a1:
        st.code(render_alignment_text(a1, a2), language=None)
        matches = sum(1 for x, y in zip(a1, a2) if x == y and x != "-")
        gaps = a1.count("-") + a2.count("-")
        c1, c2, c3 = st.columns(3)
        c1.metric("Alignment length", len(a1))
        c2.metric("Identity", f"{matches}/{len(a1)} ({100 * matches / len(a1):.1f}%)")
        c3.metric("Gaps", gaps)
    else:
        st.info("No positive-scoring local alignment was found for these scores.")

    st.subheader("Alignment Matrix and Backtrace Path")
    st.caption("Highlighted cells = backtrace path (red outline: where the traceback starts, "
               "green outline: where it ends). Arrows show the pointer stored in each cell: "
               "diagonal, up, left.")
    show_path = st.checkbox("Highlight backtrace path", value=True)
    path = res["path"] if show_path else []
    if show_path:
        st.markdown(matrix_html(seq1, seq2, res["H"], res["P"], path), unsafe_allow_html=True)
    else:
        st.markdown(matrix_html(seq1, seq2, res["H"], res["P"], [(-1, -1)]), unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Lab 1 - Protein Retrieval", "Lab 2 - Pairwise Alignment"])
with tab1:
    render_lab1()
with tab2:
    render_lab2()
