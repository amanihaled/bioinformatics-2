import time
from pathlib import Path
import pandas as pd
import requests
import streamlit as st

EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EMAIL = "batrisyiaamani@graduate.utm.my"
SAMPLES = {
    "Escherichia phage lambda (NC_001416.1)": "NC_001416.1",
    "Escherichia phage phiX174 (NC_001422.1)": "NC_001422.1",
}
OTHER = "Other NCBI accession"
DEFAULT_READS = Path(__file__).parent / "data" / "lambda_sim_reads.fastq"

def naive(p, t):
    """Return every offset of pattern p in text t, checking each alignment."""
    m, n = len(p), len(t)
    offsets = []
    if m == 0 or m > n:
        return offsets
    for i in range(n - m + 1):
        j = 0
        while j < m and p[j] == t[i + j]:
            j += 1
        if j == m:
            offsets.append(i)
    return offsets


def boyer_moore(p, t):
    """Return every offset of p in t, using Boyer-Moore with the bad character rule."""
    m, n = len(p), len(t)
    offsets = []
    if m == 0 or m > n:
        return offsets

    table, seen = [], {}
    for j, c in enumerate(p):
        table.append(dict(seen))
        seen[c] = j

    i = 0
    while i <= n - m:
        j = m - 1
        while j >= 0 and p[j] == t[i + j]:
            j -= 1
        if j < 0:
            offsets.append(i)
            i += 1
        else:
            i += j - table[j].get(t[i + j], -1)
    return offsets


def revcomp(seq):
    """Reverse complement of a DNA string."""
    pair = {"A": "T", "T": "A", "C": "G", "G": "C", "N": "N"}
    return "".join(pair.get(base, "N") for base in reversed(seq))


ALGORITHMS = {"Naive": naive, "Boyer–Moore": boyer_moore}


@st.cache_data(show_spinner=False)
def fetch_genome(accession):
    """Download a nucleotide record from NCBI and return (description, sequence).

    Raises ValueError with a readable message if the accession cannot be used.
    """
    params = {"db": "nuccore", "id": accession, "rettype": "fasta",
              "retmode": "text", "email": EMAIL}
    try:
        reply = requests.get(EFETCH_URL, params=params, timeout=60)
    except requests.RequestException as e:
        raise ValueError(f"Could not reach NCBI: {e}") from e

    lines = reply.text.strip().splitlines()
    if reply.status_code != 200 or not lines or not lines[0].startswith(">"):
        raise ValueError(f"NCBI has no nucleotide record for '{accession}' "
                         f"(HTTP {reply.status_code}). Check the accession.")
    if any(line.startswith(">") for line in lines[1:]):
        raise ValueError("Please enter a single accession.")
    sequence = "".join(line.strip() for line in lines[1:]).upper()
    if not sequence:
        raise ValueError(f"The record '{accession}' contains no sequence.")
    return lines[0][1:], sequence


def parse_fastq(text):
    """Return a list of (name, bases) from the text of a FASTQ file."""
    lines = text.strip().splitlines()
    if not lines or len(lines) % 4 != 0:
        raise ValueError("Not a FASTQ file: each read must take exactly four lines.")
    reads = []
    for k in range(0, len(lines), 4):
        header, bases, plus = lines[k], lines[k + 1].strip().upper(), lines[k + 2]
        if not header.startswith("@") or not plus.startswith("+") or not bases:
            raise ValueError(f"Not a FASTQ file: problem near line {k + 1}.")
        words = header[1:].split()
        reads.append((words[0] if words else f"read{k // 4 + 1}", bases))
    return reads


def match_reads(reads, genome, algorithm, progress=None):
    """Match each read and its reverse complement.

    Returns (list of (forward offsets, reverse offsets), seconds spent matching).
    """
    find = ALGORITHMS[algorithm]
    hits, seconds = [], 0.0
    for k, (_, read) in enumerate(reads, 1):
        start = time.perf_counter()
        forward = find(read, genome)
        reverse = find(revcomp(read), genome)
        seconds += time.perf_counter() - start
        hits.append((forward, reverse))
        if progress:
            progress(k / len(reads))
    return hits, seconds


def strand_of(forward, reverse):
    if forward and reverse:
        return "both"
    if forward:
        return "forward"
    if reverse:
        return "reverse"
    return "no match"


def results_table(reads, hits):
    return pd.DataFrame([{
        "name": name,
        "matches": "yes" if f or r else "no",
        "count": len(f) + len(r),
        "strand": strand_of(f, r),
        "offsets": "; ".join(map(str, sorted(f + r))),
    } for (name, _), (f, r) in zip(reads, hits)])


def alignment_view(read, genome, offset, reverse, flank=10, width=60):
    """The read drawn under the part of the genome it matches."""
    pattern = revcomp(read) if reverse else read
    left = max(0, offset - flank)
    right = min(len(genome), offset + len(pattern) + flank)
    top = genome[left:right]
    pad = " " * (offset - left)
    mid = pad + "|" * len(pattern)
    bottom = pad + pattern
    label = "revcomp" if reverse else "read"
    blocks = []
    for k in range(0, len(top), width):
        blocks.append(f"genome  {left + k:>9}  {top[k:k + width]}")
        blocks.append(f"                   {mid[k:k + width]}")
        blocks.append(f"{label:<19}{bottom[k:k + width]}")
        blocks.append("")
    return "\n".join(blocks)


def render_genome_tab():
    choice = st.selectbox("Genome", list(SAMPLES) + [OTHER], key="sm_choice")
    accession = SAMPLES.get(choice)
    if accession is None:
        accession = st.text_input("Accession", key="sm_accession",
                                  placeholder="e.g. NC_001416.1").strip()

    if st.button("Retrieve genome", key="sm_fetch"):
        if not accession:
            st.warning("Please enter an accession.")
        else:
            st.session_state.pop("sm_genome", None)
            st.session_state.pop("sm_results", None)
            try:
                with st.spinner("Downloading from NCBI..."):
                    description, sequence = fetch_genome(accession)
                st.session_state["sm_genome"] = {
                    "accession": accession, "description": description, "sequence": sequence}
            except ValueError as e:
                st.error(str(e))

    genome = st.session_state.get("sm_genome")
    if genome is None:
        return
    seq = genome["sequence"]
    st.write("**Description:**", genome["description"])
    c1, c2 = st.columns(2)
    c1.metric("Length (bases)", f"{len(seq):,}")
    c2.metric("GC content", f"{100 * (seq.count('G') + seq.count('C')) / len(seq):.2f}%")


def render_matching_tab():
    genome = st.session_state.get("sm_genome")
    if genome is None:
        st.info("Retrieve a genome in the Genome tab first.")
        return
    seq = genome["sequence"]
    st.caption(f"Genome: {genome['description']} ({len(seq):,} bases). Offsets start at 0.")

    upload = st.file_uploader("Reads file (FASTQ): upload to replace the default",
                              type=["fastq", "fq"], key="sm_file")
    source = upload
    if source is None and DEFAULT_READS.exists():
        source = DEFAULT_READS
        st.caption(f"Using the included file **{DEFAULT_READS.name}**.")

    if source is not None:
        try:
            data = source.read_bytes() if source is DEFAULT_READS else source.getvalue()
            reads = parse_fastq(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            st.error(str(e))
            return

        how_many = st.number_input("Number of reads to match", min_value=1,
                                   max_value=len(reads), value=min(100, len(reads)),
                                   step=100, key="sm_n")
        choice = st.radio("Algorithm", ["Naive", "Boyer–Moore", "Both"], index=2,
                          horizontal=True, key="sm_algorithm")
        if len(seq) * how_many > 50_000_000:
            st.warning("This is a large job for pure Python and may take many minutes.")

        if st.button("Match reads", type="primary", key="sm_match"):
            selected = list(ALGORITHMS) if choice == "Both" else [choice]
            subset = reads[:int(how_many)]
            runs = {}
            for name in selected:
                bar = st.progress(0.0, text=f"{name}: matching...")
                runs[name] = match_reads(
                    subset, seq, name,
                    progress=lambda x: bar.progress(x, text=f"{name}: {x:.0%}"))
                bar.empty()
            st.session_state["sm_results"] = {
                "accession": genome["accession"], "description": genome["description"],
                "reads": subset, "runs": runs}

    results = st.session_state.get("sm_results")
    if results is None or results["accession"] != genome["accession"]:
        return
    reads, runs = results["reads"], results["runs"]

    columns = st.columns(len(runs))
    for column, (name, (hits, seconds)) in zip(columns, runs.items()):
        with column:
            st.subheader(name)
            st.metric("Execution time (s)", f"{seconds:.3f}")
            st.dataframe(results_table(reads, hits), hide_index=True)
    if len(runs) == 2:
        first, second = (hits for hits, _ in runs.values())
        if first == second:
            st.success("Both algorithms returned the same offsets for every read.")
        else:
            st.error("The two algorithms returned different offsets.")

    st.subheader("View one read")
    index = st.selectbox("Read", range(len(reads)), format_func=lambda i: reads[i][0],
                         key="sm_read")
    read = reads[index][1]
    forward, reverse = next(iter(runs.values()))[0][index]
    places = [(o, False) for o in forward] + [(o, True) for o in reverse]
    if not places:
        st.info("This read does not match the genome on either strand.")
        st.code(read, language=None)
        return
    offset, is_reverse = st.selectbox(
        "Match", places, key="sm_place",
        format_func=lambda x: f"offset {x[0]} ({'reverse' if x[1] else 'forward'} strand)")
    st.code(alignment_view(read, seq, offset, is_reverse), language=None)


def render_report_tab():
    results = st.session_state.get("sm_results")
    if results is None:
        st.info("Match some reads in the Matching tab first.")
        return
    reads, runs = results["reads"], results["runs"]
    hits = next(iter(runs.values()))[0]
    total = len(reads)
    forward = sum(1 for f, _ in hits if f)
    reverse_only = sum(1 for f, r in hits if r and not f)
    matched = forward + reverse_only

    def share(n):
        return f"{n} ({100 * n / total:.1f}%)"

    st.write("**Genome:**", results["description"])
    st.write(f"**Number of reads:** {total}")
    st.write("**Algorithm used:**", " and ".join(runs))

    c1, c2 = st.columns(2)
    c1.metric("Reads that match", share(matched))
    c2.metric("Reads that do not match", share(total - matched))
    c3, c4 = st.columns(2)
    c3.metric("Match on the forward strand", share(forward))
    c4.metric("Match only as reverse complement", share(reverse_only))

    st.subheader("Execution time")
    for column, name in zip(st.columns(2), ALGORITHMS):
        column.metric(name, f"{runs[name][1]:.3f} s" if name in runs else "not run")

    st.subheader("Results per read")
    table = results_table(reads, hits)[["name", "strand", "offsets"]]
    st.dataframe(table, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False),
                       file_name="sequence_matching_report.csv", mime="text/csv",
                       key="sm_download")


def render_sequence_matching():
    st.header("Sequence matching")
    tab1, tab2, tab3 = st.tabs(["1 · Genome", "2 · Matching", "3 · Report"])
    with tab1:
        render_genome_tab()
    with tab2:
        render_matching_tab()
    with tab3:
        render_report_tab()
