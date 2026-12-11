import streamlit as st

from Bio import Entrez
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis

st.title('Lab 1 - BATRISYIA AMANI BINTI KHAIRUN HALED')

id = st.text_input('Enter Uniprot ID')
retrieve = st.button('Retrieve')

Entrez.email = "batrisyiaamani@graduate.utm.my"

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

if retrieve:
    if id != "":
        try:
            record = retrieve_data(id)
        except Exception as e:
            st.error(f"Could not retrieve '{id}': {e}")
        else:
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
    else:
        st.warning('Please enter Uniprot ID')
