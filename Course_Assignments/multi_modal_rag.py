from collections import Counter
from unstructured.partition.pdf import partition_pdf
from unstructured.documents.elements import Title, NarrativeText, ListItem, Table, Image, Figure

#pdf parsing
elements = partition_pdf(
    filename="annual report.pdf",
     strategy="hi ",
     extract_image
     )
