"""Small text helpers shared by the build script and the workflow."""
import re
import unicodedata


def norm_name(name):
    """Case/diacritic/whitespace-insensitive key: 'Waldenström' == 'waldenstrom' (item-03 09_l1_extract.norm)."""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("’", "'")
    return re.sub(r"\s+", " ", s).strip().lower()


def flat(s):
    """Tabs/newlines -> spaces, as the item-03 TSV files stored every text field."""
    return str(s if s is not None else "").replace("\t", " ").replace("\n", " ")


def mentions_gene(text, terms):
    if not text:
        return False
    for t in terms:
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])", text, re.I if len(t) > 5 else 0):
            return True
    return False
