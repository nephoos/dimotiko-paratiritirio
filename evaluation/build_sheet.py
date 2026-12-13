"""Φτιάχνει ή επεκτείνει το φύλλο αξιολόγησης evaluation/private/evaluation.xlsx.

Τρέχει την αναζήτηση της εφαρμογής για 20 ερωτήσεις σε όλους τους δήμους και
μαζεύει 20 συνόψεις της Αθήνας. Το xlsx περιέχει αποσπάσματα από το gated dataset,
γι' αυτό ο φάκελος private/ δεν ανεβαίνει στο GitHub (.gitignore).

Αν το xlsx υπάρχει ήδη, ΔΕΝ ξαναγράφεται: κρατιούνται όλες οι υπάρχουσες γραμμές
με τις βαθμολογίες και τα σχόλιά τους, και προστίθενται μόνο οι ερωτήσεις και οι
συνεδριάσεις που λείπουν (και η στήλη «Γιατί όχι σχετικό» αν λείπει). Πριν από
κάθε αλλαγή κρατιέται αντίγραφο ασφαλείας με χρονοσφραγίδα στον ίδιο φάκελο.

Εκκίνηση (από τη ρίζα του project): python evaluation/build_sheet.py
"""

import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
OUTPUT = Path(__file__).parent / "private" / "evaluation.xlsx"

SEARCH_MODEL = "intfloat/multilingual-e5-small"  # ίδιο με το app.py
TOP_K = 5

# Οι 10 αρχικές ερωτήσεις (Prompt 10) και οι 10 νέες (Prompt 12)
INITIAL_QUERIES = [
    "παιδική φτώχεια", "καθαριότητα", "ποδηλατόδρομος", "αδέσποτα ζώα",
    "ηλεκτροφωτισμός", "στέγαση", "προσβασιμότητα ΑμεΑ", "σχολικά κτίρια",
    "κυκλοφοριακό", "πάρκα και πράσινο",
]
NEW_QUERIES = [
    "ανακύκλωση", "δημοτική αστυνομία", "αθλητικές εγκαταστάσεις", "προϋπολογισμός",
    "ηλικιωμένοι", "πολιτιστικές εκδηλώσεις", "στάθμευση", "αντιπλημμυρικά έργα",
    "τουρισμός", "πυροπροστασία",
]
QUERIES = INITIAL_QUERIES + NEW_QUERIES

# Συνεδριάσεις της Αθήνας με ποικιλία: μικρές και μεγάλες, Δημοτικό Συμβούλιο,
# ειδικές συνεδριάσεις και επιτροπές, από όλους τους μήνες, κάποιες με ψήφους κατά.
INITIAL_MEETINGS = [
    "may29_2026",    # ΔΣ, 2 θέματα, με ψήφους κατά
    "mar16_2026",    # 11 θέματα
    "feb16_2026",    # 25 θέματα, 6 με ψήφους κατά
    "feb26_2026",    # ΔΣ, 51 θέματα
    "may18_3_2026",  # ΔΣ, 126 θέματα (η μεγαλύτερη)
]
NEW_MEETINGS = [
    "jan5_2026",     # Ειδική Συνεδρίαση ΔΣ, 2 θέματα
    "jan14_2026",    # ΔΣ, 62 θέματα
    "jan19_2026",    # 88 θέματα
    "feb26_2_2026",  # Ειδική Συνεδρίαση Λογοδοσίας, 6 θέματα
    "feb19_2026",    # 16 θέματα
    "feb9_2_2026",   # 81 θέματα
    "mar23_2026",    # ΔΣ, 63 θέματα, 10 με ψήφους κατά
    "mar30_2026",    # 10 θέματα
    "mar19_2026",    # 23 θέματα
    "apr20_3_2026",  # ΔΣ [Διεκόπη], 61 θέματα, 4 με ψήφους κατά
    "apr22_2_2026",  # 25 θέματα, 1 με ψήφους κατά
    "apr20_2026",    # Ειδική Συνεδρίαση Λογοδοσίας, 7 θέματα
    "may25_2026",    # ΔΣ, 68 θέματα, 12 με ψήφους κατά
    "may7_2_2026",   # 24 θέματα, 4 με ψήφους κατά
    "may18_2026",    # 2 θέματα
]
MEETINGS = INITIAL_MEETINGS + NEW_MEETINGS

RELEVANT = "Σχετικό; (1=ναι, 0=όχι)"
WHY_NOT = "Γιατί όχι σχετικό"
SEARCH_HEADERS = ["Ερώτηση", "Θέση (1-5)", "Δήμος", "Ημερομηνία", "Τίτλος θέματος",
                  "Απόσπασμα", RELEVANT, WHY_NOT]
SEARCH_WIDTHS = [20, 10, 16, 13, 45, 100, 14, 30]
SEARCH_SCORES = {RELEVANT, WHY_NOT}

SUMMARY_HEADERS = ["Ημερομηνία", "Όνομα συνεδρίασης", "Link στο OpenCouncil", "Σύνοψη",
                   "Θέματα και ψηφοφορίες", "Ακρίβεια (1-5)", "Πληρότητα (1-5)",
                   "Επινοήσεις; (ναι/όχι)", "Σχόλια"]
SUMMARY_WIDTHS = [12, 22, 26, 80, 80, 11, 11, 13, 40]
SUMMARY_SCORES = {"Ακρίβεια (1-5)", "Πληρότητα (1-5)", "Επινοήσεις; (ναι/όχι)", "Σχόλια"}

HEADER_FILL = PatternFill("solid", fgColor="DDEBF7")
SCORE_FILL = PatternFill("solid", fgColor="FFF2CC")  # οι στήλες που συμπληρώνει ο αξιολογητής
WRAP = Alignment(wrap_text=True, vertical="top")


def search(chunks, embeddings, model, query, top_k=TOP_K):
    """Ίδια λογική με το search() του app.py, σε όλους τους δήμους."""
    query_emb = model.encode(f"query: {query}", normalize_embeddings=True)
    scores = embeddings @ query_emb
    best = np.argsort(-scores)[:top_k]
    return chunks.iloc[best]


def vote_text(row):
    """Ίδιο κείμενο ψηφοφορίας με το app.py."""
    votes = [row["votes_for"], row["votes_against"], row["votes_abstain"]]
    votes = [0 if pd.isna(v) else int(v) for v in votes]
    if sum(votes) == 0:
        return "Δεν καταγράφηκε ψηφοφορία"
    return f"Υπέρ {votes[0]} · Κατά {votes[1]} · Λευκά {votes[2]}"


def search_rows(queries):
    if not queries:
        return []
    from sentence_transformers import SentenceTransformer

    chunks = pd.read_parquet(DATA_DIR / "search_chunks.parquet")
    embeddings = np.load(DATA_DIR / "search_embeddings.npy")
    model = SentenceTransformer(SEARCH_MODEL, device="cpu")

    rows = []
    for query in queries:
        results = search(chunks, embeddings, model, query)
        for position, r in enumerate(results.itertuples(), start=1):
            rows.append([
                query, position, r.city_name, f"{r.meeting_date:%d/%m/%Y}",
                r.subject_name, r.text, None, None,
            ])
    return rows


def summary_rows(meeting_ids):
    if not meeting_ids:
        return []
    summaries = json.loads((ROOT / "summaries" / "athens.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(
        DATA_DIR / "open_council_20260603.parquet",
        columns=["city_id", "meeting_id", "meeting_url", "subject_name",
                 "agenda_item_index", "votes_for", "votes_against", "votes_abstain"],
    )
    df = df[df["city_id"] == "athens"]

    rows = []
    for meeting_id in meeting_ids:
        summary = summaries[meeting_id]
        subjects = df[df["meeting_id"] == meeting_id].copy()
        subjects["order"] = pd.to_numeric(subjects["agenda_item_index"], errors="coerce")
        subjects = subjects.sort_values("order", na_position="last")
        agenda = "\n".join(
            f"{i}. {s['subject_name']} — {vote_text(s)}"
            for i, (_, s) in enumerate(subjects.iterrows(), start=1)
        )
        rows.append([
            summary["meeting_date"][:10], summary["meeting_name"],
            subjects["meeting_url"].iloc[0], summary["summary"], agenda,
            None, None, None, None,
        ])
    return rows


def style_row(ws, row_idx, headers, score_columns):
    for col, header in enumerate(headers, start=1):
        cell = ws.cell(row_idx, col)
        cell.alignment = WRAP
        if row_idx == 1:
            cell.font = Font(bold=True)
            cell.fill = HEADER_FILL
        elif header in score_columns:
            cell.fill = SCORE_FILL


def prepare_sheet(wb, title, headers, widths, score_columns):
    """Επιστρέφει το φύλλο. Αν δεν υπάρχει, το φτιάχνει· αν υπάρχει, προσθέτει
    μόνο τις στήλες που λείπουν στο τέλος, χωρίς να πειράξει τις υπάρχουσες."""
    if title not in wb.sheetnames:
        ws = wb.create_sheet(title)
        ws.append(headers)
        style_row(ws, 1, headers, score_columns)
        for col, width in enumerate(widths, start=1):
            ws.column_dimensions[ws.cell(1, col).column_letter].width = width
        ws.freeze_panes = "A2"
        return ws

    ws = wb[title]
    existing = [c.value for c in ws[1]]
    for header, width in zip(headers, widths):
        if header in existing:
            continue
        col = len(existing) + 1
        existing.append(header)
        ws.cell(1, col, header)
        ws.column_dimensions[ws.cell(1, col).column_letter].width = width
        for row_idx in range(1, ws.max_row + 1):  # μορφοποίηση μόνο της νέας στήλης
            cell = ws.cell(row_idx, col)
            cell.alignment = WRAP
            if row_idx == 1:
                cell.font = Font(bold=True)
                cell.fill = HEADER_FILL
            elif header in score_columns:
                cell.fill = SCORE_FILL
    if existing[:len(headers)] != headers:
        raise SystemExit(f"Οι στήλες του φύλλου «{title}» δεν είναι οι αναμενόμενες: {existing}")
    ws.freeze_panes = "A2"  # παγωμένη μόνο η γραμμή επικεφαλίδων
    return ws


def append_rows(ws, rows, headers, score_columns):
    for row in rows:
        ws.append(row)
        style_row(ws, ws.max_row, headers, score_columns)


def meeting_id_from_url(url):
    return str(url).rstrip("/").split("/")[-1]


INSTRUCTIONS = [
    ["Πώς βαθμολογώ"],
    [""],
    ["Γενικά"],
    ["• Βαθμολογώ ΜΟΝΟ τις γραμμές που έχουν κενά κίτρινα κελιά. Οι γραμμές που έχουν ήδη βαθμολογία είναι από την πρώτη αξιολόγηση και δεν τις αλλάζω."],
    ["• Συμπληρώνω μόνο τις κίτρινες στήλες. Δεν αλλάζω τις άλλες στήλες ούτε τη σειρά των γραμμών."],
    ["• Αφήνω κενό ό,τι δεν μπορώ να κρίνω· το κενό δεν μετράει στους υπολογισμούς."],
    [""],
    ["Φύλλο «Αναζήτηση» (20 ερωτήσεις × 5 αποτελέσματα)"],
    ["• Για κάθε ερώτηση υπάρχουν τα 5 πρώτα αποτελέσματα της αναζήτησης σε όλους τους δήμους."],
    ["• Στη στήλη «Σχετικό;» γράφω 1 αν το απόσπασμα (ή ο τίτλος του θέματος) αφορά πραγματικά το θέμα της ερώτησης, αλλιώς 0."],
    ["• Παράδειγμα: για «ποδηλατόδρομος», ένα απόσπασμα για ποδηλατόδρομο στην παραλία = 1· ένα απόσπασμα για στάθμευση αυτοκινήτων χωρίς αναφορά σε ποδήλατα = 0."],
    ["• Κρίνω το νόημα, όχι αν εμφανίζεται ακριβώς η λέξη."],
    ["• Στη στήλη «Γιατί όχι σχετικό» γράφω, ΜΟΝΟ όταν βάζω 0, έναν σύντομο λόγο με λίγες λέξεις. Τη συμπληρώνω και για τα παλιά 0 της πρώτης αξιολόγησης."],
    ["• Χρησιμοποιώ, όσο γίνεται, τις ίδιες διατυπώσεις, ώστε να ομαδοποιούνται οι λόγοι στα αποτελέσματα. Π.χ.: «άλλο θέμα με κοινή λέξη», «διαδικαστικό απόσπασμα», «γενική αναφορά χωρίς ουσία», «πολύ μικρό απόσπασμα»."],
    ["• Όταν βάζω 1, αφήνω τη στήλη «Γιατί όχι σχετικό» κενή."],
    ["• Από αυτά υπολογίζεται το Precision@5: πόσα από τα 5 αποτελέσματα ήταν σχετικά (π.χ. 3 στα 5 = 0,6)."],
    [""],
    ["Φύλλο «Συνόψεις» (20 συνεδριάσεις της Αθήνας)"],
    ["• Διαβάζω τη σύνοψη και τη συγκρίνω με τους τίτλους των θεμάτων και τις ψηφοφορίες (και, αν χρειαστεί, με τη συνεδρίαση στο OpenCouncil από το link)."],
    ["• Ακρίβεια (1-5): είναι σωστά όσα γράφει; 5 = όλα σωστά, 3 = κάποια λάθη, 1 = πολλά ή σοβαρά λάθη."],
    ["• Πληρότητα (1-5): καλύπτει τα σημαντικά θέματα και τις διαφωνίες; 5 = όλα τα σημαντικά, 3 = λείπουν αρκετά, 1 = λείπουν τα περισσότερα."],
    ["• Επινοήσεις; (ναι/όχι): «ναι» αν η σύνοψη αναφέρει κάτι που δεν υπάρχει στα δεδομένα (π.χ. όνομα, αριθμό, απόφαση ή ψηφοφορία που δεν έγινε)."],
    ["• Σχόλια: σύντομα, με δικά μου λόγια (π.χ. «λάθος αριθμός ψήφων στο θέμα 2»). Όχι αντιγραφή μεγάλων αποσπασμάτων."],
    [""],
    ["Μετά"],
    ["• Αποθηκεύω το αρχείο (ίδιο όνομα, ίδια θέση) και τρέχω: python evaluation/compute_results.py"],
    ["• Δημιουργείται το evaluation/EVALUATION.md με τα αποτελέσματα."],
]
INSTRUCTION_HEADINGS = {line[0] for line in INSTRUCTIONS
                        if line[0] and not line[0].startswith("•")}


def write_instructions(wb):
    """Ξαναγράφει το φύλλο «Οδηγίες» (δεν έχει βαθμολογίες)."""
    index = len(wb.sheetnames)
    if "Οδηγίες" in wb.sheetnames:
        index = wb.sheetnames.index("Οδηγίες")
        del wb["Οδηγίες"]
    ws = wb.create_sheet("Οδηγίες", index)
    for line in INSTRUCTIONS:
        ws.append(line)
    ws.column_dimensions["A"].width = 120
    for row in ws.iter_rows():
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
        if row[0].value in INSTRUCTION_HEADINGS:
            row[0].font = Font(bold=True, size=14 if row[0].row == 1 else 12)


def main():
    if OUTPUT.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = OUTPUT.with_name(f"evaluation_backup_{stamp}.xlsx")
        shutil.copy2(OUTPUT, backup)
        print(f"Αντίγραφο ασφαλείας: {backup}")
        wb = load_workbook(OUTPUT)
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        wb = Workbook()
        wb.remove(wb.active)

    # Αναζήτηση: προστίθενται μόνο οι ερωτήσεις που δεν υπάρχουν ήδη
    ws = prepare_sheet(wb, "Αναζήτηση", SEARCH_HEADERS, SEARCH_WIDTHS, SEARCH_SCORES)
    done = {ws.cell(r, 1).value for r in range(2, ws.max_row + 1)}
    missing = [q for q in QUERIES if q not in done]
    append_rows(ws, search_rows(missing), SEARCH_HEADERS, SEARCH_SCORES)
    print(f"Αναζήτηση: προστέθηκαν {len(missing)} ερωτήσεις {missing}")

    # Συνόψεις: προστίθενται μόνο οι συνεδριάσεις που δεν υπάρχουν ήδη
    ws = prepare_sheet(wb, "Συνόψεις", SUMMARY_HEADERS, SUMMARY_WIDTHS, SUMMARY_SCORES)
    done = {meeting_id_from_url(ws.cell(r, 3).value) for r in range(2, ws.max_row + 1)}
    missing = [m for m in MEETINGS if m not in done]
    first_new = ws.max_row + 1
    append_rows(ws, summary_rows(missing), SUMMARY_HEADERS, SUMMARY_SCORES)
    for r in range(first_new, ws.max_row + 1):
        cell = ws.cell(r, 3)
        cell.hyperlink = cell.value
        cell.font = Font(color="0563C1", underline="single")
    print(f"Συνόψεις: προστέθηκαν {len(missing)} συνεδριάσεις {missing}")

    write_instructions(wb)
    wb.save(OUTPUT)
    print(f"Αποθηκεύτηκε: {OUTPUT}")


if __name__ == "__main__":
    main()
